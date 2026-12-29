"""Nhan du lieu realtime tu gian 608 (ESP32 qua USB) cho demo: song piezo / mic, rpm, doan gan nhat de chan doan, luu file.

Goi cua firmware giam_sat_vong_bi.ino (little-endian): 'B''R''G' | loai u8 (1 piezo, 2 mic, 3 rpm) | n u16 | seq u32 |
n x int16. Piezo 20 kHz = (raw 12 bit - 2048) x 16, mic 16 kHz, rpm 4 goi/giay.
Goi piezo mat duoc lap bang gia tri HONG (khong chia het cho 16): truc thoi gian van dung va ban_thu.mau_hong tu bo cac
ban ghi co cho mat, thay vi noi hai doan tin hieu roi nhau.
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FS_P, FS_M = 20000, 16000
PIEZO, MIC, RPM = 1, 2, 3
HONG = 1                                 # khong chia het cho 16 -> ban_thu.mau_hong nhan ra
DEM_S = 60.0                             # giay giu trong bo nho
RPM_QUAY, RPM_LO, RPM_HI = 100, 1730, 1797
RPM_CU = 1.0                             # khong co goi rpm trong 1 s -> coi nhu truc dung
LUU_S = 10.0
GHI_TOI_DA_S, BO_CUOI_S = 600.0, 1.5     # luot ghi tu dong: toi da 10 phut, bo 1,5 s cuoi (truc dang giam toc)
GIA_LAP = "gia-lap"
BAC_608 = {"normal": None, "outer": 2.574, "inner": 4.426, "ball": 3.514}


def goi(loai: int, seq: int, d) -> bytes:
    d = np.asarray(d, dtype="<i2")
    return b"BRG" + struct.pack("<BHI", loai, d.size, seq & 0xFFFFFFFF) + d.tobytes()


def tach_goi(b: bytearray) -> list[tuple[int, int, np.ndarray]]:
    """Lay cac goi tron ven o dau b (xoa phan da dung) -> [(loai, seq, int16)]. Byte rac duoc bo qua."""
    ra, i, L = [], 0, len(b)
    while True:
        k = b.find(b"BRG", i)
        if k < 0:
            i = max(i, L - 2)
            break
        if L - k < 10:
            i = k
            break
        loai, n, seq = struct.unpack_from("<BHI", b, k + 3)
        if not ((loai in (PIEZO, MIC) and 0 < n <= 1024) or (loai == RPM and n == 1)):
            i = k + 3
            continue
        if k + 10 + 2 * n > L:
            i = k
            break
        ra.append((loai, seq, np.frombuffer(bytes(b[k + 10:k + 10 + 2 * n]), "<i2")))
        i = k + 10 + 2 * n
    del b[:i]
    return ra


class Vong:
    """Bo dem vong int16; tong = so mau da ghi tu dau."""

    def __init__(self, n: int):
        self.a, self.tong = np.zeros(int(n), np.int16), 0

    def ghi(self, x: np.ndarray) -> None:
        x = x[-self.a.size:]
        i = self.tong % self.a.size
        k = min(x.size, self.a.size - i)
        self.a[i:i + k] = x[:k]
        self.a[:x.size - k] = x[k:]
        self.tong += x.size

    def cuoi(self, n: int) -> np.ndarray:
        n = int(min(n, self.tong, self.a.size))
        i = self.tong % self.a.size
        return self.a[np.arange(i - n, i) % self.a.size]


class BoNhan:
    """Trang thai cua mot luong goi. nap() khong doc cong nen kiem thu truc tiep duoc."""

    def __init__(self, dong_ho=time.monotonic, khi_ghi_xong=None):
        self.dong_ho, self.khi_ghi_xong = dong_ho, khi_ghi_xong
        self.khoa = threading.RLock()
        self.tu_ghi = False
        self.moi()

    def moi(self) -> None:
        with self.khoa:
            self.b = bytearray()
            self.p, self.m = Vong(DEM_S * FS_P), Vong(DEM_S * FS_M)
            self.rpms: deque = deque(maxlen=int(GHI_TOI_DA_S * 5))
            self.cho: dict[int, int] = {}
            self.mat = {PIEZO: 0, MIC: 0}
            self.quay_tu: int | None = None                   # chi so mau piezo luc truc bat dau quay
            self.quay_luc: float | None = None
            self.dung_luc: float | None = None
            self.ghi: dict | None = None

    # ------------------------------------------------------------ nhan
    def nap(self, chunk: bytes) -> None:
        with self.khoa:
            self.b += chunk
            for loai, seq, d in tach_goi(self.b):
                self._goi(loai, seq, d)
            self._dieu_khien()

    def _goi(self, loai: int, seq: int, d: np.ndarray) -> None:
        if loai == RPM:
            self.rpms.append((self.dong_ho(), int(d[0])))
            return
        v, fs = (self.p, FS_P) if loai == PIEZO else (self.m, FS_M)
        thieu = (seq - self.cho.get(loai, seq)) & 0xFFFFFFFF
        self.cho[loai] = (seq + d.size) & 0xFFFFFFFF
        if thieu:
            self.mat[loai] += 1
            if thieu <= fs:                                    # mat duoi 1 s: lap cho trong
                d = np.r_[np.full(thieu, HONG if loai == PIEZO else 0, np.int16), d]
            elif loai == PIEZO:                                # ESP32 khoi dong lai hoac mat lau: cat dut
                self.quay_tu = self.quay_luc = None
                self._ket_thuc_ghi()
        v.ghi(d)
        if self.ghi:
            self.ghi["p" if loai == PIEZO else "m"].append(d)

    def rpm(self) -> int:
        with self.khoa:
            if not self.rpms or self.dong_ho() - self.rpms[-1][0] > RPM_CU:
                return 0
            return max(0, self.rpms[-1][1])

    def _dieu_khien(self) -> None:
        t, r = self.dong_ho(), self.rpm()
        if r >= RPM_QUAY:
            self.dung_luc = None
            if self.quay_tu is None:
                self.quay_tu, self.quay_luc = self.p.tong, t
            if self.tu_ghi and self.ghi is None and t - self.quay_luc >= 1.0:
                self.ghi = {"p": [], "m": [], "t0": t, "luc": datetime.now()}
        else:
            self.quay_tu = self.quay_luc = None
            self.dung_luc = self.dung_luc or t
        if self.ghi and ((self.dung_luc and t - self.dung_luc >= 0.5) or t - self.ghi["t0"] >= GHI_TOI_DA_S):
            self._ket_thuc_ghi()

    def _ket_thuc_ghi(self) -> None:
        g, self.ghi = self.ghi, None
        if not g or not g["p"]:
            return
        p, m = np.concatenate(g["p"]), np.concatenate(g["m"] or [np.zeros(0, np.int16)])
        p, m = p[:max(0, len(p) - int(BO_CUOI_S * FS_P))], m[:max(0, len(m) - int(BO_CUOI_S * FS_M))]
        if len(p) >= 2 * FS_P and self.khi_ghi_xong:
            self.khi_ghi_xong({"raw": p, "mic": m, "luc": g["luc"], **self._rpm_tu(g["t0"])})

    def dung_ghi(self) -> None:
        with self.khoa:
            self._ket_thuc_ghi()

    def _rpm_tu(self, t0: float) -> dict:
        r = [v for t, v in self.rpms if t >= t0 and v >= RPM_QUAY] or [0]
        return {"rpm": float(np.median(r)), "rpm_min": min(r), "rpm_max": max(r)}

    # ------------------------------------------------------------ lay ra
    def quay_s(self) -> float:
        with self.khoa:
            return 0.0 if self.rpm() < RPM_QUAY or self.quay_tu is None else (self.p.tong - self.quay_tu) / FS_P

    def doan(self, giay: float) -> dict | None:
        """Doan piezo + mic gan nhat, chi tinh luc truc dang quay lien tuc. None neu truc dang dung."""
        with self.khoa:
            s = min(giay, self.quay_s(), DEM_S)
            if s <= 0:
                return None
            return {"raw": self.p.cuoi(round(s * FS_P)), "mic": self.m.cuoi(round(s * FS_M)), "luc": datetime.now(),
                    **self._rpm_tu(self.dong_ho() - s)}

    def anh_chup(self) -> dict:
        """So lieu de ve: 100 ms song piezo (V) va mic, bao 5 s (50 diem/giay), rpm, ti le mau hong 2 s."""
        from ban_thu import mau_hong
        with self.khoa:
            p, m = self.p.cuoi(5 * FS_P), self.m.cuoi(FS_M // 10)
            ra = {"rpm": self.rpm(), "quay_s": round(self.quay_s(), 1), "mat": self.mat[PIEZO],
                  "ghi_s": round(self.dong_ho() - self.ghi["t0"], 1) if self.ghi else None}
        v = (p / 16.0 + 2048.0) * 3.3 / 4095.0
        n = len(v) // 400 * 400
        e = v[len(v) - n:].reshape(-1, 400)
        gan = p[-2 * FS_P:]
        ra.update(p=np.round(v[-FS_P // 10:], 3).tolist(), m=np.round(m / 32768.0, 4).tolist(),
                  mn=np.round(e.min(1), 3).tolist() if n else [], mx=np.round(e.max(1), 3).tolist() if n else [],
                  hong=round(float(mau_hong(gan).mean()) * 100, 2) if len(gan) else 0.0)
        return ra


# ---------------------------------------------------------------- luu file (cung dinh dang web_giam_sat.py)
def _sach(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "", str(s or "").replace(" ", "_"))[:30]


def _ghi_wav(f: Path, fs: int, x: np.ndarray) -> None:
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(np.asarray(x, "<i2").tobytes())


def luu(goc, d: dict, nhan: str, ma: str, loai: str, gia_lap: bool = False) -> Path:
    """Ghi piezo.wav, mic.wav, thong_tin.json vao thu muc moi <nhan>_<ma>_<loai>_<thoi gian>_<rpm>rpm; khong ghi de."""
    nhan = "gia_lap" if gia_lap else _sach(nhan) or "chua_gan"
    ten = "_".join(x for x in (nhan, _sach(ma), loai, f"{d['luc']:%Y%m%d_%H%M%S}", f"{d['rpm']:.0f}rpm") if x)
    goc = Path(goc).expanduser()
    goc.mkdir(parents=True, exist_ok=True)
    k = 1
    while True:
        out = goc / (ten if k == 1 else f"{ten}_{k}")
        try:
            out.mkdir()
            break
        except FileExistsError:
            k += 1
    _ghi_wav(out / "piezo.wav", FS_P, d["raw"])
    if len(d["mic"]):
        _ghi_wav(out / "mic.wav", FS_M, d["mic"])
    info = {"loai": "cat 10 giay" if loai == "cat10s" else "toan bo luot chay", "nguon": "demo realtime", "gia_lap": gia_lap,
            "bat_dau": f"{d['luc']:%Y-%m-%d %H:%M:%S}", "thoi_luong_s": round(len(d["raw"]) / FS_P, 2),
            "nhan": nhan, "ma_vong_bi": _sach(ma), "fs_piezo_Hz": FS_P, "fs_mic_Hz": FS_M,
            "rpm_trung_vi": round(d["rpm"]), "rpm_min": d["rpm_min"], "rpm_max": d["rpm_max"],
            "vong_bi": {"ma": "608", "so_bi": 7, "d_mm": 3.969, "D_mm": 15.0}}
    (out / "thong_tin.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------- gia lap ESP32
class GiaLap:
    """Phat goi nhu firmware: truc quay deu, xung loi theo loai. Chi de thu giao dien, khong noi gi ve do dung cua mo hinh."""

    def __init__(self, loi: str = "outer", rpm: float = 1760.0, dong_ho=time.monotonic, bo_moi: int = 0, seed: int = 0):
        self.loi, self.toc_do, self.dong_ho, self.bo_moi = loi, rpm, dong_ho, bo_moi
        self.t0, self.sp, self.sm, self.sr, self.k = dong_ho(), 0, 0, 0, 0
        self.rng = np.random.default_rng(seed)

    def doc(self) -> bytes:
        t, ra = self.dong_ho() - self.t0, []
        fr = self.toc_do / 60.0
        while self.sp + 256 <= t * FS_P:
            s = (self.sp + np.arange(256)) / FS_P
            v = 1.5 + 0.04 * np.sin(2 * np.pi * fr * s) + 0.01 * self.rng.standard_normal(256)
            if BAC_608[self.loi] and fr:
                f = BAC_608[self.loi] * fr
                tau = (s * f) % 1.0 / f
                v += 0.25 * np.exp(-tau * 900) * np.sin(2 * np.pi * 3000 * tau)
            self.k += 1
            if not (self.bo_moi and self.k % self.bo_moi == 0):
                ra.append(goi(PIEZO, self.sp, (np.round(v / 3.3 * 4095).astype(int) - 2048) * 16))
            self.sp += 256
        while self.sm + 256 <= t * FS_M:
            s = (self.sm + np.arange(256)) / FS_M
            ra.append(goi(MIC, self.sm, 2500 * np.sin(2 * np.pi * fr * 7 * s) + 900 * self.rng.standard_normal(256)))
            self.sm += 256
        while self.sr < t * 4:
            ra.append(goi(RPM, self.sr, [self.toc_do + self.rng.integers(-4, 5) if self.toc_do else 0]))
            self.sr += 1
        return b"".join(ra)


# ---------------------------------------------------------------- ket noi
def cac_cong() -> list[tuple[str, str]]:
    """[(ten hien, cong)] cac cong USB serial, cong giong ESP32 (CH340 / usbserial) len dau."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    ds = [(p.device, f"{p.device} {p.description or ''}") for p in list_ports.comports()
          if not re.search(r"bluetooth|debug-console|/ttyS\d", f"{p.device} {p.description}", re.I)]
    giong = re.compile(r"usbserial|wchusb|ch340|cp210|ttyUSB|SLAB", re.I)
    return [(c, c) for c, _ in sorted(ds, key=lambda x: (not giong.search(x[1]), x[0]))]


LOI_VIET = (("pyserial", "Thiếu thư viện pyserial.", "Chạy: pip install pyserial, rồi mở lại demo."),
            ("khong thay goi", "Mở được cổng nhưng không thấy dữ liệu từ giàn.",
             "Kiểm tra ESP32 đã nạp firmware giam_sat_vong_bi và đúng cổng, rồi bấm Kết nối lại."),
            ("busy|denied|permission|exclusively|khoa", "Cổng đang bị chương trình khác dùng.",
             "Tắt web giám sát cũ và Serial Monitor của Arduino, rồi bấm Kết nối lại."),
            ("", "Không mở được cổng.", "Cắm lại cáp USB, bấm Tìm lại cổng rồi Kết nối."))


def loi_viet(s: str) -> tuple[str, str]:
    return next((a, b) for k, a, b in LOI_VIET if re.search(k, s, re.I))


class KetNoi:
    """Mot ket noi tai mot thoi diem. Cong that doc o tien trinh rieng (doc_cong.py); mat cap thi tu noi lai moi 2 giay."""

    def __init__(self, khi_ghi_xong=None):
        self.nhan = BoNhan(khi_ghi_xong=khi_ghi_xong)
        self._khoa = threading.Lock()
        self.cong: str | None = None
        self.baud = 0
        self.loi = ""
        self.trang_thai = "tat"                               # tat | dang_noi | chay | mat
        self._luot = 0                                        # moi lan noi / ngat tang 1, luong cu tu thoat
        self._tt: subprocess.Popen | None = None

    @property
    def gia_lap(self) -> bool:
        return self.cong == GIA_LAP

    def noi(self, cong: str, cho: float = 9.0) -> None:
        """Mo cong va doi den khi co du lieu. ValueError kem ly do goc neu khong duoc."""
        self.ngat()
        with self._khoa:
            self._luot += 1
            luot, self.cong, self.loi, self.trang_thai = self._luot, cong, "", "dang_noi"
            self.nhan.moi()
        xong = threading.Event()
        threading.Thread(target=self._chay_gia if cong == GIA_LAP else self._chay_that, args=(luot, xong, cong), daemon=True).start()
        xong.wait(cho)
        if self.trang_thai != "chay":
            loi = self.loi or "khong thay goi"
            self.ngat()
            raise ValueError(loi)

    def ngat(self) -> None:
        with self._khoa:
            self._luot += 1
            tt, self._tt, self.trang_thai, self.cong = self._tt, None, "tat", None
        if tt:
            tt.kill()
            tt.wait()
        self.nhan.dung_ghi()

    def _dat(self, luot: int, tt: str) -> bool:
        with self._khoa:
            if luot != self._luot:
                return False
            self.trang_thai = tt
            return True

    def _chay_gia(self, luot: int, xong: threading.Event, _cong: str) -> None:
        g = GiaLap()
        if self._dat(luot, "chay"):
            xong.set()
        while luot == self._luot:
            self.nhan.nap(g.doc())
            time.sleep(0.02)

    def _chay_that(self, luot: int, xong: threading.Event, cong: str) -> None:
        tung_chay = False
        while luot == self._luot:
            tt = subprocess.Popen([sys.executable, str(HERE / "doc_cong.py"), cong], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            with self._khoa:
                if luot != self._luot:
                    tt.kill()
                    return
                self._tt = tt

            def doc_loi():
                for dong in tt.stderr:
                    s = dong.decode("utf-8", "replace").strip()
                    if s.startswith("BAUD "):
                        self.baud = int(s[5:])
                        self._dat(luot, "chay")
                        xong.set()
                    elif s.startswith("LOI ") and luot == self._luot:
                        self.loi = s[4:]

            t = threading.Thread(target=doc_loi, daemon=True)
            t.start()
            while True:
                b = tt.stdout.read(1 << 16)
                if not b or luot != self._luot:
                    break
                self.nhan.nap(b)
            tt.kill()
            tt.wait()
            t.join(1.0)
            tung_chay = tung_chay or self.trang_thai == "chay"
            if not self._dat(luot, "mat" if tung_chay else "tat"):
                return
            self.nhan.dung_ghi()
            if not tung_chay:
                xong.set()
                return
            time.sleep(2.0)
            if luot == self._luot:
                self.nhan.moi()

    def anh_chup(self) -> dict:
        d = {"tt": self.trang_thai, "gia_lap": self.gia_lap, "baud": self.baud, "lo": RPM_LO, "hi": RPM_HI}
        if self.trang_thai == "chay":
            d.update(self.nhan.anh_chup())
        return d
