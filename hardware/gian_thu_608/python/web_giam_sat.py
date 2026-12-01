"""
WEB GIAM SAT REALTIME - gian thu vong bi 608  (chay tren localhost)

  - Xem song piezo / mic realtime tren trinh duyet: http://127.0.0.1:8608
  - GHI TOAN BO tu dong: truc quay (rpm >= 100 lien tuc 1 s) -> bat dau ghi;
    IR het xung (rpm = 0 trong 0,5 s) -> dung, xuat WAV + anh CWT cua TOAN BO luot chay.
  - CAT 10 GIAY: bam "Bat dau cat" -> ghi dung 10 s roi tu dung, xuat WAV + anh CWT cua 10 s do.
    Song realtime van chay tiep, luot ghi toan bo khong bi anh huong.
  - Thu muc xuat do ban chon tren trang (nut "Chon thu muc..." mo hop chon thu muc cua macOS).

  - CHAN DOAN J2 (code v3 cua nhom): sau moi doan cat 10 s, 15 model J2 (3 backbone x 5 fold) + kiem tra
    pho bao cho ket luan normal / outer / inner / ball / khong chac chan. Chan doan lai duoc moi thu muc xuat.
    Tuy chon de nhieu moi truong (Noises-master) o muc SNR 10 / 5 / 0 / -5 dB.

Anh CWT: neu co thu muc v3 + PyWavelets thi dung DUNG pipeline luc train J2 (prepare_data.py: 12 kHz,
cua so 2048 buoc 1024, z-score, Morlet 128 tan so 50-5400 Hz, jet, 224x224). Khong co thi dung CWT cu
(scale 1..64). Cua so co mau loi (piezo ~0 V, bao hoa, goi hong) dua vao anh_cwt/loi/.

Doc cong USB o mot TIEN TRINH rieng: chan doan / xuat anh nang CPU khong lam roi byte nua.
Toc do baud tu do: thu 1.000.000 roi 2.000.000 (firmware moi cua nhom la 1M, ban cu la 2M).

Chay:   python3 web_giam_sat.py                 (tu tim cong /dev/cu.usbserial-* hoac COMx)
        python3 web_giam_sat.py --port COM9     (Windows)
        python3 web_giam_sat.py --gia-lap       (khong can ESP32, du lieu gia de thu giao dien)
Dong Arduino Serial Monitor truoc khi chay.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse, glob, io, json, multiprocessing as mp, queue, re, struct, subprocess, sys, threading, time, wave, webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.figure import Figure

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import serial  # noqa: F401  (pyserial)
except ImportError:
    if "--gia-lap" not in sys.argv:
        sys.exit("Thieu thu vien pyserial: chay  python3 -m pip install pyserial")
    import types
    sys.modules["serial"] = types.SimpleNamespace(Serial=None)   # che do gia lap khong can pyserial
import ghi_tu_dong as g  # Rx (doc serial), write_wav, to_volt, FS_P, FS_M
import chan_doan_j2 as j2mod

FS_P, FS_M = g.FS_P, g.FS_M
N_BALLS, D_BALL, D_PITCH = 7, 3.969, 15.0
RPM_LO, RPM_HI = 1730, 1797
RPM_MIN = 100            # rpm toi thieu coi la "truc dang quay"
CUT_S = 10.0             # do dai doan cat
TRIM_END_S = 1.5         # bo 1,5 s cuoi luot ghi toan bo (luc truc dang giam toc)
MODEL_FS, WINDOW, HOP, IMG = 12000, 2048, 1024, 224
SCALES = np.arange(1, 65)
CFG = os.path.join(HERE, "cau_hinh_web.json")
HTML = os.path.join(HERE, "web_giam_sat.html")

# ---------------- CWT Morlet (tuong duong pywt.cwt 'morl', tinh bang FFT cho nhanh) ----------------
try:
    import pywt

    def cwt_abs(seg):
        return np.abs(pywt.cwt(seg, SCALES, "morl")[0])
    CWT_SRC = "pywt"
except Exception:
    _x = np.linspace(-8, 8, 2 ** 10); _st = _x[1] - _x[0]
    _ip = np.cumsum(np.exp(-_x ** 2 / 2) * np.cos(5 * _x)) * _st
    _K = []
    for _a in SCALES:
        _j = (np.arange(_a * (_x[-1] - _x[0]) + 1) / (_a * _st)).astype(int)
        _K.append((_a, _ip[_j[_j < len(_ip)]][::-1]))
    _NFFT = 1 << int(np.ceil(np.log2(WINDOW + max(len(k) for _, k in _K) + 1)))
    _KF = [(a, len(k), np.fft.rfft(k, _NFFT)) for a, k in _K]

    def cwt_abs(seg):
        S = np.fft.rfft(seg, _NFFT)
        out = np.empty((len(SCALES), len(seg)))
        for r, (a, lk, kf) in enumerate(_KF):
            conv = np.fft.irfft(S * kf, _NFFT)[: len(seg) + lk - 1]
            c = -np.sqrt(a) * np.diff(conv)
            d = (len(c) - len(seg)) / 2.0
            out[r] = np.abs(c[int(np.floor(d)): len(c) - int(np.ceil(d))])
        return out
    CWT_SRC = "numpy (tuong duong pywt morl)"


def to12k(x):
    x = np.asarray(x, dtype=np.float64)
    n = int(round(len(x) * MODEL_FS / FS_P))
    X = np.fft.rfft(x); Y = np.zeros(n // 2 + 1, complex)
    k = min(len(Y), len(X)); Y[:k] = X[:k]
    return np.fft.irfft(Y, n) * (n / len(x))


def scalogram(seg12):
    s = (seg12 - seg12.mean()) / (seg12.std() + 1e-8)
    a = cwt_abs(s)
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    rgb = (colormaps["jet"](a)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((IMG, IMG), Image.BILINEAR)


def bad_mask(raw):
    volt = g.to_volt(raw.astype(np.float64))
    return (volt < 0.05) | (volt > 3.05) | (raw.astype(np.int32) % 16 != 0)


def fault_freqs(rpm):
    fr = rpm / 60.0; r = D_BALL / D_PITCH
    return {"fr_Hz": round(fr, 3), "BPFO_Hz": round(N_BALLS / 2 * fr * (1 - r), 2),
            "BPFI_Hz": round(N_BALLS / 2 * fr * (1 + r), 2), "2BSF_Hz": round(D_PITCH / D_BALL * fr * (1 - r * r), 2)}


def safe(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "", s.replace(" ", "_"))[:30]


# ---------------- Gia lap ESP32 (--gia-lap) ----------------
class FakeSerial:
    """Phat goi BRG nhu firmware that: quay 1760 rpm 25 s, dung 6 s, lap lai."""
    def __init__(self, *a, **k):
        self.t0 = time.monotonic(); self.sp = self.sm = self.sr = 0; self.buf = b""; self.in_waiting = 0

    def reset_input_buffer(self):
        pass

    def _gen(self):
        now = time.monotonic() - self.t0
        out = []
        while self.sp < now * FS_P:
            t = (self.sp + np.arange(256)) / FS_P
            spinning = (t[0] % 31) < 25
            x = (0.25 * np.sin(2 * np.pi * 75.5 * t) * np.exp(-((t * 75.5) % 1) * 6) * 3
                 + 0.12 * np.sin(2 * np.pi * 2900 * t)) * spinning + 0.02 * np.random.randn(256)
            raw = np.clip(np.round(x / 3.3 * 4095 + 1861), 0, 4095).astype(int)
            out.append(b"BRG" + struct.pack("<BHI", 1, 256, self.sp) + ((raw - 2048) * 16).astype("<i2").tobytes())
            self.sp += 256
        while self.sm < now * FS_M:
            out.append(b"BRG" + struct.pack("<BHI", 2, 256, self.sm) + (800 * np.random.randn(256)).astype("<i2").tobytes())
            self.sm += 256
        while self.sr < now * 4:
            rpm = (1760 + int(np.random.randint(-6, 7))) if ((self.sr / 4) % 31) < 25 else 0
            out.append(b"BRG" + struct.pack("<BHI", 3, 1, self.sr) + struct.pack("<h", rpm))
            self.sr += 1
        return b"".join(out)

    def read(self, n):
        time.sleep(0.01); self.buf += self._gen(); r, self.buf = self.buf[:n], self.buf[n:]
        return r

    def close(self):
        pass


def _reader_proc(port, baud, q, stop):
    """Tien trinh con: chi doc cong serial va day byte sang tien trinh chinh (khong bao gio bi nghen GIL)."""
    s = None
    try:
        if port == "gia-lap":
            s = FakeSerial()
        else:
            import serial as _ser
            s = _ser.Serial(port, baud, timeout=0.02)
            s.reset_input_buffer()
        q.put(("ok", None))
        while not stop.is_set():
            b = s.read(getattr(s, "in_waiting", 0) or 4096)
            if b:
                q.put(("d", b))
    except Exception as e:
        q.put(("err", f"{type(e).__name__}: {e}"))
    finally:
        try:
            s.close()
        except Exception:
            pass


class ProcSerial:
    """Giao dien giong serial.Serial cho Rx, nhung byte den tu tien trinh con _reader_proc."""
    def __init__(self, port, baud, timeout=0.02):
        ctx = mp.get_context("spawn")
        self.q, self.stop = ctx.Queue(), ctx.Event()
        self.p = ctx.Process(target=_reader_proc, args=(port, baud, self.q, self.stop), daemon=True)
        self.p.start()
        self.in_waiting = 0
        try:
            k, v = self.q.get(timeout=15)
        except queue.Empty:
            self.close()
            raise IOError("tien trinh doc cong khong khoi dong")
        if k == "err":
            self.close()
            raise IOError(v)

    def read(self, n=4096):
        try:
            k, v = self.q.get(timeout=0.05)
        except queue.Empty:
            if not self.p.is_alive():
                raise IOError("tien trinh doc cong da dung")
            return b""
        if k == "err":
            raise IOError(v)
        out = [v]
        try:
            for _ in range(64):
                k, v = self.q.get_nowait()
                if k == "err":
                    raise IOError(v)
                out.append(v)
        except queue.Empty:
            pass
        return b"".join(out)

    def reset_input_buffer(self):
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def close(self):
        self.stop.set()
        self.p.join(1.5)
        if self.p.is_alive():
            self.p.terminate()


def list_serial_ports():
    ports = sorted(glob.glob("/dev/cu.usbserial-*")) + sorted(glob.glob("/dev/cu.wchusbserial*")) \
        + sorted(glob.glob("/dev/ttyUSB*"))
    if not ports:
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()
                     if "CH340" in (p.description or "") or "USB" in (p.description or "")]
        except Exception:
            pass
    return ports


class Tap(deque):
    """deque cua Rx: moi lan Rx append goi moi thi goi them cb (dang giu rx.lock)."""
    def __init__(self, maxlen, cb):
        super().__init__(maxlen=maxlen); self.cb = cb

    def append(self, d):
        super().append(d); self.cb(d)


# ---------------- Bo dieu khien ----------------
class Rig:
    def __init__(self, port, baud, demo):
        self.port, self.baud, self.demo = port, baud, demo
        self.lock = threading.RLock()
        self.rx = None
        self.cfg = {"folder": os.path.join(os.path.expanduser("~"), "Documents", "GianThu608", "du_lieu_web"),
                    "label": "normal", "bearing": "b01", "auto_full": True,
                    "v3": "", "models": "", "noise": "", "auto_diag": True, "snr": None}
        try:
            self.cfg.update(json.load(open(CFG, encoding="utf-8")))
        except Exception:
            pass
        self.full = {"state": "CHO", "t_on": None, "t_off": None, "t0": None, "p": [], "m": [], "rr": []}
        self.cut = None
        self.msg = deque(maxlen=8)
        self.jobs = []
        self.q = queue.Queue()
        self.dq = queue.Queue()
        self.last_diag = None
        self._scal = (0.0, b"")
        self._pipe = None
        self.j2 = j2mod.J2(self.cfg.get("v3") or None, self.cfg.get("models") or None, self.cfg.get("noise") or None)
        self.j2.load_async()
        g.serial.Serial = ProcSerial          # Rx doc qua tien trinh rieng
        self.connect()
        threading.Thread(target=self._control, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._diag_worker, daemon=True).start()

    # --- ket noi serial (tu do baud) ---
    def connect(self):
        if self.demo:
            ports = ["gia-lap"]
        else:
            ports = [self.port] if self.port else list_serial_ports()
        if not ports:
            self.rx = None
            return False
        port = ports[0]
        bauds = [self.baud] if self.baud else [b for b in dict.fromkeys(
            [self.cfg.get("baud_ok"), 1_000_000, 2_000_000]) if b]
        if self.demo:
            bauds = bauds[:1]
        for baud in bauds:
            try:
                rx = g.Rx(port, baud)
            except Exception as e:
                self.rx = None
                self.note(f"Khong mo duoc cong {port}: {e}")
                return False
            rx.vp = Tap(400, self._on_p)    # ~5 s piezo cho bieu do bao
            rx.vm = Tap(60, self._on_m)
            rx.start()
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.5 and not (1 in rx.exp and 3 in rx.exp) and rx.alive:
                time.sleep(0.1)
            if 1 in rx.exp or self.demo:
                self.rx, self.port_used, self.baud_used = rx, port, baud
                if not self.demo and self.cfg.get("baud_ok") != baud:
                    self.cfg["baud_ok"] = baud
                    self.save_cfg()
                self.note(f"Da ket noi {port} @ {baud:,} baud".replace(",", "."))
                return True
            rx.alive = False
            try:
                rx.ser.close()
            except Exception:
                pass
            self.note(f"{port} @ {baud:,} baud: khong co du lieu, thu toc do khac".replace(",", "."))
        self.rx = None
        return False

    def note(self, s):
        if self.msg and self.msg[0][10:] == s:          # khong lap lai cung mot dong (vd. thu ket noi lai)
            return
        self.msg.appendleft(f"{datetime.now():%H:%M:%S}  {s}")
        print(s)

    def save_cfg(self):
        try:
            json.dump(self.cfg, open(CFG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception:
            pass

    # --- nhan du lieu (chay trong luong Rx, dang giu rx.lock) ---
    def _on_p(self, d):
        if self.full["state"] == "GHI":
            self.full["p"].append(d)
        c = self.cut
        if c is not None:
            c["p"].append(d); c["np"] += len(d)

    def _on_m(self, d):
        if self.full["state"] == "GHI":
            self.full["m"].append(d)
        c = self.cut
        if c is not None:
            c["m"].append(d)

    def rpm_now(self):
        rx = self.rx
        if rx is None:
            return 0
        return rx.rpm if time.time() - rx.rpm_t < 1.0 else 0

    # --- vong dieu khien 20 Hz ---
    def _control(self):
        last_rr = 0.0
        last_try = 0.0
        while True:
            time.sleep(0.05)
            now = time.monotonic()
            if (self.rx is None or not self.rx.alive) and now - last_try > 2:
                last_try = now
                if self.rx is not None:
                    self.note("Mat ket noi ESP32, dang thu ket noi lai...")
                    try:
                        self.rx.ser.close()
                    except Exception:
                        pass
                    self.rx = None
                self.connect()
            if self.rx is None:
                continue
            rpm = self.rpm_now()
            with self.rx.lock:
                f = self.full
                if now - last_rr >= 0.25:
                    last_rr = now
                    if f["state"] == "GHI":
                        f["rr"].append(rpm)
                    if self.cut is not None:
                        self.cut["rr"].append(rpm)
                # ghi toan bo tu dong theo IR
                if f["state"] == "CHO":
                    if self.cfg.get("auto_full", True) and rpm >= RPM_MIN:
                        f["t_on"] = f["t_on"] or now
                        if now - f["t_on"] >= 1.0:
                            f.update(state="GHI", t0=now, t_off=None, p=[], m=[], rr=[], start_dt=datetime.now(),
                                     lost0=dict(self.rx.lost))
                            self.note("Truc dang quay -> bat dau GHI TOAN BO")
                    else:
                        f["t_on"] = None
                elif f["state"] == "GHI":
                    f["t_off"] = (f["t_off"] or now) if rpm == 0 else None
                    if f["t_off"] and now - f["t_off"] >= 0.5:
                        self._finish_full("IR khong con thay truc quay")
                # cat 10 s
                c = self.cut
                if c is not None:
                    c["t_off"] = (c["t_off"] or now) if rpm == 0 else None
                    if c["np"] >= int(CUT_S * FS_P):
                        self.cut = None
                        p = np.concatenate(c["p"])[: int(CUT_S * FS_P)]
                        m = np.concatenate(c["m"])[: int(CUT_S * FS_M)] if c["m"] else np.zeros(0, np.int16)
                        self._enqueue("cat10s", p, m, c["rr"], c["start"], self._lost_since(c.get("lost0")))
                        self.note("Da cat xong 10 s -> dang xuat file")
                    elif c["t_off"] and now - c["t_off"] >= 0.5:
                        self.cut = None
                        self.note("HUY doan cat: truc dung giua chung (chua du 10 s)")

    def _finish_full(self, why):
        f = self.full
        p = np.concatenate(f["p"]) if f["p"] else np.zeros(0, np.int16)
        m = np.concatenate(f["m"]) if f["m"] else np.zeros(0, np.int16)
        rr, start = f["rr"], f.get("start_dt")
        lost = self._lost_since(f.get("lost0"))
        f.update(state="CHO", t_on=None, t_off=None, t0=None, p=[], m=[], rr=[])
        p = p[: max(0, len(p) - int(TRIM_END_S * FS_P))]
        m = m[: max(0, len(m) - int(TRIM_END_S * FS_M))]
        if len(p) < WINDOW * FS_P / MODEL_FS:
            self.note("Luot ghi qua ngan, bo qua")
            return
        self._enqueue("toanbo", p, m, rr, start or datetime.now(), lost)
        self.note(f"{why} -> dung ghi, dang xuat TOAN BO ({len(p) / FS_P:.1f} s)")

    # --- lenh tu trang web ---
    def start_cut(self):
        if self.rx is None:
            return "Chua ket noi ESP32"
        if self.cut is not None:
            return "Dang cat roi"
        if self.rpm_now() == 0:
            return "Truc chua quay - bat motor truoc khi cat"
        with self.rx.lock:
            self.cut = {"p": [], "m": [], "np": 0, "rr": [], "t_off": None, "start": datetime.now(),
                        "lost0": dict(self.rx.lost)}
        self.note("Bat dau cat 10 s")
        return None

    def cancel_cut(self):
        self.cut = None
        self.note("Da huy doan cat")

    def stop_full(self):
        if self.rx is None or self.full["state"] != "GHI":
            return "Khong co luot ghi nao dang chay"
        with self.rx.lock:
            self._finish_full("Bam dung tay")
        return None

    def discard_full(self):
        if self.rx is None:
            return None
        with self.rx.lock:
            self.full.update(state="CHO", t_on=None, t_off=None, t0=None, p=[], m=[], rr=[])
        self.note("Da bo luot ghi toan bo dang chay")
        return None

    def _lost_since(self, lost0):
        """Goi mat CUA RIENG ban thu nay (Rx dem cong don tu luc ket noi)."""
        if self.rx is None:
            return {}
        cur = dict(self.rx.lost)
        lost0 = lost0 or {}
        return {str(k): max(0, int(v) - int(lost0.get(k, 0))) for k, v in cur.items()}

    # --- xuat file (luong rieng, lan luot) ---
    def _enqueue(self, kind, p, m, rr, start, lost=None):
        r = [x for x in rr if x > 0]
        med = int(np.median(r)) if r else 0
        label, bearing = safe(self.cfg.get("label", "")) or "chua_gan", safe(self.cfg.get("bearing", ""))
        name = "_".join(x for x in [label, bearing, kind, f"{start:%Y%m%d_%H%M%S}", f"{med}rpm"] if x)
        n_win = max(0, (int(round(len(p) * MODEL_FS / FS_P)) - WINDOW) // HOP + 1)
        job = {"name": name, "kind": kind, "status": "cho", "done": 0, "total": n_win, "path": "",
               "good": 0, "bad": 0, "sec": round(len(p) / FS_P, 2), "rpm": med, "lost": lost or {},
               "diag_status": None, "diag": None, "diag_prog": 0}
        self.jobs.insert(0, job)
        del self.jobs[12:]
        self.q.put((job, p, m, rr, dict(self.cfg), start))

    def _worker(self):
        while True:
            job, p, m, rr, cfg, start = self.q.get()
            try:
                self._export(job, p, m, rr, cfg, start)
            except Exception as e:
                job["status"] = f"loi: {e}"
                self.note(f"Loi xuat {job['name']}: {e}")
                continue
            if job["kind"] == "cat10s" and cfg.get("auto_diag", True):
                self.request_diag(job["path"], job)

    # --- chan doan J2 (luong rieng, lan luot) ---
    def request_diag(self, path, job=None):
        info = self.j2.info()
        if job is None:
            job = next((j for j in self.jobs if j.get("path") == path), None)
        if job is None:
            job = {"name": os.path.basename(path.rstrip("/\\")), "kind": "co_san", "status": "xong", "done": 0,
                   "total": 0, "path": path, "good": 0, "bad": 0, "sec": 0, "rpm": 0, "lost": {},
                   "diag_status": None, "diag": None, "diag_prog": 0}
            self.jobs.insert(0, job)
            del self.jobs[12:]
        if info["status"] not in ("san_sang", "dang_nap"):
            job["diag_status"] = "Model chưa sẵn sàng: " + (info["detail"] or info["status"])
            return info["detail"] or "Model J2 chua san sang"
        job["diag_status"] = "chờ chẩn đoán"
        self.dq.put(job)
        return None

    def _diag_worker(self):
        while True:
            job = self.dq.get()
            while self.j2.info()["status"] == "dang_nap":
                job["diag_status"] = "chờ nạp model J2..."
                time.sleep(0.5)
            snr = self.cfg.get("snr")

            def prog(frac, text=""):
                job["diag_prog"] = round(float(frac), 3)
                job["diag_status"] = f"đang chẩn đoán · {text}"
            try:
                job["diag_status"] = "đang chẩn đoán"
                s = self.j2.diagnose_folder(job["path"], None if snr in (None, "") else float(snr), progress=prog)
                light = {k: s[k] for k in ("thu_muc", "ket_luan", "ten_ket_luan", "do_tin_cay", "ly_do", "model_du_doan",
                                           "xac_suat", "pho_bao_db", "nguong_pho_bao_db", "tan_so_loi_hz",
                                           "canh_bao", "nhan_that", "rpm", "thoi_gian_chay_s", "so_cua_so",
                                           "nhan_doan", "snr_db", "nhieu")}
                light["theo_backbone"] = {b: {"pred": v["pred"], "confidence": v["confidence"]}
                                          for b, v in s["theo_backbone"].items()}
                light["path"] = job["path"]
                job["diag"], job["diag_status"], job["diag_prog"] = light, "xong", 1
                self.last_diag = light
                self.note(f"Chan doan {job['name']}: {s['ten_ket_luan']} ({s['do_tin_cay'] * 100:.0f}%)")
            except Exception as e:
                job["diag_status"] = "lỗi: " + self.j2._msg_text(e)
                self.note(f"Loi chan doan {job['name']}: {self.j2._msg_text(e)}")

    def list_exports(self):
        base = os.path.expanduser(self.cfg["folder"])
        out = []
        for jp in glob.glob(os.path.join(base, "*", "thong_tin.json")):
            d = os.path.dirname(jp)
            if not os.path.isfile(os.path.join(d, "piezo.wav")):
                continue
            item = {"name": os.path.basename(d), "path": d, "mtime": os.path.getmtime(jp)}
            try:
                t = json.load(open(jp, encoding="utf-8"))
                item.update(sec=t.get("thoi_luong_s"), rpm=t.get("rpm_trung_vi"), loai=t.get("loai"),
                            good=t.get("so_anh_tot"), bad=t.get("so_anh_loi"))
            except Exception:
                pass
            cp = os.path.join(d, "chan_doan.json")
            if os.path.isfile(cp):
                try:
                    c = json.load(open(cp, encoding="utf-8"))
                    item["diag"] = {"ket_luan": c.get("ket_luan"), "ten_ket_luan": c.get("ten_ket_luan"),
                                    "do_tin_cay": c.get("do_tin_cay")}
                except Exception:
                    pass
            out.append(item)
        out.sort(key=lambda i: -i["mtime"])
        return out[:40]

    def cwt_pipe(self):
        """Pipeline anh CWT: J2 (v3 prepare_data) neu co, khong thi CWT cu."""
        if self._pipe is not None and self._pipe[1] is None and self.j2.status == "san_sang":
            self._pipe = None                       # thu vien vua co: chuyen sang CWT cua J2
        if self._pipe is None:
            p = self.j2.cwt_pipeline()
            if p:
                r12, wins, img = p
                self._pipe = (r12, wins, img, "J2 v3 prepare_data (morl, 128 tan so 50-5400 Hz)")
            else:
                self._pipe = (lambda x, fs: to12k(x), None, None, CWT_SRC + " (CWT cu, scale 1..64)")
        return self._pipe

    def _export(self, job, p, m, rr, cfg, start):
        job["status"] = "dang xuat"
        base = os.path.expanduser(cfg["folder"])
        out = os.path.join(base, job["name"])
        k = 2
        while os.path.exists(out):
            out = os.path.join(base, f"{job['name']}_{k}"); k += 1
        img_dir = os.path.join(out, "anh_cwt"); bad_dir = os.path.join(img_dir, "loi")
        os.makedirs(bad_dir, exist_ok=True)
        job["path"] = out
        g.write_wav(os.path.join(out, "piezo.wav"), FS_P, p)
        if len(m):
            g.write_wav(os.path.join(out, "mic.wav"), FS_M, m)

        r12, wins_f, img_f, cwt_src = self.cwt_pipe()
        x = r12(p.astype(np.float64), FS_P)
        bad = bad_mask(p)
        b12 = bad[np.minimum((np.arange(len(x)) * FS_P / MODEL_FS).astype(int), len(bad) - 1)]
        sample = None
        wins = wins_f(x) if wins_f else None
        for i, s in enumerate(range(0, len(x) - WINDOW + 1, HOP)):
            img = img_f(wins[i]) if wins_f else scalogram(x[s:s + WINDOW])
            if b12[s:s + WINDOW].any():
                img.save(os.path.join(bad_dir, f"w{i:04d}.png")); job["bad"] += 1
            else:
                img.save(os.path.join(img_dir, f"w{i:04d}.png")); job["good"] += 1
                if sample is None:
                    sample = (s, img)
            job["done"] = i + 1

        r = [v for v in rr if v > 0]
        info = {"loai": "cat 10 giay" if job["kind"] == "cat10s" else "toan bo luot chay",
                "bat_dau": f"{start:%Y-%m-%d %H:%M:%S}", "thoi_luong_s": job["sec"],
                "nhan": cfg.get("label", ""), "ma_vong_bi": cfg.get("bearing", ""),
                "fs_piezo_Hz": FS_P, "fs_mic_Hz": FS_M,
                "rpm_trung_vi": job["rpm"], "rpm_min": min(r) if r else 0, "rpm_max": max(r) if r else 0,
                "rpm_trong_dai_1730_1797": bool(r) and RPM_LO <= job["rpm"] <= RPM_HI,
                "vong_bi": {"ma": "608", "so_bi": N_BALLS, "d_mm": D_BALL, "D_mm": D_PITCH},
                **fault_freqs(job["rpm"]),
                "cwt": {"fs": MODEL_FS, "cua_so": WINDOW, "buoc": HOP, "wavelet": "morl",
                        "anh": f"{IMG}x{IMG} jet", "nguon": cwt_src},
                "so_anh_tot": job["good"], "so_anh_loi": job["bad"],
                "goi_mat": job.get("lost", {}), "goi_mat_rieng_ban_thu": True,
                "baud": getattr(self, "baud_used", None)}
        json.dump(info, open(os.path.join(out, "thong_tin.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        try:
            self._overview(os.path.join(out, "tong_quan.png"), p, x, sample, rr, info)
        except Exception as e:
            print("Khong ve duoc tong quan:", e)
        job["status"] = "xong"
        self.note(f"Xuat xong {job['name']}: {job['good']} anh tot, {job['bad']} anh loi")

    def _overview(self, path, p, x, sample, rr, info):
        volt = g.to_volt(p.astype(np.float64)); t = np.arange(len(volt)) / FS_P
        fig = Figure(figsize=(12, 8))
        a1 = fig.add_subplot(3, 1, 1)
        a1.plot(t, volt, lw=0.3, color="#c0392b"); a1.set_ylim(0, 3.3); a1.set_ylabel("Piezo (V)")
        a1.set_title(f"{info['loai']} | {info['thoi_luong_s']} s | {info['rpm_trung_vi']} rpm | "
                     f"{info['so_anh_tot']} anh tot, {info['so_anh_loi']} anh loi")
        a2 = fig.add_subplot(3, 1, 2)
        a2.specgram(x - x.mean(), NFFT=1024, Fs=MODEL_FS, noverlap=512, cmap="jet"); a2.set_ylabel("Hz")
        if sample is not None:
            a3 = fig.add_subplot(3, 2, 5); a3.imshow(sample[1]); a3.axis("off"); a3.set_title("Vi du anh CWT 224x224")
        a4 = fig.add_subplot(3, 2, 6)
        if rr:
            a4.plot(np.arange(len(rr)) * 0.25, rr, color="#27ae60")
            a4.axhspan(RPM_LO, RPM_HI, color="#27ae60", alpha=0.2)
        a4.set_ylabel("rpm"); a4.set_xlabel("s")
        fig.tight_layout(); fig.savefig(path, dpi=100)

    # --- du lieu cho trang ---
    def state(self):
        rx = self.rx
        d = {"conn": rx is not None, "port": getattr(self, "port_used", None) if rx else None,
             "baud": getattr(self, "baud_used", None) if rx else None,
             "demo": self.demo, "rpm": self.rpm_now(), "lo": RPM_LO, "hi": RPM_HI,
             "cfg": self.cfg, "msg": list(self.msg), "cut_s": CUT_S,
             "jobs": [dict((k, v) for k, v in j.items()) for j in self.jobs],
             "j2": self.j2.info(), "diag_last": self.last_diag, "cwt": self.cwt_pipe()[3]}
        if rx is None:
            return d
        with rx.lock:
            p = np.concatenate(list(rx.vp)) if rx.vp else np.zeros(0, np.int16)
            m = np.concatenate(list(rx.vm)) if rx.vm else np.zeros(0, np.int16)
            f, c = self.full, self.cut
            d["full"] = {"state": f["state"], "sec": round(time.monotonic() - f["t0"], 1) if f["t0"] else 0}
            d["cut"] = None if c is None else {"sec": round(c["np"] / FS_P, 2)}
            d["lost"] = dict(rx.lost)
        w = g.to_volt(p[-int(0.1 * FS_P):].astype(np.float64))
        d["wave"] = np.round(w, 3).tolist()
        d["mic"] = np.round(m[-int(0.1 * FS_M):] / 32768.0, 3).tolist()
        blk = FS_P // 50                                   # bao 5 s, 50 diem/giay
        n = (len(p) // blk) * blk
        if n:
            v = g.to_volt(p[len(p) - n:].astype(np.float64)).reshape(-1, blk)
            d["env"] = [np.round(v.min(1), 3).tolist(), np.round(v.max(1), 3).tolist()]
        if len(w):
            d["stat"] = [round(float(w.mean()), 3), round(float(w.min()), 3), round(float(w.max()), 3)]
        return d

    def scal_png(self):
        t, png = self._scal
        if time.monotonic() - t < 0.2 and png:
            return png
        rx = self.rx
        need = int(np.ceil(WINDOW * FS_P / MODEL_FS)) + 8
        if rx is None:
            return png
        with rx.lock:
            p = np.concatenate(list(rx.vp))[-need:] if rx.vp else np.zeros(0)
        if len(p) < need:
            return png
        r12, wins_f, img_f, _ = self.cwt_pipe()
        x12 = r12(p.astype(np.float64), FS_P)[-WINDOW:]
        if wins_f:
            img = img_f(wins_f(x12)[0])
        else:
            img = scalogram(x12)
        b = io.BytesIO(); img.save(b, "PNG")
        self._scal = (time.monotonic(), b.getvalue())
        return self._scal[1]


def pick_folder(start):
    if sys.platform != "darwin":
        return None
    scr = 'POSIX path of (choose folder with prompt "Chon thu muc xuat file gian 608")'
    try:
        r = subprocess.run(["osascript", "-e", scr], capture_output=True, text=True, timeout=300)
        return r.stdout.strip() or None
    except Exception:
        return None


def make_handler(rig):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, open(HTML, "rb").read(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._send(200, rig.state())
            if path == "/api/scalogram.png":
                return self._send(200, rig.scal_png(), "image/png")
            if path == "/api/exports":
                return self._send(200, rig.list_exports())
            if path == "/api/diag_png":
                from urllib.parse import parse_qs, urlparse
                fp = parse_qs(urlparse(self.path).query).get("path", [""])[0]
                png = os.path.join(fp, "chan_doan.png")
                if fp and os.path.isfile(png) and os.path.realpath(fp).startswith(
                        os.path.realpath(os.path.expanduser(rig.cfg["folder"]))):
                    return self._send(200, open(png, "rb").read(), "image/png")
                return self._send(404, {"err": "khong co"})
            self._send(404, {"err": "khong co"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            path = self.path
            err = None
            if path == "/api/cut":
                err = rig.start_cut()
            elif path == "/api/cut_cancel":
                rig.cancel_cut()
            elif path == "/api/full_stop":
                err = rig.stop_full()
            elif path == "/api/full_discard":
                err = rig.discard_full()
            elif path == "/api/cfg":
                for k in ("label", "bearing"):
                    if k in body:
                        rig.cfg[k] = str(body[k])[:40]
                if "auto_full" in body:
                    rig.cfg["auto_full"] = bool(body["auto_full"])
                if "auto_diag" in body:
                    rig.cfg["auto_diag"] = bool(body["auto_diag"])
                if "snr" in body:
                    v = body["snr"]
                    rig.cfg["snr"] = None if v in (None, "", "clean") else float(v)
                if any(k in body for k in ("v3", "models", "noise")):
                    for k in ("v3", "models", "noise"):
                        if k in body:
                            rig.cfg[k] = os.path.expanduser(str(body[k]).strip())
                    rig.j2.configure(rig.cfg["v3"] or None, rig.cfg["models"] or None, rig.cfg["noise"] or None)
                    rig._pipe = None
                    rig.j2.load_async()
                    rig.note("Nap lai model J2 voi duong dan moi")
                if "folder" in body:
                    fp = os.path.expanduser(str(body["folder"]).strip())
                    try:
                        os.makedirs(fp, exist_ok=True)
                        rig.cfg["folder"] = fp
                        rig.note(f"Thu muc xuat: {fp}")
                    except Exception as e:
                        err = f"Khong tao duoc thu muc: {e}"
                rig.save_cfg()
            elif path == "/api/pick":
                fp = pick_folder(rig.cfg["folder"])
                if fp:
                    rig.cfg["folder"] = fp.rstrip("/"); rig.save_cfg(); rig.note(f"Thu muc xuat: {rig.cfg['folder']}")
                else:
                    err = "Khong chon thu muc (hoac khong phai macOS) - go duong dan vao o"
            elif path == "/api/diagnose":
                fp = str(body.get("path") or "")
                if not os.path.isfile(os.path.join(fp, "piezo.wav")):
                    err = "Thu muc khong co piezo.wav"
                else:
                    err = rig.request_diag(fp)
            elif path == "/api/j2_load":
                rig.j2.load_async()
            elif path == "/api/open":
                fp = body.get("path") or rig.cfg["folder"]
                os.makedirs(os.path.expanduser(rig.cfg["folder"]), exist_ok=True)
                if sys.platform == "darwin" and os.path.exists(fp):
                    subprocess.run(["open", fp])
            else:
                return self._send(404, {"err": "khong co"})
            self._send(200, {"ok": err is None, "err": err})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="cong serial, mac dinh tu tim /dev/cu.usbserial-*")
    ap.add_argument("--baud", type=int, default=0, help="0 = tu do (1.000.000 roi 2.000.000)")
    ap.add_argument("--http", type=int, default=8608)
    ap.add_argument("--gia-lap", action="store_true", help="du lieu gia, khong can ESP32")
    ap.add_argument("--khong-mo-trinh-duyet", action="store_true")
    a = ap.parse_args()
    rig = Rig(a.port, a.baud, a.gia_lap)
    srv = ThreadingHTTPServer(("127.0.0.1", a.http), make_handler(rig))
    url = f"http://127.0.0.1:{a.http}"
    print(f"Mo trinh duyet: {url}   (Ctrl+C de tat)")
    if not a.khong_mo_trinh_duyet:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    if rig.full["state"] == "GHI" and rig.rx is not None:
        with rig.rx.lock:
            rig._finish_full("Tat chuong trinh")
    print("Dang xuat not file con lai...")
    while any(j["status"] in ("cho", "dang xuat") for j in rig.jobs):
        time.sleep(0.5)
    if rig.rx is not None:
        try:
            rig.rx.alive = False
            rig.rx.ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
