"""Doc ban thu cua gian 608 (thu muc do web_giam_sat.py xuat) -> ban ghi 22 cua so cho CNN v8 + P3.

Moi ban thu la mot thu muc <nhan>_<ma vong bi>_{cat10s|toanbo}_<thoi gian>_<rpm>/ co piezo.wav + thong_tin.json.
piezo.wav giu nguyen so nguyen tu firmware: (raw 12 bit - 2048) x 16. Mau hong = khong chia het cho 16 (rot byte
tren duong USB), hoac dien ap < 0,05 V / > 3,05 V (tuot day, bao hoa) - cung quy tac voi web_giam_sat.bad_mask.

Ban ghi 1,96 s chi duoc dung khi ti le mau hong <= MAX_LOI va khong co doan hong dai hon MAX_DOAN mau; vai mau hong le
duoc noi suy. Ban ghi khong dat thi BO, khong va: tin hieu rach lam CWT va pho bao sai theo cach giong xung loi.

  python ban_thu.py <thu muc du_lieu_web>        # liet ke cac ban thu va so ban ghi dung duoc
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo"))

import suy_luan as SL                                    # noqa: E402
from cwt_core import CLASSES, FS, HOP, WIN, resample_to   # noqa: E402

VONG_BI_608 = "gian_608"                 # khoa trong hinh_hoc_vong_bi.GEOMETRY
MAX_LOI = 0.001                          # muc tieu cua gian: < 0,1% mau hong
MAX_DOAN = 8                             # doan hong lien tiep dai nhat con noi suy duoc (0,4 ms o 20 kHz)
DO_DAI = WIN + HOP * (SL.REC - 1)        # so mau 12 kHz cua mot ban ghi
LECH_RPM = 0.02                          # P3 chiu duoc sai toc do khoang 2% (HOI_DAP_DU_AN cau 20)


@dataclass
class BanThu:
    ten: str
    duong_dan: Path
    sha: str
    fs: float
    rpm: float
    nhan: int | None                     # chi so trong CLASSES, None = chua gan nhan
    vong_bi: str
    giay: float
    ti_le_loi: float
    ban_ghi: np.ndarray                  # [R,22,2048] float32, 12 kHz
    uid: np.ndarray                      # [R,22]
    bat_dau_s: list = field(default_factory=list)
    canh_bao: list = field(default_factory=list)

    @property
    def ma_vb(self) -> str:
        """Dinh danh vong bi vat ly (nhan + ma): dung de tach vong bi moi voi vong bi test."""
        return f"{'?' if self.nhan is None else CLASSES[self.nhan]}:{self.vong_bi or '?'}"


def mau_hong(raw: np.ndarray) -> np.ndarray:
    v = (raw.astype(np.float64) / 16.0 + 2048.0) * 3.3 / 4095.0
    return (raw.astype(np.int32) % 16 != 0) | (v < 0.05) | (v > 3.05)


def doan_dai_nhat(b: np.ndarray) -> int:
    if not b.any():
        return 0
    d = np.flatnonzero(np.diff(np.r_[0, b.astype(np.int8), 0]))
    return int((d[1::2] - d[::2]).max())


def cat_ban_ghi(x12: np.ndarray, hong: np.ndarray, fs: float, toi_da: int | None = None) -> tuple[np.ndarray, list[int]]:
    """Quet tu trai sang: ban ghi dat thi lay va nhay qua no, khong dat thi dich 1 buoc (HOP). Cac ban ghi khong
    dung chung cua so nao."""
    out, dau, s = [], [], 0
    while s + DO_DAI <= len(x12) and (toi_da is None or len(out) < toi_da):
        h = hong[int(s * fs / FS):int(np.ceil((s + DO_DAI) * fs / FS))]
        if h.mean() <= MAX_LOI and doan_dai_nhat(h) <= MAX_DOAN:
            i = np.arange(WIN)[None] + HOP * np.arange(SL.REC)[:, None] + s
            out.append(x12[i].astype(np.float32)); dau.append(s)
            s += HOP * SL.REC
        else:
            s += HOP
    return (np.stack(out) if out else np.empty((0, SL.REC, WIN), np.float32)), dau


def doc_ban_thu(thu_muc, toi_da: int | None = None, rpm: float | None = None) -> BanThu:
    """Doc mot thu muc ban thu. ValueError kem ly do neu file thieu / sai dinh dang / khong co rpm."""
    from scipy.io import wavfile
    d = Path(thu_muc)
    f = d / "piezo.wav"
    if not f.is_file():
        raise ValueError(f"khong thay {f}")
    fs, raw = wavfile.read(str(f))
    if raw.dtype != np.int16 or raw.ndim != 1:
        raise ValueError(f"{f.name}: can WAV 16 bit 1 kenh do web giam sat xuat")
    tt = d / "thong_tin.json"
    info = json.loads(tt.read_text(encoding="utf-8")) if tt.is_file() else {}
    v = float(rpm or info.get("rpm_trung_vi") or 0)
    if v <= 0:
        raise ValueError(f"{d.name}: khong co toc do quay (rpm_trung_vi trong thong_tin.json)")
    ten_nhan = str(info.get("nhan", "")).strip().lower()
    b = tu_raw(raw, float(fs), v, d.name, toi_da, ten_nhan, str(info.get("ma_vong_bi", "")).strip(),
               float(info.get("rpm_min") or 0), float(info.get("rpm_max") or 0))
    b.duong_dan, b.sha = d, hashlib.sha256(f.read_bytes()).hexdigest()
    return b


def tu_raw(raw: np.ndarray, fs: float, rpm: float, ten: str, toi_da: int | None = None, nhan: str = "", vong_bi: str = "",
           rpm_min: float = 0.0, rpm_max: float = 0.0) -> BanThu:
    """Mau piezo int16 cua firmware -> BanThu (dung chung cho file va cho doan realtime)."""
    cb = []
    if rpm_min > 0 and max(rpm - rpm_min, rpm_max - rpm) > LECH_RPM * rpm:
        cb.append(f"Tốc độ dao động {rpm_min:.0f}–{rpm_max:.0f} vòng/phút, lệch quá 2% nên P3 có thể sai tần số lỗi.")
    b = mau_hong(raw)
    x = raw.astype(np.float64)
    if b.any() and not b.all():
        i = np.arange(len(x))
        x[b] = np.interp(i[b], i[~b], x[~b])
    bg, dau = cat_ban_ghi(resample_to(x, fs, FS), b, fs, toi_da) if len(x) else (
        np.empty((0, SL.REC, WIN), np.float32), [])
    ti_le = float(b.mean()) if len(b) else 0.0
    if ti_le > MAX_LOI:
        cb.append(f"{ti_le * 100:.2f}% mẫu piezo hỏng (mục tiêu dưới 0,1%): kiểm tra dây và tốc độ baud.")
    uid = np.array([[f"gian_608/{ten}/{s // HOP + k:05d}" for k in range(SL.REC)] for s in dau]).reshape(-1, SL.REC)
    return BanThu(ten, Path(), hashlib.sha256(raw.tobytes()).hexdigest(), fs, rpm,
                  CLASSES.index(nhan) if nhan in CLASSES else None, vong_bi, len(raw) / fs, ti_le, bg, uid,
                  [s / FS for s in dau], cb)


def liet_ke(goc) -> list[Path]:
    """Cac thu muc ban thu trong goc, moi nhat truoc."""
    goc = Path(goc)
    if not goc.is_dir():
        return []
    d = {f.parent for f in [*goc.glob("piezo.wav"), *goc.glob("*/piezo.wav")]}
    return sorted(d, key=lambda p: ((p / "piezo.wav").stat().st_mtime, p.name), reverse=True)


def doc_nhieu(cac_thu_muc, log=print) -> list[BanThu]:
    """Doc nhieu thu muc (moi muc la 1 ban thu hoac thu muc goc chua nhieu ban thu); bo ban thu khong dung duoc."""
    out, da_co = [], set()
    for g in cac_thu_muc:
        ds = liet_ke(g)
        if not ds:
            raise SystemExit(f"khong thay ban thu nao (piezo.wav) trong {g}")
        for d in ds:
            try:
                b = doc_ban_thu(d)
            except ValueError as ex:
                log(f"  bo qua {d.name}: {ex}")
                continue
            if not len(b.ban_ghi):
                log(f"  bo qua {b.ten}: khong co ban ghi sach nao ({b.ti_le_loi * 100:.2f}% mau hong, {b.giay:.1f} s)")
            elif b.sha not in da_co:
                da_co.add(b.sha)
                out.append(b)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("thu_muc", nargs="+")
    a = ap.parse_args(argv)
    for g in a.thu_muc:
        for d in liet_ke(g):
            try:
                b = doc_ban_thu(d)
            except ValueError as ex:
                print(f"{d.name}: LOI {ex}")
                continue
            print(f"{b.ten}: {b.ma_vb} | {b.giay:.1f} s | {b.rpm:.0f} rpm | mau hong {b.ti_le_loi * 100:.3f}% | "
                  f"{len(b.ban_ghi)} ban ghi dung duoc" + "".join(f"\n    ! {c}" for c in b.canh_bao))


if __name__ == "__main__":
    main()
