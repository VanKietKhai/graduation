"""Ghep co cong (gated): CNN quyet dinh, P3 (5 mo hinh da khoa p3_r0..r4) xac minh va ho tro.

  S = a_CNN + w_P3 * b_P3        a, b = log xac suat ban ghi (22 cua so)
  nhieu rat nang (~ -10 dB) hoac thieu hinh hoc vong bi -> w = 0
  max p_CNN >= nguong (0,75)                            -> w = w_cao  (0,3-0,4): CNN chac, P3 chi doi chieu
  max p_CNN <  nguong va co nen khoe hop le             -> w = w_thap (0,7-1,0): CNN luong lu, P3 ho tro manh
  max p_CNN <  nguong nhung KHONG co nen khoe hop le    -> w = w_cao  (P3 thieu moc nen khong duoc tang phieu)
Muc nhieu luc van hanh lay tu bo do da khoa (bo_do_nhieu.npz), khong dung SNR that.
Xac minh dinh pho (BPFO / BPFI / 2xBSF) chi sinh canh bao, khong doi S.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import chung_v10 as C
from khoa_hust_v10 import kiem_file

LOP = ("normal", "outer", "inner", "ball")
DINH = {1: "BPFO", 2: "BPFI", 3: "2xBSF"}


@dataclass(frozen=True)
class CauHinh:
    nguong: float = 0.75
    w_cao: float = 0.35
    w_thap: float = 0.85
    db_dinh: float = 3.0                                    # giong p3_dac_trung.RULE_DB

    def __post_init__(self):
        if not (0.25 < self.nguong < 1 and 0.3 <= self.w_cao <= 0.4 and 0.7 <= self.w_thap <= 1.0):
            raise ValueError(f"ngoai khoang cho phep cua ke hoach: {asdict(self)}")


def lsm(a):
    a = np.asarray(a, float)
    return a - np.logaddexp.reduce(a, axis=-1, keepdims=True)


def trong_so(a_cnn, nhieu_nang, co_hinh_hoc, co_nen, ch: CauHinh = CauHinh()) -> np.ndarray:
    p = np.exp(lsm(a_cnn)).max(-1)
    w = np.where(p >= ch.nguong - 1e-9, ch.w_cao, np.where(np.broadcast_to(co_nen, p.shape), ch.w_thap, ch.w_cao))
    return np.where(np.broadcast_to(nhieu_nang, p.shape) | ~np.broadcast_to(co_hinh_hoc, p.shape), 0.0, w)


def ghep(a_cnn, b_p3, nhieu_nang=False, co_hinh_hoc=True, co_nen=True, ch: CauHinh = CauHinh()) -> dict:
    """a_cnn, b_p3 [..., 4]. Ban ghi thieu hinh hoc: b_p3 co the la NaN."""
    a = lsm(a_cnn)
    w = trong_so(a, nhieu_nang, co_hinh_hoc, co_nen, ch)
    b = np.where(w[..., None] > 0, np.nan_to_num(np.asarray(b_p3, float), nan=0.0), 0.0)
    if (~np.isfinite(np.asarray(b_p3, float)).all(-1) & (w > 0)).any():
        raise ValueError("P3 tra NaN/inf o ban ghi dang duoc tinh phieu")
    S = lsm(a + w[..., None] * b)
    return {"S": S, "nhan": S.argmax(-1), "cnn": a.argmax(-1), "w": w}


def xac_minh(nhan, F57, ch: CauHinh = CauHinh()) -> list[str]:
    """Doi chieu nhan CNN voi dinh pho bao trong 57 dac trung P3 (luoc 3 hai dau, dB tren nen).
    -> 'khop' | 'khong thay dinh' | 'mau thuan: ...' cho tung ban ghi."""
    import p3_dac_trung as P
    i = P.FEATURE_NAMES.index("bsao_luoc_bpfo")
    out = []
    for k, c in zip(np.atleast_1d(nhan), np.atleast_2d(F57)[:, i:i + 3]):
        m = int(np.argmax(c)) + 1
        if not np.isfinite(c).all():
            out.append("khong thay dinh")
        elif k == 0:
            out.append("khop" if c[m - 1] < ch.db_dinh else f"mau thuan: CNN noi binh thuong nhung co dinh {DINH[m]} {c[m - 1]:.1f} dB")
        elif c[m - 1] < ch.db_dinh:
            out.append("khong thay dinh")
        else:
            out.append("khop" if m == k else f"mau thuan: CNN noi {LOP[k]} nhung dinh ro nhat la {DINH[m]} {c[m - 1]:.1f} dB")
    return out


# ---------------------------------------------------------------- P3 da khoa (chi doc)
class P3Khoa:
    """Nap p3_r0..r4 tu demo_models/p3, kiem SHA256 cung trong code, tinh giong src/demo/suy_luan.P3Mo."""

    def __init__(self, thu_muc):
        import torch
        import p3_pilot as PP
        self.vong, thu_muc = [], kiem_file(thu_muc)
        for r in range(5):
            f = thu_muc / f"p3_r{r}.npz"
            if hashlib.sha256(f.read_bytes()).hexdigest() != C.SHA_P3[r]:
                raise SystemExit(f"{f} khac ban da khoa (SHA256)")
            z, mt = dict(np.load(f)), json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            net = PP.build_net(mt["bien_the"].split("_")[0])
            net.load_state_dict(torch.load(f.with_suffix(".pt"), map_location="cpu", weights_only=True))
            self.vong.append((z, mt["hc"], net.eval()))

    def nen(self, r: int, F_khoe):
        """Nen khoe hop le khi co >= 5 ban ghi khoe; khong thi None (dung nen gop)."""
        if F_khoe is None or len(F_khoe) < 5:
            return None
        return F_khoe.mean(0), np.maximum(F_khoe.std(0), 0.1 * self.vong[r][0]["cal_sd___gop"] + 1e-6)

    def chuan(self, r: int, F57, F_khoe):
        z = self.vong[r][0]
        mu, sd = self.nen(r, F_khoe) or (z["cal_mu___gop"], z["cal_sd___gop"])
        return (np.asarray(F57, float) - mu) / sd

    def logp(self, F57, F_khoe=None, vong=range(5)) -> np.ndarray:
        """log cua TB xac suat cac vong. May la: dung ca 5 vong."""
        import torch
        pr = 0
        for r in vong:
            z, hc, net = self.vong[r]
            X = self.chuan(r, F57, F_khoe) if hc else np.asarray(F57, float)
            X = np.clip((X - z["mu"]) / z["sd"], -10, 10)
            with torch.no_grad():
                pr = pr + torch.softmax(net(torch.tensor(X, dtype=torch.float32)).double(), 1).numpy() / len(vong)
        return np.log(np.clip(pr, 1e-12, None))


class BoDoNhieu:
    """Bo do nhieu gan -10 dB da khoa (demo_models/bo_do_nhieu.npz): da so 5 vong."""

    def __init__(self, f, p3: P3Khoa):
        self.z, self.p3 = dict(np.load(kiem_file(f))), p3
        if [str(s) for s in self.z["p3_sha256"]] != list(C.SHA_P3):
            raise SystemExit("bo_do_nhieu.npz khong di cung P3 da khoa")

    def __call__(self, F57, F_khoe=None) -> np.ndarray:
        co = []
        for r in range(5):
            X = np.clip((self.p3.chuan(r, F57, F_khoe) - self.z["mu"][r]) / self.z["sd"][r], -10, 10)
            co.append(1 / (1 + np.exp(-np.clip(X @ self.z["th"][r][:-1] + self.z["th"][r][-1], -50, 50))) > self.z["nguong"][r])
        return np.mean(co, 0) > 0.5
