"""Phan suy luan cua demo (CNN v8 + P3), chi doc goi demo_models/ (khong can store, khong can GPU).

Dung chung cho app.py va xuat_mo_hinh_demo.py. Chay tren Windows va macOS (Apple/Intel, torch >= 2.2.2).
Mac dinh CPU, float32, khong AMP de so lieu on dinh.

Chong ro ri:
  - mau trong mien (CWRU/MFPT/PU/Ottawa): chi dung mo hinh cua dung vong r co vong bi do trong fold test
    (CNN + P3 vong r, nen khoe lay tu train+val vong r), giong luc cham.
  - mau HUST va file tai len: TB xac suat 5 mo hinh theo vong. Nen khoe P3: HUST dung ban ghi normal sach 6204/6205;
    file tai len dung ban ghi khoe nguoi dung gui kem (>= 5 ban ghi), neu khong co thi dung nen gop va canh bao.
Ban ghi = 22 cua so 2048 mau (buoc 1024, 12 kHz, ~1,96 s). CNN = log_softmax(TB log p 22 cua so, cat 1e-6);
gop = CNN + phieu * log p_P3. Phieu = 1 (giong chi_so_ban_ghi.py va p3_pilot.fuse), giam khi bo do bao nhieu gan -10 dB
(tn_giam_p3.py; tat bang giam_p3=False). HUST va file tai len: phieu = TB 5 vong.

Kiem tra nhanh:  python suy_luan.py --goi demo_models --kiem-tra [--snr clean,0] [--gioi-han 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _find_model_dir() -> Path:
    """Thu muc chua models.py: AIP491_MODEL -> ../model -> thu muc cha -> thu muc hien tai."""
    for c in (os.environ.get("AIP491_MODEL"), HERE.parent / "model", HERE.parent, HERE):
        if c and (Path(c) / "models.py").is_file() and (Path(c) / "p3_dac_trung.py").is_file():
            return Path(c).resolve()
    raise SystemExit("khong tim thay thu muc model (models.py, p3_dac_trung.py): dat bien AIP491_MODEL=<duong dan>")


MODEL_DIR = _find_model_dir()
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import engine                                            # noqa: E402

engine.add_pipeline_path(None)

import torch                                             # noqa: E402

import p3_dac_trung as P                                 # noqa: E402
from cwt_core import CLASSES, FS, HOP, WIN, frame, resample_to, zscore   # noqa: E402
from hinh_hoc_vong_bi import GEOMETRY, fault_orders     # noqa: E402

REC = 22                                                 # cua so / ban ghi (giong chi_so_ban_ghi.REC)
SNRS = ("clean", 10, 5, 0, -5, -10)
NGUON_NHIEU = ("noise15", "trang")
BACKBONES = ("resnet18", "efficientnet_b0", "convnext_tiny")
TEN_MO_HINH = {"resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
TEN_LOP = ("Bình thường", "Lỗi vòng ngoài", "Lỗi vòng trong", "Lỗi bi")
MANIFEST = "demo_manifest.json"
TY_LE_LOP = "ty_le_lop.json"                            # ty le lop luc train cua tung mo hinh (xuat_mo_hinh_demo.ghi_ty_le_lop)
TAU = 0.5                                               # hieu chinh logit cho CNN: p * (1 / ty le lop)^TAU; chot tren HUST 6204/6205
BO_DO = "bo_do_nhieu.npz"                               # bo do nhieu gan -10 dB (tn_giam_p3.py --xuat); khong co file -> phieu P3 luon = 1
MIN_NEN = 5                                              # it nhat 5 ban ghi khoe moi lap nen rieng (giong p3_pilot.MIN_BASE)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def chon_thiet_bi(ten: str = "cpu") -> torch.device:
    """'cpu' (mac dinh, so lieu on dinh) | 'auto': cuda -> mps (Mac chip Apple) -> cpu."""
    if ten == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(ten)


# ---------------------------------------------------------------- P3 (mo hinh nho, chi numpy + torch)
class P3Mo:
    """Tai tao p3_pilot.Variant da fit (bien the da chot cua 1 vong) tu file da xuat."""

    def __init__(self, z: dict, sd: dict):
        import p3_pilot as PP
        self.ten, self.hc = str(z["bien_the"]), bool(z["hc"])
        self.mu, self.sd = np.asarray(z["mu"], float), np.asarray(z["sd"], float)
        self.cal = {k: (np.asarray(v[0], float), np.asarray(v[1], float)) for k, v in z["cal"].items()}
        self.net = PP.build_net(self.ten.split("_")[0])
        self.net.load_state_dict(sd)
        self.net.eval()

    def nen(self, Fh: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
        """Nen khoe tu dac trung ban ghi khoe [k,57] (giong p3_hust.base_A: san sd = 0,1 x sd nen gop cua vong)."""
        if Fh is None or len(Fh) < MIN_NEN:
            return None
        floor = 0.1 * self.cal["_gop"][1] + 1e-6
        return Fh.mean(0), np.maximum(Fh.std(0), floor)

    def theo_nen(self, F: np.ndarray, khoa: str, nen=None) -> np.ndarray:
        """Dac trung da chuan hoa theo nen khoe (giong p3_pilot.apply_calib) - dau vao cua bo do nhieu."""
        mu, sd = nen if nen is not None else self.cal.get(khoa, self.cal["_gop"])
        return (np.asarray(F, float) - mu) / sd

    @torch.no_grad()
    def logp(self, F: np.ndarray, khoa: str, nen=None) -> np.ndarray:
        """F [R,57] dac trung tho; khoa = ten bo du lieu hoac 'hust'/'tai_len'.
        nen (mu, sd) neu co se thay nen cua khoa; khong co thi dung nen bo, roi den nen gop."""
        X = np.asarray(F, float).copy()
        if self.hc:
            mu, sd = nen if nen is not None else self.cal.get(khoa, self.cal["_gop"])
            X = (X - mu) / sd
        X = np.clip((X - self.mu) / self.sd, -10, 10)
        return torch.log_softmax(self.net(torch.tensor(X, dtype=torch.float32)), 1).numpy().astype(float)


def p3_tu_variant(mdl) -> tuple[dict, dict]:
    """p3_pilot.Variant da fit -> (thong so numpy, state_dict) de luu (xuat_mo_hinh_demo.py)."""
    cal = {k: [np.asarray(v[0], float), np.asarray(v[1], float)] for k, v in mdl.cal.items() if not k.startswith("_") or k == "_gop"}
    z = {"bien_the": mdl.name, "hc": bool(mdl.hc), "mu": np.asarray(mdl.mu, float), "sd": np.asarray(mdl.sd, float), "cal": cal}
    return z, {k: v.detach().clone() for k, v in mdl.net.state_dict().items()}


def luu_p3(path: Path, z: dict, sd: dict) -> None:
    arr = {"mu": z["mu"], "sd": z["sd"]}
    for k, (m, s) in z["cal"].items():
        arr[f"cal_mu__{k}"], arr[f"cal_sd__{k}"] = m, s
    np.savez(path.with_suffix(".npz"), **arr)
    torch.save(sd, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps({"bien_the": z["bien_the"], "hc": z["hc"], "cal": sorted(z["cal"])}), encoding="utf-8")


def doc_p3(path: Path) -> P3Mo:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    a = np.load(path.with_suffix(".npz"))
    z = {"bien_the": meta["bien_the"], "hc": meta["hc"], "mu": a["mu"], "sd": a["sd"],
         "cal": {k: (a[f"cal_mu__{k}"], a[f"cal_sd__{k}"]) for k in meta["cal"]}}
    return P3Mo(z, torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))


# ---------------------------------------------------------------- goi demo
class GoiDemo:
    """Goi demo_models/ da xuat. Kiem tra SHA256 moi file voi demo_manifest.json; mo hinh nap luc can (tiet kiem RAM)."""

    def __init__(self, root, kiem_sha: bool = True, thiet_bi: str = "cpu"):
        self.root = Path(root)
        mf = self.root / MANIFEST
        if not mf.is_file():
            raise SystemExit(f"khong thay {mf}: chay xuat_mo_hinh_demo.py tren may co store + ket qua da khoa truoc")
        self.mf = json.loads(mf.read_text(encoding="utf-8"))
        if kiem_sha:
            bad = [n for n, h in self.mf["sha256"].items() if not (self.root / n).is_file() or sha_file(self.root / n) != h]
            if bad:
                raise SystemExit(f"goi demo bi sua hoac thieu file (SHA256 khong khop): {bad[:5]}")
        self.dev = chon_thiet_bi(thiet_bi)
        self.rounds = list(self.mf["rounds"])
        self.groups = dict(self.mf["groups"])                 # backbone -> ten nhom
        import pandas as pd
        self.mau = pd.read_csv(self.root / "mau" / "mau.csv")
        self._w = np.load(self.root / "mau" / "cua_so.npy", mmap_mode="r")
        self._uid = np.load(self.root / "mau" / "uid.npy")
        self._cnn, self._p3, self._pool, self._cwt = {}, {}, None, None
        self.ty_le = self._doc_ty_le()
        self.bo_do = self._doc_bo_do()
        self.nen_hust = np.load(self.root / "p3" / "nen_hust_A.npy") if (self.root / "p3" / "nen_hust_A.npy").is_file() else None

    # ---- tai nguyen
    def _doc_ty_le(self) -> dict:
        """{(backbone, vong): ty le lop [4]}; phai di cung dung best.pt trong manifest."""
        f = self.root / TY_LE_LOP
        if not f.is_file():
            raise SystemExit(f"khong thay {f}: chay  python xuat_mo_hinh_demo.py --chi-ty-le-lop --runs <result> --out {self.root}")
        d = json.loads(f.read_text(encoding="utf-8"))
        o = {}
        for bb in self.groups:
            if d[bb]["best_pt_sha256"] != self.mf["cnn"][bb]["best_pt_sha256"]:
                raise SystemExit(f"{TY_LE_LOP} khong cung mo hinh voi goi demo ({bb})")
            for r in self.rounds:
                n = np.array([d[bb]["windows_per_class"][str(r)][c] for c in CLASSES], float)
                if not (n > 0).all():
                    raise SystemExit(f"{TY_LE_LOP}: {bb} vong {r} co lop khong co cua so train")
                o[(bb, r)] = n / n.sum()
        return o

    def _doc_bo_do(self) -> dict | None:
        f = self.root / BO_DO
        if not f.is_file():
            return None
        z = np.load(f)
        if any(str(h) != self.mf["sha256"][f"p3/p3_r{r}.npz"] for r, h in enumerate(z["p3_sha256"])):
            raise SystemExit(f"{BO_DO} khong cung P3 voi goi demo: chay lai python tn_giam_p3.py --xuat")
        return {k: z[k] for k in ("mu", "sd", "th", "nguong", "w", "q")}

    # ---- tai nguyen
    def cua_so(self, rid: int) -> tuple[np.ndarray, np.ndarray]:
        """Cua so tho [22,2048] float32 va uid [22] cua mau rid."""
        return np.asarray(self._w[rid]), self._uid[rid]

    def cwt(self):
        if self._cwt is None:
            from cwt_core import MorletCWT
            self._cwt = MorletCWT(device=self.dev)
        return self._cwt

    def cnn(self, bb: str, r: int):
        key = (bb, r)
        if key not in self._cnn:
            from models import build_model
            if len([k for k in self._cnn if k[0] != bb]):                # chi giu mo hinh cua 1 backbone trong RAM
                self._cnn = {k: v for k, v in self._cnn.items() if k[0] == bb}
            meta = self.mf["cnn"][bb]
            m = build_model(meta["arch"], meta["cbam"], pretrained=False, hybrid=True, fault=False)
            sd = torch.load(self.root / "cnn" / f"{bb}_r{r}.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(sd)
            self._cnn[key] = m.to(self.dev).eval()
        return self._cnn[key]

    def p3(self, r: int) -> P3Mo:
        if r not in self._p3:
            self._p3[r] = doc_p3(self.root / "p3" / f"p3_r{r}")
        return self._p3[r]

    def pool(self):
        """Kho nhieu Noise15 de tao lai dung cua so nhieu luc cham."""
        if self._pool is None:
            from noise import NoisePool
            z = np.load(self.root / "nhieu" / "noise15_test.npz")
            mt = json.loads((self.root / "nhieu" / "noise15_test.json").read_text(encoding="utf-8"))
            self._pool = NoisePool("test", mt["names"], mt["set_of"], z["offsets"], z["lengths"], mt["split_sha256"], data=z["data"])
        return self._pool


# ---------------------------------------------------------------- tin hieu -> ban ghi
def doc_file_tin_hieu(path: str, kenh: str | None = None) -> tuple[np.ndarray, float | None, list[str]]:
    """Doc file tai len (.npz .npy .mat .csv .txt .wav). Tra (tin hieu 1D, fs neu file co ghi, danh sach bien/cot co the chon)."""
    p = Path(path)
    ext = p.suffix.lower()
    fs = None
    cands: dict[str, np.ndarray] = {}
    if ext == ".wav":
        from scipy.io import wavfile
        fs, x = wavfile.read(str(p))
        x = np.asarray(x, dtype=np.float64)
        cands = {"kenh_0": x} if x.ndim == 1 else {f"kenh_{i}": x[:, i] for i in range(x.shape[1])}
    elif ext in (".npz", ".npy"):
        z = np.load(str(p), allow_pickle=False)
        items = {"du_lieu": z} if ext == ".npy" else {k: z[k] for k in z.files}
        for k, v in items.items():
            v = np.asarray(v)
            if v.size == 1 and k.lower() in ("fs", "sr", "sample_rate", "sampling_rate"):
                fs = float(v.ravel()[0])
            elif v.ndim == 1 and v.size > WIN:
                cands[k] = v
            elif v.ndim == 2 and min(v.shape) <= 16 and max(v.shape) > WIN:
                vv = v if v.shape[0] > v.shape[1] else v.T
                cands.update({f"{k}[{i}]": vv[:, i] for i in range(vv.shape[1])})
    elif ext == ".mat":
        from scipy.io import loadmat
        try:
            m = loadmat(str(p), squeeze_me=True)
        except NotImplementedError:
            raise ValueError("file .mat v7.3 (HDF5) chua ho tro: luu lai bang MATLAB voi '-v7' hoac doi sang .npz/.csv")
        for k, v in m.items():
            if k.startswith("__"):
                continue
            v = np.asarray(v)
            if v.dtype.kind not in "fiu":
                continue
            if v.size == 1 and k.lower() in ("fs", "sr", "sample_rate", "sampling_rate"):
                fs = float(v.ravel()[0])
            elif v.ndim == 1 and v.size > WIN:
                cands[k] = v
            elif v.ndim == 2 and min(v.shape) <= 16 and max(v.shape) > WIN:
                vv = v if v.shape[0] > v.shape[1] else v.T
                cands.update({f"{k}[{i}]": vv[:, i] for i in range(vv.shape[1])})
    elif ext in (".csv", ".txt"):
        import pandas as pd
        d = pd.read_csv(str(p), sep=None, engine="python", header=None)
        if pd.to_numeric(d.iloc[0], errors="coerce").isna().any():          # dong dau la tieu de
            d.columns = [str(c) for c in d.iloc[0]]
            d = d.iloc[1:]
        else:
            d.columns = [f"cot_{i}" for i in range(d.shape[1])]
        for c in d.columns:
            v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
            if np.isfinite(v).mean() > 0.99 and v.size > WIN:
                cands[str(c)] = v[np.isfinite(v)]
    else:
        raise ValueError(f"dinh dang {ext} chua ho tro (nhan .npz .npy .mat .csv .txt .wav)")
    if not cands:
        raise ValueError("khong tim thay tin hieu 1D nao dai hon 2048 mau trong file")
    ten = list(cands)
    k = kenh if kenh in cands else max(ten, key=lambda t: cands[t].size)
    x = np.asarray(cands[k], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"tin hieu '{k}' co NaN/inf")
    return x, fs, ten


def thanh_ban_ghi(x: np.ndarray, fs: float, ten: str, toi_da: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Tin hieu tho -> giong build_store: resample 12 kHz -> cua so 2048/1024 -> float32 -> ban ghi 22 cua so.
    Tra (cua so [R,22,2048] float32, uid [R,22]); R = min(toi_da, so ban ghi du 22 cua so)."""
    if not (fs and fs > 0):
        raise ValueError("can tan so lay mau (Hz)")
    w = frame(resample_to(np.asarray(x, np.float64), float(fs), FS)).astype(np.float32)
    R = min(int(toi_da), len(w) // REC)
    if R < 1:
        can = (WIN + HOP * (REC - 1)) / FS
        raise ValueError(f"tin hieu qua ngan: can it nhat {can:.2f} s (1 ban ghi = 22 cua so), file co {len(x) / fs:.2f} s")
    uid = np.array([[f"tai_len/{ten}/{k:05d}" for k in range(j * REC, (j + 1) * REC)] for j in range(R)])
    return w[:R * REC].reshape(R, REC, WIN), uid


def lam_nhieu(w: np.ndarray, uid, snr, nguon: str, goi: GoiDemo | None) -> np.ndarray:
    """Cua so tho [n,2048] -> cua so da tron nhieu (float64), co dinh theo (uid, SNR) nhu luc cham.
    noise15: dung cua so nhieu CNN da thay o giao thuc 2. trang: nhieu trang seed 42."""
    from noise import eval_window, eval_window_v8
    snr = "clean" if str(snr) == "clean" else int(snr)
    if nguon == "noise15":
        pool = goi.pool()
        return np.stack([eval_window_v8(np.asarray(a, np.float64), str(u), snr, "p2", pool, 42) for a, u in zip(w, uid)])
    if nguon == "trang":
        return np.stack([eval_window(np.asarray(a, np.float64), str(u), snr, "white", None, 42) for a, u in zip(w, uid)])
    raise ValueError(f"nguon nhieu khong hop le: {nguon}")


# ---------------------------------------------------------------- CNN
@torch.no_grad()
def cnn_xac_suat(goi: GoiDemo, bb: str, vong: list[int], xn: np.ndarray, rpm: float, lo: int = 22,
                 tau: float = TAU) -> np.ndarray:
    """xn [n,2048] cua so da tron nhieu -> TB xac suat cua cac mo hinh `vong` [n,4] (float32, khong AMP).
    Moi mo hinh: softmax -> hieu chinh tau theo ty le lop train cua chinh no -> TB. tau = 0: softmax goc (da khoa)."""
    from cwt_core import windows_to_images
    xz = np.stack([zscore(a) for a in xn]).astype(np.float32)
    cwt = goi.cwt()
    out = []
    for s in range(0, len(xz), lo):
        x = torch.from_numpy(xz[s:s + lo]).to(goi.dev)
        img = windows_to_images(x, cwt, already_normalized=True)
        r = torch.full((len(x),), float(rpm), dtype=torch.float32, device=goi.dev)
        ps = [torch.softmax(goi.cnn(bb, k)(img, x, r).float(), 1).cpu().numpy() for k in vong]
        out.append(np.mean([chinh_tau(p, goi.ty_le[(bb, k)], tau) for p, k in zip(ps, vong)], 0))
    return np.concatenate(out)


def chinh_tau(p: np.ndarray, ty_le: np.ndarray, tau: float) -> np.ndarray:
    """p [n,4] * (1 / ty le lop)^tau, chuan hoa lai tong = 1. tau = 0 -> giu nguyen p."""
    if tau == 0:
        return p
    q = p * (1.0 / ty_le) ** tau
    return (q / q.sum(1, keepdims=True)).astype(p.dtype)


def tong_log(p: np.ndarray) -> np.ndarray:
    """[22,4] xac suat cua so -> tong log p (cat 1e-6) [4] (= cot l0..l3 cua p3_pilot.v6_records)."""
    return np.log(np.clip(np.asarray(p, float), 1e-6, None)).sum(0)


def log_softmax(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return a - np.logaddexp.reduce(a, axis=-1, keepdims=True)


def gop(l_sum: np.ndarray, logp3: np.ndarray | None, n: int = REC) -> np.ndarray:
    """log_softmax(TB log p n cua so) + log p_P3 (1:1), giong p3_pilot.fuse. logp3 None -> chi CNN."""
    a = log_softmax(np.asarray(l_sum, float) / n)
    return a if logp3 is None else a + logp3


# ---------------------------------------------------------------- P3
def dac_trung_p3(xn_ban_ghi: list[np.ndarray], rpm: float, orders) -> np.ndarray:
    """Danh sach ban ghi [22,2048] da tron nhieu, chua z-score -> dac trung P3 [R,57]."""
    R = len(xn_ban_ghi)
    fr = np.full(R, float(rpm) / 60.0)
    od = np.tile(np.asarray(orders, np.float32)[None], (R, 1))
    return P.features_for_records(lambda i: xn_ban_ghi[i], fr, od)


def p3_logp(goi: GoiDemo, vong: list[int], F: np.ndarray, khoa: str, F_nen: np.ndarray | None = None) -> np.ndarray:
    """log cua TB xac suat P3 cac vong (1 vong -> dung log p cua vong do). F_nen: dac trung ban ghi khoe (nen A)."""
    if len(vong) == 1:
        m = goi.p3(vong[0])
        return m.logp(F, khoa, m.nen(F_nen))
    Pm = np.zeros((len(F), 4))
    for r in vong:
        m = goi.p3(r)
        Pm += np.exp(m.logp(F, khoa, m.nen(F_nen))) / len(vong)
    return np.log(np.clip(Pm, 1e-12, None))


def phieu_p3(goi: GoiDemo, vong: list[int], F: np.ndarray, khoa: str, F_nen: np.ndarray | None = None) -> np.ndarray:
    """Phieu P3 [R] trong [w, 1]: moi vong cho w neu diem nhieu vuot nguong, khong thi 1; lay TB cac vong."""
    b, o = goi.bo_do, []
    for r in vong:
        m = goi.p3(r)
        z = np.clip((m.theo_nen(F, khoa, m.nen(F_nen)) - b["mu"][r]) / b["sd"][r], -10, 10) @ b["th"][r][:-1] + b["th"][r][-1]
        o.append(np.where(1 / (1 + np.exp(-np.clip(z, -50, 50))) > b["nguong"][r], float(b["w"]), 1.0))
    return np.mean(o, 0)


def orders_vong_bi(ten: str | None = None, n=None, d=None, D=None, goc: float = 0.0):
    """Bac loi (BPFO, BPFI, BSF, FTF) tu ten trong hinh_hoc_vong_bi.GEOMETRY hoac tu 4 thong so. Khong du -> None."""
    if ten and ten in GEOMETRY:
        nn_, dd, DD, a, _ = GEOMETRY[ten]
        return np.array(fault_orders(nn_, dd, DD, a), np.float32)
    try:
        nn_, dd, DD = int(n), float(d), float(D)
    except (TypeError, ValueError):
        return None
    if nn_ < 3 or dd <= 0 or DD <= dd:
        return None
    return np.array(fault_orders(nn_, dd, DD, float(goc or 0.0)), np.float32)


def orders_mau(dataset: str, group: str):
    from hinh_hoc_vong_bi import orders_for_rows
    o = orders_for_rows(np.array([dataset]), np.array([group]))[0]
    return None if np.isnan(o).any() else o


# ---------------------------------------------------------------- chan doan 1 mau / 1 file
def chan_doan_mau(goi: GoiDemo, rid: int, bb: str, snr, nguon: str = "noise15", dung_p3: bool = True,
                  giam_p3: bool = True) -> dict:
    """Mau co san rid -> ket qua. Trong mien: vong r cua mau (chong ro ri). HUST: TB 5 vong, nen A."""
    row = goi.mau.iloc[rid]
    w, uid = goi.cua_so(rid)
    xn = lam_nhieu(w, uid, snr, nguon, goi)
    hust = row["nguon"] == "hust"
    vong = list(goi.rounds) if hust else [int(row["vong"])]
    p = cnn_xac_suat(goi, bb, vong, xn, float(row["rpm"]))
    ls = tong_log(p)
    lp3, phieu = None, 1.0
    if dung_p3:
        o = orders_mau(row["dataset"], row["group"])
        if o is not None:
            F = dac_trung_p3([xn], float(row["rpm"]), o)
            lp3 = p3_logp(goi, vong, F, "hust" if hust else row["dataset"], goi.nen_hust if hust else None)[0]
            if giam_p3 and goi.bo_do is not None:
                phieu = float(phieu_p3(goi, vong, F, "hust" if hust else row["dataset"], goi.nen_hust if hust else None)[0])
    return _ket_qua(ls, lp3, xn, p, float(row["rpm"]), orders_mau(row["dataset"], row["group"]), vong,
                    nen="A (6204/6205 khoẻ)" if hust else f"train+val vòng {vong[0]} ({row['dataset']})", phieu=phieu)


def chan_doan_tai_len(goi: GoiDemo, ban_ghi: np.ndarray, uid: np.ndarray, rpm: float, bb: str, snr, nguon: str,
                      orders=None, ban_ghi_khoe: np.ndarray | None = None, giam_p3: bool = True,
                      F_nen: np.ndarray | None = None) -> list[dict]:
    """File tai len -> ket qua tung ban ghi (TB 5 vong). orders None thi chi dung CNN.
    ban_ghi_khoe [k,22,2048]: ban ghi khoe cung may de lap nen P3; < 5 ban ghi thi dung nen gop.
    F_nen [k,57]: dac trung P3 da tinh san cua ban ghi khoe (gian 608), dung thay ban_ghi_khoe.
    Chi giam phieu P3 khi co nen khoe cua may do."""
    vong = list(goi.rounds)
    if orders is None or (F_nen is not None and len(F_nen) < MIN_NEN):
        F_nen = None
    if F_nen is None and orders is not None and ban_ghi_khoe is not None and len(ban_ghi_khoe) >= MIN_NEN:
        F_nen = dac_trung_p3([np.asarray(b, np.float64) for b in ban_ghi_khoe], rpm, orders)
    out = []
    for j in range(len(ban_ghi)):
        xn = lam_nhieu(ban_ghi[j], uid[j], snr, nguon, goi)
        p = cnn_xac_suat(goi, bb, vong, xn, rpm)
        lp3, phieu = None, 1.0
        if orders is not None:
            F = dac_trung_p3([xn], rpm, orders)
            lp3 = p3_logp(goi, vong, F, "tai_len", F_nen)[0]
            if giam_p3 and goi.bo_do is not None and F_nen is not None:
                phieu = float(phieu_p3(goi, vong, F, "tai_len", F_nen)[0])
        nen = "khoẻ của máy bạn tải lên" if F_nen is not None else "gộp train+val (không có dữ liệu khoẻ của máy này)"
        out.append(_ket_qua(tong_log(p), lp3, xn, p, rpm, orders, vong, nen=nen, phieu=phieu))
    return out


def _ket_qua(ls, lp3, xn, p_cua_so, rpm, orders, vong, nen: str, phieu: float = 1.0) -> dict:
    cnn = np.exp(gop(ls, None))
    g = np.exp(gop(ls, phieu * lp3)) if lp3 is not None else None
    g = None if g is None else g / g.sum()
    return {"cnn": cnn, "p3": None if lp3 is None else np.exp(lp3), "gop": g,
            "cuoi": g if g is not None else cnn, "lop": int(np.argmax(g if g is not None else cnn)),
            "cua_so": xn, "p_cua_so": p_cua_so, "rpm": rpm, "orders": orders, "vong": vong, "nen": nen, "phieu_p3": phieu}


# ---------------------------------------------------------------- hinh giai thich
def anh_cwt(xn_window: np.ndarray) -> np.ndarray:
    """1 cua so (da tron nhieu) -> anh CWT RGB uint8 [224,224,3] dung y nguyen anh CNN thay."""
    from cwt_core import MorletCWT, windows_to_images
    img = windows_to_images(zscore(xn_window)[None].astype(np.float32), MorletCWT(), already_normalized=True)[0]
    return (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def pho_bao(xn: np.ndarray, rpm: float, orders):
    """Pho bao TB ban ghi o dai B* (dai octave kurtosis lon nhat, nhu P3). Tra (tan so Hz, pho, dai, {ten: tan so})."""
    S, kb, _, _, _ = P.window_stats(np.asarray(xn, np.float64))
    S, kb = S.mean(0), kb.mean(0)
    b = int(kb.argmax())
    fr = float(rpm) / 60.0
    vach = {}
    if orders is not None:
        o = np.asarray(orders, float)
        vach = {"BPFO (vòng ngoài)": o[0] * fr, "BPFI (vòng trong)": o[1] * fr, "2×BSF (bi)": 2 * o[2] * fr, "Tần số quay": fr}
    return P.FREQ, S[1 + b], P.BANDS[1 + b], vach


# ---------------------------------------------------------------- kiem tra khop ket qua da khoa
def kiem_tra(goi: GoiDemo, snrs=("clean", 0), gioi_han: int | None = None, log=print) -> dict:
    """So voi tham chieu da khoa (mau/tham_chieu.csv.gz, xuat tu preds_test_p2 / preds_hust_p2 / P3 da khoa).
    Tra ty le trung quyet dinh ban ghi CNN, P3, gop + sai lech lon nhat TB log p CNN.
    Ket qua khoa duoc cham truoc khi co hieu chinh tau nen o day chay voi tau = 0."""
    import pandas as pd
    T = pd.read_csv(goi.root / "mau" / "tham_chieu.csv.gz", dtype={"snr": str})
    want = {str(s) for s in snrs}
    T = T[T.snr.isin(want)]
    rids = sorted(T.rid.unique())
    if gioi_han:
        rng = np.random.default_rng(2026)
        rids = sorted(rng.choice(rids, min(gioi_han, len(rids)), replace=False).tolist())
        T = T[T.rid.isin(rids)]
    rows, t0 = [], time.time()
    feat_cache: dict = {}
    for n, (key, g) in enumerate(T.groupby(["rid", "snr"], sort=True)):
        rid, s = int(key[0]), key[1]
        row = goi.mau.iloc[rid]
        w, uid = goi.cua_so(rid)
        xn = lam_nhieu(w, uid, s, "noise15", goi)
        hust = row["nguon"] == "hust"
        vong = list(goi.rounds) if hust else [int(row["vong"])]
        o = orders_mau(row["dataset"], row["group"])
        F = dac_trung_p3([xn], float(row["rpm"]), o)
        lp3 = p3_logp(goi, vong, F, "hust" if hust else row["dataset"], goi.nen_hust if hust else None)[0]
        for _, t in g.iterrows():
            bb = t["backbone"]
            ls = tong_log(cnn_xac_suat(goi, bb, vong, xn, float(row["rpm"]), tau=0.0))
            ref = t[["l0", "l1", "l2", "l3"]].to_numpy(float)
            rows.append({"rid": rid, "snr": s, "nguon": row["nguon"], "backbone": bb, "label_id": int(row["label_id"]),
                         "cnn_trung": int(ls.argmax() == ref.argmax()),
                         "lech_logp_tb": float(np.abs((ls - ref) / REC).max()),
                         "p3_trung": int(lp3.argmax() == int(t["p3_ref"])),
                         "gop_trung": int(gop(ls, lp3).argmax() == int(t["gop_ref"])),
                         "cnn_dung": int(ls.argmax() == int(row["label_id"])),
                         "gop_dung": int(gop(ls, lp3).argmax() == int(row["label_id"]))})
        if (n + 1) % 20 == 0:
            log(f"  kiem tra {n + 1} cap (mau, SNR), {time.time() - t0:.0f} s")
    R = pd.DataFrame(rows)
    res = {"n": int(len(R)), "snr": sorted(want), "thiet_bi": str(goi.dev), "torch": torch.__version__,
           "cnn_trung": float(R.cnn_trung.mean()), "p3_trung": float(R.p3_trung.mean()), "gop_trung": float(R.gop_trung.mean()),
           "lech_logp_tb_max": float(R.lech_logp_tb.max()), "giay": round(time.time() - t0, 1),
           "theo_nguon": {k: {c: float(v[c].mean()) for c in ("cnn_trung", "p3_trung", "gop_trung")} for k, v in R.groupby("nguon")}}
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Kiem tra goi demo khop ket qua da khoa (khong can store)")
    ap.add_argument("--goi", default=str(HERE / "demo_models"))
    ap.add_argument("--kiem-tra", action="store_true")
    ap.add_argument("--snr", default="clean,0")
    ap.add_argument("--gioi-han", type=int, default=0, help="chi kiem tra ngau nhien N mau (0 = tat ca)")
    ap.add_argument("--thiet-bi", default="cpu", help="cpu (mac dinh) | auto (cuda -> mps -> cpu)")
    a = ap.parse_args(argv)
    goi = GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    if not a.kiem_tra:
        print(json.dumps({k: goi.mf[k] for k in ("groups", "rounds", "tao_luc", "n_mau")}, indent=1, ensure_ascii=False))
        return {}
    res = kiem_tra(goi, [s.strip() for s in a.snr.split(",")], a.gioi_han or None)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
