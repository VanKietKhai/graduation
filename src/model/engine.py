"""engine.py - phan dung chung cho train / evaluate / score_hust: tim thu muc pipeline, du doan, tinh chi so."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def add_pipeline_path(p: str | None = None) -> Path:
    """Tim thu muc chua dataset.py + cwt_core.py: --pipeline -> bien moi truong AIP491_PIPELINE -> ../pipeline -> ./pipeline."""
    for c in (p, os.environ.get("AIP491_PIPELINE"), HERE.parent / "pipeline", HERE / "pipeline"):
        if c and (Path(c) / "dataset.py").is_file() and (Path(c) / "cwt_core.py").is_file():
            c = Path(c).resolve()
            if str(c) not in sys.path:
                sys.path.insert(1, str(c))            # SAU thu muc model: file cua model luon duoc uu tien
            stale = [f for f in ("train.py", "evaluate.py", "engine.py", "models.py", "cbam.py", "summarize.py", "score_hust.py")
                     if (c / f).is_file() and c != HERE]
            if stale:
                print(f"[canh bao] thu muc pipeline {c} co file cua phan mo hinh {stale}: nen xoa de tranh dung nham ban cu")
            return c
    raise SystemExit("khong tim thay thu muc pipeline (dataset.py, cwt_core.py); dung --pipeline <duong dan>")


def code_sha() -> str:
    """SHA256 gop cua cac file .py trong model/ (ghi vao config.json de biet ket qua sinh ra tu ban code nao)."""
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def _confusion(y: np.ndarray, pred: np.ndarray, k: int = 4) -> np.ndarray:
    """Ma tran nham lan [k,k]: hang = nhan that, cot = du doan. Viet bang numpy (khong can scikit-learn)."""
    return np.bincount(np.asarray(y, int) * k + np.asarray(pred, int), minlength=k * k).reshape(k, k)


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 tren 4 lop, lop khong co mau thi F1 = 0 (giong sklearn f1_score(labels=[0..3], average='macro', zero_division=0))."""
    cm = _confusion(y, pred)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)                     # = 2TP + FP + FN
    f1 = np.divide(2 * tp, denom, out=np.zeros(4), where=denom > 0)
    return float(f1.mean())


def recalls(y: np.ndarray, pred: np.ndarray) -> list[float]:
    cm = _confusion(y, pred)
    n = cm.sum(1)
    return [float(v) for v in np.divide(np.diag(cm), n, out=np.zeros(4), where=n > 0)]


def balanced_nll(y: np.ndarray, prob: np.ndarray, eps: float = 1e-7) -> float:
    """v6: log-loss can bang theo lop = trung binh (tren cac lop CO MAT) cua log-loss trung binh moi lop.
    prob: xac suat softmax [N,4]. Moi lop co trong so bang nhau (val vong 1 chi co 1 vong bi ball, PU nhieu cua so)."""
    y = np.asarray(y, int)
    nll = -np.log(np.clip(prob[np.arange(len(y)), y], eps, 1.0))
    per = [nll[y == c].mean() for c in range(prob.shape[1]) if (y == c).any()]
    return float(np.mean(per))


class Ema:
    """v6: ban sao trong so trung binh truot mu (EMA) cua mo hinh. decay hieu dung = min(decay, (1+n)/(10+n)) voi n = so buoc
    da cap nhat (dau qua trinh chua co nhieu lich su). Trung binh ca tham so lan buffer so thuc (BN running mean/var);
    buffer so nguyen (num_batches_tracked) chep thang. self.model dung de val/test, luu vao best.pt nhu mo hinh thuong."""

    def __init__(self, model, decay: float = 0.999):
        import copy
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.n = float(decay), 0

    def update(self, model) -> None:
        import torch
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        with torch.no_grad():
            for e, v in zip(self.model.state_dict().values(), model.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.mul_(d).add_(v.detach().to(e.dtype), alpha=1 - d)
                else:
                    e.copy_(v)

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "n": self.n, "decay": self.decay}

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd["model"]); self.n, self.decay = int(sd["n"]), float(sd["decay"])


def default_workers() -> int:
    """Windows tao tien trinh con bang 'spawn' (moi tien trinh chep lai du lieu) -> dung it hon."""
    return 2 if os.name == "nt" else 4


def light_store(store):
    """Ban sao nhe cua Store KHONG co noise_bank (nhieu moi truong).
    Train va val chi dung nhieu trang, nen cac tien trinh nap du lieu khong can chep kho nhieu (vai tram MB moi tien trinh tren Windows)."""
    import copy
    c = copy.copy(store)
    c.bank = None
    return c


class MultiSNRSet:
    """Gop nhieu muc SNR vao MOT Dataset (thu tu: het SNR thu nhat roi den SNR tiep theo), de chi can 1 DataLoader.
    Moi phan tu: (cua so da z-score, nhan, chi so dong, so thu tu SNR)."""

    def __init__(self, store, idx, snrs, kind: str, base_seed: int = 42, pool=None):
        from dataset import EvalSet
        self.snrs = list(snrs)
        self.n = len(idx)
        kw = {} if pool is None else {"pool": pool}           # v8: kho nhieu theo vai tro (giu loi goi cu y nguyen)
        self.sets = [EvalSet(store, idx, s, kind, base_seed, **kw) for s in self.snrs]

    def __len__(self) -> int:
        return self.n * len(self.sets)

    def __getitem__(self, k: int):
        s, j = divmod(int(k), self.n)
        x, y, r = self.sets[s][j]
        return x, y, r, s


def make_loader(ds, batch: int, workers: int, device, persistent: bool = False):
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
                      persistent_workers=persistent and workers > 0)


def rpm_table(store, fault: bool = False, need=None):
    """rpm theo chi so dong cua store (tensor float32, CPU). Dung cho mo hinh hybrid (pho bao theo bac).
    fault=True (v7): tra [N,5] = (rpm, BPFO, BPFI, BSF, FTF) theo hinh_hoc_vong_bi. need: chi so cac dong SE DUNG;
    neu dong nao trong need chua co hinh hoc -> dung chuong trinh (khong tu dien gia tri doan)."""
    import torch
    rpm = store.m["rpm"].values.astype(np.float32)
    order = getattr(store, "order", None)
    if order is not None:                                  # v9b: rpm hieu dung = rpm * he so keo gian ve ref_rpm
        if fault:
            raise SystemExit("v9b khong di voi dac trung v7 (fault)")
        from dataset import order_factor
        rows = np.arange(len(rpm)) if need is None else np.unique(np.asarray(need))
        ok = np.isfinite(rpm) & (rpm > 0)
        if not ok[rows].all():
            raise SystemExit(f"v9b: {int((~ok[rows]).sum())} dong can dung khong co rpm -> dung")
        out = np.full(len(rpm), np.nan, dtype=np.float64)
        out[ok] = rpm[ok].astype(np.float64) * order_factor(rpm[ok], order["ref_rpm"])
        return torch.tensor(out.astype(np.float32))
    if not fault:
        return torch.tensor(rpm)
    from hinh_hoc_vong_bi import orders_for_rows
    o = orders_for_rows(store.m["dataset"].values, store.m["group"].values)
    if need is not None:
        need = np.asarray(need)
        bad = need[~np.isfinite(o[need]).all(1)]
        if len(bad):
            miss = sorted(set(map(str, store.m["dataset"].values[bad])))
            raise SystemExit(f"v7: {len(bad)} dong (bo {miss}) chua co hinh hoc vong bi trong hinh_hoc_vong_bi.py -> dung")
    return torch.tensor(np.concatenate([rpm[:, None], o], 1))


def scale_rpm(rows, scale):
    """rpm hieu dung sau co gian thoi gian = rpm * he so. Voi bang v7 [B,5] chi nhan cot rpm (bac loi khong doi)."""
    if rows.dim() == 1:
        return rows * scale
    out = rows.clone()
    out[:, 0] = out[:, 0] * scale
    return out


def model_rpm_table(model, store, need=None):
    """Bang rpm dung voi mo hinh: v7 (model.fault) -> [N,5]; hybrid v4.2-v6 -> [N]; v4.1 -> None."""
    if not getattr(model, "hybrid", False):
        return None
    return rpm_table(store, fault=getattr(model, "fault", False), need=need)


def forward(model, img, x, rpm):
    """Goi model: mo hinh hybrid (v4.2) can them cua so 1D x va rpm; mo hinh v4.1 chi can anh."""
    return model(img, x, rpm) if getattr(model, "hybrid", False) else model(img)


def predict(model, loader, cwt, device, amp: bool = True, rpm_rows=None):
    """Chay model tren mot DataLoader cua MultiSNRSet. Tra ve (xac suat [N,4], nhan, chi so dong, so thu tu SNR).
    rpm_rows: rpm_table(store) - bat buoc voi mo hinh hybrid."""
    import torch
    from cwt_core import windows_to_images
    model.eval()
    if getattr(model, "hybrid", False) and rpm_rows is None:
        raise ValueError("mo hinh hybrid can rpm_rows (engine.rpm_table(store))")
    if getattr(model, "fault", False) and rpm_rows.dim() != 2:
        raise ValueError("mo hinh v7 can rpm_rows [N,5] (engine.rpm_table(store, fault=True))")
    P, Y, R, S = [], [], [], []
    with torch.no_grad():
        for x, y, r, s in loader:
            xd = x.to(device, non_blocking=True)
            img = windows_to_images(xd, cwt, already_normalized=True)
            rpm = rpm_rows[r].to(device) if rpm_rows is not None else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = forward(model, img, xd, rpm)
            P.append(torch.softmax(logits.float(), 1).cpu().numpy())
            Y.append(y.numpy()); R.append(r.numpy()); S.append(s.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(R), np.concatenate(S)


SPEC_P, SPEC_MAX_FRAC = 0.5, 0.10       # v5 muc 5 (chot truoc): xac suat 0.5, moi dai rong toi da 10% anh


def spec_augment(img, gen, p: float = SPEC_P, max_frac: float = SPEC_MAX_FRAC):
    """SpecAugment cho lo anh CWT [B,3,H,W] (H = thang do/tan so, W = thoi gian), CHI dung khi train (v5).
    Moi anh, voi xac suat p: che 1 dai thoi gian + 1 dai tan so, moi dai rong 0..max_frac kich thuoc, lap bang
    gia tri trung binh cua chinh anh do (ca 3 kenh). gen: torch.Generator tren CPU (tat dinh theo seed + epoch).
    Nhanh 53 dac trung vat ly KHONG bi anh huong (tinh tu cua so 1D)."""
    import torch
    B, _, H, W = img.shape
    r = lambda *sh: torch.rand(*sh, generator=gen).to(img.device)
    on = r(B) < p
    fw, tw = (r(B) * (max_frac * H + 1)).floor(), (r(B) * (max_frac * W + 1)).floor()   # do rong 0..max_frac
    f0, t0 = (r(B) * (H - fw + 1)).floor(), (r(B) * (W - tw + 1)).floor()
    hh = torch.arange(H, device=img.device)[None, :]
    ww = torch.arange(W, device=img.device)[None, :]
    mf = (hh >= f0[:, None]) & (hh < (f0 + fw)[:, None]) & on[:, None]          # [B,H]
    mt = (ww >= t0[:, None]) & (ww < (t0 + tw)[:, None]) & on[:, None]          # [B,W]
    mask = (mf[:, :, None] | mt[:, None, :])[:, None]                           # [B,1,H,W]
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    return torch.where(mask, mean.expand_as(img), img)


def time_mask_1d(x, gen, p: float = SPEC_P, max_frac: float = SPEC_MAX_FRAC):
    """CNN 1D (ablation T4): phan thoi gian cua SpecAugment cho cua so [B,1,L] - voi xac suat p che 1 doan dai
    0..max_frac*L bang trung binh cua chinh cua so. Khong co dai tan so (khong co anh). Chi dung khi train."""
    import torch
    B, _, L = x.shape
    r = lambda *sh: torch.rand(*sh, generator=gen).to(x.device)
    on = r(B) < p
    tw = (r(B) * (max_frac * L + 1)).floor()
    t0 = (r(B) * (L - tw + 1)).floor()
    ll = torch.arange(L, device=x.device)[None, :]
    mask = ((ll >= t0[:, None]) & (ll < (t0 + tw)[:, None]) & on[:, None])[:, None]
    return torch.where(mask, x.mean(dim=-1, keepdim=True).expand_as(x), x)


def snr_tag(s) -> str:
    return str(s)


def parse_snrs(text: str):
    """'clean,10,0' -> ['clean', 10, 0]."""
    out = []
    for t in text.split(","):
        t = t.strip()
        out.append("clean" if t == "clean" else int(t))
    return out
