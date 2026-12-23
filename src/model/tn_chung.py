"""Ham dung chung cho cac thu nghiem tn_* (GD1-GD7). Chi doc code/ket qua cu; ghi vao result_tn/."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

GOC = Path(__file__).resolve().parent
os.environ.setdefault("AIP491_PIPELINE", str(GOC.parent / "pipeline1"))
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import torch                                        # noqa: E402

import engine                                       # noqa: E402

engine.add_pipeline_path(None)
import gop_theo_nhieu as GN                         # noqa: E402
import hieu_chinh_khoe as HK                        # noqa: E402
import p3_dac_trung as P                            # noqa: E402
import p3_hust as PH                                # noqa: E402
import p3_pilot as PP                               # noqa: E402
from hinh_hoc_vong_bi import orders_for_rows        # noqa: E402
from tn_quy_tac import OUT, QUY_TAC, SEED           # noqa: E402

SNRS = ["clean", 10, 5, 0, -5, -10]
CACHE = OUT / "cache"
STORE = GOC.parent / "pipeline" / "store_v41"
NOISE = GOC / "noise_v8" / "noise_split.json"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BB = ["resnet18", "efficientnet_b0", "convnext_tiny"]
FOLD = {"D1": ("6204", "6205"), "D2": ("6205", "6204")}          # (nen / thich nghi, do)
BO_TEST = ("6206", "6207", "6208")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def kiem_quy_tac():
    q = json.loads((OUT / "quy_tac.json").read_text(encoding="utf-8")); q.pop("thoi_diem")
    assert q == json.loads(json.dumps(QUY_TAC)), "quy_tac.json khac code"


def sha_dong(m, idx) -> str:
    return hashlib.sha256("\n".join(m["uid"].values[idx]).encode()).hexdigest()


def lsm(a):
    return a - np.logaddexp.reduce(a, axis=-1, keepdims=True)


def moi() -> GN.Nen:
    a = argparse.Namespace(runs=str(GOC / "result"), p3=str(GOC / "result/p3_pilot"), out=str(GOC / "result/ab_phieu_p3"), p3_runs=None,
                           p3_p2=str(GOC / "result/p3_p2_v8"), noise_split=str(NOISE), store=str(STORE))
    return GN.Nen(a)


def dong_adapt(m) -> np.ndarray:
    from dataset import round_split
    i = round_split(m, 0)["hust_adapt"]
    g = set(m["group"].values[i])
    assert set(m["role"].values[i]) == {"hust_adapt"} and all(("6204" in x) or ("6205" in x) for x in g)
    assert not g & set(m["group"].values[m["role"].values == "hust_test"])
    return i


# ---------------------------------------------------------------- P3: thong ke tho theo ban ghi (doi rpm / gop 44 cua so khong can tinh lai)
def thong_ke_tho(st, uid, rows, snr, kind, pool, seed, lo=16) -> dict:
    from noise import eval_window_v8
    o = []
    for s in range(0, len(rows), lo):
        rr = rows[s:s + lo]
        X = np.concatenate([np.stack([eval_window_v8(np.asarray(st.w[q], np.float64), uid[q], snr, kind, pool, seed) for q in r]) for r in rr])
        o.append([a.reshape(len(rr), -1, *a.shape[1:]).mean(1) for a in P.window_stats(X)])
    return dict(zip(("S", "kb", "kf", "cr", "lr"), (np.concatenate(x) for x in zip(*o))))


def dt_tu_tho(T: dict, meta: pd.DataFrame, he_so_rpm: float = 1.0) -> np.ndarray:
    return P.record_features(T["S"], T["kb"], T["kf"], T["cr"], T["lr"], meta.rpm.values / 60.0 * he_so_rpm,
                             orders_for_rows(meta.dataset.values, meta.group.values))


def bang(meta, F, snr) -> pd.DataFrame:
    return GN.bang(meta, F, snr)


def p3_logp(mdls, T: pd.DataFrame, F_nen: np.ndarray | None) -> np.ndarray:
    """log TB xac suat 5 vong; F_nen = dac trung ban ghi khoe sach (nen A) hoac None (nen B = nen gop)."""
    pr = np.zeros((len(T), 4))
    for mdl, cal in mdls.values():
        mdl.cal = cal if F_nen is None else dict(cal, hust=PH.base_A(F_nen, cal))
        pr += np.exp(mdl.logp(T)) / len(mdls)
        mdl.cal = cal
    return np.log(np.clip(pr, 1e-12, None))


def p3_mo_hinh(N) -> dict:
    f = CACHE / "p3_mo_hinh.pkl"
    if f.is_file():
        return pickle.loads(f.read_bytes())
    out = {}
    for r in range(5):
        mdl, cal, tl = PH.refit_round(N.st, N.m, r, N.reg, N.p3, N.cap, N.old)
        out[r] = (mdl, cal)
    f.write_bytes(pickle.dumps(out))
    return out


# ---------------------------------------------------------------- CNN
def nap_mo_hinh(N) -> list:
    """[(backbone, vong, cfg, model)] 15 mo hinh v8 da khoa."""
    dirs = HK._v8_runs(N.runs, N.groups)
    out = []
    for g in N.groups:
        for r in range(5):
            cfg, mdl = HK._load(dirs[g][r], DEV)
            assert cfg["noise_split_sha256"] == N.nsp["sha256"]
            out.append((cfg["backbone"], r, cfg, mdl))
    return out


def pi_lop(N) -> np.ndarray:
    """[3,5,4] ty le lop luc train (config.json)."""
    from cwt_core import CLASSES
    dirs = HK._v8_runs(N.runs, N.groups)
    o = np.zeros((3, 5, 4))
    for i, g in enumerate(N.groups):
        for r in range(5):
            w = json.loads((dirs[g][r] / "config.json").read_text(encoding="utf-8"))["train"]["windows_per_class"]
            o[i, r] = [w[c] for c in CLASSES]
    return o / o.sum(-1, keepdims=True)


class TapCuaSo(torch.utils.data.Dataset):
    """Cua so da tron nhieu + z-score theo MultiSNRSet (cung cua so voi luc cham)."""
    def __init__(self, N, idx, snrs, kind, pool, seed):
        self.s = engine.MultiSNRSet(engine.light_store(N.st), idx, snrs, kind, base_seed=seed, pool=pool)

    def __len__(self):
        return len(self.s)

    def __getitem__(self, k):
        return self.s[k]


def xs_lop(model, e, f):
    return torch.softmax(model.fc(torch.cat([e, f.to(e.dtype)], 1)).float(), 1)


# ---------------------------------------------------------------- ban ghi tu cua so
def a_tu_cua_so(pw: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """pw [S,n_win,4] (da TB mo hinh), pos [R,k] -> lsm(TB log p) [S,R,4]."""
    return lsm(np.log(np.clip(pw, 1e-6, None))[:, pos].mean(2))


def chinh_tau(p: np.ndarray, pi: np.ndarray, tau: float) -> np.ndarray:
    """p [...,4]; pi [4] hoac phat rong duoc."""
    q = p * (1.0 / pi) ** tau
    return q / q.sum(-1, keepdims=True)


# ---------------------------------------------------------------- he gop
def g1(a, l3, w):
    return w * a + l3


def g2(a, l3):
    pn = np.clip(np.exp(a[..., :1]), 1e-6, 1 - 1e-6)
    return np.concatenate([np.log(pn) + l3[..., :1], np.log(1 - pn) + l3[..., 1:]], -1)


def recall(y, p):
    return [float((p[..., y == k] == k).mean()) if (y == k).any() else np.nan for k in range(4)]


# ---------------------------------------------------------------- tang 1
T1 = [P.FEATURE_NAMES.index(n) for n in QUY_TAC["GD3"]["tang1"]["dac_trung"]]


def nen_t1(Fk: np.ndarray, san: np.ndarray):
    """Fk [v, n, 7]: v ban (sach / nhieu) cua n ban ghi khoe. Tra (mu, sd, diem LOO [v*n])."""
    n = Fk.shape[1]
    def ms(X):
        X = X.reshape(-1, X.shape[-1])
        return X.mean(0), np.maximum(X.std(0), san)
    loo = []
    for i in range(n):
        mu, sd = ms(np.delete(Fk, i, 1))
        loo.append((((Fk[:, i] - mu) / sd) ** 2).mean(-1))
    mu, sd = ms(Fk)
    return mu, sd, np.concatenate(loo)


def diem_t1(F, mu, sd):
    return (((F[..., T1] - mu) / sd) ** 2).mean(-1)


def san_t1(cal):
    return (0.1 * cal["_gop"][1] + 1e-6)[T1]


def luat3(F):
    i = P.FEATURE_NAMES.index("bsao_luoc_bpfo")
    return F[..., i:i + 3].argmax(-1) + 1


def tang2(kieu, a, l3, F):
    """kieu 'a' | 'b' | ('c', w) -> lop loi 1..3."""
    if kieu == "b":
        return luat3(F)
    w = 0.0 if kieu == "a" else kieu[1]
    return (lsm(l3[..., 1:]) + w * lsm(a[..., 1:])).argmax(-1) + 1
