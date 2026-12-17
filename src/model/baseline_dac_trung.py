"""baseline_dac_trung.py - KIEM TRA CHAN DOAN: mo hinh don gian tren dac trung thu cong, CUNG cach chia voi CNN.

Muc dich: xem pipeline CNN (z-score tung cua so -> CWT -> anh) co lam MAT thong tin khong.
  - Neu mo hinh don gian dat ngang CNN (vd PU ~0.6 khi sach) -> do kho nam o du lieu.
  - Neu cao hon han CNN -> pipeline CNN dang bo mat thong tin, can sua truoc khi chay tiep.
KHONG dung de chon mo hinh, KHONG cham HUST. Chi cham khong nhieu (clean) de tach rieng van de nhieu.

Dac trung moi cua so (2048 mau, 12 kHz), tinh tren cua so THO (chua z-score):
  bien do (8) : log RMS, log dinh, log do lech chuan, he so dinh, kurtosis, do lech, he so hinh dang, he so xung
  pho (16)    : nang luong 16 dai log 50-5400 Hz, chuan hoa tong = 1
  pho bao (32): pho cua duong bao (Hilbert) theo BAC (tan so / tan so truc, dung rpm): 32 dai 0.5-12 bac, chuan hoa
Hai bien the: "co bien do" (du 56) va "khong bien do" (bo 3 dac trung log tuyet doi - giong CNN chi thay hinh dang).
Hai bo phan loai: MLP nho (PyTorch, CPU) va kNN (k=5). Khong dung scikit-learn.

  python baseline_dac_trung.py --store ..\\pipeline\\store_v41                    # cap 2 (vong bi moi), 5 vong
  python baseline_dac_trung.py --store ..\\pipeline\\store_v41 --protocol known   # cap 1
Ghi ket qua: <out>/baseline_<protocol>.json va in bang so sanh. Thoi gian: ~10-30 phut tren CPU.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import engine

DS = ("cwru", "mfpt", "pu", "ottawa")
ABS_COLS = [0, 1, 2]          # log RMS, log dinh, log std: phu thuoc don vi / do khuech dai cam bien


def features(w: np.ndarray, rpm: np.ndarray, fs: int = 12000) -> np.ndarray:
    """w [N, 2048] tho -> [N, 56]."""
    from scipy.signal import hilbert
    from scipy.stats import kurtosis, skew
    x = w.astype(np.float64)
    x = x - x.mean(1, keepdims=True)
    rms = np.sqrt((x ** 2).mean(1)) + 1e-12
    pk = np.abs(x).max(1) + 1e-12
    sd = x.std(1) + 1e-12
    mabs = np.abs(x).mean(1) + 1e-12
    t = np.c_[np.log(rms), np.log(pk), np.log(sd), pk / rms, kurtosis(x, axis=1), skew(x, axis=1), rms / mabs, pk / mabs]
    n = x.shape[1]
    f = np.fft.rfftfreq(n, 1 / fs)
    P = np.abs(np.fft.rfft(x * np.hanning(n), axis=1)) ** 2
    edges = np.geomspace(50, 5400, 17)
    sp = np.stack([P[:, (f >= a) & (f < b)].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    sp = sp / (sp.sum(1, keepdims=True) + 1e-20)
    env = np.abs(hilbert(x, axis=1))
    env = env - env.mean(1, keepdims=True)
    E = np.abs(np.fft.rfft(env * np.hanning(n), axis=1)) ** 2
    shaft = np.where(np.isfinite(rpm) & (rpm > 0), rpm / 60.0, np.nan)[:, None]
    order = f[None, :] / shaft
    oe = np.geomspace(0.5, 12, 33)
    es = np.stack([np.where((order >= a) & (order < b), E, 0).sum(1) for a, b in zip(oe[:-1], oe[1:])], 1)
    es = es / (es.sum(1, keepdims=True) + 1e-20)
    es = np.nan_to_num(es)
    return np.c_[t, sp, es].astype(np.float32)


def all_features(store, rows: np.ndarray, chunk: int = 4096) -> np.ndarray:
    rpm = store.m["rpm"].values.astype(float)
    out = []
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        out.append(features(np.asarray(store.w[np.sort(r)])[np.argsort(np.argsort(r))], rpm[r]))
    return np.concatenate(out)


def knn_predict(Xtr, ytr, Xte, k=5, chunk=2048):
    pred = np.empty(len(Xte), dtype=int)
    tn = (Xtr ** 2).sum(1)
    for s in range(0, len(Xte), chunk):
        q = Xte[s:s + chunk]
        d = tn[None, :] - 2 * q @ Xtr.T
        nn = np.argpartition(d, k, axis=1)[:, :k]
        votes = np.zeros((len(q), 4))
        np.add.at(votes, (np.repeat(np.arange(len(q)), k), ytr[nn].ravel()), 1)
        pred[s:s + chunk] = votes.argmax(1)
    return pred


def mlp_predict(Xtr, ytr, Xva, yva, Xte, seed=42, epochs=60):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    cw = torch.tensor(len(ytr) / (4 * np.bincount(ytr, minlength=4).clip(1)), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss(weight=cw)
    g = torch.Generator().manual_seed(seed)
    best, best_state = -1.0, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr_t), generator=g).split(256):
            opt.zero_grad(); crit(net(Xtr_t[b]), ytr_t[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            f1 = engine.macro_f1(yva, net(torch.tensor(Xva)).argmax(1).numpy()) if len(yva) else 0.0
        if f1 > best:                                    # chon epoch theo VAL, khong nhin test
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        return net(torch.tensor(Xte)).argmax(1).numpy()


def mf1_present(y, p):
    f = []
    for k in np.unique(y):
        tp = np.sum((y == k) & (p == k)); fp = np.sum((y != k) & (p == k)); fn = np.sum((y == k) & (p != k))
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--protocol", default="bearing", choices=["bearing", "known"])
    ap.add_argument("--rounds", default="0,1,2,3,4")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args(argv)
    engine.add_pipeline_path(a.pipeline)
    from dataset import Store, pu_cap_mask, round_split
    t0 = time.time()
    st = Store(a.store)
    m = st.m
    cv = np.where(m["role"].values == "cv")[0]
    print(f"tinh dac trung {len(cv):,} cua so cv ...", flush=True)
    F = np.zeros((len(m), 56), dtype=np.float32)
    F[cv] = all_features(st, cv)
    y_all = m["label_id"].values
    ds_all = m["dataset"].values
    print(f"  xong sau {time.time() - t0:.0f} s", flush=True)
    res = {"protocol": a.protocol, "rounds": {}}
    for r in [int(x) for x in a.rounds.split(",")]:
        if a.protocol == "known":
            from known_split import known_split, pu_cap_idx
            sp = known_split(m, r)
            tr, va = pu_cap_idx(m, sp["train"], 5), pu_cap_idx(m, sp["val"], 2)
        else:
            sp = round_split(m, r)
            cap = pu_cap_mask(m)
            tr, va = sp["train"][cap[sp["train"]]], sp["val"][cap[sp["val"]]]
        te = sp["test"]
        out = {}
        for variant, cols in (("co_bien_do", np.arange(56)), ("khong_bien_do", np.setdiff1d(np.arange(56), ABS_COLS))):
            mu, sd = F[tr][:, cols].mean(0), F[tr][:, cols].std(0) + 1e-6
            Z = lambda ix: ((F[ix][:, cols] - mu) / sd).astype(np.float32)
            for clf in ("mlp", "knn"):
                p = mlp_predict(Z(tr), y_all[tr], Z(va), y_all[va], Z(te), epochs=a.epochs) if clf == "mlp" \
                    else knn_predict(Z(tr), y_all[tr], Z(te))
                yt = y_all[te]
                row = {"acc": float((p == yt).mean()), "macro_f1": engine.macro_f1(yt, p),
                       "per_ds_acc": {d: float((p[ds_all[te] == d] == yt[ds_all[te] == d]).mean()) for d in DS if (ds_all[te] == d).any()},
                       "per_ds_mf1": {d: mf1_present(yt[ds_all[te] == d], p[ds_all[te] == d]) for d in DS if (ds_all[te] == d).any()}}
                out[f"{clf}_{variant}"] = row
                print(f"vong {r} {clf:3s} {variant:13s}: acc {row['acc']:.3f} macro-F1 {row['macro_f1']:.3f} | "
                      + " ".join(f"{d} {v:.2f}" for d, v in row["per_ds_acc"].items()), flush=True)
        res["rounds"][str(r)] = out
    keys = next(iter(res["rounds"].values())).keys()
    res["mean"] = {k: {"acc": float(np.mean([v[k]["acc"] for v in res["rounds"].values()])),
                       "macro_f1": float(np.mean([v[k]["macro_f1"] for v in res["rounds"].values()])),
                       "per_ds_acc": {d: float(np.mean([v[k]["per_ds_acc"][d] for v in res["rounds"].values() if d in v[k]["per_ds_acc"]]))
                                      for d in DS if any(d in v[k]["per_ds_acc"] for v in res["rounds"].values())}}
                   for k in keys}
    print("\n== TRUNG BINH cac vong (khong nhieu) | so voi CNN ResNet18 cap 2 khi sach: acc .60, CWRU .47, MFPT .80, PU .60, Ottawa .79")
    for k, v in res["mean"].items():
        print(f"{k:22s} acc {v['acc']:.3f} macro-F1 {v['macro_f1']:.3f} | " + " ".join(f"{d} {x:.2f}" for d, x in v["per_ds_acc"].items()))
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    (o / f"baseline_{a.protocol}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nda ghi {o / f'baseline_{a.protocol}.json'} sau {(time.time() - t0) / 60:.1f} phut")
    return res


if __name__ == "__main__":
    main()
