"""known_split.py - CAP 1 "vong bi da biet, ban ghi moi" (ke hoach cap 1, 08/12/2026).

Moi vong bi (moi lop) co mat o CA train, val va test. Chia moi bo thanh 5 PHAN, vong r: test = phan r,
val = phan r+1, train = 3 phan con lai (giong cau truc vong cua v4.1).

  PU     : theo LAN DO. Moi (vong bi, dieu kien) co ~20 lan do; xao tron (seed 42) roi gan phan = thu tu % 5.
           Test/val la nhung lan ghi khac han train.
  CWRU, MFPT, Ottawa: theo THOI GIAN trong tung file: file cat thanh 5 khoi lien tiep theo win_idx.
           Bo GAP cua so dau moi khoi (tru khoi 0). GAP = 2 vi: cua so chong 50% (bo 1 la du cho val/test),
           nhung khi co gian toc do (>1) train noi them nua sau cua cua so ke tiep (dataset.TrainSet._segment)
           -> can bo 2 de doan noi them cung khong cham cua so cua phan sau.
HUST (role != cv) khong bao gio vao cap 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 5
GAP = 2
PU_RE = r"^(N\d{2}_M\d{2}_F\d{2})_(K[AI]?\d{2,3})_(\d+)\.mat$"


def pu_parts(m: pd.DataFrame) -> pd.Series:
    """Phan (0-4) cho tung file PU (index = ten file)."""
    pu = m[m["dataset"] == "pu"].drop_duplicates("file")
    p = pu["file"].str.extract(PU_RE)
    if p.isna().any().any():
        raise ValueError("ten file PU khong dung mau N??_M??_F??_<ma>_<lan do>.mat")
    d = pd.DataFrame({"file": pu["file"].values, "cond": p[0].values, "bearing": p[1].values,
                      "run": p[2].astype(int).values}).sort_values(["bearing", "cond", "run"])
    rng = np.random.default_rng(42)
    out = {}
    for _, g in d.groupby(["bearing", "cond"], sort=True):
        files = g["file"].values[rng.permutation(len(g))]
        for k, f in enumerate(files):
            out[f] = k % K
    return pd.Series(out)


def known_parts(m: pd.DataFrame) -> np.ndarray:
    """Phan 0-4 cho moi dong manifest; -1 = bo (khoang dem) hoac khong phai cv."""
    part = np.full(len(m), -1, dtype=int)
    cv = m["role"].values == "cv"
    pu = cv & (m["dataset"].values == "pu")
    pp = pu_parts(m[pu]) if pu.any() else pd.Series(dtype=int)
    part[pu] = pp.loc[m.loc[pu, "file"]].values
    oth = cv & ~pu
    sub = m[oth]
    n = sub.groupby(["dataset", "file"])["win_idx"].transform("max").values + 1
    k = sub["win_idx"].values
    blk = np.minimum(k * K // n, K - 1)
    start = np.ceil(blk * n / K).astype(int)            # win_idx dau tien cua khoi
    blk = np.where((blk > 0) & (k < start + GAP), -1, blk)
    part[oth] = blk
    return part


def known_split(m: pd.DataFrame, r: int) -> dict[str, np.ndarray]:
    part = known_parts(m)
    t, v = r % K, (r + 1) % K
    return {"train": np.where((part >= 0) & (part != t) & (part != v))[0],
            "val": np.where(part == v)[0], "test": np.where(part == t)[0]}


def pu_cap_idx(m: pd.DataFrame, idx: np.ndarray, runs_per_condition: int = 5, seed: int = 42) -> np.ndarray:
    """Got PU TRONG idx: moi (vong bi, dieu kien) giu toi da `runs_per_condition` lan do (seed co dinh)."""
    idx = np.asarray(idx)
    s = m.iloc[idx]
    pu = s["dataset"].values == "pu"
    if not pu.any():
        return idx
    p = s.loc[pu, "file"].str.extract(PU_RE)
    files = pd.DataFrame({"file": s.loc[pu, "file"].values, "cond": p[0].values, "bearing": p[1].values}) \
        .drop_duplicates("file").sort_values("file")
    rng = np.random.default_rng(seed)
    keep = set()
    for _, g in files.groupby(["bearing", "cond"], sort=True):
        fl = g["file"].values
        keep.update(fl if len(fl) <= runs_per_condition else rng.choice(fl, runs_per_condition, replace=False))
    ok = ~pu | s["file"].isin(keep).values
    return idx[ok]


def coverage(m: pd.DataFrame, idx: np.ndarray, extend: bool, hop: int = 1024, win: int = 2048) -> dict:
    """{(dataset, file): [(dau, cuoi), ...]} doan mau cua moi cua so; extend=True them nua sau cua so ke tiep (co gian)."""
    s = m.iloc[np.asarray(idx)]
    nmax = m.groupby(["dataset", "file"])["win_idx"].max()
    out: dict = {}
    for (ds, f), g in s.groupby(["dataset", "file"]):
        k = g["win_idx"].values
        end = k * hop + win + (np.where(k < nmax.loc[(ds, f)], hop, 0) if extend else 0)
        out[(ds, f)] = list(zip(k * hop, end))
    return out


def overlaps(a: dict, b: dict) -> int:
    """So cap doan mau chong nhau giua 2 tap (cung file)."""
    bad = 0
    for key, iv in a.items():
        if key not in b:
            continue
        jv = np.array(b[key])
        for s0, e0 in iv:
            bad += int(np.sum((jv[:, 0] < e0) & (jv[:, 1] > s0)))
    return bad


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path
    ap = argparse.ArgumentParser(description="In thong ke chia cap 1 (khong train)")
    ap.add_argument("--store", required=True)
    a = ap.parse_args()
    m = pd.read_csv(Path(a.store) / "manifest.csv")
    part = known_parts(m)
    cv = m["role"].values == "cv"
    print(f"bo (khoang dem): {int(((part < 0) & cv).sum()):,} / {int(cv.sum()):,} cua so cv")
    for r in range(K):
        sp = known_split(m, r)
        tr = pu_cap_idx(m, sp["train"])
        line = []
        for name, ix in (("train(got PU)", tr), ("val", sp["val"]), ("test", sp["test"])):
            s = m.iloc[ix]
            line.append(f"{name} {len(s):,} cs, " + "/".join(str(s[s.label == c].group.nunique()) for c in ("normal", "outer", "inner", "ball")) + " vb")
        miss = set(m.loc[cv, "group"]) - set(m.iloc[sp["test"]]["group"])
        ov = overlaps(coverage(m, sp["train"], True), coverage(m, sp["test"], False)) + \
            overlaps(coverage(m, sp["train"], True), coverage(m, sp["val"], False)) + \
            overlaps(coverage(m, sp["val"], False), coverage(m, sp["test"], False))
        print(f"vong {r}: " + " | ".join(line) + f" | vong bi thieu trong test: {len(miss)} | doan mau chong nhau: {ov}")
        if ov:
            sys.exit("LOI: co doan mau chung giua cac phan")
