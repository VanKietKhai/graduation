"""phan_tich_theo_bo.py - tach ket qua fold test theo tung bo du lieu va tung vong bi (phat hien duong tat).

  python phan_tich_theo_bo.py --runs runs --group resnet18_cbam1_pre1_bal1

In ra: ty le cua so theo bo; macro-F1 (lop co mat) theo bo x vong; ma tran nham lan OOF theo bo (khong nhieu);
ma tran OOF chung o -5 dB; cac vong bi bi doan sai nhieu nhat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

C = ["normal", "outer", "inner", "ball"]
DS = ["cwru", "mfpt", "pu", "ottawa"]


def mf1_present(g: pd.DataFrame) -> float:
    f = []
    for k in sorted(g.label_id.unique()):
        tp = ((g.label_id == k) & (g.pred == k)).sum(); fp = ((g.label_id != k) & (g.pred == k)).sum()
        fn = ((g.label_id == k) & (g.pred != k)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def cm(g: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(g.label_id.map(dict(enumerate(C))).values, g.pred.map(dict(enumerate(C))).values, normalize="index")
    return t.reindex(columns=C, fill_value=0).round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    files = sorted(Path(a.runs).glob(f"{a.group}_r[0-4]/preds_test.csv.gz"))
    d = pd.concat([pd.read_csv(f, dtype={"snr": str}).assign(round=int(f.parent.name[-1])) for f in files], ignore_index=True)
    rounds = sorted(d["round"].unique())
    print(f"{a.group}: {len(files)} vong")
    print("Ty le cua so test theo bo:", d[d.snr == "clean"].dataset.value_counts(normalize=True).round(3).to_dict())
    print("\n== Macro-F1 (lop co mat) theo bo x vong: khong nhieu / TB cac SNR")
    rows = []
    for ds in DS:
        cells, per_ds = [], []
        for r in rounds:
            g = d[(d.dataset == ds) & (d["round"] == r)]
            if len(g) == 0:
                cells.append("    -    "); continue
            c, m = mf1_present(g[g.snr == "clean"]), np.mean([mf1_present(x) for _, x in g.groupby("snr")])
            cells.append(f"{c:.2f}/{m:.2f}"); per_ds.append(m)
        rows.append(np.mean(per_ds))
        print(f"{ds:7s}", " ".join(cells), f"| TB {np.mean(per_ds):.3f}")
    print(f"Trung binh deu 4 bo (TB SNR): {np.mean(rows):.3f}")
    print("\n== Ma tran nham lan OOF, KHONG NHIEU (hang = that, cot = du doan, ty le theo hang)")
    for ds in DS:
        g = d[(d.dataset == ds) & (d.snr == "clean")]
        print(f"-- {ds} (n={len(g)})"); print(cm(g).to_string())
    print("\n== Ma tran OOF chung o -5 dB"); print(cm(d[d.snr == "-5"]).to_string())
    g = d[d.snr == "clean"].copy(); g["ok"] = g.label_id == g.pred
    b = g.groupby("group").agg(lop=("label_id", lambda x: C[x.iloc[0]]), n=("ok", "size"), acc=("ok", "mean"),
                               doan_nhieu_nhat=("pred", lambda x: C[x.mode().iloc[0]]), vong=("round", "first"))
    print(f"\n== Vong bi doan sai nhieu nhat (khong nhieu); {int((b.acc < 0.5).sum())}/{len(b)} vong bi co acc < 0.5")
    print(b.sort_values("acc").head(15).round(2).to_string())


if __name__ == "__main__":
    main()
