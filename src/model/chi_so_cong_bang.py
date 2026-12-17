"""chi_so_cong_bang.py - 2 CHI SO "CONG BANG" THEO TUNG MUC SNR, tinh lai tu preds_test.csv.gz (KHONG train lai).

Chi so BAO CAO, KHONG dung de chon mo hinh (chon mo hinh chi theo Chi so 1, muc 4.5; selection_v5.json da khoa).

  python chi_so_cong_bang.py --runs result
  python chi_so_cong_bang.py --runs result --groups resnet18_cbam1_pre1_bal1_hyb1_v5,convnext_tiny_cbam1_pre1_bal1_hyb1_v5

Mac dinh: 3 nhom v5 *_hyb1_v5 (moi nhom du 5 vong r0..r4). Cho moi nhom, moi muc SNR (sach, 10, 5, 0, -5, -10 dB),
tinh tren tung vong roi lay trung binh +- SD qua 5 vong:
  - cs1     : macro-F1 theo cua so (= Chi so 1 tai muc SNR do, de doi chieu voi metrics_test.json).
  - deu4bo  : trung binh DEU 4 bo (CWRU, MFPT, Ottawa, PU) cua macro-F1 trong tung bo (chi cac lop co mat trong bo).
              Tranh viec PU (~88% cua so test) quyet dinh diem chung.
  - vote10  : 10 cua so lien tiep cung 1 file, cung muc SNR -> 1 quyet dinh = argmax trung binh softmax;
              macro-F1 va accuracy tren cac khoi (cung quy tac khoi nhu chi_so_phu.py).
Ghi: <runs>/chi_so_cong_bang.md va <runs>/chi_so_cong_bang.csv. Chi dung numpy + pandas (khong sklearn).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import engine
from chi_so_phu import DS, mf1_present, standard, vote_blocks

SNR_ORDER = ["clean", "10", "5", "0", "-5", "-10"]
DEFAULT_GROUPS = [f"{b}_cbam1_pre1_bal1_hyb1_v5" for b in ("resnet18", "efficientnet_b0", "convnext_tiny")]
V6_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v6" for b in ("resnet18", "efficientnet_b0", "convnext_tiny")]   # tu them neu co
V7_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v7" for b in ("resnet18", "efficientnet_b0", "convnext_tiny")]   # tu them neu co


def per_snr(d: pd.DataFrame) -> pd.DataFrame:
    """1 vong -> bang (snr x chi so)."""
    v = vote_blocks(d)
    rows = []
    for s in SNR_ORDER:
        w = d[d.snr == s]
        if not len(w):
            continue
        b = v[v.snr == s]
        ds_f1 = [mf1_present(g.label_id.values, g.pred.values) for _, g in w.groupby("dataset")]
        rows.append({"snr": s,
                     "cs1": engine.macro_f1(w.label_id.values, w.pred.values),
                     "acc": float((w.label_id.values == w.pred.values).mean()),
                     "deu4bo": float(np.mean(ds_f1)),
                     "vote10_f1": engine.macro_f1(b.label_id.values, b.pred.values),
                     "vote10_acc": float((b.label_id.values == b.pred.values).mean()),
                     "n_blocks": int(len(b))})
    return pd.DataFrame(rows)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--groups", default=None, help="mac dinh: 3 nhom v5 + 3 nhom v6, v7 (neu da co lan chay)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    if a.groups is None:
        a.groups = ",".join(DEFAULT_GROUPS + [g for g in V6_GROUPS + V7_GROUPS if any(runs.glob(f"{g}_r[0-4]"))])
    allr = []
    for gname in a.groups.split(","):
        dirs = [d for d in sorted(runs.glob(f"{gname}_r[0-4]")) if standard(d) and (d / "preds_test.csv.gz").is_file()]
        if len(dirs) != 5:
            print(f"[canh bao] {gname}: {len(dirs)}/5 vong co preds_test.csv.gz")
        for d in dirs:
            t = per_snr(pd.read_csv(d / "preds_test.csv.gz", dtype={"snr": str}))
            t["group"], t["round"] = gname, int(d.name[-1])
            allr.append(t)
    if not allr:
        raise SystemExit(f"khong tim thay run nao trong {runs}")
    R = pd.concat(allr, ignore_index=True)
    R.to_csv(runs / "chi_so_cong_bang.csv", index=False)
    cols = ["cs1", "deu4bo", "vote10_f1", "acc", "vote10_acc"]
    names = {"cs1": "Macro-F1 cua so (Chi so 1)", "deu4bo": "Macro-F1 deu 4 bo", "vote10_f1": "Macro-F1 vote10",
             "acc": "Accuracy cua so", "vote10_acc": "Accuracy vote10"}
    out = ["# Chi so cong bang theo muc SNR (bao cao, khong dung de chon mo hinh)", ""]
    for c in cols:
        out += [f"## {names[c]} (TB 5 vong +- SD)", "", "| Nhom | " + " | ".join(SNR_ORDER) + " | TB 6 SNR |",
                "|---|" + "---|" * (len(SNR_ORDER) + 1)]
        for g, gd in R.groupby("group", sort=False):
            cells = []
            for s in SNR_ORDER:
                x = gd[gd.snr == s][c]
                cells.append(f"{x.mean():.3f} +- {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}")
            m6 = gd.groupby("round")[c].mean()
            cells.append(f"{m6.mean():.3f} +- {m6.std(ddof=1):.3f}" if len(m6) > 1 else f"{m6.mean():.3f}")
            out.append(f"| {g} | " + " | ".join(cells) + " |")
        out.append("")
    md = "\n".join(out)
    print(md)
    (runs / "chi_so_cong_bang.md").write_text(md + "\n", encoding="utf-8")
    return R


if __name__ == "__main__":
    main()
