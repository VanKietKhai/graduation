"""chi_so_phu.py - CHI SO PHU de bao cao (KHONG dung de chon mo hinh; chon mo hinh chi theo Chi so 1, muc 4.5).

  python chi_so_phu.py --runs runs                        # moi nhom *_r0..r4 co trong thu muc
  python chi_so_phu.py --runs runs --groups resnet18_cbam1_pre1_bal1,efficientnet_b0_cbam1_pre1_bal1

Cho moi nhom (moi vong roi trung binh cac vong), deu tinh tren fold test, trung binh 6 muc SNR:
  - cap     : 1 = vong bi da biet, ban ghi moi (*_known); 2 = vong bi moi (v4.1).
  - cs1     : macro-F1 theo cua so (= Chi so 1, de doi chieu).
  - deu4bo  : trung binh DEU 4 bo (CWRU, MFPT, PU, Ottawa) cua macro-F1 trong tung bo (chi cac lop co mat trong bo do).
              Lam ro vi PU chiem ~88% cua so test nen Chi so 1 gan nhu la diem PU.
  - vote10  : gop 10 cua so lien tiep cung 1 file (cung muc SNR) thanh 1 quyet dinh = argmax trung binh softmax,
              roi macro-F1 tren cac khoi. Khoi le cuoi file (< 10 cua so) bi bo, tru khi file co < 10 cua so
              (khi do ca file la 1 khoi). 10 cua so (hop 1024) ~ 0.94 s tin hieu o 12 kHz.
  - v3_gop  : "kieu v3" - gop khoi vote10 cua CA 5 vong va CA 6 muc SNR lai roi tinh 1 macro-F1 (pooled OOF),
              dung cach du an cu tinh 0.797. v3_gop_3bo: chi CWRU+MFPT+PU (v3 bao 0.797 tren 55 vong bi goc, khong Ottawa).
  --noise white: doc preds_test_white.csv.gz (evaluate.py --noise white) = BANG PHU dieu kien giong v3 (nhieu trang).
Lan chay thu (epochs != 25 hoac samples != 20000) bi bo qua, giong summarize.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import engine

DS = ("cwru", "mfpt", "pu", "ottawa")
BLOCK = 10


def mf1_present(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 chi tren cac lop co mat trong y (dung cho tung bo: MFPT khong co ball, PU khong co ball...)."""
    f = []
    for k in np.unique(y):
        tp = np.sum((y == k) & (p == k)); fp = np.sum((y != k) & (p == k)); fn = np.sum((y == k) & (p != k))
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def vote_blocks(d: pd.DataFrame, block: int = BLOCK) -> pd.DataFrame:
    """Tra ve 1 dong moi khoi: label_id, pred (argmax TB softmax), snr, dataset."""
    d = d.copy()
    d["file"] = d["uid"].str.rsplit("/", n=1).str[0]
    d["k"] = d["uid"].str.rsplit("/", n=1).str[1].astype(int)
    d = d.sort_values(["snr", "file", "k"])
    n = d.groupby(["snr", "file"])["k"].transform("size")
    pos = d.groupby(["snr", "file"]).cumcount()
    d["blk"] = np.where(n < block, 0, pos // block)
    full = d.groupby(["snr", "file", "blk"])["k"].transform("size")
    d = d[(full == block) | (n < block)]
    pc = [c for c in d.columns if c.startswith("p_")]
    g = d.groupby(["snr", "file", "blk"], sort=False)
    out = g[pc].mean()
    out["pred"] = out.values.argmax(1)
    out["label_id"] = g["label_id"].first()
    out["dataset"] = g["dataset"].first()
    assert (g["label_id"].nunique() == 1).all(), "1 file co 2 nhan"
    return out.reset_index()


def round_metrics(d: pd.DataFrame) -> dict:
    snrs = list(dict.fromkeys(d["snr"]))
    cs1 = np.mean([engine.macro_f1(g.label_id.values, g.pred.values) for _, g in d.groupby("snr")])
    per_ds = {}
    for ds in DS:
        g = d[d.dataset == ds]
        if len(g):
            per_ds[ds] = float(np.mean([mf1_present(x.label_id.values, x.pred.values) for _, x in g.groupby("snr")]))
    v = vote_blocks(d)
    vote = np.mean([engine.macro_f1(g.label_id.values, g.pred.values) for _, g in v.groupby("snr")])
    return {"cs1": float(cs1), "deu4bo": float(np.mean(list(per_ds.values()))), "per_ds": per_ds,
            "vote10": float(vote), "n_snr": len(snrs), "n_blocks": int(len(v) / len(snrs))}


def standard(run: Path) -> bool:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    return cfg.get("epochs") == 25 and cfg.get("samples") == 20000 and int(cfg.get("round", 0)) >= 0


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--groups", default=None, help="mac dinh: moi nhom co lan chay _r0.._r4")
    ap.add_argument("--noise", default="env", choices=["env", "white"], help="white: doc preds_test_white.csv.gz (bang phu)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    fname = "preds_test.csv.gz" if a.noise == "env" else "preds_test_white.csv.gz"
    tag = "" if a.noise == "env" else "_white"
    groups = a.groups.split(",") if a.groups else sorted({p.parent.name.rsplit("_r", 1)[0] for p in runs.glob(f"*_r[0-4]/{fname}")})
    res = {}
    for gname in groups:
        dirs = sorted(runs.glob(f"{gname}_r[0-4]"))
        skip = [d.name for d in dirs if not standard(d)]
        dirs = [d for d in dirs if standard(d) and (d / fname).is_file()]
        if skip:
            print(f"[bo qua] {skip}: lan chay thu")
        if not dirs:
            continue
        per, blocks = {}, []
        for d in dirs:
            p = pd.read_csv(d / fname, dtype={"snr": str})
            per[int(d.name[-1])] = round_metrics(p)
            blocks.append(vote_blocks(p))
        agg = {k: float(np.mean([m[k] for m in per.values()])) for k in ("cs1", "deu4bo", "vote10")}
        agg.update({f"{k}_sd": float(np.std([m[k] for m in per.values()], ddof=1)) if len(per) > 1 else 0.0 for k in ("cs1", "deu4bo", "vote10")})
        B = pd.concat(blocks, ignore_index=True)
        B3 = B[B.dataset != "ottawa"]
        agg["v3_gop"] = engine.macro_f1(B.label_id.values, B.pred.values)
        agg["v3_gop_3bo"] = engine.macro_f1(B3.label_id.values, B3.pred.values)
        agg["per_ds"] = {ds: float(np.mean([m["per_ds"][ds] for m in per.values() if ds in m["per_ds"]])) for ds in DS}
        res[gname] = {"rounds": sorted(per), "mean": agg, "per_round": per}
    lines = ["| Cap | Nhom | Vong | Chi so 1 | Deu 4 bo | vote10 | Kieu v3 (4 bo) | Kieu v3 (3 bo) | CWRU | MFPT | PU | Ottawa |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, r in res.items():
        m = r["mean"]
        lines.append(f"| {1 if g.endswith('_known') else 2} | {g} | {len(r['rounds'])} | {m['cs1']:.3f} +- {m['cs1_sd']:.3f} | {m['deu4bo']:.3f} +- {m['deu4bo_sd']:.3f} | "
                     f"{m['vote10']:.3f} +- {m['vote10_sd']:.3f} | {m['v3_gop']:.3f} | {m['v3_gop_3bo']:.3f} | " + " | ".join(f"{m['per_ds'][ds]:.3f}" for ds in DS) + " |")
    md = "\n".join(lines)
    print(md)
    (runs / f"chi_so_phu{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    title = "Chi so phu" + (" - NHIEU TRANG o fold test (bang phu, dieu kien giong v3)" if tag else " (nhieu moi truong)")
    (runs / f"chi_so_phu{tag}.md").write_text(f"# {title} - bao cao, khong dung de chon mo hinh\n\n" + md + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
