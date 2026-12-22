"""evaluate.py - cham fold TEST trong mien (nhieu moi truong, 6 muc SNR) va ghi ket qua.

Goi tu dong o cuoi train.py. Chay rieng (vi du sau khi Kaggle bi ngat):
  python evaluate.py --store <store_v41> --run runs/resnet18_cbam1_pre1_bal1_r0
v4.2 - BANG PHU "dieu kien giong v3" (nhieu TRANG o fold test; KHONG dung de chon mo hinh):
  python evaluate.py --store <store_v41> --run runs/resnet18_cbam1_pre1_bal1_r0 --noise white
  -> ghi preds_test_white.csv.gz + metrics_test_white.json (KHONG dong vao file chinh thuc),
     va doi chieu muc 'clean' voi metrics_test.json (phai trung: kiem tra nap dung mo hinh).

v8 - GIAO THUC 2 (test chi dung nhieu bo Noise15; ban chia noise_v8/noise_split.json):
  python evaluate.py --store <store_v41> --run result/resnet18_cbam1_pre1_bal0_hyb1_v6_r0 --noise noise15 --noise-split noise_v8/noise_split.json
  -> preds_test_p2.csv.gz + metrics_test_p2.json (A0 = v6 cham lai, KHONG train lai). Muc 'clean' phai trung giao thuc 1.
  python evaluate.py ... --noise valpool --noise-split ...   -> preds_test_p2v.csv.gz (bang phu: nhieu that kho val, 5 muc co nhieu)
  File _p2 / _p2v da co thi TU CHOI (khong ghi de ket qua da cham). Lan chay v8 khong duoc cham lai bang --noise env
  (giao thuc 1 co NOISEX/Nonspeech = nhieu da dung khi train v8).

Dau ra trong thu muc run:
  preds_test.csv.gz  moi dong: uid, row, dataset, group, label_id, snr, p_normal, p_outer, p_inner, p_ball, pred
  metrics_test.json  macro-F1 tung SNR, trung binh 6 SNR (Chi so 1 cua vong), trung binh 0/-5/-10 dB, recall tung lop
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import engine

LOW_SNRS = (0, -5, -10)


def evaluate_model(model, store, idx, snrs, kind: str, cwt, device, batch=128, workers=4, amp=True, pool=None) -> pd.DataFrame:
    """Cham idx o moi muc SNR bang MOT DataLoader (MultiSNRSet). store phai co noise_bank khi kind='env'.
    v8: kind 'p2' (pool vai tro test = Noise15) hoac 'p2v' (pool vai tro val)."""
    from cwt_core import CLASSES
    m = store.m
    snrs = list(snrs)
    loader = engine.make_loader(engine.MultiSNRSet(store, idx, snrs, kind, pool=pool), batch, workers, device)
    P, Y, R, S = engine.predict(model, loader, cwt, device, amp, rpm_rows=engine.model_rpm_table(model, store, need=idx))
    d = pd.DataFrame({"uid": m["uid"].values[R], "row": R, "dataset": m["dataset"].values[R],
                      "group": m["group"].values[R], "label_id": Y, "snr": [engine.snr_tag(snrs[k]) for k in S]})
    for k, c in enumerate(CLASSES):
        d[f"p_{c}"] = P[:, k]
    d["pred"] = P.argmax(1)
    for k, s in enumerate(snrs):
        g = S == k
        print(f"    SNR {s!s:>5}: macro-F1 {engine.macro_f1(Y[g], d['pred'].values[g]):.4f}  (n={int(g.sum())})", flush=True)
    return d


def metrics_from_preds(d: pd.DataFrame) -> dict:
    per = {}
    for s, g in d.groupby("snr", sort=False):
        y, p = g["label_id"].values, g["pred"].values
        per[s] = {"macro_f1": engine.macro_f1(y, p), "recall": engine.recalls(y, p), "n": int(len(g))}
    f1s = [v["macro_f1"] for v in per.values()]
    low = [per[str(s)]["macro_f1"] for s in LOW_SNRS if str(s) in per]
    return {"per_snr": per,
            "macro_f1_mean_snr": float(np.mean(f1s)),
            "macro_f1_low_snr": float(np.mean(low)) if low else None,
            "ball_recall_mean_snr": float(np.mean([v["recall"][3] for v in per.values()])),
            "n_snr": len(per)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--run", required=True, help="thu muc run (co config.json + best.pt)")
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--snr", default=None, help="mac dinh clean,10,5,0,-5,-10 (valpool: 10,5,0,-5,-10)")
    ap.add_argument("--noise", default="env", choices=["env", "white", "noise15", "valpool"],
                    help="env: chinh thuc giao thuc 1 (ghi de preds_test/metrics_test). white: bang phu giong v3 (file *_white rieng). "
                         "noise15: giao thuc 2 (file *_p2). valpool: bang phu v8 (file *_p2v)")
    ap.add_argument("--noise-split", default=None, help="noise15 / valpool: duong dan noise_split.json")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    a = ap.parse_args(argv)
    engine.add_pipeline_path(a.pipeline)
    import torch
    from cwt_core import make_tf
    from dataset import Store
    from models import build_model
    import train as T
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from dataset import with_order
    st = with_order(Store(a.store), cfg)              # v9b: keo gian ve ref_rpm theo config; lan chay khac: y nguyen
    model = build_model(cfg["backbone"], cfg["cbam"], pretrained=False, hybrid=cfg.get("hybrid", False),
                        fault=cfg.get("fault_feats", False)).to(dev)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=False)["model"])
    idx = T.make_split(st.m, split_args(cfg))["test"]
    suffix = {"env": "", "white": "_white", "noise15": "_p2", "valpool": "_p2v"}[a.noise]
    if a.snr is None:
        a.snr = "10,5,0,-5,-10" if a.noise == "valpool" else "clean,10,5,0,-5,-10"
    kind, pool, st_eval = a.noise, None, st
    if cfg.get("recipe") in ("v8", "v9") and a.noise == "env":
        raise SystemExit(f"lan chay {cfg.get('recipe')}: giao thuc 1 (env) co nhieu NOISEX/Nonspeech da dung khi train -> chi cham --noise noise15")
    if a.noise in ("noise15", "valpool"):
        if not a.noise_split:
            raise SystemExit(f"--noise {a.noise} can --noise-split <noise_v8/noise_split.json>")
        for f in (f"preds_test{suffix}.csv.gz", f"metrics_test{suffix}.json"):
            if (run / f).exists():
                raise SystemExit(f"{run / f} da co: khong cham lai / ghi de (xoa tay neu that su can, va ghi ro trong bao cao)")
        from chia_nhieu import load_split
        from noise import NoisePool
        nsp = load_split(a.noise_split)
        if cfg.get("recipe") in ("v8", "v9") and cfg.get("noise_split_sha256") != nsp["sha256"]:
            raise SystemExit("ban chia nhieu khac ban da dung khi train lan chay v8 nay")
        role = "test" if a.noise == "noise15" else "val"
        pool = NoisePool.from_bank(st.bank, nsp, role)
        kind, st_eval = ("p2" if a.noise == "noise15" else "p2v"), engine.light_store(st)
        print(f"   kho nhieu {role}: {len(pool.names)} file, ban chia {nsp['sha256'][:16]}...", flush=True)
    print(f"== {run.name} | nhieu {a.noise} | {len(idx):,} cua so test", flush=True)
    d = evaluate_model(model, st_eval, idx, engine.parse_snrs(a.snr), kind, make_tf(cfg.get("bieu_dien", "morl"), device=dev), dev, a.batch, a.workers, pool=pool)
    met = save(run, d, suffix)
    if suffix:
        met["kiem_tra_clean"] = check_clean(run, d)
        if a.noise in ("noise15", "valpool"):
            met.update({"test_protocol": "p2_noise15" if a.noise == "noise15" else "p2v_valpool", "noise_split_sha256": nsp["sha256"],
                        "best_epoch": torch.load(run / "best.pt", map_location="cpu", weights_only=False).get("epoch")})
        (run / f"metrics_test{suffix}.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
    return met


def split_args(cfg: dict):
    """Tai tao tham so chia du lieu cua lan chay tu config.json (vong, cap, cac bo train)."""
    import argparse as _ap
    sets = cfg.get("train_sets", "all")
    return _ap.Namespace(round=int(cfg["round"]), protocol=cfg.get("protocol", "bearing"),
                         train_sets=sets if isinstance(sets, str) else ",".join(sets))


def check_clean(run: Path, d: pd.DataFrame) -> dict:
    """Muc 'clean' khong co nhieu -> phai trung voi lan cham chinh thuc (cung mo hinh, cung cua so)."""
    f = run / "preds_test.csv.gz"
    if not f.is_file() or "clean" not in set(d["snr"]):
        return {"trang_thai": "khong co file chinh thuc de doi chieu"}
    o = pd.read_csv(f, dtype={"snr": str})
    o = o[o["snr"] == "clean"].set_index("row")["pred"]
    n = d[d["snr"] == "clean"].set_index("row")["pred"]
    same = float((o.reindex(n.index) == n).mean())
    ok = same >= 0.999 and len(o) == len(n)
    print(f"  doi chieu muc clean voi file chinh thuc: {same * 100:.2f}% du doan trung -> {'OK' if ok else 'CANH BAO: KHAC'}", flush=True)
    return {"ty_le_trung": same, "ok": bool(ok)}


def save(run: Path, d: pd.DataFrame, suffix: str = "") -> dict:
    d.to_csv(run / f"preds_test{suffix}.csv.gz", index=False)
    met = metrics_from_preds(d)
    (run / f"metrics_test{suffix}.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
    print(f"  TEST: macro-F1 trung binh {met['n_snr']} SNR = {met['macro_f1_mean_snr']:.4f} | "
          f"0/-5/-10 dB = {met['macro_f1_low_snr']} | recall ball = {met['ball_recall_mean_snr']:.4f}")
    return met


if __name__ == "__main__":
    main()
