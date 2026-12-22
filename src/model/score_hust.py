"""score_hust.py - CHAM HUST DUNG 1 LAN (ke hoach v4.1 muc 6.1, Chi so 2). Chi chay sau khi summarize.py da khoa selection.json.

  python score_hust.py --store <store_v41> --runs runs --i-confirm-final-hust
  python score_hust.py ... --groups resnet18_cbam1_pre1_bal1,resnet18_cbam0_pre1_bal1   # them nhom doi chung trong CUNG lan cham

- Tap: hust_test (6206, 6207, 6208), nhieu moi truong, 6 muc SNR, seed co dinh.
- Moi nhom: trung binh softmax cua 5 mo hinh theo vong. Nhom moc 6.2 (vd *_dscwru): 1 mo hinh <nhom>_rall.
- Kiem tra best.pt trung SHA256 ghi trong file chon mo hinh (khong doi trong so sau khi chon): nhom cuoi va MOI nhom
  duoc liet ke co trong danh sach ung vien.
- Thu tu uu tien file chon: selection_v6.json > selection_v5.json > selection_v42.json > selection.json.
  Co lan chay v6 (*_v6_r*) ma chua co selection_v6.json thi tu choi.
  Co lan chay v5 (*_v5_r*) ma chua co selection_v5.json thi tu choi. Cham ca 3 model:
  --groups <3 nhom trong final_groups cua selection_v5.json> (them nhom doi chung neu can), MOT lenh duy nhat.
- v9b (ke hoach v9): co lan chay *_v9_* ma chua co selection_v9.json (hoac bien_the_v9b.json voi di_tiep = false) thi tu choi;
  nhom v9b duoc keo gian ve ref_rpm theo config (dataset.with_order), rpm HUST tu manifest.
- v8 (ke hoach nhieu da dang): co lan chay v8 (*_v8_r*, *_v8_env*_r*) ma chua co selection_v8.json thi tu choi.
  HUST cham bang GIAO THUC 2: --test-noise noise15 --noise-split noise_v8/noise_split.json (nhieu chi tu bo Noise15).
  Ket qua ghi preds_hust_p2.csv.gz / metrics_hust_p2.json. Co lan chay v8 thi BAT BUOC --test-noise noise15.
- Ghi runs/HUST_DA_CHAM.lock ngay truoc khi cham; neu file nay da co thi tu choi chay.
  Vi vay hay liet ke MOI nhom can cham (mo hinh chinh + doi chung) trong cung mot lenh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import engine

LOCK = "HUST_DA_CHAM.lock"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--groups", default=None, help="mac dinh: chi nhom thang trong selection.json")
    ap.add_argument("--snr", default="clean,10,5,0,-5,-10")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    ap.add_argument("--test-noise", default="env", choices=["env", "noise15"],
                    help="env: giao thuc 1 (ca kho 130 file). noise15: giao thuc 2 (chi bo Noise15, ban chia v8)")
    ap.add_argument("--noise-split", default=None, help="--test-noise noise15: duong dan noise_split.json")
    ap.add_argument("--i-confirm-final-hust", action="store_true")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    selp = runs / "selection.json"
    if not selp.is_file():
        raise SystemExit("chua co selection.json: chay summarize.py (du 5 vong x 3 mo hinh) truoc")
    if not a.i_confirm_final_hust:
        raise SystemExit("HUST chi cham 1 lan. Them --i-confirm-final-hust khi da chac chan")
    if (runs / LOCK).exists():
        raise SystemExit(f"HUST da duoc cham ({runs / LOCK}). Khong cham lai.")
    sel = json.loads(selp.read_text(encoding="utf-8"))
    final, cands = sel["winner_group"], sel["candidates"]
    p42 = runs / "selection_v42.json"
    if p42.is_file():                                     # v4.2: mo hinh cuoi = theo quy tac 3 cua ke hoach v4.2
        s42 = json.loads(p42.read_text(encoding="utf-8"))
        final, cands = s42["final_group"], s42["candidates"] + sel["candidates"]
    elif any(runs.glob("*_hyb1_r[0-4]")):
        raise SystemExit("co lan chay hybrid (v4.2) nhung chua co selection_v42.json: chay summarize.py --v42 truoc khi cham HUST")
    p5 = runs / "selection_v5.json"
    if p5.is_file():                                      # v5: bo dung tiep (v5 hoac v4.2) theo ke hoach v5
        s5 = json.loads(p5.read_text(encoding="utf-8"))
        final, cands = s5["final_group"], s5["candidates"] + cands
        print(f"selection_v5.json: {'NHAN v5' if s5['adopt_v5'] else 'GIU v4.2'} | bo dung tiep {s5['final_groups']}")
    elif any(runs.glob("*_v5_r[0-4]")):
        raise SystemExit("co lan chay v5 nhung chua co selection_v5.json: chay summarize.py --v5 truoc khi cham HUST")
    p6 = runs / "selection_v6.json"
    if p6.is_file():                                      # v6: bo dung tiep (v6 hoac bo cu) theo ke hoach v6
        s6 = json.loads(p6.read_text(encoding="utf-8"))
        final, cands = s6["final_group"], s6["candidates"] + cands
        print(f"selection_v6.json: {'NHAN v6' if s6['adopt_v6'] else 'GIU bo cu'} | bo dung tiep {s6['final_groups']}")
    elif any(runs.glob("*_v6_r[0-4]")):
        raise SystemExit("co lan chay v6 nhung chua co selection_v6.json: chay summarize.py --v6 truoc khi cham HUST")
    p7 = runs / "selection_v7.json"
    if p7.is_file():                                      # v7: bo dung tiep (v7 hoac bo cu) theo ke hoach v7
        s7 = json.loads(p7.read_text(encoding="utf-8"))
        final, cands = s7["final_group"], s7["candidates"] + cands
        print(f"selection_v7.json: {'NHAN v7' if s7['adopt_v7'] else 'GIU bo cu'} | bo dung tiep {s7['final_groups']}")
    elif any(runs.glob("*_v7_r[0-4]")):
        raise SystemExit("co lan chay v7 nhung chua co selection_v7.json: chay summarize.py --v7 truoc khi cham HUST")
    p8 = runs / "selection_v8.json"
    has_v8 = any(runs.glob("*_v8_r[0-4]")) or any(runs.glob("*_v8_env*_r[0-4]"))
    if p8.is_file():                                      # v8: bo dung tiep (v8 hoac bo cu) theo ke hoach v8, giao thuc 2
        s8 = json.loads(p8.read_text(encoding="utf-8"))
        final, cands = s8["final_group"], s8["candidates"] + cands
        print(f"selection_v8.json: {'NHAN v8' if s8['adopt_v8'] else 'GIU bo cu'} | bo dung tiep {s8['final_groups']}")
    elif has_v8:
        raise SystemExit("co lan chay v8 nhung chua co selection_v8.json: chay summarize.py --v8 truoc khi cham HUST")
    p9 = runs / "selection_v9.json"
    has_v9 = any(runs.glob("*_v9_*_r[0-4]"))
    if p9.is_file():                                      # v9b: bo dung tiep (v9b hoac v8) theo ke hoach v9, giao thuc 2
        s9 = json.loads(p9.read_text(encoding="utf-8"))
        final, cands = s9["final_group"], s9["candidates"] + cands
        print(f"selection_v9.json: {'NHAN v9b' if s9['adopt_v9b'] else 'GIU v8'} | bo dung tiep {s9['final_groups']}")
    elif has_v9:
        pb = runs / "bien_the_v9b.json"
        if not pb.is_file() or json.loads(pb.read_text(encoding="utf-8")).get("di_tiep", True):
            raise SystemExit("co lan chay v9b nhung chua quyet dinh: chay summarize.py --v9b-bien-the (va --v9 neu di tiep) truoc HUST")
        print("bien_the_v9b.json: v9b dung o ResNet18 (khong dat dieu kien di tiep) -> giu bo v8")
    has_v8 = has_v8 or has_v9 or p9.is_file()
    if (p8.is_file() or has_v8) and a.test_noise != "noise15":
        raise SystemExit("da co v8: HUST phai cham bang giao thuc 2 (--test-noise noise15 --noise-split ...), nhieu v8 da dung NOISEX/Nonspeech")
    if a.test_noise == "noise15" and not a.noise_split:
        raise SystemExit("--test-noise noise15 can --noise-split <noise_v8/noise_split.json>")
    groups = a.groups.split(",") if a.groups else [final]
    if final not in groups:
        raise SystemExit(f"danh sach --groups phai co mo hinh cuoi {final}")
    by_group = {}
    for c in cands:
        by_group.setdefault(c["group"], c)
    for g in groups:
        if g not in by_group:
            continue                                          # nhom doi chung (khong co trong file chon): khong co SHA de so
        for r, d in by_group[g]["run_dirs"].items():
            p = runs / Path(d).name / "best.pt"
            if hashlib.sha256(p.read_bytes()).hexdigest() != by_group[g]["best_pt_sha256"][r]:
                raise SystemExit(f"{p} khac SHA256 luc chon mo hinh")
    found = {}
    for g in groups:
        if g.endswith("_known"):
            raise SystemExit(f"nhom {g}: cap 1 (vong bi da biet) khong cham HUST")
        ds = sorted(runs.glob(f"{g}_r[0-4]"))
        if not ds and (runs / f"{g}_rall").is_dir():          # moc 6.2 (train don bo): 1 mo hinh duy nhat
            ds = [runs / f"{g}_rall"]
        if any(json.loads((d / "config.json").read_text(encoding="utf-8")).get("samples") != 20000 for d in ds):
            raise SystemExit(f"nhom {g}: co lan chay thu (samples != 20000), khong cham HUST")
        if len(ds) not in (1, 5) or (len(ds) == 1 and not ds[0].name.endswith("_rall")) \
                or not all((d / "best.pt").is_file() for d in ds):
            raise SystemExit(f"nhom {g}: can du 5 vong (hoac 1 lan chay _rall) co best.pt, tim thay {len(ds)}")
        found[g] = ds

    engine.add_pipeline_path(a.pipeline)
    import torch
    from torch.utils.data import DataLoader
    from cwt_core import CLASSES, MorletCWT, windows_to_images
    from dataset import EvalSet, Store, round_split
    from models import build_model

    st = Store(a.store)
    idx = round_split(st.m, 0)["hust_test"]
    assert set(st.m["role"].values[idx]) == {"hust_test"}
    kind, pool, st_eval, tag, nsha = "env", None, st, "", None
    if a.test_noise == "noise15":                         # kiem tra ban chia + SHA kho Noise15 TRUOC khi ghi khoa
        from chia_nhieu import load_split
        from noise import NoisePool
        nsp = load_split(a.noise_split)
        pool, kind, st_eval, tag, nsha = NoisePool.from_bank(st.bank, nsp, "test"), "p2", engine.light_store(st), "_p2", nsp["sha256"]
        for g, ds in found.items():
            for d in ds:
                c = json.loads((d / "config.json").read_text(encoding="utf-8"))
                if c.get("recipe") in ("v8", "v9") and c.get("noise_split_sha256") != nsha:
                    raise SystemExit(f"{d.name}: train voi ban chia nhieu khac {nsha[:12]}")
        print(f"HUST giao thuc 2: nhieu tu {len(pool.names)} file Noise15, ban chia {nsha[:16]}...")
    for g, ds in found.items():                           # ablation bieu dien (sau HUST) khong bao gio duoc cham HUST
        for d in ds:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if c.get("bieu_dien", "morl") != "morl":
                raise SystemExit(f"{d.name}: lan chay ablation bieu dien ({c['bieu_dien']}) chi de bao cao, khong cham HUST")
    (runs / LOCK).write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "groups": groups,
                                         "test_noise": a.test_noise, "noise_split_sha256": nsha}), encoding="utf-8")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    cwt = MorletCWT(device=dev)
    res = {}
    for g, ds in found.items():
        models, cfgs = [], []
        for d in ds:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            mdl = build_model(cfg["backbone"], cfg["cbam"], pretrained=False, hybrid=cfg.get("hybrid", False),
                              fault=cfg.get("fault_feats", False)).to(dev).eval()
            mdl.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=False)["model"])
            models.append(mdl); cfgs.append(cfg)
        if len({getattr(mm, "fault", False) for mm in models}) != 1:
            raise SystemExit(f"nhom {g}: tron mo hinh v7 va khong v7")
        od = {(c.get("recipe") == "v9", c.get("ref_rpm"), c.get("bang_tan")) for c in cfgs}
        if len(od) != 1:
            raise SystemExit(f"nhom {g}: tron lan chay co / khong chuan hoa bac quay (v9b)")
        from dataset import with_order
        st_g = with_order(st_eval, cfgs[0])                          # v9b: keo gian HUST ve ref_rpm (rpm tu manifest)
        rpm_rows = engine.model_rpm_table(models[0], with_order(st, cfgs[0]), need=idx)   # v7: [N,5]; v9b: rpm * he so
        out = runs / "hust" / g
        out.mkdir(parents=True, exist_ok=True)
        parts, per = [], {}
        print(f"== HUST {g} (trung binh softmax {len(models)} mo hinh)")
        for s in engine.parse_snrs(a.snr):
            dl = DataLoader(EvalSet(st_g, idx, s, kind, **({"pool": pool} if pool is not None else {})),
                            batch_size=a.batch, num_workers=a.workers)
            P, Y, R = [], [], []
            with torch.no_grad():
                for x, y, r in dl:
                    xd = x.to(dev)
                    img = windows_to_images(xd, cwt, already_normalized=True)
                    rpm = rpm_rows[r].to(dev) if rpm_rows is not None else None
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                        p = torch.stack([torch.softmax(engine.forward(mm, img, xd, rpm).float(), 1) for mm in models]).mean(0)
                    P.append(p.cpu().numpy()); Y.append(y.numpy()); R.append(r.numpy())
            P, Y, R = np.concatenate(P), np.concatenate(Y), np.concatenate(R)
            d = pd.DataFrame({"uid": st.m["uid"].values[R], "group": st.m["group"].values[R], "label_id": Y, "snr": str(s)})
            for k, c in enumerate(CLASSES):
                d[f"p_{c}"] = P[:, k]
            d["pred"] = P.argmax(1)
            parts.append(d)
            per[str(s)] = {"macro_f1": engine.macro_f1(Y, d["pred"].values), "recall": engine.recalls(Y, d["pred"].values), "n": int(len(Y))}
            print(f"   SNR {s!s:>5}: macro-F1 {per[str(s)]['macro_f1']:.4f} | recall {['%.2f' % v for v in per[str(s)]['recall']]}")
        pd.concat(parts).to_csv(out / f"preds_hust{tag}.csv.gz", index=False)
        met = {"per_snr": per, "macro_f1_mean_snr": float(np.mean([v["macro_f1"] for v in per.values()])),
               "macro_f1_low_snr": float(np.mean([per[k]["macro_f1"] for k in ("0", "-5", "-10") if k in per]))}
        met["test_noise"] = a.test_noise
        (out / f"metrics_hust{tag}.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
        res[g] = met["macro_f1_mean_snr"]
        print(f"   => macro-F1 trung binh SNR = {met['macro_f1_mean_snr']:.4f}")
    lock = json.loads((runs / LOCK).read_text(encoding="utf-8"))
    lock.update({"done": time.strftime("%Y-%m-%d %H:%M:%S"), "macro_f1_mean_snr": res})
    (runs / LOCK).write_text(json.dumps(lock, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
