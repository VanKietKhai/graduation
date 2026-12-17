"""p3_giao_thuc2.py - P3 theo GIAO THUC 2 (v8: nhieu test chi tu bo Noise15). CHI BAO CAO, khong co quy tac nhan/loai moi.

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  python p3_giao_thuc2.py --store <store_v41> --runs result --p3 result\\p3_pilot --noise-split noise_v8\\noise_split.json --out result\\p3_p2
  python p3_giao_thuc2.py ... --groups <3 nhom v8> --out result\\p3_p2_v8      # sau khi co v8: gop CUNG mo hinh P3 voi v8

KHONG sua p3_pilot.py / p3_dac_trung.py (P3_KHOA.json giu nguyen). Thu tu:
  0. Kiem tra khoa P3 (p3_khoa_ci.lock_or_verify). Chua co khoa -> dung (khong tu ghi khoa).
  1. Moi vong: doc dac trung train/val tu cache cua pilot (cung tham so da chot), fit lai DUNG bien the da chot
     (pre_registration_p3.json). Hieu chinh nen khoe, chuan hoa: y nguyen pilot.
  2. Tai lap: du doan P3 tren test GIAO THUC 1 (cache pilot) phai trung du doan da khoa trong p3_ban_ghi_test.csv.gz
     (>= 99,9% ban ghi) -> khong thi dung.
  3. Dac trung test GIAO THUC 2: tao lai DUNG cua so nhieu Noise15 ma CNN thay (noise.eval_window_v8(..., 'p2', kho test, 42)).
  4. Gop voi preds_test_p2.csv.gz cua tung nhom (log_softmax(TB log p cua 22 cua so) + log p_P3, 1:1 nhu pilot).
Ghi <out>/p3_p2_ket_qua.md/.csv, p3_p2_ban_ghi_test.csv.gz, cache/ (dac trung test p2).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import engine

engine.add_pipeline_path(None)

import chi_so_ban_ghi as BG                         # noqa: E402
import p3_dac_trung as P                            # noqa: E402
import p3_pilot as PP                               # noqa: E402
from hinh_hoc_vong_bi import orders_for_rows        # noqa: E402

TAI_LAP_MIN = 0.999
KEY = ["snr", "file", "j"]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def test_p2_features(st, meta: pd.DataFrame, rows: np.ndarray, pool, snrs, cdir: Path) -> pd.DataFrame:
    """Dac trung ban ghi test giao thuc 2 (cung cua so nhieu Noise15 ma CNN thay: kieu 'p2', seed 42)."""
    from noise import eval_window_v8
    orders = orders_for_rows(meta["dataset"].values, meta["group"].values)
    fr = meta["rpm"].values / 60.0
    uid = st.m["uid"].values
    out = []
    for s in snrs:
        cf = cdir / f"test_p2_{s}.npz"
        if cf.is_file():
            F = np.load(cf)["F"]
        else:
            t0 = time.time()

            def get(i, s=s):
                return np.stack([eval_window_v8(np.asarray(st.w[r], np.float64), uid[r], s, "p2", pool, 42) for r in rows[i]])
            F = P.features_for_records(get, fr, orders)
            np.savez(cf, F=F)
            log(f"  test_p2_{s}: {len(meta)} ban ghi, {time.time() - t0:.0f} s")
        df = meta.copy()
        df["ten"], df["snr"] = f"test_p2_{s}", str(s)
        out.append(pd.concat([df.reset_index(drop=True), pd.DataFrame(F, columns=PP.FC)], axis=1))
    return pd.concat(out, ignore_index=True)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot", help="thu muc pilot P3 da khoa (P3_KHOA.json)")
    ap.add_argument("--noise-split", required=True, help="noise_v8/noise_split.json")
    ap.add_argument("--out", default="result/p3_p2")
    ap.add_argument("--groups", default=",".join(BG.V6_GROUPS), help="nhom CNN co preds_test_p2.csv.gz (mac dinh 3 nhom v6 = A0)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    from chia_nhieu import load_split
    from cwt_core import SNR_LEVELS
    from dataset import Store, pu_cap_mask, round_split
    from noise import NoisePool
    from p3_khoa_ci import KHOA, lock_or_verify
    if a.threads:
        torch.set_num_threads(a.threads)
    p3, runs, out = Path(a.p3), Path(a.runs), Path(a.out)
    if not (p3 / KHOA).is_file():
        raise SystemExit(f"chua co {p3 / KHOA}: khoa pilot P3 (p3_khoa_ci.py) truoc")
    lock_or_verify(p3, runs)                                            # buoc 0
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    prm, csha = reg["params"], reg["params_sha"][:10]
    PP.P_SNR = list(SNR_LEVELS)
    rounds = [int(x) for x in prm["rounds"].split(",")]
    nsp = load_split(a.noise_split)
    st = Store(a.store)
    m = st.m
    pool = NoisePool.from_bank(st.bank, nsp, "test")
    cap = pu_cap_mask(m)
    old = pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
    groups = a.groups.split(",")
    (out / "cache").mkdir(parents=True, exist_ok=True)
    rows_out, recs, tai_lap = [], [], {}
    for r in rounds:
        ch = reg["chon"][str(r)]
        log(f"== vong {r}: fit lai bien the da chot '{ch}' tu cache pilot")
        sp = round_split(m, r)
        cdir = p3 / "cache" / f"r{r}_{csha}"
        if not cdir.is_dir():
            raise SystemExit(f"khong thay cache pilot {cdir}: pilot phai chay tren may nay voi cung --out")
        tr_meta, tr_rows = PP.make_records(m, sp["train"][cap[sp["train"]]])
        va_meta, va_rows = PP.make_records(m, sp["val"][cap[sp["val"]]])
        Tr = PP.split_features(st, tr_meta, tr_rows, [(f"train{c}", None, f"train{c}") for c in range(prm["train_copies"] + 1)],
                               prm["seed"], cdir)
        Va = PP.split_features(st, va_meta, va_rows, [("val_clean", "clean", "val")] + [(f"val_{s}", s, "val") for s in PP.VAL_SNR],
                               prm["seed"], cdir)
        cal = PP.calib_stats(pd.concat([Tr[Tr.ten == "train0"], Va[Va.ten == "val_clean"]], ignore_index=True))
        mdl = PP.Variant(ch, prm["steps"], prm["seed"] + r).fit(Tr, cal)
        te_meta, te_rows = PP.make_records(m, sp["test"])
        T1 = PP.split_features(st, te_meta, te_rows, [(f"test_{s}", s, "test") for s in SNR_LEVELS], prm["seed"], cdir)
        T1["p3_moi"] = mdl.logp(T1).argmax(1)
        o = old[old["round"] == r].drop_duplicates(KEY)[KEY + ["p3"]]
        M = T1[KEY + ["p3_moi"]].merge(o, on=KEY, how="inner")
        same = float((M.p3_moi == M.p3).mean()) if len(M) else 0.0
        tai_lap[r] = {"ty_le_trung": same, "n": int(len(M)), "n_khoa": int(len(o))}
        log(f"   tai lap P3 giao thuc 1: {same * 100:.2f}% ban ghi trung du doan da khoa ({len(M)}/{len(o)})")
        if same < TAI_LAP_MIN or len(M) != len(o):
            raise SystemExit(f"vong {r}: P3 fit lai KHONG tai lap pilot da khoa ({same:.4f}) -> dung")
        cd2 = out / "cache" / f"r{r}_{csha}_{nsp['sha256'][:10]}"
        cd2.mkdir(parents=True, exist_ok=True)
        Te = test_p2_features(st, te_meta, te_rows, pool, SNR_LEVELS, cd2)
        lp3 = mdl.logp(Te)
        Te["p3"] = lp3.argmax(1)
        for g in groups:
            d = runs / f"{g}_r{r}"
            f = d / "preds_test_p2.csv.gz"
            if not f.is_file():
                log(f"[canh bao] thieu {f}")
                continue
            V = PP.v6_records(pd.read_csv(f, dtype={"snr": str}))
            M = Te[KEY + ["dataset", "label_id", "p3"]].assign(i=np.arange(len(Te))).merge(V, on=KEY, how="outer", indicator=True)
            if (M["_merge"] != "both").any():
                raise SystemExit(f"{g}_r{r}: ban ghi P3 va CNN (p2) khong khop ({(M._merge != 'both').sum()}) -> sai --store / --runs")
            lv = M[PP.LC].to_numpy(float)
            M["cnn"], M["gop"] = lv.argmax(1), PP.fuse(lv, lp3[M["i"].values]).argmax(1)
            for s in BG.SNR_ORDER:
                b = M[M.snr == s]
                if not len(b):
                    continue
                row = {"group": g, "round": r, "snr": s, "n_ban_ghi": len(b)}
                for c in ("cnn", "p3", "gop"):
                    row[f"{c}_deu"] = PP.acc_deu(b, b[c].values)
                    row[f"{c}_gop"] = float((b.label_id.values == b[c].values).mean())
                for ds in BG.DS:
                    bx = b[b.dataset == ds]
                    for c in ("cnn", "gop"):
                        row[f"{c}_{ds}"] = float((bx.label_id == bx[c]).mean()) if len(bx) else np.nan
                rows_out.append(row)
            recs.append(M[KEY + ["dataset", "label_id", "cnn", "p3", "gop"]].assign(group=g, round=r))
    if not rows_out:
        raise SystemExit("khong co nhom nao co preds_test_p2.csv.gz (A0: evaluate.py --noise noise15 cho cac lan chay v6)")
    R = pd.DataFrame(rows_out)
    R.to_csv(out / "p3_p2_ket_qua.csv", index=False)
    pd.concat(recs, ignore_index=True).to_csv(out / "p3_p2_ban_ghi_test.csv.gz", index=False)
    c = R[R.snr.isin(BG.SNR_CHINH)].groupby(["group", "round"])[["cnn_deu", "p3_deu", "gop_deu", "cnn_gop", "gop_gop"]].mean()
    S = c.groupby("group").mean()
    md = ["# P3 theo giao thuc 2 (nhieu test Noise15) - CHI BAO CAO", "",
          f"Ban chia nhieu {nsp['sha256'][:16]}... | P3 = mo hinh pilot da khoa (fit lai, tai lap giao thuc 1: "
          + ", ".join(f"vong {k} {v['ty_le_trung'] * 100:.1f}%" for k, v in tai_lap.items()) + ")", "",
          "| Nhom | Vong | CNN deu bo | P3 deu bo | Gop deu bo | Gop - CNN | CNN gop chung | Gop gop chung |", "|---|---|---|---|---|---|---|---|"]
    for g, x in S.iterrows():
        n = int(c.loc[g].shape[0])
        md.append(f"| {g} | {n} | {x.cnn_deu:.3f} | {x.p3_deu:.3f} | {x.gop_deu:.3f} | {x.gop_deu - x.cnn_deu:+.3f} | "
                  f"{x.cnn_gop:.3f} | {x.gop_gop:.3f} |")
    md += ["", "Chi so: accuracy ban ghi (22 cua so), TB deu cac bo, TB sach/10/5/0 dB trong vong, roi TB cac vong."]
    (out / "p3_p2_ket_qua.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "p3_p2_tai_lap.json").write_text(json.dumps(tai_lap, indent=1), encoding="utf-8")
    print("\n".join(md))
    return R


if __name__ == "__main__":
    main()
