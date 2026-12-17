"""ghep_ensemble.py - HUONG B (phan tich PHU, chi bao cao): ghep 3 CNN v8 + P3, trong so CO DINH chot truoc.

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  python ghep_ensemble.py --store %STORE% --runs result --p3 result\\p3_pilot --noise-split noise_v8\\noise_split.json

Quy tac (chot truoc khi tinh, khong do trong so, khong chon tap con mo hinh):
  moi ban ghi (22 cua so): a_m = log_softmax(TB log p 22 cua so cua CNN m), m = 3 nhom bo dung tiep (selection_v9/v8);
  CNN-ensemble = (a_R18 + a_EFF + a_CNX) / 3;  ensemble + P3 = CNN-ensemble + log p_P3 (1:1, nhu pilot).
  So sanh voi TB 3 mo hinh ghep rieng (a_m + log p_P3). Khong co nguong nhan/loai; KHONG doi he cuoi, KHONG thay so HUST .730.
1. Trong mien (giao thuc 2, Noise15): preds_test_p2.csv.gz cua 15 run; P3 fit lai tu cache pilot (tai lap >= 99,9 %),
   dac trung test p2 dung lai cache cua p3_giao_thuc2 (--p3-p2, mac dinh result/p3_p2_v8) neu co.
   Chi so: accuracy ban ghi deu bo, TB sach/10/5/0 dB, TB 5 vong; CI 95 % bootstrap theo vong bi (tang = vong x bo).
2. HUST (PHAN TICH SAU KHI CHAM, can P3_HUST_DA_CHAM.lock): doc preds_hust_p2.csv.gz + p3_hust_logp.csv.gz (nen A) da luu.
   KHONG cham HUST lai. CI bootstrap theo vong bi (tang = lop).
Ghi <out>/ensemble_quy_tac.json, ensemble_ket_qua.md / .csv, ensemble_ci.csv. Chi doc cac file khac.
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
import p3_hust as PH                                # noqa: E402
import p3_pilot as PP                               # noqa: E402

KEY = ["snr", "file", "j"]
QUY_TAC = ("a_m = log_softmax(TB log p 22 cua so CNN m); ensemble = TB deu 3 a_m; ensemble + P3 = ensemble + log p_P3 (1:1); "
           "so voi TB 3 mo hinh ghep rieng; trong so co dinh, khong do, khong chon tap con; chi bao cao")
NBOOT, SEED = 2000, 2026


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lsm(x: np.ndarray) -> np.ndarray:
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def norm_cnn(V: pd.DataFrame) -> np.ndarray:
    """Tong log p 22 cua so (l0..l3) -> log_softmax(TB)."""
    return lsm(V[PP.LC].to_numpy(float) / BG.REC)


def final_groups(runs: Path) -> list[str]:
    s = PH._json(runs / "selection_v9.json") or PH._json(runs / "selection_v8.json")
    if s is None:
        raise SystemExit("chua co selection_v8.json / selection_v9.json")
    g = list(s["final_groups"])
    if len(g) != 3:
        raise SystemExit(f"bo dung tiep phai co 3 nhom, thay {g}")
    return g


def combine(T: pd.DataFrame, cnn: dict, lp3: np.ndarray) -> pd.DataFrame:
    """T: ban ghi (KEY, label_id, ...), cnn: g -> [N,4] log_softmax da can theo T, lp3 [N,4]. Them cot du doan."""
    T = T.copy()
    A = np.stack(list(cnn.values()))
    ens = A.mean(0)
    T["ens"], T["ens_p3"] = ens.argmax(1), (ens + lp3).argmax(1)
    for i, g in enumerate(cnn):
        T[f"cnn|{g}"], T[f"gop|{g}"] = A[i].argmax(1), (A[i] + lp3).argmax(1)
    return T


def align(T: pd.DataFrame, V: pd.DataFrame, name: str) -> np.ndarray:
    M = T[KEY].merge(V, on=KEY, how="left", indicator=True)
    if (M["_merge"] != "both").any() or len(V) != len(T):
        raise SystemExit(f"{name}: ban ghi CNN va P3 khong khop ({(M._merge != 'both').sum()} thieu, {len(V)} vs {len(T)})")
    return norm_cnn(M)


def cols_of(groups) -> list[str]:
    return ["ens", "ens_p3"] + [f"{c}|{g}" for g in groups for c in ("cnn", "gop")]


# ---------------------------------------------------------------- 1. trong mien
def in_domain(a, groups, out: Path) -> pd.DataFrame:
    from chia_nhieu import load_split
    from cwt_core import SNR_LEVELS
    from dataset import Store, pu_cap_mask, round_split
    from noise import NoisePool
    from p3_giao_thuc2 import test_p2_features
    from p3_khoa_ci import KHOA, lock_or_verify
    runs, p3 = Path(a.runs), Path(a.p3)
    if not (p3 / KHOA).is_file():
        raise SystemExit(f"chua co {p3 / KHOA}")
    lock_or_verify(p3, Path(a.p3_runs or a.runs))
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    PP.P_SNR = list(SNR_LEVELS)
    rounds = [int(x) for x in reg["params"]["rounds"].split(",")]
    nsp = load_split(a.noise_split)
    st = Store(a.store)
    m = st.m
    cap = pu_cap_mask(m)
    old = pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
    pool = NoisePool.from_bank(st.bank, nsp, "test")
    recs = []
    for r in rounds:
        mdl, _, _ = PH.refit_round(st, m, r, reg, p3, cap, old)
        sub = f"r{r}_{reg['params_sha'][:10]}_{nsp['sha256'][:10]}"
        cdir = Path(a.p3_p2) / "cache" / sub
        if not cdir.is_dir():
            cdir = out / "cache" / sub
            cdir.mkdir(parents=True, exist_ok=True)
        te_meta, te_rows = PP.make_records(m, round_split(m, r)["test"])
        T = test_p2_features(st, te_meta, te_rows, pool, SNR_LEVELS, cdir)
        lp3 = mdl.logp(T)
        cnn = {}
        for g in groups:
            f = runs / f"{g}_r{r}" / "preds_test_p2.csv.gz"
            if not f.is_file():
                raise SystemExit(f"thieu {f}")
            cnn[g] = align(T, PP.v6_records(pd.read_csv(f, dtype={"snr": str})), f"{g}_r{r}")
        recs.append(combine(T[KEY + ["dataset", "group", "label_id"]].assign(round=r), cnn, lp3))
    return pd.concat(recs, ignore_index=True)


def score_deu(D: pd.DataFrame, cols) -> dict:
    """accuracy deu bo, TB SNR chinh trong vong, TB vong."""
    D = D[D.snr.isin(BG.SNR_CHINH)]
    out = {}
    for c in cols:
        ok = (D[c].values == D.label_id.values)
        per = pd.Series(ok).groupby([D["round"].values, D.snr.values, D.dataset.values]).mean()
        out[c] = float(per.groupby(level=[0, 1]).mean().groupby(level=0).mean().mean())
    return out


def boot_in_domain(D: pd.DataFrame, groups, nboot=NBOOT, seed=SEED) -> pd.DataFrame:
    """Rut vong bi co hoan lai trong tung tang (vong, bo); SNR chinh gop chung trong tang (cung so ban ghi moi SNR)."""
    from p3_khoa_ci import draw_weights
    D = D[D.snr.isin(BG.SNR_CHINH)]
    cols = cols_of(groups)
    agg = D.assign(**{f"ok_{c}": (D[c].values == D.label_id.values).astype(float) for c in cols}) \
        .groupby("group").agg(round=("round", "first"), dataset=("dataset", "first"), n=("label_id", "size"),
                              **{f"ok_{c}": (f"ok_{c}", "sum") for c in cols}).reset_index()
    if (D.groupby("group")["round"].nunique() > 1).any():
        raise SystemExit("vong bi nam o nhieu vong test")
    B = agg.rename(columns={"group": "vong_bi"})
    W = np.vstack([np.ones(len(B)), draw_weights(B, nboot, seed)])          # dong 0 = uoc luong goc
    acc = {}
    for c in cols:
        per_r = []
        for r in sorted(B["round"].unique()):
            accs = []
            for ds in sorted(B.dataset[B["round"] == r].unique()):
                ix = np.where((B["round"].values == r) & (B.dataset.values == ds))[0]
                accs.append((W[:, ix] @ B[f"ok_{c}"].values[ix]) / (W[:, ix] @ B.n.values[ix]))
            per_r.append(np.mean(accs, 0))
        acc[c] = np.mean(per_r, 0)
    return ci_table(acc, groups)


def ci_table(acc: dict, groups) -> pd.DataFrame:
    single_gop = np.mean([acc[f"gop|{g}"] for g in groups], 0)
    single_cnn = np.mean([acc[f"cnn|{g}"] for g in groups], 0)
    stats = {"Ensemble 3 CNN + P3": acc["ens_p3"], "TB 3 mo hinh ghep rieng (CNN + P3)": single_gop,
             "Delta ensemble+P3 - TB ghep rieng": acc["ens_p3"] - single_gop,
             "Ensemble 3 CNN (khong P3)": acc["ens"], "TB 3 CNN rieng": single_cnn,
             "Delta ensemble CNN - TB CNN rieng": acc["ens"] - single_cnn}
    return pd.DataFrame([{"chi_so": k, "uoc_luong": float(v[0]), "ci_thap": float(np.percentile(v[1:], 2.5)),
                          "ci_cao": float(np.percentile(v[1:], 97.5)), "p_le_0": float((v[1:] <= 0).mean())}
                         for k, v in stats.items()])


# ---------------------------------------------------------------- 2. HUST (sau khi cham)
def hust(a, groups, out: Path) -> pd.DataFrame | None:
    runs = Path(a.runs)
    ph = runs / "p3_hust"
    lk = PH._json(ph / PH.LOCK3)
    if lk is None or "done" not in lk:
        log("[HUST] chua co P3_HUST_DA_CHAM.lock (H3) -> bo qua phan HUST")
        return None
    rg = PH._json(ph / PH.REG)
    if PH.sha(ph / PH.LOGP) != rg["logp_sha256"]:
        raise SystemExit(f"{ph / PH.LOGP} da doi sau khi chot")
    D = pd.read_csv(ph / PH.LOGP, dtype={"snr": str})
    cnn = {}
    for g in groups:
        f = runs / "hust" / g / "preds_hust_p2.csv.gz"
        if not f.is_file():
            raise SystemExit(f"thieu {f}")
        V = PP.v6_records(pd.read_csv(f, dtype={"snr": str}))
        T = D[D.snr.isin(set(V.snr))].reset_index(drop=True)
        cnn[g] = align(T, V, f"HUST {g}")
    return combine(T.assign(vong_bi=T.group), cnn, T[PH.LA].to_numpy(float))


def boot_hust(H: pd.DataFrame, groups) -> pd.DataFrame:
    B = H[H.snr.isin(BG.SNR_CHINH)]
    cols = cols_of(groups)
    B = B.assign(**{c: (B[c].values == B.label_id.values).astype(float) for c in cols})
    stats = {}
    mk = lambda f, cs: (f, cs)
    sg = [f"gop|{g}" for g in groups]
    sc = [f"cnn|{g}" for g in groups]
    stats["Ensemble 3 CNN + P3"] = mk(lambda acc: acc["ens_p3"], ["ens_p3"])
    stats["TB 3 mo hinh ghep rieng (CNN + P3)"] = mk(lambda acc: np.mean([acc[c] for c in sg], 0), sg)
    stats["Delta ensemble+P3 - TB ghep rieng"] = mk(lambda acc: acc["ens_p3"] - np.mean([acc[c] for c in sg], 0), ["ens_p3"] + sg)
    stats["Ensemble 3 CNN (khong P3)"] = mk(lambda acc: acc["ens"], ["ens"])
    stats["TB 3 CNN rieng"] = mk(lambda acc: np.mean([acc[c] for c in sc], 0), sc)
    stats["Delta ensemble CNN - TB CNN rieng"] = mk(lambda acc: acc["ens"] - np.mean([acc[c] for c in sc], 0), ["ens"] + sc)
    return PH.boot_ci(B, stats, NBOOT, SEED)


# ---------------------------------------------------------------- bao cao
def table(D: pd.DataFrame, groups, deu: bool) -> dict:
    if deu:
        return score_deu(D, cols_of(groups))
    B = D[D.snr.isin(BG.SNR_CHINH)]
    return {c: float((B[c].values == B.label_id.values).mean()) for c in cols_of(groups)}


def md_block(title: str, s: dict, ci: pd.DataFrame, groups, note: str) -> list[str]:
    f = lambda x: f"{x:.3f}"
    o = [f"## {title}", "", note, "", "| Mo hinh | CNN rieng | CNN + P3 |", "|---|---|---|"]
    for g in groups:
        o.append(f"| {g} | {f(s[f'cnn|{g}'])} | {f(s[f'gop|{g}'])} |")
    o.append(f"| TB 3 mo hinh | {f(np.mean([s[f'cnn|{g}'] for g in groups]))} | {f(np.mean([s[f'gop|{g}'] for g in groups]))} |")
    o.append(f"| **Ensemble 3 CNN** | {f(s['ens'])} | **{f(s['ens_p3'])}** |")
    o += ["", "| Chi so | Uoc luong | CI 95% | P(<= 0) |", "|---|---|---|---|"]
    for _, x in ci.iterrows():
        o.append(f"| {x.chi_so} | {x.uoc_luong:.3f} | [{x.ci_thap:.3f}, {x.ci_cao:.3f}] | {x.p_le_0:.3f} |")
    return o + [""]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot")
    ap.add_argument("--p3-runs", default=None, help="thu muc lan chay v6 da khoa trong P3_KHOA.json (mac dinh = --runs)")
    ap.add_argument("--p3-p2", default="result/p3_p2_v8", help="thu muc p3_giao_thuc2 cua v8 (dung lai cache dac trung)")
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--out", default=None, help="mac dinh <runs>/ensemble_v8")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    out = Path(a.out or runs / "ensemble_v8")
    out.mkdir(parents=True, exist_ok=True)
    groups = final_groups(runs)
    qt = out / "ensemble_quy_tac.json"
    rule = {"quy_tac": QUY_TAC, "nhom": groups, "bootstrap": {"B": NBOOT, "seed": SEED}}
    if qt.is_file():
        old = json.loads(qt.read_text(encoding="utf-8"))
        if {k: old[k] for k in rule} != rule:
            raise SystemExit(f"{qt} da chot voi quy tac/nhom KHAC -> dung --out khac va ghi ro trong bao cao")
    else:
        qt.write_text(json.dumps(dict(rule, thoi_diem=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False),
                      encoding="utf-8")
    log(f"quy tac chot truoc: {qt}")
    D = in_domain(a, groups, out)
    s1, ci1 = table(D, groups, True), boot_in_domain(D, groups)
    md = ["# Huong B: ensemble 3 CNN v8 + P3 (PHAN TICH PHU, chi bao cao)", "", f"Quy tac (chot truoc): {QUY_TAC}", ""]
    md += md_block("Trong mien (4 bo, giao thuc 2 Noise15)", s1, ci1, groups,
                   "Accuracy ban ghi, deu bo, TB sach/10/5/0 dB, TB 5 vong. CI: bootstrap vong bi trong tang (vong, bo).")
    rows = [dict(phan="trong_mien", **s1)]
    ci1["phan"] = "trong_mien"
    cis = [ci1]
    H = hust(a, groups, out)
    if H is not None:
        s2, ci2 = table(H, groups, False), boot_hust(H, groups)
        md += md_block("HUST - PHAN TICH SAU KHI CHAM (khong thay so chinh .730)", s2, ci2, groups,
                       "Accuracy ban ghi, TB sach/10/5/0 dB, nen P3 = A (da chot). CI: bootstrap vong bi trong tang lop. "
                       "HUST da bi nhin truoc phan tich nay.")
        rows.append(dict(phan="hust_sau_khi_cham", **s2))
        ci2["phan"] = "hust_sau_khi_cham"
        cis.append(ci2)
    pd.DataFrame(rows).to_csv(out / "ensemble_ket_qua.csv", index=False)
    pd.concat(cis).to_csv(out / "ensemble_ci.csv", index=False)
    (out / "ensemble_ket_qua.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return {"D": D, "H": H, "s1": s1, "ci1": ci1, "s2": None if H is None else s2}


if __name__ == "__main__":
    main()
