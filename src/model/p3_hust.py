"""p3_hust.py - P3 tren HUST + gop voi CNN, CHAM DUNG 1 LAN (ke hoach HUST 2026-12-17, "Dong y trien khai").

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  H1  python p3_hust.py --store <store_v41> --runs result --p3 result\\p3_pilot --noise-split noise_v8\\noise_split.json --chuan-bi
  H2  python score_hust.py ... (lenh day du do H1 in ra; MOT lenh, ghi HUST_DA_CHAM.lock)
  H3  python p3_hust.py --runs result --cham

H1 --chuan-bi (CPU, chay lai duoc cho toi khi HUST bi cham):
  - tu choi neu <runs>/HUST_DA_CHAM.lock da co; kiem tra khoa P3 (P3_KHOA.json).
  - moi vong: fit lai DUNG bien the P3 da chot tu cache pilot, du doan giao thuc 1 phai trung >= 99,9 % ban da khoa
    (giong p3_giao_thuc2.py) -> khong thi dung, HUST chua bi dung toi.
  - dac trung HUST test giao thuc 2 (cung cua so Noise15 ma CNN thay: kieu 'p2', seed 42), 6 muc SNR.
  - nen khoe A (chinh) = ban ghi normal SACH cua hust_adapt (6204/6205, khong thuoc test); B = nen gop train+val cua vong.
  - P3 moi ban ghi = TB xac suat 5 mo hinh theo vong (A va B). KHONG tinh chi so nao.
  - ghi <out>/p3_hust_logp.csv.gz + pre_registration_p3_hust.json (nhom se cham, chi so chinh, SHA file log p) va in lenh H2.
H3 --cham (CPU, chay 1 lan): can HUST_DA_CHAM.lock da xong, chot truoc co TRUOC lock, SHA log p khop, cung ban chia nhieu.
  Gop log_softmax(TB log p 22 cua so CNN) + log p_P3 (1:1 nhu pilot). Chi so chinh: accuracy ban ghi, TB sach/10/5/0 dB,
  v8 + P3 (A), tung mo hinh va TB 3. CHI BAO CAO (khong co nguong). Ghi p3_hust_ket_qua.md/.csv + P3_HUST_DA_CHAM.lock.
KHONG sua score_hust.py / p3_pilot.py / p3_dac_trung.py / best.pt / selection_*.json.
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

engine.add_pipeline_path(None)

import chi_so_ban_ghi as BG                         # noqa: E402
import p3_dac_trung as P                            # noqa: E402
import p3_pilot as PP                               # noqa: E402
from hinh_hoc_vong_bi import orders_for_rows        # noqa: E402

TAI_LAP_MIN = 0.999
KEY = ["snr", "file", "j"]
REG = "pre_registration_p3_hust.json"
LOGP = "p3_hust_logp.csv.gz"
LOCK3 = "P3_HUST_DA_CHAM.lock"
HUST_LOCK = "HUST_DA_CHAM.lock"
NBOOT, BOOT_SEED = 2000, 2026
LA, LB = [f"la{i}" for i in range(4)], [f"lb{i}" for i in range(4)]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ---------------------------------------------------------------- nhom se cham
def default_groups(runs: Path) -> tuple[list[str], list[str]]:
    """(chinh, doi_chung): chinh = bo dung tiep (selection_v9 neu co, khong thi selection_v8); doi chung = 3 nhom v6
    (selection_v6) + ResNet18 v9b bien the da chot neu v9b dung som."""
    s9, s8, s6 = _json(runs / "selection_v9.json"), _json(runs / "selection_v8.json"), _json(runs / "selection_v6.json")
    if s8 is None:
        raise SystemExit("chua co selection_v8.json: HUST cham sau khi khoa v8")
    if any(runs.glob("*_v9_*_r[0-4]")) and s9 is None:
        raise SystemExit("co lan chay v9b nhung chua co selection_v9.json: chay summarize.py --v9 (hoac --v9 --dung-som) truoc")
    chinh = list((s9 or s8)["final_groups"])
    ctrl = [g for g in (s6 or {}).get("final_groups", []) if g not in chinh]
    bt = _json(runs / "bien_the_v9b.json")
    if s9 is not None and s9.get("dung_som") and bt is not None and bt["group_resnet18"] not in chinh:
        ctrl.append(bt["group_resnet18"])
    return chinh, ctrl


def check_runs(runs: Path, groups: list[str]) -> None:
    for g in groups:
        ds = sorted(runs.glob(f"{g}_r[0-4]"))
        if len(ds) != 5 or not all((d / "best.pt").is_file() for d in ds):
            raise SystemExit(f"nhom {g}: can du 5 vong co best.pt trong {runs} (thay {len(ds)})")


def hust_cmd(groups: list[str], noise_split: str, runs: str) -> str:
    return (f"python score_hust.py --store %STORE% --runs {runs} --groups " + ",".join(groups)
            + f" --test-noise noise15 --noise-split {noise_split} --i-confirm-final-hust")


# ---------------------------------------------------------------- H1
def refit_round(st, m, r: int, reg: dict, p3: Path, cap, old: pd.DataFrame):
    """Fit lai bien the da chot cua vong r tu cache pilot + kiem tra tai lap giao thuc 1 (giong p3_giao_thuc2)."""
    from cwt_core import SNR_LEVELS
    from dataset import round_split
    prm, csha = reg["params"], reg["params_sha"][:10]
    ch = reg["chon"][str(r)]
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
    if "hust" in cal:
        raise SystemExit("ro ri: nen hieu chinh train+val co du lieu HUST")
    mdl = PP.Variant(ch, prm["steps"], prm["seed"] + r).fit(Tr, cal)
    te_meta, te_rows = PP.make_records(m, sp["test"])
    T1 = PP.split_features(st, te_meta, te_rows, [(f"test_{s}", s, "test") for s in SNR_LEVELS], prm["seed"], cdir)
    T1["p3_moi"] = mdl.logp(T1).argmax(1)
    o = old[old["round"] == r].drop_duplicates(KEY)[KEY + ["p3"]]
    M = T1[KEY + ["p3_moi"]].merge(o, on=KEY, how="inner")
    same = float((M.p3_moi == M.p3).mean()) if len(M) else 0.0
    log(f"vong {r} ({ch}): tai lap P3 giao thuc 1 {same * 100:.2f}% ({len(M)}/{len(o)} ban ghi)")
    if same < TAI_LAP_MIN or len(M) != len(o):
        raise SystemExit(f"vong {r}: P3 fit lai KHONG tai lap pilot da khoa ({same:.4f}) -> dung, HUST chua bi dung toi")
    return mdl, cal, {"bien_the": ch, "ty_le_trung": same, "n": int(len(M))}


def base_A(F: np.ndarray, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Nen khoe HUST (A) tu dac trung ban ghi normal sach hust_adapt; san do lech chuan nhu pilot (0,1 x sd nen gop)."""
    floor = 0.1 * cal["_gop"][1] + 1e-6
    return F.mean(0), np.maximum(F.std(0), floor)


def chuan_bi(a) -> dict:
    import torch
    from chia_nhieu import load_split
    from cwt_core import SNR_LEVELS
    from dataset import Store, pu_cap_mask, round_split
    from noise import NoisePool
    from p3_giao_thuc2 import test_p2_features
    from p3_khoa_ci import KHOA, lock_or_verify
    if a.threads:
        torch.set_num_threads(a.threads)
    runs, p3, out = Path(a.runs), Path(a.p3), Path(a.out)
    if (runs / HUST_LOCK).exists():
        raise SystemExit(f"HUST da cham ({runs / HUST_LOCK}): khong chuan bi lai P3 sau khi cham")
    if (out / LOCK3).exists():
        raise SystemExit(f"{out / LOCK3} da co: P3 HUST da cham")
    chinh, ctrl = default_groups(runs)
    if a.groups:
        ctrl = [g for g in a.groups.split(",") if g not in chinh]
    groups = chinh + ctrl
    check_runs(runs, groups)
    if not (p3 / KHOA).is_file():
        raise SystemExit(f"chua co {p3 / KHOA}: khoa pilot P3 (p3_khoa_ci.py) truoc")
    lock_or_verify(p3, Path(a.p3_runs or a.runs))
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    PP.P_SNR = list(SNR_LEVELS)
    rounds = [int(x) for x in reg["params"]["rounds"].split(",")]
    nsp = load_split(a.noise_split)
    st = Store(a.store)
    m = st.m
    cap = pu_cap_mask(m)
    old = pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
    sp0 = round_split(m, 0)
    ad = sp0["hust_adapt"][m["label_id"].values[sp0["hust_adapt"]] == 0]
    ad_meta, ad_rows = PP.make_records(m, ad)
    te_meta, te_rows = PP.make_records(m, sp0["hust_test"])
    if not len(te_meta) or set(te_meta.dataset) != {"hust"}:
        raise SystemExit("khong co ban ghi hust_test du 22 cua so")
    if set(ad_meta.group) & set(te_meta.group):
        raise SystemExit("ro ri: nen A co vong bi test HUST")
    if len(ad_meta) < PP.MIN_BASE:
        raise SystemExit(f"nen A: chi {len(ad_meta)} ban ghi normal sach hust_adapt (< {PP.MIN_BASE})")
    if np.isnan(orders_for_rows(te_meta.dataset.values, te_meta.group.values)).any():
        raise SystemExit("thieu hinh hoc vong bi HUST (hinh_hoc_vong_bi.py)")
    mdls, tai_lap = {}, {}
    for r in rounds:                                                   # buoc 1: tai lap P3 TRUOC khi tinh gi tren HUST
        mdl, cal, tl = refit_round(st, m, r, reg, p3, cap, old)
        mdls[r], tai_lap[r] = (mdl, cal), tl
    cdir = out / "cache" / f"hust_{reg['params_sha'][:10]}_{nsp['sha256'][:10]}"
    cdir.mkdir(parents=True, exist_ok=True)
    cf = cdir / "adapt_normal_clean.npz"
    if cf.is_file():
        Fa = np.load(cf)["F"]
    else:
        Fa = P.features_for_records(lambda i: np.stack([np.asarray(st.w[q], np.float64) for q in ad_rows[i]]),
                                    ad_meta["rpm"].values / 60.0, orders_for_rows(ad_meta.dataset.values, ad_meta.group.values))
        np.savez(cf, F=Fa)
    pool = NoisePool.from_bank(st.bank, nsp, "test")
    log(f"HUST: {len(te_meta)} ban ghi test x {len(SNR_LEVELS)} SNR (Noise15, seed 42); nen A {len(ad_meta)} ban ghi "
        f"normal sach ({', '.join(sorted(set(ad_meta.group)))})")
    Te = test_p2_features(st, te_meta, te_rows, pool, SNR_LEVELS, cdir)
    PA, PB = np.zeros((len(Te), 4)), np.zeros((len(Te), 4))
    for r, (mdl, cal) in mdls.items():
        mu, sd = base_A(Fa, cal)
        mdl.cal = dict(cal, hust=(mu, sd))
        PA += np.exp(mdl.logp(Te)) / len(mdls)
        mdl.cal = cal                                                  # B: khong co khoa 'hust' -> nen gop (nhanh du phong pilot)
        PB += np.exp(mdl.logp(Te)) / len(mdls)
    D = Te[KEY + ["dataset", "group", "label_id", "rpm"]].copy()
    D[LA], D[LB] = np.log(np.clip(PA, 1e-12, None)), np.log(np.clip(PB, 1e-12, None))
    D["luat"] = P.rule_predict(Te[PP.FC].to_numpy(float))
    D.to_csv(out / LOGP, index=False)
    rg = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"), "nhom_chinh": chinh, "nhom_doi_chung": ctrl,
          "nen_chinh": "A", "nen_A": {"vong_bi": sorted(set(ad_meta.group)), "n_ban_ghi": int(len(ad_meta))},
          "logp_sha256": sha(out / LOGP), "noise_split_sha256": nsp["sha256"], "p3_params_sha": reg["params_sha"],
          "tai_lap": tai_lap, "n_ban_ghi_test": int(len(te_meta)), "vong_bi_test": sorted(set(te_meta.group)),
          "chi_so_chinh": "accuracy ban ghi (22 cua so), TB sach/10/5/0 dB, v8 + P3 (nen A), tung mo hinh va TB 3 nhom chinh",
          "gop": "log_softmax(TB log p 22 cua so CNN) + log p_P3 (1:1); P3 = TB xac suat 5 mo hinh theo vong",
          "quy_tac": "CHI BAO CAO: HUST la may khac, khong co nguong nhan/loai, khong dung de chon/doi bat cu gi",
          "bootstrap": {"B": NBOOT, "seed": BOOT_SEED, "tang": "lop (label)", "don_vi": "vong bi"},
          "code_sha": engine.code_sha(), "lenh_H2": hust_cmd(groups, a.noise_split, a.runs)}
    (out / REG).write_text(json.dumps(rg, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nda chot {out / REG} (KHONG tinh chi so nao tren HUST)\nnhom chinh: {chinh}\nnhom doi chung: {ctrl}\n"
          f"\nBuoc H2 (GPU, MOT lenh, copy nguyen dong duoi):\n  {rg['lenh_H2']}\n\nSau do H3: python p3_hust.py --runs {runs} --cham")
    return rg


# ---------------------------------------------------------------- H3
def _acc(y, p) -> float:
    return float((y == p).mean()) if len(y) else np.nan


def _f1(y, p) -> float:
    return engine.macro_f1(np.asarray(y), np.asarray(p))


def boot_ci(B: pd.DataFrame, stats: dict, nboot: int = NBOOT, seed: int = BOOT_SEED) -> pd.DataFrame:
    """B: 1 dong/ban ghi (chi muc chinh) co vong_bi, label_id va cot dung/sai. stats: ten -> ham(dict cot -> acc) tren tong theo vong bi.
    Rut vong bi co hoan lai trong tung lop (giu so vong bi moi lop)."""
    cols = sorted({c for f in stats.values() for c in f[1]})
    agg = B.groupby("vong_bi").agg(lop=("label_id", "first"), n=("label_id", "size"), **{c: (c, "sum") for c in cols})
    rng = np.random.default_rng(seed)
    idx = [np.where(agg.lop.values == k)[0] for k in sorted(set(agg.lop))]
    W = np.zeros((nboot, len(agg)))
    for ix in idx:
        pick = ix[rng.integers(0, len(ix), (nboot, len(ix)))]
        for b in range(nboot):
            np.add.at(W[b], pick[b], 1)
    n = W @ agg.n.values
    acc = {c: (W @ agg[c].values) / n for c in cols}
    acc0 = {c: agg[c].sum() / agg.n.sum() for c in cols}
    rows = []
    for name, (fn, _) in stats.items():
        v = fn(acc)
        rows.append({"chi_so": name, "uoc_luong": float(fn(acc0)), "ci_thap": float(np.percentile(v, 2.5)),
                     "ci_cao": float(np.percentile(v, 97.5)), "p_le_0": float((v <= 0).mean())})
    return pd.DataFrame(rows)


def cham(a) -> dict:
    runs, out = Path(a.runs), Path(a.out)
    rg = _json(out / REG)
    if rg is None:
        raise SystemExit(f"chua co {out / REG}: chay H1 (--chuan-bi) TRUOC khi cham HUST")
    lk = _json(runs / HUST_LOCK)
    if lk is None or "done" not in lk:
        raise SystemExit(f"{runs / HUST_LOCK} chua co hoac chua xong: chay H2 (score_hust.py) truoc")
    if (out / LOCK3).exists():
        raise SystemExit(f"{out / LOCK3} da co: P3 HUST da cham, khong cham lai")
    if not lk["started"] >= rg["thoi_diem"]:                  # H1 tu choi chay khi lock da co -> chot truoc luon truoc lock
        raise SystemExit(f"chot truoc P3 ({rg['thoi_diem']}) KHONG co truoc luc cham HUST ({lk['started']}) -> khong hop le")
    if sha(out / LOGP) != rg["logp_sha256"]:
        raise SystemExit(f"{out / LOGP} da doi sau khi chot")
    if lk.get("test_noise") != "noise15" or lk.get("noise_split_sha256") != rg["noise_split_sha256"]:
        raise SystemExit("HUST khong cham bang giao thuc 2 voi CUNG ban chia nhieu da chot")
    (out / LOCK3).write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    D = pd.read_csv(out / LOGP, dtype={"snr": str})
    D["vong_bi"], D["loai"] = D["group"], D["group"].str.split(":").str[-1].str[:4]
    y = D.label_id.values
    for c, L in (("p3a", LA), ("p3b", LB)):
        D[c] = D[L].to_numpy(float).argmax(1)
    planned = rg["nhom_chinh"] + rg["nhom_doi_chung"]
    thieu = [g for g in planned if g not in lk["groups"] or not (runs / "hust" / g / "preds_hust_p2.csv.gz").is_file()]
    groups = [g for g in planned if g not in thieu]
    rows, per_rec = [], {}
    for g in groups:
        V = PP.v6_records(pd.read_csv(runs / "hust" / g / "preds_hust_p2.csv.gz", dtype={"snr": str}))
        M = D[D.snr.isin(set(V.snr))].merge(V, on=KEY, how="outer", indicator=True)     # chi cac muc SNR score_hust da cham
        if (M["_merge"] != "both").any():
            raise SystemExit(f"{g}: ban ghi P3 va CNN (HUST p2) khong khop ({(M._merge != 'both').sum()})")
        lv = M[PP.LC].to_numpy(float)
        M["cnn"] = lv.argmax(1)
        M["gopa"] = PP.fuse(lv, M[LA].to_numpy(float)).argmax(1)
        M["gopb"] = PP.fuse(lv, M[LB].to_numpy(float)).argmax(1)
        per_rec[g] = M
        for s in BG.SNR_ORDER:
            b = M[M.snr == s]
            if not len(b):
                continue
            row = {"group": g, "vai_tro": "chinh" if g in rg["nhom_chinh"] else "doi_chung", "snr": s, "n_ban_ghi": len(b)}
            for c in ("cnn", "p3a", "p3b", "gopa", "gopb", "luat"):
                row[f"{c}_acc"] = _acc(b.label_id.values, b[c].values)
                row[f"{c}_f1"] = _f1(b.label_id.values, b[c].values)
                row[f"{c}_ty_le_normal"] = float((b[c].values == 0).mean())
                for k, lop in enumerate(BG.LOP):
                    row[f"{c}_recall_{lop}"] = _acc(np.zeros(0), np.zeros(0)) if not (b.label_id == k).any() else \
                        float((b[c].values[b.label_id.values == k] == k).mean())
                for t in sorted(set(b.loai)):
                    bt = b[b.loai == t]
                    row[f"{c}_{t}"] = _acc(bt.label_id.values, bt[c].values)
            rows.append(row)
    if not rows:
        raise SystemExit("khong co nhom nao co preds_hust_p2.csv.gz")
    R = pd.DataFrame(rows)
    R.to_csv(out / "p3_hust_ket_qua.csv", index=False)
    md = report(R, rg, thieu, per_rec, runs, out)
    (out / "p3_hust_ket_qua.md").write_text(md + "\n", encoding="utf-8")
    l3 = _json(out / LOCK3)
    l3.update({"done": time.strftime("%Y-%m-%d %H:%M:%S"), "nhom": groups, "thieu": thieu,
               "ket_qua_sha256": sha(out / "p3_hust_ket_qua.csv")})
    (out / LOCK3).write_text(json.dumps(l3, indent=1), encoding="utf-8")
    print(md)
    return {"R": R, "thieu": thieu}


def report(R: pd.DataFrame, rg: dict, thieu: list, per_rec: dict, runs: Path, out: Path) -> str:
    f = lambda x: "-" if x is None or pd.isna(x) else f"{x:.3f}"
    c = R[R.snr.isin(BG.SNR_CHINH)]
    S = c.groupby(["group", "vai_tro"], sort=False).mean(numeric_only=True).reset_index()
    ch = S[S.vai_tro == "chinh"]
    o = ["# HUST (may khac) - cham 1 lan, giao thuc 2 (Noise15). CHI BAO CAO", "",
         f"Chot truoc luc {rg['thoi_diem']}; nen chinh A = normal sach {', '.join(rg['nen_A']['vong_bi'])} "
         f"({rg['nen_A']['n_ban_ghi']} ban ghi); {rg['n_ban_ghi_test']} ban ghi test / SNR, {len(rg['vong_bi_test'])} vong bi.", ""]
    if thieu:
        o += [f"**THIEU (khong co trong lan cham HUST): {thieu}**", ""]
    o += [f"**So chinh: v8 + P3 (A), TB {len(ch)} nhom chinh = {ch.gopa_acc.mean():.3f}** (CNN rieng {ch.cnn_acc.mean():.3f}, "
          f"P3 rieng (A) {ch.p3a_acc.mean():.3f}). Accuracy ban ghi, TB sach/10/5/0 dB.", "",
          "| Nhom | Vai tro | CNN | P3 (A) | CNN+P3 (A) | Delta (A) | CNN+P3 (B) | P3 (B) | Luat vat ly | Macro-F1 ban ghi CNN+P3 (A) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, s in S.iterrows():
        o.append(f"| {s.group} | {s.vai_tro} | {f(s.cnn_acc)} | {f(s.p3a_acc)} | {f(s.gopa_acc)} | {s.gopa_acc - s.cnn_acc:+.3f} | "
                 f"{f(s.gopb_acc)} | {f(s.p3b_acc)} | {f(s.luat_acc)} | {f(s.gopa_f1)} |")
    o.append(f"| **TB nhom chinh** | | {f(ch.cnn_acc.mean())} | {f(ch.p3a_acc.mean())} | **{f(ch.gopa_acc.mean())}** | "
             f"{ch.gopa_acc.mean() - ch.cnn_acc.mean():+.3f} | {f(ch.gopb_acc.mean())} | {f(ch.p3b_acc.mean())} | {f(ch.luat_acc.mean())} | "
             f"{f(ch.gopa_f1.mean())} |")
    o += ["", "## Theo muc SNR (accuracy ban ghi, TB nhom chinh)", "", "| SNR | CNN | P3 (A) | CNN+P3 (A) | CNN+P3 (B) | Ty le doan normal CNN / gop A |",
          "|---|---|---|---|---|---|"]
    for s in BG.SNR_ORDER:
        x = R[(R.snr == s) & (R.vai_tro == "chinh")]
        if len(x):
            o.append(f"| {s} | {f(x.cnn_acc.mean())} | {f(x.p3a_acc.mean())} | {f(x.gopa_acc.mean())} | {f(x.gopb_acc.mean())} | "
                     f"{f(x.cnn_ty_le_normal.mean())} / {f(x.gopa_ty_le_normal.mean())} |")
    o += ["", "## Recall tung lop (TB sach..0 dB)", "", "| Nhom | " + " | ".join(f"{l} CNN / gop A" for l in BG.LOP) + " |",
          "|---|" + "---|" * len(BG.LOP)]
    for _, s in S.iterrows():
        o.append(f"| {s.group} | " + " | ".join(f"{f(s[f'cnn_recall_{l}'])} / {f(s[f'gopa_recall_{l}'])}" for l in BG.LOP) + " |")
    o.append("| P3 (A) | " + " | ".join(f"{f(ch[f'p3a_recall_{l}'].mean())}" for l in BG.LOP) + " |")
    loai = sorted({k.split("_")[-1] for k in R.columns if k.startswith("cnn_") and k.split("_")[-1].isdigit()})
    if loai:
        o += ["", "## Theo loai vong bi (TB sach..0 dB, TB nhom chinh)", "", "| Loai | CNN | P3 (A) | CNN+P3 (A) |", "|---|---|---|---|"]
        for t in loai:
            o.append(f"| {t} | {f(ch[f'cnn_{t}'].mean())} | {f(ch[f'p3a_{t}'].mean())} | {f(ch[f'gopa_{t}'].mean())} |")
    o += ["", "## Macro-F1 cua so, TB 6 SNR (score_hust.py, noi tiep Chi so 2 cu)", "", "| Nhom | Macro-F1 cua so |", "|---|---|"]
    for g in S.group:
        mt = _json(runs / "hust" / g / "metrics_hust_p2.json")
        o.append(f"| {g} | {f(mt['macro_f1_mean_snr']) if mt else '-'} |")
    ci = bootstrap_table(per_rec, rg)
    if ci is not None:
        ci.to_csv(out / "p3_hust_ci.csv", index=False)
        o += ["", f"## Khoang tin cay 95% (bootstrap theo vong bi, phan tang theo lop, B = {NBOOT}, seed {BOOT_SEED}; RAT THO: "
                  f"{len(rg['vong_bi_test'])} vong bi)", "", "| Chi so | Uoc luong | CI 95% | P(<= 0) |", "|---|---|---|---|"]
        for _, x in ci.iterrows():
            o.append(f"| {x.chi_so} | {x.uoc_luong:.3f} | [{x.ci_thap:.3f}, {x.ci_cao:.3f}] | {x.p_le_0:.3f} |")
    o += ["", "Ghi chu: HUST la may khac (6206-6208); khong co nguong nhan/loai; muc 75% chi do tren 4 bo trong mien. "
          "Nen A dung them du lieu khoe cua may moi (6204/6205), CNN khong dung. D cua HUST la gia tri xap xi."]
    return "\n".join(o)


def bootstrap_table(per_rec: dict, rg: dict) -> pd.DataFrame | None:
    ch = [g for g in rg["nhom_chinh"] if g in per_rec]
    if not ch:
        return None
    base = per_rec[ch[0]]
    B = base[base.snr.isin(BG.SNR_CHINH)][KEY + ["vong_bi", "label_id"]].copy()
    cols = {}
    for g, M in per_rec.items():
        x = M[M.snr.isin(BG.SNR_CHINH)].set_index(KEY).loc[pd.MultiIndex.from_frame(B[KEY])]
        for c in ("cnn", "gopa"):
            cols[f"{c}|{g}"] = (x[c].values == x.label_id.values).astype(float)
    x = base[base.snr.isin(BG.SNR_CHINH)]
    cols["p3a"] = (x.p3a.values == x.label_id.values).astype(float)
    B = B.assign(**cols)
    v6 = [g for g in rg["nhom_doi_chung"] if g in per_rec and "_v6" in g]
    mean = lambda acc, c, gs: np.mean([acc[f"{c}|{g}"] for g in gs], axis=0)
    stats = {"CNN+P3 (A), TB nhom chinh": (lambda acc: mean(acc, "gopa", ch), [f"gopa|{g}" for g in ch]),
             "CNN rieng, TB nhom chinh": (lambda acc: mean(acc, "cnn", ch), [f"cnn|{g}" for g in ch]),
             "P3 rieng (A)": (lambda acc: acc["p3a"], ["p3a"]),
             "Delta CNN+P3 (A) - CNN": (lambda acc: mean(acc, "gopa", ch) - mean(acc, "cnn", ch),
                                        [f"{c}|{g}" for g in ch for c in ("cnn", "gopa")])}
    if len(v6) == len(ch):
        stats["Delta CNN chinh - CNN v6"] = (lambda acc: mean(acc, "cnn", ch) - mean(acc, "cnn", v6),
                                             [f"cnn|{g}" for g in ch + v6])
    return boot_ci(B, stats)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chuan-bi", action="store_true", help="H1: P3 tren HUST + chot truoc (truoc score_hust.py)")
    ap.add_argument("--cham", action="store_true", help="H3: cham sau score_hust.py, 1 lan")
    ap.add_argument("--store", default=None)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot", help="thu muc pilot P3 da khoa (P3_KHOA.json)")
    ap.add_argument("--p3-runs", default=None, help="thu muc chua lan chay v6 da khoa trong P3_KHOA.json (mac dinh = --runs)")
    ap.add_argument("--noise-split", default=None, help="noise_v8/noise_split.json")
    ap.add_argument("--out", default=None, help="mac dinh <runs>/p3_hust")
    ap.add_argument("--groups", default=None, help="H1: thay danh sach nhom DOI CHUNG (nhom chinh luon lay tu selection)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    a.out = a.out or str(Path(a.runs) / "p3_hust")
    if a.chuan_bi == a.cham:
        raise SystemExit("chon dung 1 trong --chuan-bi (H1) / --cham (H3)")
    if a.chuan_bi:
        if not a.store or not a.noise_split:
            raise SystemExit("--chuan-bi can --store va --noise-split")
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return chuan_bi(a)
    return cham(a)


if __name__ == "__main__":
    main()
