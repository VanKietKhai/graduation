"""chi_so_ban_ghi.py - CHI SO THEO BAN GHI cho moc 75% (dinh nghia chot voi nguoi dung 2026-12-14).

Tinh lai tu preds_test.csv.gz da co (KHONG train lai, KHONG sua file nao trong thu muc run).

  python chi_so_ban_ghi.py --runs result
  python chi_so_ban_ghi.py --runs result --groups resnet18_cbam1_pre1_bal0_hyb1_v6,convnext_tiny_cbam1_pre1_bal0_hyb1_v6
  python chi_so_ban_ghi.py --runs result --noise white     # bang phu: doc preds_test_white.csv.gz (evaluate.py --noise white)
  python chi_so_ban_ghi.py --runs result --noise noise15   # v8, GIAO THUC 2: doc preds_test_p2.csv.gz -> chi_so_ban_ghi_p2.md/.csv

Mac dinh: 3 nhom v5 + 3 nhom v6 + 3 nhom v7 (nhom nao co lan chay trong --runs thi tinh).

Dinh nghia (ghi y nguyen vao bao cao):
  - Ban ghi = 22 cua so lien tiep cua cung 1 file, cung muc SNR. Cua so 2048 mau, buoc 1024, 12 kHz
    -> 2048 + 21*1024 = 23 552 mau ~ 1,96 s. Ban ghi thu j gom cac cua so co chi so k = 22j .. 22j+21;
    chi giu ban ghi DU 22 cua so; phan le cuoi file bi bo.
  - Quyet dinh cua 1 ban ghi = argmax TONG log-xac suat cua 22 cua so (xac suat cat duoi o 1e-6).
  - Nhieu van tron theo tung cua so nhu luc cham (noise.fixed_rng theo uid), khong phai 1 doan nhieu lien tuc.
  - CHI SO CHINH (moc 75%): accuracy theo ban ghi, TRUNG BINH DEU cac bo co mat trong fold test
    (CWRU, MFPT, PU, Ottawa; fold 2 khong co MFPT nen vong 2 la 3 bo), trung binh 4 muc sach / 10 / 5 / 0 dB
    trong tung vong, roi TB +- SD qua 5 vong. Dat moc neu TB >= 0.75.
  - Luon bao cao kem: accuracy gop moi ban ghi (PU ~88% so ban ghi), macro-F1 (deu bo va gop), muc -5 / -10 dB
    (bai kiem tra suc chiu dung), cung chi so tinh theo cua so (khong gop) de doi chieu, va do nhay khi gop bang
    TB softmax thay vi tong log.
  - Luu y khi bao cao: cach "deu bo" duoc chon SAU KHI da xem so ban ghi cua v5 (cach nay da duoc de xuat lam
    chi so phu tu 2026-12-07).
Chi so BAO CAO cho moc 75%: khong doi cac selection_*.json da khoa; quy tac nhan phien ban moi (neu co) dang ky rieng.
Ghi: <runs>/chi_so_ban_ghi.md va <runs>/chi_so_ban_ghi.csv. Chi dung numpy + pandas (khong sklearn).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import engine
from chi_so_phu import DS, mf1_present, standard

REC = 22                                   # so cua so / ban ghi (~1,96 s)
MOC = 0.75                                 # moc accuracy theo ban ghi
SNR_ORDER = ["clean", "10", "5", "0", "-5", "-10"]
SNR_CHINH = ["clean", "10", "5", "0"]      # cac muc tinh vao chi so chinh
PC = ["p_normal", "p_outer", "p_inner", "p_ball"]
LOP = ["normal", "outer", "inner", "ball"]
BB = ("resnet18", "efficientnet_b0", "convnext_tiny")
V5_GROUPS = [f"{b}_cbam1_pre1_bal1_hyb1_v5" for b in BB]
V6_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v6" for b in BB]
V7_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v7" for b in BB]
V8_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v8{s}" for s in ("", "_env0", "_env100") for b in BB]
NOISE_FILE = {"env": ("preds_test.csv.gz", "", "moi truong (giao thuc 1)"),
              "white": ("preds_test_white.csv.gz", "_white", "trang (bang phu)"),
              "noise15": ("preds_test_p2.csv.gz", "_p2", "Noise15 (giao thuc 2, v8)")}


def records(d: pd.DataFrame, rec: int = REC) -> pd.DataFrame:
    """1 dong moi ban ghi: snr, file, j, dataset, label_id, pred (tong log-xac suat), pred_tb (TB softmax)."""
    d = d.copy()
    d["file"] = d["uid"].str.rsplit("/", n=1).str[0]
    d["k"] = d["uid"].str.rsplit("/", n=1).str[1].astype(int)
    d["j"] = d["k"] // rec
    g0 = d.groupby(["snr", "file", "j"])["k"]
    d = d[(g0.transform("size") == rec) & (g0.transform("nunique") == rec)]     # du 22 cua so k = 22j..22j+21
    lc = [f"l{i}" for i in range(len(PC))]
    d = d.assign(**dict(zip(lc, np.log(np.clip(d[PC].to_numpy(float), 1e-6, None)).T)))
    g = d.groupby(["snr", "file", "j"], sort=False)
    assert (g["label_id"].nunique() == 1).all(), "1 ban ghi co 2 nhan"
    out = pd.DataFrame({"dataset": g["dataset"].first(), "label_id": g["label_id"].first()})
    out["pred"] = g[lc].sum().to_numpy().argmax(1)
    out["pred_tb"] = g[PC].mean().to_numpy().argmax(1)
    return out.reset_index()


def _acc(y: np.ndarray, p: np.ndarray) -> float:
    return float((y == p).mean())


def _deu(b: pd.DataFrame, fn, pred: str = "pred") -> float:
    """Trung binh deu cac bo co mat trong b."""
    return float(np.mean([fn(g.label_id.values, g[pred].values) for _, g in b.groupby("dataset")]))


def run_tables(d: pd.DataFrame, rec: int = REC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 vong -> (bang snr x chi so, bang snr x bo x lop: so ban ghi va so dung)."""
    r = records(d, rec)
    rows, cls = [], []
    for s in SNR_ORDER:
        b, w = r[r.snr == s], d[d.snr == s]
        if not len(b):
            continue
        row = {"snr": s,
               "acc_deu": _deu(b, _acc), "acc_gop": _acc(b.label_id.values, b.pred.values),
               "f1_deu": _deu(b, mf1_present), "f1_gop": engine.macro_f1(b.label_id.values, b.pred.values),
               "acc_deu_tbsoftmax": _deu(b, _acc, "pred_tb"),
               "acc_deu_cuaso": _deu(w, _acc), "acc_gop_cuaso": _acc(w.label_id.values, w.pred.values),
               "n_bo": int(b.dataset.nunique()), "n_ban_ghi": int(len(b))}
        for x in DS:
            bx = b[b.dataset == x]
            row[f"acc_{x}"] = _acc(bx.label_id.values, bx.pred.values) if len(bx) else np.nan
        rows.append(row)
        for (x, y), g in b.groupby(["dataset", "label_id"]):
            cls.append({"snr": s, "dataset": x, "label_id": int(y), "n": int(len(g)), "dung": int((g.pred == y).sum())})
    return pd.DataFrame(rows), pd.DataFrame(cls)


def _ms(x: pd.Series) -> str:
    x = x.dropna()
    return f"{x.mean():.3f} +- {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "-")


def summarize_groups(R: pd.DataFrame) -> pd.DataFrame:
    """Chi so chinh moi nhom: TB 4 muc SNR chinh trong tung vong, roi TB +- SD qua cac vong."""
    out = []
    for gname, gd in R.groupby("group", sort=False):
        per = gd[gd.snr.isin(SNR_CHINH)].groupby("round")
        n_snr = per["snr"].nunique()
        v = per["acc_deu"].mean()
        out.append({"group": gname, "n_vong": int(len(v)), "du_4_snr": bool((n_snr == len(SNR_CHINH)).all()),
                    "chinh_tb": float(v.mean()), "chinh_sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                    "tung_vong": {int(k): round(float(x), 4) for k, x in v.items()},
                    "gop_tb": float(per["acc_gop"].mean().mean()),
                    "dat_moc": bool(len(v) == 5 and (n_snr == len(SNR_CHINH)).all() and v.mean() >= MOC)})
    return pd.DataFrame(out)


def to_markdown(R: pd.DataFrame, C: pd.DataFrame, S: pd.DataFrame, noise: str) -> str:
    out = [f"# Chi so theo ban ghi (moc {MOC:.0%}), nhieu test: {noise}", "",
           f"Ban ghi = {REC} cua so lien tiep (~1,96 s), quyet dinh = argmax tong log-xac suat. "
           "Chi so chinh = accuracy ban ghi, trung binh deu cac bo trong fold test (vong 2 khong co MFPT), "
           "TB 4 muc sach/10/5/0 dB trong tung vong, roi TB +- SD qua 5 vong.", "",
           "## Chi so chinh", "", "| Nhom | So vong | Deu bo, sach..0 dB | Tung vong | Gop moi ban ghi, sach..0 dB | Moc 75% |",
           "|---|---|---|---|---|---|"]
    for _, s in S.iterrows():
        tv = " / ".join(f"{x:.3f}" for x in s.tung_vong.values())
        sd = f" +- {s.chinh_sd:.3f}" if pd.notna(s.chinh_sd) else ""
        flag = "DAT" if s.dat_moc else ("CHUA DAT" if s.n_vong == 5 and s.du_4_snr else "chua du 5 vong / 4 muc SNR")
        out.append(f"| {s.group} | {s.n_vong} | {s.chinh_tb:.3f}{sd} | {tv} | {s.gop_tb:.3f} | {flag} |")
    names = {"acc_deu": "Accuracy ban ghi, deu bo (CHINH)", "acc_gop": "Accuracy ban ghi, gop",
             "f1_deu": "Macro-F1 ban ghi, deu bo", "f1_gop": "Macro-F1 ban ghi, gop",
             "acc_deu_cuaso": "Doi chieu: accuracy theo CUA SO, deu bo (khong gop)",
             "acc_deu_tbsoftmax": "Do nhay: accuracy ban ghi deu bo, gop bang TB softmax"}
    for c, title in names.items():
        out += ["", f"## {title} (TB 5 vong +- SD)", "",
                "| Nhom | " + " | ".join(SNR_ORDER) + " | TB sach..0 dB | TB 6 SNR |", "|---|" + "---|" * (len(SNR_ORDER) + 2)]
        for g, gd in R.groupby("group", sort=False):
            cells = [_ms(gd[gd.snr == s][c]) for s in SNR_ORDER]
            cells.append(_ms(gd[gd.snr.isin(SNR_CHINH)].groupby("round")[c].mean()))
            cells.append(_ms(gd.groupby("round")[c].mean()))
            out.append(f"| {g} | " + " | ".join(cells) + " |")
    out += ["", "## Accuracy ban ghi theo bo (TB sach..0 dB, TB cac vong co bo do)", "",
            "| Nhom | " + " | ".join(DS) + " |", "|---|" + "---|" * len(DS)]
    for g, gd in R.groupby("group", sort=False):
        gm = gd[gd.snr.isin(SNR_CHINH)].groupby("round")[[f"acc_{x}" for x in DS]].mean()
        vals = [gm[f"acc_{x}"].mean() for x in DS]
        out.append(f"| {g} | " + " | ".join("-" if pd.isna(v) else f"{v:.3f}" for v in vals) + " |")
    out += ["", "## Ty le dung theo bo x lop (gop cac vong, sach..0 dB)", "",
            "| Nhom | Bo | " + " | ".join(LOP) + " |", "|---|---|" + "---|" * len(LOP)]
    Cc = C[C.snr.isin(SNR_CHINH)].groupby(["group", "dataset", "label_id"])[["n", "dung"]].sum()
    for g in R["group"].unique():
        for x in DS:
            cells = []
            for k in range(len(LOP)):
                key = (g, x, k)
                cells.append(f"{Cc.loc[key, 'dung'] / Cc.loc[key, 'n']:.2f}" if key in Cc.index else "-")
            out.append(f"| {g} | {x} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--groups", default=None, help="mac dinh: cac nhom v5, v6, v7 co lan chay trong --runs")
    ap.add_argument("--noise", default="env", choices=["env", "white", "noise15"],
                    help="env = preds_test.csv.gz (chinh thuc giao thuc 1); white = preds_test_white.csv.gz (bang phu); "
                         "noise15 = preds_test_p2.csv.gz (giao thuc 2, v8)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    fname, suf, noise_name = NOISE_FILE[a.noise]
    if a.groups is None:
        cand = V5_GROUPS + V6_GROUPS + V7_GROUPS + (V8_GROUPS if a.noise == "noise15" else [])
        a.groups = ",".join(g for g in cand if any((d / fname).is_file() for d in runs.glob(f"{g}_r[0-4]")))
    if not a.groups:
        raise SystemExit(f"khong tim thay nhom v5/v6/v7 nao trong {runs}; dung --groups")
    allr, allc = [], []
    for gname in a.groups.split(","):
        dirs = [d for d in sorted(runs.glob(f"{gname}_r[0-4]")) if (d / fname).is_file() and standard(d)]
        if len(dirs) != 5:
            print(f"[canh bao] {gname}: {len(dirs)}/5 vong co {fname}")
        for d in dirs:
            t, c = run_tables(pd.read_csv(d / fname, dtype={"snr": str}))
            for x in (t, c):
                x["group"], x["round"] = gname, int(d.name[-1])
            allr.append(t); allc.append(c)
    if not allr:
        raise SystemExit(f"khong tim thay run nao co {fname} trong {runs}")
    R, C = pd.concat(allr, ignore_index=True), pd.concat(allc, ignore_index=True)
    S = summarize_groups(R)
    R.to_csv(runs / f"chi_so_ban_ghi{suf}.csv", index=False)
    md = to_markdown(R, C, S, noise_name)
    print(md)
    (runs / f"chi_so_ban_ghi{suf}.md").write_text(md + "\n", encoding="utf-8")
    return R, S


if __name__ == "__main__":
    main()
