"""ablation_tf.py - tong hop ablation bieu dien tin hieu (ke hoach 22/12/2026). CHI DOC, khong ghi file khoa nao.

Cau hoi: giu nguyen cong thuc v8 (ResNet18, 5 vong, giao thuc 2 = nhieu test Noise15), chi doi buoc cua so -> anh:
  T0 morl (= ResNet18 v8 da khoa, khong chay lai) | T1 mexh | T2 cmor1.5-1.0 (do lon) | T3 stft | T4 cnn1d (tuy chon)
thi ket qua doi bao nhieu? Day la thi nghiem SAU HUST, CHI BAO CAO: khong thay he cuoi (v8 + P3), khong cham HUST.

Luat bao cao (chot truoc khi chay):
  - Chi so: Chi so 1 (macro-F1 cua so, TB 6 SNR, TB 5 vong), acc ban ghi deu bo (sach..0 dB), acc ban ghi gop chung,
    macro-F1 0/-5/-10 dB, recall ball (TB 6 SNR).
  - KTC 95% bootstrap GHEP CAP theo vong bi (rut co hoan lai trong tung tang (vong, bo), B = 2000, seed 2026) cho Tk - T0.
  - |Delta| < .01 hoac KTC chua 0 -> "tuong duong"; nguoc lai ghi "tot hon" / "kem hon". Moi bien the deu duoc bao cao.

Chay (trong code\\, base env):
  python ablation_tf.py --runs result                     # -> result\\ablation_tf\\ablation_tf.md + .csv
  python ablation_tf.py --runs result --bien-the mexh,cmor,stft,cnn1d

Kiem tra truoc khi tinh: du 5 vong cho moi nhom, cau hinh dung (recipe v8, seed 2026, cung ban chia nhieu, cung bieu dien
nhu ten nhom), va moi nhom cham DUNG cung cac cua so test (cung uid, nhan) o tung vong va SNR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import chi_so_ban_ghi as BG
import engine

LOW = ("0", "-5", "-10")
SNR_ALL = ("clean", "10", "5", "0", "-5", "-10")
TOL = 0.01
NAMES = {"morl": "T0 CWT morl (v8 da khoa)", "mexh": "T1 CWT mexh", "cmor": "T2 CWT cmor1.5-1.0", "stft": "T3 STFT",
         "cnn1d": "T4 CNN 1D"}


def group_name(backbone: str, tf: str) -> str:
    if tf == "cnn1d":
        return "cnn1d_cbam0_pre0_bal0_hyb1_v8"
    return f"{backbone}_cbam1_pre1_bal0_hyb1_v8" + ("" if tf == "morl" else f"_tf-{tf}")


def find_rounds(runs: Path, group: str) -> dict[int, Path]:
    out = {}
    for r in range(5):
        d = runs / f"{group}_r{r}"
        if (d / "preds_test_p2.csv.gz").is_file() and (d / "metrics_test_p2.json").is_file() and (d / "config.json").is_file():
            out[r] = d
    return out


def load_group(tf: str, rounds: dict[int, Path]) -> pd.DataFrame:
    """Doc preds_test_p2 cua 5 vong, kiem tra config. -> bang cua so: round, uid, snr, dataset, group(vong bi), label_id, pred."""
    parts, shas = [], set()
    for r, d in sorted(rounds.items()):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        want = "morl" if tf == "cnn1d" else tf
        if c.get("recipe") != "v8" or int(c.get("round", -9)) != r or c.get("seed") != 2026 or c.get("trial"):
            raise SystemExit(f"{d.name}: khong phai lan chay v8 chinh thuc vong {r} seed 2026 (recipe {c.get('recipe')}, seed {c.get('seed')})")
        if c.get("bieu_dien", "morl") != want:
            raise SystemExit(f"{d.name}: config bieu_dien = {c.get('bieu_dien', 'morl')}, ten nhom noi {want}")
        shas.add(c.get("noise_split_sha256"))
        p = pd.read_csv(d / "preds_test_p2.csv.gz", dtype={"snr": str})
        met = json.loads((d / "metrics_test_p2.json").read_text(encoding="utf-8"))
        f1 = np.mean([engine.macro_f1(g.label_id.values, g.pred.values) for _, g in p.groupby("snr", sort=False)])
        if abs(f1 - met["macro_f1_mean_snr"]) > 1e-9:
            raise SystemExit(f"{d.name}: preds_test_p2 khong khop metrics_test_p2.json ({f1:.6f} vs {met['macro_f1_mean_snr']:.6f})")
        p["round"] = r
        parts.append(p[["round", "uid", "snr", "dataset", "group", "label_id", "pred"] + [x for x in BG.PC if x in p.columns]])
    if len(shas) != 1:
        raise SystemExit(f"nhom {tf}: cac vong dung ban chia nhieu khac nhau {shas}")
    out = pd.concat(parts, ignore_index=True)
    out.attrs["noise_sha"] = shas.pop()
    return out


def bearing_index(base: pd.DataFrame) -> pd.DataFrame:
    """Bang vong bi: vong_bi, round, dataset (moi vong bi o dung 1 vong test)."""
    B = base.drop_duplicates("group")[["group", "round", "dataset"]].rename(columns={"group": "vong_bi"})
    rr = base.groupby("group")["round"].nunique()
    if (rr > 1).any():
        raise SystemExit(f"vong bi nam o nhieu vong test: {list(rr[rr > 1].index)[:5]}")
    return B.sort_values(["round", "dataset", "vong_bi"]).reset_index(drop=True)


def window_counts(d: pd.DataFrame, B: pd.DataFrame) -> np.ndarray:
    """[K, 6 SNR, 16] so cua so theo (vong bi, SNR, o ma tran nham that*4+du doan)."""
    kid = pd.Series(np.arange(len(B)), index=B.vong_bi.values)
    sid = {s: i for i, s in enumerate(SNR_ALL)}
    C = np.zeros((len(B), len(SNR_ALL), 16))
    np.add.at(C, (d.group.map(kid).values, d.snr.map(sid).values, (d.label_id.values * 4 + d.pred.values).astype(int)), 1)
    return C


def record_counts(rec: pd.DataFrame, B: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Ban ghi sach..0 dB -> (n [K, 4 SNR], dung [K, 4 SNR])."""
    kid = pd.Series(np.arange(len(B)), index=B.vong_bi.values)
    sid = {s: i for i, s in enumerate(BG.SNR_CHINH)}
    rec = rec[rec.snr.isin(BG.SNR_CHINH)]
    n, a = np.zeros((len(B), 4)), np.zeros((len(B), 4))
    ki, si = rec.vong_bi.map(kid).values, rec.snr.map(sid).values
    np.add.at(n, (ki, si), 1)
    np.add.at(a, (ki, si), (rec.pred.values == rec.label_id.values).astype(float))
    return n, a


def _f1_recall(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cm [..., 16] -> (macro-F1 [...], recall ball [...]); lop vang mat -> F1 = 0 (nhu engine.macro_f1)."""
    m = cm.reshape(cm.shape[:-1] + (4, 4))
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    den = m.sum(-2) + m.sum(-1)
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(-1)
    nb = m[..., 3, :].sum(-1)
    rb = np.divide(m[..., 3, 3], nb, out=np.zeros_like(nb), where=nb > 0)
    return f1, rb


def metrics(W: np.ndarray, B: pd.DataFrame, C: np.ndarray, n: np.ndarray, a: np.ndarray) -> dict[str, np.ndarray]:
    """W [nb, K] trong so vong bi -> moi chi so [nb] (TB vong). W = 1 -> uoc luong diem (= cach tinh chinh thuc)."""
    low = [SNR_ALL.index(s) for s in LOW]
    c1, lo, ball, deu, gop = [], [], [], [], []
    for r in sorted(B["round"].unique()):
        ir = np.where(B["round"].values == r)[0]
        cm = np.einsum("bk,ksc->bsc", W[:, ir], C[ir])                  # [nb, 6, 16]
        f1, rb = _f1_recall(cm)
        c1.append(f1.mean(1)); lo.append(f1[:, low].mean(1)); ball.append(rb.mean(1))
        accs = []
        for ds in sorted(set(B.dataset.values[ir])):
            k = ir[B.dataset.values[ir] == ds]
            accs.append((W[:, k] @ a[k]) / (W[:, k] @ n[k]))             # [nb, 4]
        deu.append(np.mean(accs, 0).mean(1))
        gop.append(((W[:, ir] @ a[ir]) / (W[:, ir] @ n[ir])).mean(1))
    return {"chi_so_1": np.mean(c1, 0), "ban_ghi_deu_bo": np.mean(deu, 0), "ban_ghi_gop": np.mean(gop, 0),
            "f1_snr_thap": np.mean(lo, 0), "recall_ball": np.mean(ball, 0)}


def draw_weights(B: pd.DataFrame, nboot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = np.zeros((nboot, len(B)))
    for _, ix in B.groupby(["round", "dataset"]).indices.items():
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=nboot)
    return W


def verdict(d: float, lo: float, hi: float) -> str:
    if abs(d) < TOL or lo <= 0 <= hi:
        return "tuong duong"
    return "tot hon" if d > 0 else "kem hon"


def analyse(data: dict[str, pd.DataFrame], nboot: int = 2000, seed: int = 2026) -> tuple[pd.DataFrame, dict]:
    """data: {tf: bang cua so}; 'morl' bat buoc. -> (bang ket qua, thong tin)."""
    base = data["morl"]
    key = ["round", "snr", "uid"]
    ref = base.sort_values(key)[key + ["label_id"]].reset_index(drop=True)
    for tf, d in data.items():
        x = d.sort_values(key)[key + ["label_id"]].reset_index(drop=True)
        if not ref.equals(x):
            raise SystemExit(f"nhom {tf}: cua so test (uid/SNR/nhan) khac T0 -> khong ghep cap duoc")
        if d.attrs.get("noise_sha") != base.attrs.get("noise_sha"):
            raise SystemExit(f"nhom {tf}: ban chia nhieu khac T0")
    B = bearing_index(base)
    W = draw_weights(B, nboot, seed)
    one = np.ones((1, len(B)))
    pt, bs = {}, {}
    for tf, d in data.items():
        rec = pd.concat([BG.records(g).assign(round=r) for r, g in d.groupby("round")], ignore_index=True)
        rec["vong_bi"] = rec["file"].map(d.assign(file=d.uid.str.rsplit("/", n=1).str[0]).drop_duplicates("file")
                                         .set_index("file")["group"])
        if rec.vong_bi.isna().any():
            raise SystemExit(f"nhom {tf}: ban ghi khong gan duoc vong bi")
        C = window_counts(d, B)
        n, a = record_counts(rec, B)
        pt[tf] = {k: float(v[0]) for k, v in metrics(one, B, C, n, a).items()}
        bs[tf] = metrics(W, B, C, n, a)
    rows = []
    for tf in data:
        for k, v in pt[tf].items():
            row = {"bien_the": tf, "ten": NAMES.get(tf, tf), "chi_so": k, "uoc_luong": v}
            if tf != "morl":
                dist = bs[tf][k] - bs["morl"][k]
                dlt = v - pt["morl"][k]
                lo, hi = np.percentile(dist, [2.5, 97.5])
                row.update({"delta_vs_T0": dlt, "ci_thap": float(lo), "ci_cao": float(hi),
                            "p_delta_le_0": float((dist <= 0).mean()), "ket_luan": verdict(dlt, lo, hi)})
            rows.append(row)
    info = {"n_vong_bi": int(len(B)), "nboot": nboot, "seed": seed, "noise_split_sha256": base.attrs.get("noise_sha"),
            "tang": {f"{k[0]}|{k[1]}": int(v) for k, v in B.groupby(["round", "dataset"]).size().items()}}
    return pd.DataFrame(rows), info


def to_markdown(T: pd.DataFrame, info: dict, missing: list[str]) -> str:
    lab = {"chi_so_1": "Chi so 1", "ban_ghi_deu_bo": "Ban ghi deu bo (sach..0 dB)", "ban_ghi_gop": "Ban ghi gop chung",
           "f1_snr_thap": "Macro-F1 0/-5/-10 dB", "recall_ball": "Recall ball"}
    out = ["# Ablation bieu dien tin hieu (sau HUST, chi bao cao)", "",
           f"ResNet18, cong thuc v8, 5 vong, giao thuc 2 (Noise15). Bootstrap ghep cap theo vong bi: {info['n_vong_bi']} vong bi, "
           f"B = {info['nboot']}, seed {info['seed']}, tang (vong, bo). Ban chia nhieu {str(info['noise_split_sha256'])[:16]}...", "",
           f"Luat: |Delta| < {TOL} hoac KTC 95% chua 0 -> tuong duong. Khong thay he cuoi, khong cham HUST.", ""]
    if missing:
        out += [f"Chua du 5 vong (bo qua): {', '.join(missing)}", ""]
    out += ["| Chi so | Bien the | Uoc luong | Delta so voi T0 | KTC 95% | P(Delta <= 0) | Ket luan |", "|---|---|---|---|---|---|---|"]
    for k in lab:
        for _, r in T[T.chi_so == k].iterrows():
            if r.bien_the == "morl":
                out.append(f"| {lab[k]} | {r.ten} | {r.uoc_luong:.4f} | - | - | - | moc |")
            else:
                out.append(f"| {lab[k]} | {r.ten} | {r.uoc_luong:.4f} | {r.delta_vs_T0:+.4f} | [{r.ci_thap:+.4f}, {r.ci_cao:+.4f}] | "
                           f"{r.p_delta_le_0:.3f} | {r.ket_luan} |")
    return "\n".join(out)


def main(argv=None) -> tuple[pd.DataFrame, dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="result", help="thu muc chua cac run (chi doc)")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--bien-the", default="mexh,cmor,stft", help="cac bien the so voi T0 morl (them cnn1d neu da chay)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=None, help="mac dinh <runs>/ablation_tf")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    data, missing = {}, []
    for tf in ["morl"] + [t for t in a.bien_the.split(",") if t and t != "morl"]:
        if tf not in NAMES:
            raise SystemExit(f"bien the la: {tf} (chon {list(NAMES)})")
        g = group_name(a.backbone, tf)
        rounds = find_rounds(runs, g)
        if len(rounds) < 5:
            if tf == "morl":
                raise SystemExit(f"thieu moc T0 {g}: tim thay {len(rounds)}/5 vong co preds_test_p2.csv.gz")
            missing.append(f"{g} ({len(rounds)}/5)")
            continue
        data[tf] = load_group(tf, rounds)
        print(f"  {NAMES[tf]}: {g} du 5 vong, {len(data[tf]):,} dong du doan", flush=True)
    if len(data) < 2:
        raise SystemExit("chua co bien the nao du 5 vong de so voi T0")
    T, info = analyse(data, a.nboot, a.seed)
    out = Path(a.out) if a.out else runs / "ablation_tf"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "ablation_tf.csv", index=False)
    md = to_markdown(T, info, missing)
    (out / "ablation_tf.md").write_text(md + "\n", encoding="utf-8")
    (out / "ablation_tf_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    return T, info


if __name__ == "__main__":
    main()
