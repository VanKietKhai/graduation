"""trich_so_bao_ve.py - GOM CAC SO CON THIEU cho ban tong hop bao ve (CHI DOC, khong train, khong cham lai, khong ghi vao thu muc run).

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  cd C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\code
  python trich_so_bao_ve.py --runs result

Doc cac file da co trong --runs (ket qua da khoa) va ghi MOT thu muc moi <runs>/so_bao_ve/ :
  so_bao_ve.md   bang tong hop (gui file nay la du)
  *.csv          so lieu chi tiet tung bang
Cac muc (thieu file nao thi ghi [THIEU FILE ...] va lam tiep muc khac):
  A. File khoa: selection_v8.json, bien_the_v8.json, P3_KHOA.json, noise_split.json, HUST_DA_CHAM.lock (noi dung + SHA256).
  B. Moi lan chay v8 (3 mo hinh x 5 vong): so cua so / vong bi train-val-test theo lop, so tham so, GPU, torch,
     epoch chon, thoi gian train + val moi epoch (history.csv).
  C. CNN v8 theo CUA SO (preds_test_p2.csv.gz, gop 5 vong): precision / recall / F1 tung lop, macro-F1, weighted-F1,
     ma tran nham, theo tung SNR.
  D. CNN v8 theo BAN GHI 22 cua so (cung dinh nghia chi_so_ban_ghi.py): per-class, weighted-F1, ma tran nham.
  E. v8 + P3 theo BAN GHI (result/p3_p2_v8): theo SNR, theo bo, theo vong, per-class, weighted-F1, ma tran nham.
  F. HUST (result/p3_hust/p3_hust_ket_qua.csv + result/hust/<nhom>/preds_hust_p2.csv.gz): recall tung lop, ma tran nham.
  G. Bien the P3 da chot tung vong (result/p3_pilot/pre_registration_p3.json, p3_vong.json).
  H. Gamma cua GatedCBAM va do lon trong so lop cuoi theo nhanh (anh / 53 dac trung) trong 15 best.pt.
  I. Do tre suy luan tren CPU may nay (float32): 1 ban ghi = 22 cua so (CWT + 53 dac trung + CNN), 3 mo hinh.
Chi numpy + pandas + torch (khong sklearn).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import engine

engine.add_pipeline_path(None)

LOP = ["normal", "outer", "inner", "ball"]
PC = ["p_normal", "p_outer", "p_inner", "p_ball"]
SNR_ORDER = ["clean", "10", "5", "0", "-5", "-10"]
SNR_CHINH = ["clean", "10", "5", "0"]
BB = ("resnet18", "efficientnet_b0", "convnext_tiny")
V8 = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in BB]
REC = 22
MD: list[str] = []


def out(s: str = "") -> None:
    print(s, flush=True)
    MD.append(s)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def table(df: pd.DataFrame, nd: int = 3) -> None:
    if df is None or not len(df):
        out("(trong)")
        return
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    out("| " + " | ".join(map(str, d.columns)) + " |")
    out("|" + "---|" * len(d.columns))
    for _, r in d.iterrows():
        out("| " + " | ".join(map(str, r.values)) + " |")
    out()


def confusion(y, p, k: int = 4) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(p, int)), 1)
    return cm


def per_class(y, p) -> tuple[pd.DataFrame, dict]:
    """Bang precision / recall / F1 / support tung lop + macro-F1, weighted-F1, accuracy (giong sklearn, zero_division=0)."""
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    pred_n, true_n = cm.sum(0).astype(float), cm.sum(1).astype(float)
    prec = np.divide(tp, pred_n, out=np.zeros(4), where=pred_n > 0)
    rec = np.divide(tp, true_n, out=np.zeros(4), where=true_n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0)
    t = pd.DataFrame({"lop": LOP, "precision": prec, "recall": rec, "f1": f1, "support": true_n.astype(int)})
    tong = {"accuracy": float(tp.sum() / max(1, cm.sum())), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * true_n).sum() / max(1, true_n.sum())), "n": int(cm.sum())}
    return t, tong


def cm_table(y, p) -> pd.DataFrame:
    cm = confusion(y, p)
    d = pd.DataFrame(cm, columns=[f"du_doan_{l}" for l in LOP])
    d.insert(0, "that", LOP)
    return d


def records(d: pd.DataFrame) -> pd.DataFrame:
    """preds (1 dong/cua so) -> 1 dong/ban ghi 22 cua so, quyet dinh = argmax tong log p (giong chi_so_ban_ghi.records)."""
    d = d.copy()
    d["file"] = d["uid"].str.rsplit("/", n=1).str[0]
    d["k"] = d["uid"].str.rsplit("/", n=1).str[1].astype(int)
    d["j"] = d["k"] // REC
    g0 = d.groupby(["snr", "file", "j"])["k"]
    d = d[(g0.transform("size") == REC) & (g0.transform("nunique") == REC)]
    L = np.log(np.clip(d[PC].to_numpy(float), 1e-6, None))
    d = d.assign(l0=L[:, 0], l1=L[:, 1], l2=L[:, 2], l3=L[:, 3])
    g = d.groupby(["snr", "file", "j"], sort=False)
    r = pd.DataFrame({"dataset": g["dataset"].first(), "label_id": g["label_id"].first()})
    r["pred"] = g[["l0", "l1", "l2", "l3"]].sum().to_numpy().argmax(1)
    return r.reset_index()


def section(name: str, fn, *a) -> None:
    out(f"## {name}")
    out()
    try:
        fn(*a)
    except Exception as e:                       # 1 muc loi khong lam hong cac muc khac
        out(f"[LOI MUC NAY] {type(e).__name__}: {e}")
        out("```")
        out(traceback.format_exc().strip())
        out("```")
    out()


# ---------------------------------------------------------------- A
def muc_a(runs: Path) -> None:
    files = [runs / "selection_v8.json", runs / "bien_the_v8.json", runs / "p3_pilot" / "P3_KHOA.json",
             runs / "HUST_DA_CHAM.lock", runs / "p3_hust" / "P3_HUST_DA_CHAM.lock", runs / "selection_v9.json"]
    files += sorted(runs.parent.glob("noise_v8/noise_split.json")) + sorted(Path("noise_v8").glob("noise_split.json"))
    for f in dict.fromkeys(files):
        if not f.is_file():
            out(f"- [THIEU FILE] `{f}`")
            continue
        out(f"- `{f}` SHA256 `{sha(f)}`")
        if f.name == "noise_split.json":
            sp = json.loads(f.read_text(encoding="utf-8"))
            out("  - so file: " + ", ".join(f"{k} {len(sp[k])}" for k in ("train", "val", "test", "loai") if k in sp))
            continue
        txt = f.read_text(encoding="utf-8")
        out("```json")
        out(txt if len(txt) < 6000 else txt[:6000] + "\n... (cat bot)")
        out("```")


# ---------------------------------------------------------------- B
def muc_b(runs: Path) -> None:
    rows, cls = [], []
    for g in V8:
        for r in range(5):
            d = runs / f"{g}_r{r}"
            if not (d / "config.json").is_file():
                out(f"- [THIEU FILE] `{d / 'config.json'}`")
                continue
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            row = {"nhom": g.split("_cbam")[0], "vong": r, "tham_so": c.get("params"), "gpu": c.get("device"),
                   "torch": c.get("torch"), "seed": c.get("seed")}
            for s in ("train", "val", "test"):
                st = c.get(s) or {}
                row[f"{s}_cua_so"] = st.get("windows")
                for l in LOP:
                    cls.append({"nhom": row["nhom"], "vong": r, "tap": s, "lop": l,
                                "cua_so": (st.get("windows_per_class") or {}).get(l, 0),
                                "vong_bi": (st.get("bearings_per_class") or {}).get(l, 0)})
            row["val_day_du"] = c.get("val_full_windows")
            h = d / "history.csv"
            if h.is_file():
                hd = pd.read_csv(h)
                row["so_epoch"] = len(hd)
                for k in ("t_train_s", "t_val_s"):
                    if k in hd:
                        row[k + "_tb"] = float(hd[k].mean())
                row["tong_gio"] = float(hd[[k for k in ("t_train_s", "t_val_s") if k in hd]].sum().sum() / 3600)
            if (d / "best.pt").is_file():
                import torch
                ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
                row["epoch_chon"] = ck.get("epoch")
            rows.append(row)
    R = pd.DataFrame(rows)
    table(R)
    R.to_csv(OUT / "B_lan_chay_v8.csv", index=False)
    C = pd.DataFrame(cls)
    C.to_csv(OUT / "B_so_cua_so_theo_lop.csv", index=False)
    if len(C):
        out("So cua so / so vong bi theo lop (ResNet18; 3 mo hinh cung cach chia):")
        out()
        c0 = C[C.nhom == C.nhom.iloc[0]]
        p = c0.assign(o=c0.cua_so.astype(str) + " (" + c0.vong_bi.astype(str) + ")").pivot_table(
            index=["vong", "tap"], columns="lop", values="o", aggfunc="first")[LOP].reset_index()
        table(p)


def load_preds(runs: Path, g: str, name: str) -> pd.DataFrame | None:
    parts = []
    for r in range(5):
        f = runs / f"{g}_r{r}" / name
        if not f.is_file():
            out(f"- [THIEU FILE] `{f}`")
            continue
        parts.append(pd.read_csv(f, dtype={"snr": str}).assign(round=r))
    return pd.concat(parts, ignore_index=True) if parts else None


# ---------------------------------------------------------------- C, D
def muc_cd(runs: Path) -> None:
    tong_rows, snr_rows = [], []
    for g in V8:
        d = load_preds(runs, g, "preds_test_p2.csv.gz")
        if d is None:
            continue
        bb = g.split("_cbam")[0]
        for muc, D in (("cua_so", d), ("ban_ghi", None)):
            if muc == "ban_ghi":
                D = pd.concat([records(x).assign(round=r) for r, x in d.groupby("round")], ignore_index=True)
                y, p = D.label_id.values, D.pred.values
            else:
                y, p = D.label_id.values, D.pred.values
            for tap, sel in (("6 SNR", np.ones(len(D), bool)), ("sach..0 dB", D.snr.isin(SNR_CHINH).values)):
                t, s = per_class(y[sel], p[sel])
                tong_rows.append({"nhom": bb, "muc": muc, "snr": tap, **s,
                                  **{f"P_{l}": v for l, v in zip(LOP, t.precision)},
                                  **{f"R_{l}": v for l, v in zip(LOP, t.recall)},
                                  **{f"F1_{l}": v for l, v in zip(LOP, t.f1)}})
            for snr in SNR_ORDER:
                m = (D.snr == snr).values
                if m.any():
                    t, s = per_class(y[m], p[m])
                    snr_rows.append({"nhom": bb, "muc": muc, "snr": snr, **s,
                                     **{f"R_{l}": v for l, v in zip(LOP, t.recall)}})
            out(f"### {bb} - {muc} - ma tran nham (gop 5 vong, 6 SNR)")
            out()
            table(cm_table(y, p))
    T = pd.DataFrame(tong_rows)
    S = pd.DataFrame(snr_rows)
    T.to_csv(OUT / "CD_per_class.csv", index=False)
    S.to_csv(OUT / "CD_theo_snr.csv", index=False)
    out("### Tong hop per-class (gop 5 vong; macro-F1 o day la gop chung, KHAC Chi so 1 = TB tung SNR roi TB 5 vong)")
    out()
    table(T)
    out("### Theo SNR")
    out()
    table(S)


# ---------------------------------------------------------------- E
def muc_e(runs: Path) -> None:
    base = runs / "p3_p2_v8"
    f = base / "p3_p2_ket_qua.csv"
    if f.is_file():
        K = pd.read_csv(f, dtype={"snr": str})
        K = K[K.group.isin(V8)]
        K.to_csv(OUT / "E_p3_p2_ket_qua_v8.csv", index=False)
        cols = [c for c in K.columns if c.endswith("_deu") or c.endswith("_gop")]
        out("### v8 / P3 / v8+P3 theo SNR (TB 5 vong; _deu = deu bo, _gop = gop chung)")
        out()
        table(K.groupby(["group", "snr"], sort=False)[cols].mean().reset_index().assign(
            group=lambda x: x.group.str.split("_cbam").str[0]))
        ds = [c for c in K.columns if c.startswith("gop_") and c not in ("gop_deu", "gop_gop")]
        out("### v8+P3 theo bo (TB 5 vong, sach..0 dB)")
        out()
        k4 = K[K.snr.isin(SNR_CHINH)]
        table(k4.groupby("group")[ds + [c.replace("gop_", "cnn_") for c in ds if c.replace("gop_", "cnn_") in K]].mean()
              .reset_index().assign(group=lambda x: x.group.str.split("_cbam").str[0]))
        out("### v8+P3 theo vong (deu bo, sach..0 dB)")
        out()
        table(k4.groupby(["group", "round"])[["cnn_deu", "p3_deu", "gop_deu"]].mean().reset_index()
              .assign(group=lambda x: x.group.str.split("_cbam").str[0]))
    else:
        out(f"- [THIEU FILE] `{f}`")
    f = base / "p3_p2_ban_ghi_test.csv.gz"
    if not f.is_file():
        out(f"- [THIEU FILE] `{f}`")
        return
    B = pd.read_csv(f, dtype={"snr": str})
    B = B[B.group.isin(V8) & B.snr.isin(SNR_CHINH)]
    rows = []
    for g, b in B.groupby("group", sort=False):
        for c in ("cnn", "p3", "gop"):
            t, s = per_class(b.label_id.values, b[c].values)
            rows.append({"nhom": g.split("_cbam")[0], "nhanh": c, **s,
                         **{f"P_{l}": v for l, v in zip(LOP, t.precision)},
                         **{f"R_{l}": v for l, v in zip(LOP, t.recall)},
                         **{f"F1_{l}": v for l, v in zip(LOP, t.f1)}})
        out(f"### {g.split('_cbam')[0]} + P3 - ma tran nham ban ghi (gop 5 vong, sach..0 dB)")
        out()
        table(cm_table(b.label_id.values, b["gop"].values))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "E_per_class_ban_ghi.csv", index=False)
    out("### Per-class theo ban ghi, sach..0 dB, gop chung moi bo (cnn / p3 / gop = v8+P3)")
    out()
    table(T)


# ---------------------------------------------------------------- F
def muc_f(runs: Path) -> None:
    f = runs / "p3_hust" / "p3_hust_ket_qua.csv"
    if f.is_file():
        K = pd.read_csv(f, dtype={"snr": str})
        K.to_csv(OUT / "F_p3_hust_ket_qua.csv", index=False)
        cols = [c for c in K.columns if any(c.startswith(x) for x in ("cnn_", "gopa_", "p3a_", "p3b_", "luat_"))
                and ("_acc" in c or "_recall_" in c or c.endswith("_f1"))]
        out("### HUST theo ban ghi, TB sach..0 dB")
        out()
        k4 = K[K.snr.isin(SNR_CHINH)]
        table(k4.groupby("group", sort=False)[cols].mean().T.reset_index().rename(columns={"index": "chi_so"}))
    else:
        out(f"- [THIEU FILE] `{f}`")
    for g in V8:
        f = runs / "hust" / g / "preds_hust_p2.csv.gz"
        if not f.is_file():
            out(f"- [THIEU FILE] `{f}`")
            continue
        d = pd.read_csv(f, dtype={"snr": str})
        out(f"### HUST {g.split('_cbam')[0]} CNN theo cua so (6 SNR; nhieu vong thi TB xac suat da co san trong file)")
        out()
        t, s = per_class(d.label_id.values, d[PC].to_numpy(float).argmax(1))
        out(f"accuracy {s['accuracy']:.3f} | macro-F1 {s['macro_f1']:.3f} | weighted-F1 {s['weighted_f1']:.3f} | n {s['n']}")
        out()
        table(t)
        table(cm_table(d.label_id.values, d[PC].to_numpy(float).argmax(1)))


# ---------------------------------------------------------------- G
def muc_g(runs: Path) -> None:
    for name in ("pre_registration_p3.json", "p3_vong.json"):
        f = runs / "p3_pilot" / name
        if not f.is_file():
            out(f"- [THIEU FILE] `{f}`")
            continue
        txt = f.read_text(encoding="utf-8")
        out(f"`{f}`:")
        out("```json")
        out(txt if len(txt) < 8000 else txt[:8000] + "\n... (cat bot)")
        out("```")


# ---------------------------------------------------------------- H
def muc_h(runs: Path) -> None:
    import torch
    rows = []
    for g in V8:
        for r in range(5):
            f = runs / f"{g}_r{r}" / "best.pt"
            if not f.is_file():
                out(f"- [THIEU FILE] `{f}`")
                continue
            sd = torch.load(f, map_location="cpu", weights_only=False)["model"]
            gam = [float(v) for k, v in sd.items() if k.endswith(".gamma")]
            w = sd["fc.weight"].float()
            n_feat = sd["feat_branch.0.weight"].shape[0] if "feat_branch.0.weight" in sd else 0
            n_img = w.shape[1] - n_feat
            rows.append({"nhom": g.split("_cbam")[0], "vong": r, "gamma_cbam_tang_3": gam[0] if gam else np.nan,
                         "gamma_cbam_tang_4": gam[1] if len(gam) > 1 else np.nan,
                         "norm_fc_anh": float(w[:, :n_img].norm()), "norm_fc_dac_trung": float(w[:, n_img:].norm()),
                         "so_chieu_anh": n_img, "so_chieu_dac_trung": n_feat})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "H_gamma_cbam.csv", index=False)
    out("gamma = 0 nghia la CBAM bi tat hoan toan (y = x); |gamma| lon = mang dung CBAM.")
    out()
    table(R, 4)


# ---------------------------------------------------------------- I
def muc_i(runs: Path, reps: int) -> None:
    import torch
    from cwt_core import MorletCWT, windows_to_images
    from models import build_model
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")
    cwt = MorletCWT(device=dev)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((REC, 2048)).astype(np.float32)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    xt = torch.as_tensor(x)
    rpm = torch.full((REC,), 1500.0)
    rows = []
    for g in V8:
        f = runs / f"{g}_r0" / "best.pt"
        if not f.is_file():
            out(f"- [THIEU FILE] `{f}`")
            continue
        bb = g.split("_cbam")[0]
        m = build_model(bb, cbam=True, pretrained=False, hybrid=True)
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["model"])
        m.eval()
        t_cwt, t_net = [], []
        for i in range(reps + 2):
            t0 = time.perf_counter()
            img = windows_to_images(xt, cwt, already_normalized=True)
            t1 = time.perf_counter()
            m(img, xt, rpm)
            t2 = time.perf_counter()
            if i >= 2:                                  # bo 2 lan dau (khoi dong)
                t_cwt.append(t1 - t0); t_net.append(t2 - t1)
        rows.append({"mo_hinh": bb, "tham_so": sum(p.numel() for p in m.parameters()),
                     "cwt_ms_ban_ghi": 1000 * float(np.median(t_cwt)), "cnn_53dt_ms_ban_ghi": 1000 * float(np.median(t_net)),
                     "tong_ms_ban_ghi": 1000 * float(np.median(np.add(t_cwt, t_net))),
                     "ms_moi_cua_so": 1000 * float(np.median(np.add(t_cwt, t_net))) / REC})
    out(f"May: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
        f"torch {torch.__version__} | {torch.get_num_threads()} luong CPU | float32 | trung vi {reps} lan | "
        f"1 ban ghi = {REC} cua so (~1,96 s tin hieu). Chua tinh P3 va doc file.")
    out()
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "I_do_tre_cpu.csv", index=False)
    table(R, 1)


def main(argv=None) -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--reps", type=int, default=10, help="so lan do do tre")
    ap.add_argument("--bo-do-tre", action="store_true", help="bo muc I (do tre)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    if not runs.is_dir():
        raise SystemExit(f"khong thay thu muc {runs}")
    OUT = runs / "so_bao_ve"
    OUT.mkdir(exist_ok=True)
    out(f"# So lieu bo sung cho bao ve (trich_so_bao_ve.py, {time.strftime('%Y-%m-%d %H:%M')})")
    out()
    out(f"Thu muc ket qua: `{runs.resolve()}`. Script chi doc; khong doi file nao trong cac thu muc run.")
    out()
    section("A. File khoa", muc_a, runs)
    section("B. Lan chay v8: chia du lieu, tham so, thoi gian", muc_b, runs)
    section("C-D. CNN v8: per-class, weighted-F1, ma tran nham (cua so va ban ghi)", muc_cd, runs)
    section("E. v8 + P3 theo ban ghi", muc_e, runs)
    section("F. HUST", muc_f, runs)
    section("G. Bien the P3 da chot", muc_g, runs)
    section("H. Gamma CBAM va trong so lop cuoi", muc_h, runs)
    if not a.bo_do_tre:
        section("I. Do tre suy luan CPU", muc_i, runs, a.reps)
    (OUT / "so_bao_ve.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print(f"\nXONG: {OUT / 'so_bao_ve.md'}  (gui file nay, kem cac file .csv neu can)")


OUT = Path(".")

if __name__ == "__main__":
    main()
