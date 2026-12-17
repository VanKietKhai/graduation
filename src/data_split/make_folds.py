"""make_folds.py - chia 5 fold theo VONG BI cho 4 bo train (CWRU, MFPT, PU, Ottawa). HUST khong chia.

Dau vao : audit_files.csv (do audit_data.py tao). Chi doc CSV, KHONG doc du lieu tho.
Dau ra  : <out>/groups_folds.csv   moi nhom vong bi -> fold
          <out>/files_folds.csv    moi file -> nhom -> fold (de buoc tao anh CWT dung lai)
          <out>/rounds.csv         5 vong: train 3 fold, val 1 fold, test 1 fold
          <out>/fold_report.md     bang kiem tra + ma SHA256 cua files_folds.csv

Quy tac gom nhom (moi nhom nam tron trong 1 fold):
  CWRU  : bearing_id da bo rpm (B_14 o 4 muc tai = 1 vong bi). Normal = 1 nhom.
  MFPT  : (A) gom theo thu muc 1-4 (--mfpt-group folder, mac dinh) hoac theo file (--mfpt-group file).
  PU    : ma vong bi (K001, KA04, ...).
  Ottawa: so vong bi; H_x_0 + I/O/B_x_1,2 la CUNG vong bi -> cung nhom. (B) bo O_7_2 (--keep-o72 de giu).

Thuat toan: chia tang (stratified) theo (bo du lieu, lop loi chinh, loai hu hong PU) bang cach xoay vong,
roi thu --n-trials lan ngau nhien (seed co dinh) va giu cach chia co do lech so cua so moi lop giua cac fold nho nhat,
voi dieu kien bat buoc moi fold co du 4 lop.

Chay:  python make_folds.py --audit-csv ../data_audit/ket_qua_20261201/audit_files.csv --out split_out
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["normal", "outer", "inner", "ball"]
TRAIN_SETS = ["cwru", "mfpt", "pu", "ottawa"]
K = 5


def group_id(r) -> str:
    ds = r["dataset"]
    if ds == "mfpt":
        return r["_mfpt_group"]
    return f"{ds}:{r['bearing_id']}"


def load(audit_csv: str, mfpt_group: str, keep_o72: bool) -> pd.DataFrame:
    d = pd.read_csv(audit_csv, encoding="utf-8-sig")
    d = d[(d["kept"] == True) & d["dataset"].isin(TRAIN_SETS)].copy()  # noqa: E712
    d["n_windows_12k"] = d["n_windows_12k"].astype(int)
    if not keep_o72:
        d = d[~((d["dataset"] == "ottawa") & (d["file"].str.upper() == "O_7_2.MAT"))]
    folder = d["rel_path"].str.replace("/", "\\").str.split("\\").str[-2].fillna("")
    if mfpt_group == "folder":
        d["_mfpt_group"] = "mfpt:" + folder.str.split(" - ").str[0].str.strip()
    else:
        d["_mfpt_group"] = "mfpt:" + d["bearing_id"].astype(str)
    d["group"] = d.apply(group_id, axis=1)
    return d


def group_table(d: pd.DataFrame) -> pd.DataFrame:
    w = d.pivot_table(index="group", columns="label", values="n_windows_12k", aggfunc="sum", fill_value=0)
    for c in CLASSES:
        if c not in w:
            w[c] = 0
    w = w[CLASSES]
    g = w.copy()
    g["dataset"] = d.groupby("group")["dataset"].first()
    g["n_files"] = d.groupby("group").size()
    # lop chinh = lop loi neu co, nguoc lai normal (Ottawa 1-15 co ca normal + loi)
    faults = [c for c in CLASSES if c != "normal"]
    g["main_label"] = [next((c for c in faults if row[c] > 0), "normal") for _, row in w.iterrows()]
    dmg = d.groupby("group")["damage"].first().fillna("")
    g["damage"] = np.where(g["dataset"] == "pu", dmg.reindex(g.index), "")
    g["stratum"] = g["dataset"] + "|" + g["main_label"] + "|" + g["damage"].astype(str)
    return g.reset_index()


def assign(W: np.ndarray, strata: list, rng: np.random.Generator) -> np.ndarray:
    """Xoay vong trong tung tang; fold dang nhe nhat (tong cua so) nhan nhom truoc de can bang tong."""
    fold = np.empty(len(W), dtype=int)
    load_w = np.zeros(K)
    tot = W.sum(axis=1)
    for idx in strata:
        idx = idx[rng.permutation(len(idx))]
        # tang du lon: fold nhe nhat nhan truoc; tang nho (< K nhom): chon fold ngau nhien de cac lan thu khac nhau
        order = np.argsort(load_w + rng.random(K) * 1e-6) if len(idx) >= K else rng.permutation(K)
        for j, i in enumerate(idx):
            f = order[j % K]
            fold[i] = f
            load_w[f] += tot[i]
    return fold


def score(W: np.ndarray, fold: np.ndarray, ds_codes: np.ndarray, n_ds: int) -> float:
    w = np.zeros((K, W.shape[1]))
    np.add.at(w, fold, W)
    if (w == 0).any():
        return np.inf                     # bat buoc: moi fold du 4 lop
    main = float((w.std(axis=0) / w.mean(axis=0)).sum())   # tong do lech tuong doi 4 lop
    # phu: moi bo du lieu rai deu so nhom qua cac fold (tranh don MFPT / cac Normal 1 nhom vao 1 fold)
    cnt = np.zeros((n_ds, K))
    np.add.at(cnt, (ds_codes, fold), 1)
    spread = float((cnt.max(axis=1) - np.ceil(cnt.sum(axis=1) / K)).sum())
    return main + 0.05 * spread


def best_split(g: pd.DataFrame, n_trials: int, seed: int):
    rng = np.random.default_rng(seed)
    W = g[CLASSES].values.astype(float)
    ds_codes, ds_names = pd.factorize(g["dataset"])
    order = sorted(g["stratum"].unique(), key=lambda s: -W[g["stratum"].values == s].sum())
    strata = [np.where(g["stratum"].values == s)[0] for s in order]
    best, best_s = None, np.inf
    for _ in range(n_trials):
        f = assign(W, strata, rng)
        s = score(W, f, ds_codes, len(ds_names))
        if s < best_s:
            best, best_s = f, s
    if best is None:
        raise SystemExit("Khong tim duoc cach chia nao co du 4 lop o moi fold.")
    return best, best_s


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def check_and_report(d, g, out: Path, args, s) -> str:
    gf = dict(zip(g["group"], g["fold"]))
    d = d.assign(fold=d["group"].map(gf))
    # kiem tra ro ri: moi nhom chi 1 fold, moi file chi 1 dong
    assert d.groupby("group")["fold"].nunique().max() == 1
    assert not d["sha256"].duplicated().any(), "co file trung noi dung (sha256)"
    lines = [f"# Kết quả chia 5 fold theo vòng bi\n",
             f"Nguồn: `{args.audit_csv}`. MFPT gom theo: **{args.mfpt_group}**. O_7_2: **{'giữ' if args.keep_o72 else 'bỏ'}**. "
             f"Bộ chia fold: {', '.join(TRAIN_SETS)}. Seed {args.seed}, {args.n_trials} lần thử, điểm lệch (tổng CV 4 lớp + phạt dồn nhóm) = {s:.3f}.\n"]
    # 1. so cua so moi lop moi fold
    w = d.pivot_table(index="fold", columns="label", values="n_windows_12k", aggfunc="sum", fill_value=0)[CLASSES]
    w["tổng"] = w.sum(axis=1)
    tot = w.sum()
    pct = (w[CLASSES].div(w["tổng"], axis=0) * 100).round(1)
    t1 = w.reset_index().rename(columns={"fold": "fold"})
    t1["fold"] = "F" + (t1["fold"] + 1).astype(str)
    lines += ["## 1. Số cửa sổ mỗi lớp trong mỗi fold\n", md(t1),
              f"\nLệch so với trung bình (min–max mỗi lớp): " +
              ", ".join(f"{c} {w[c].min():,}–{w[c].max():,} (TB {tot[c] / K:,.0f})" for c in CLASSES) + "\n"]
    t1p = pct.reset_index(); t1p["fold"] = "F" + (t1p["fold"] + 1).astype(str)
    lines += ["## 2. Tỉ lệ % mỗi lớp trong fold\n", md(t1p), ""]
    # 2. so vong bi moi lop
    gg = g.copy()
    rows = []
    for f in range(K):
        x = gg[gg["fold"] == f]
        row = {"fold": f"F{f + 1}"}
        for c in CLASSES:
            row[c] = int((x[c] > 0).sum())
        row["số nhóm"] = len(x)
        rows.append(row)
    lines += ["## 3. Số nhóm vòng bi có chứa từng lớp\n", md(pd.DataFrame(rows)), ""]
    # 3. bo x lop x fold (so nhom)
    rows = []
    for ds in TRAIN_SETS:
        for c in CLASSES:
            x = gg[(gg["dataset"] == ds) & (gg[c] > 0)]
            if len(x) == 0:
                continue
            rows.append({"bộ": ds, "lớp": c, **{f"F{f + 1}": int((x["fold"] == f).sum()) for f in range(K)}})
    lines += ["## 4. Số nhóm vòng bi theo bộ × lớp × fold\n", md(pd.DataFrame(rows)), ""]
    # 4. PU hu hong that
    pu = gg[gg["dataset"] == "pu"]
    rows = [{"fold": f"F{f + 1}", **{f"PU {m}": int(((pu['fold'] == f) & (pu['damage'] == m)).sum())
                                     for m in sorted(pu["damage"].unique()) if m}} for f in range(K)]
    lines += ["## 5. PU: hư hỏng thật / nhân tạo (chỉ vòng bi lỗi)\n", md(pd.DataFrame(rows)), ""]
    # 5. danh sach nhom
    lst = gg.sort_values(["fold", "dataset", "main_label", "group"])
    rows = [{"fold": f"F{f + 1}", "nhóm vòng bi": ", ".join(x["group"].str.split(":").str[1] .radd(x["dataset"].str.upper() + " ").tolist())}
            for f, x in lst.groupby("fold")]
    lines += ["## 6. Danh sách nhóm trong từng fold\n", md(pd.DataFrame(rows)), ""]
    # 6. vong
    rounds = pd.DataFrame([{"vòng": r + 1, "test": f"F{r + 1}", "val": f"F{(r + 1) % K + 1}",
                            "train": ", ".join(f"F{(r + j) % K + 1}" for j in range(2, K))} for r in range(K)])
    rounds.to_csv(out / "rounds.csv", index=False, encoding="utf-8-sig")
    lines += ["## 7. Năm vòng chạy (3 train · 1 val · 1 test)\n", md(rounds), ""]
    # luu file
    cols = ["dataset", "file", "rel_path", "label", "group", "fold", "n_windows_12k", "sha256"]
    d[cols].sort_values(["fold", "dataset", "group", "file"]).to_csv(out / "files_folds.csv", index=False, encoding="utf-8")
    g.to_csv(out / "groups_folds.csv", index=False, encoding="utf-8")
    sha = hashlib.sha256((out / "files_folds.csv").read_bytes()).hexdigest()
    (out / "files_folds.sha256").write_text(sha + "  files_folds.csv\n")
    lines += [f"## Khóa\n\nSHA256 của `files_folds.csv`: `{sha}`\n",
              "Kiểm tra đã chạy: mỗi nhóm vòng bi chỉ nằm trong 1 fold; không có file trùng nội dung (sha256); mỗi fold có đủ 4 lớp.\n"]
    rep = "\n".join(lines)
    (out / "fold_report.md").write_text(rep, encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-csv", required=True)
    ap.add_argument("--out", default="split_out")
    ap.add_argument("--mfpt-group", choices=["folder", "file"], default="folder")
    ap.add_argument("--keep-o72", action="store_true")
    ap.add_argument("--train-sets", default="cwru,mfpt,pu,ottawa",
                    help="cac bo dua vao chia fold; vd thi nghiem phu bo PU: cwru,mfpt,ottawa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-trials", type=int, default=5000)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    global TRAIN_SETS
    TRAIN_SETS = [x.strip() for x in args.train_sets.split(",") if x.strip()]
    d = load(args.audit_csv, args.mfpt_group, args.keep_o72)
    g = group_table(d)
    fold, s = best_split(g, args.n_trials, args.seed)
    g["fold"] = fold
    print(check_and_report(d, g, out, args, s))


if __name__ == "__main__":
    main()
