"""build_store.py - tao KHO CUA SO 1D cho ke hoach v4.1 (muc 8.1). Chay MOT lan tren may co du lieu tho.

Dau vao:
  - files_folds.csv (data_split/make_folds.py) - cach chia DA KHOA, kiem tra SHA256 truoc khi chay.
  - audit_files.csv (data_audit/audit_data.py) - lay rpm, sha256 file goc va danh sach file HUST.
  - Thu muc du lieu tho (mac dinh = duong dan trong audit_data.py) + thu muc nhieu Noises-master.

Dau ra (thu muc --out):
  windows.f32      cua so 1D THO (chua tron nhieu, chua z-score), float32, 12 kHz, [N, 2048]
  manifest.csv     moi dong 1 cua so: uid, dataset, file, label, label_id, group, fold, role, rpm, win_idx
                   role = cv (4 bo, fold 0-4) | hust_adapt (6204, 6205) | hust_test (6206, 6207, 6208)
  noise_bank.npz   130 file nhieu moi truong da dua ve 12 kHz
  store_info.json  thong so, so luong, SHA256 cua manifest va cua files_folds.csv

Doc lai:  w = np.memmap("windows.f32", np.float32, "r", shape=(N, 2048))   (N trong store_info.json)

Chay (Windows), khi files_folds.csv va audit_files.csv nam cung thu muc voi file nay:
  python build_store.py --out store_v41
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _audit_dir() -> Path:
    """Tim thu muc chua audit_data.py: --audit-dir (neu co) -> cung thu muc -> ../data_audit -> ../Code_2."""
    cands = []
    if "--audit-dir" in sys.argv:
        cands.append(Path(sys.argv[sys.argv.index("--audit-dir") + 1]))
    cands += [HERE, HERE.parent / "data_audit", HERE.parent / "Code_2",
              Path(r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Code_2")]
    for d in cands:
        if (d / "audit_data.py").is_file():
            return d
    raise SystemExit("khong tim thay audit_data.py; chay lai voi --audit-dir <thu muc chua audit_data.py>")


AUDIT_DIR = _audit_dir()
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(HERE))

import audit_data as ad                      # noqa: E402  (bo doc file + nhan cua buoc kiem ke)
from cwt_core import CLASSES, FS, HOP, WIN, frame, resample_to   # noqa: E402
from noise import NOISE_ROOT, build_noise_bank   # noqa: E402

LOCKED_FOLDS_SHA = "1c363ae570f28132ba8bd2146d2d22915b62d7c53e196c2a8aed111722af0df7"
HUST_ADAPT_MODELS = {"6204", "6205"}         # muc 6.3 v4.1: nhom moi; con lai la nhom test
TRAIN_SETS = ("cwru", "mfpt", "pu", "ottawa")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan_rows(folds_csv: Path, audit_csv: Path) -> pd.DataFrame:
    f = pd.read_csv(folds_csv)
    a = pd.read_csv(audit_csv, encoding="utf-8-sig")
    a = a[a["kept"] == True]  # noqa: E712
    meta = a.set_index(["dataset", "rel_path"])[["rpm", "bearing_id"]]
    f = f.join(meta, on=["dataset", "rel_path"])
    if f["bearing_id"].isna().any():
        raise SystemExit("files_folds.csv co file khong co trong audit_files.csv (khong cung lan kiem ke?)")
    f["role"] = "cv"
    h = a[a["dataset"] == "hust"].copy()
    h["group"] = "hust:" + h["bearing_id"].astype(str)
    h["fold"] = -1
    h["role"] = np.where(h["bearing_id"].str[:4].isin(HUST_ADAPT_MODELS), "hust_adapt", "hust_test")
    cols = ["dataset", "file", "rel_path", "label", "group", "fold", "role", "rpm", "sha256", "n_windows_12k"]
    return pd.concat([f[cols], h[cols]], ignore_index=True)


def check_hust_roles(rows: pd.DataFrame) -> None:
    """Ca nhom moi va nhom test HUST phai du 4 lop (muc 6.3)."""
    for role in ("hust_adapt", "hust_test"):
        labs = set(rows.loc[rows["role"] == role, "label"])
        if labs != set(CLASSES):
            raise SystemExit(f"{role} thieu lop {set(CLASSES) - labs}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-csv", default=str(HERE / "files_folds.csv"))
    ap.add_argument("--audit-csv", default=str(HERE / "audit_files.csv"))
    ap.add_argument("--out", default="store_v41")
    for ds in ad.DEFAULT_PATHS:
        ap.add_argument(f"--{ds}", default=ad.DEFAULT_PATHS[ds])
    ap.add_argument("--noise-root", default=NOISE_ROOT)
    ap.add_argument("--audit-dir", default=str(AUDIT_DIR), help="thu muc chua audit_data.py")
    ap.add_argument("--no-verify", action="store_true", help="bo qua kiem tra sha256 tung file goc (nhanh hon)")
    ap.add_argument("--allow-other-split", action="store_true", help="cho phep files_folds.csv khac ban da khoa")
    ap.add_argument("--skip-noise", action="store_true")
    args = ap.parse_args()

    folds_csv, out = Path(args.folds_csv), Path(args.out)
    sha_f = sha256(folds_csv)
    if sha_f != LOCKED_FOLDS_SHA and not args.allow_other_split:
        raise SystemExit(f"files_folds.csv co SHA256 {sha_f[:12]}... khac ban da khoa {LOCKED_FOLDS_SHA[:12]}...")
    out.mkdir(parents=True, exist_ok=True)
    rows = plan_rows(folds_csv, Path(args.audit_csv))
    check_hust_roles(rows)
    roots = {ds: Path(getattr(args, ds)) for ds in ad.DEFAULT_PATHS}
    print(f"audit_data.py: {AUDIT_DIR}")
    print(f"Se doc {len(rows)} file: {rows['dataset'].value_counts().to_dict()}")

    lab_id = {c: i for i, c in enumerate(CLASSES)}
    man, n_total, t0 = [], 0, time.time()
    mismatch = []
    with open(out / "windows.f32", "wb") as fw:
        for i, r in enumerate(rows.itertuples(index=False), 1):
            ds = r.dataset
            p = roots[ds].joinpath(*PureWindowsPath(r.rel_path).parts)
            if not p.is_file():
                raise SystemExit(f"khong thay file: {p}")
            if not args.no_verify and sha256(p) != r.sha256:
                raise SystemExit(f"file da thay doi so voi luc kiem ke (sha256 khac): {p}")
            info = {}
            x, fs, _ = ad.DATASETS[ds][2](p, info)
            w = frame(resample_to(x, fs, FS)).astype(np.float32)
            if np.isfinite(r.n_windows_12k) and abs(len(w) - int(r.n_windows_12k)) > 1:
                mismatch.append((r.file, len(w), int(r.n_windows_12k)))
            fw.write(np.ascontiguousarray(w).tobytes())
            stem = Path(r.file).stem
            for k in range(len(w)):
                man.append((f"{ds}/{stem}/{k:05d}", ds, r.file, r.label, lab_id[r.label], r.group,
                            int(r.fold), r.role, r.rpm, k, n_total + k))
            n_total += len(w)
            if i % 100 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} file, {n_total:,} cua so ({time.time() - t0:.0f} s)", flush=True)

    m = pd.DataFrame(man, columns=["uid", "dataset", "file", "label", "label_id", "group", "fold", "role",
                                   "rpm", "win_idx", "row"])
    if m["uid"].duplicated().any():
        raise SystemExit("uid bi trung (2 file cung ten trong mot bo?)")
    m.to_csv(out / "manifest.csv", index=False, encoding="utf-8")
    info = {
        "plan": "AIP491 v4.1", "fs": FS, "win": WIN, "hop": HOP, "n_windows": int(n_total), "dtype": "float32",
        "content": "cua so 1D tho sau resample 12 kHz; chua tron nhieu, chua z-score",
        "files_folds_sha256": sha_f, "manifest_sha256": sha256(out / "manifest.csv"),
        "hust_adapt_models": sorted(HUST_ADAPT_MODELS),
        "counts": {f"{k[0]}|{k[1]}": int(v) for k, v in m.groupby(["role", "label"]).size().items()},
        "per_fold": {str(k): int(v) for k, v in m[m["role"] == "cv"].groupby("fold").size().items()},
        "window_count_mismatch_vs_audit": mismatch[:50],
    }
    if not args.skip_noise:
        info["noise_bank"] = build_noise_bank(args.noise_root, str(out / "noise_bank.npz"))
    (out / "store_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("n_windows", "per_fold", "counts")}, indent=1, ensure_ascii=False))
    if mismatch:
        print(f"CANH BAO: {len(mismatch)} file co so cua so lech > 1 so voi kiem ke (xem store_info.json)")
    print(f"Xong: {out.resolve()}")


if __name__ == "__main__":
    main()
