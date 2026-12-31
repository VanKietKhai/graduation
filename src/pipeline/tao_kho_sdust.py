"""Tao kho SDUST (may la) tu file .mat goc. Chi doc tin hieu, khong chay mo hinh.

  git clone https://github.com/JRWang-SDUST/SDUST-Dataset      (vong bi ~19 GB)
  python tao_kho_sdust.py --goc SDUST-Dataset --out store_sdust

Quy tac chon du lieu (khoa truoc khi cham, xem docs/huong_dan/HUONG_DAN_SDUST.md):
  - 10 vong bi 6205: 1 khoe (NC), 3 vong trong (IF), 3 vong ngoai (OF), 3 bi (RF).
  - 5 toc do on dinh 1000, 1500, 1800, 2000, 2500 v/ph. Bo 3000: P3 da khoa chi giu pho bao den 1000 Hz, o toc do nay
    boi thu 4 cua tan so loi vong trong la 1178 Hz nen khong tinh duoc. Bo file bien thien toc do (khong co kenh toc do) va file 1797 (khong co trong bang che do do).
  - Kenh 0 = cam bien tren than o do, truc +Z (thang dung). Dua ve 12 kHz bang resample_to nhu kho chinh.
  - Cham: tai 20/40/60, moi file 3 ban ghi (dau, giua, cuoi file: j = 0, 10, 20).
  - Nen khoe cua P3: vong bi NC o tai 0, 5 toc do, ca 21 ban ghi moi file. Tai 0 khong dung de cham cho bat ky lop nao.
Dau ra giong kho chinh (windows.f32, manifest.csv, store_info.json) nen dataset.Store doc duoc; role = sdust_nen | sdust_test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cwt_core import CLASSES, FS, HOP, WIN, frame, resample_to

REC = 22
TOC_DO, TAI_CHAM, TAI_NEN, J_CHAM, KENH = (1000, 1500, 1800, 2000, 2500), (20, 40, 60), 0, (0, 10, 20), 0
LOP = {"NC": "normal", "OF": "outer", "IF": "inner", "RF": "ball"}
VONG_BI = ["NC"] + [f"{a}{b}" for a in ("IF", "OF", "RF") for b in ("0.2", "0.4", "0.6")]
TEN_KENH = "zcjshang:+Z"


def danh_sach() -> list[tuple]:
    """(ten file, vong bi, rpm, tai, role)"""
    L = [(f"{b} {v} {t}", b, v, t, "sdust_test") for b in VONG_BI for v in TOC_DO for t in TAI_CHAM]
    return L + [(f"NC {v} {TAI_NEN}", "NC", v, TAI_NEN, "sdust_nen") for v in TOC_DO]


def doc_mat(p: Path) -> tuple[np.ndarray, float]:
    import scipy.io as si
    s = [v for k, v in si.loadmat(p, squeeze_me=True, struct_as_record=False).items() if k[0] != "_"]
    if len(s) != 1:
        raise SystemExit(f"{p}: co {len(s)} bien, can 1")
    s = s[0]
    if str(np.atleast_1d(s.function_record.primary_channel.label)[KENH]) != TEN_KENH:
        raise SystemExit(f"{p}: kenh {KENH} khong phai {TEN_KENH}")
    return np.asarray(s.y_values.values, np.float64)[:, KENH], float(round(1 / s.x_values.increment))


def mot_file(a) -> tuple:
    p, (ten, _, _, _, role) = a
    x, fs = doc_mat(p)
    w = frame(resample_to(x, fs, FS)).astype(np.float32)
    js = range(len(w) // REC) if role == "sdust_nen" else J_CHAM
    k = np.concatenate([np.arange(j * REC, (j + 1) * REC) for j in js])
    if k.max() >= len(w):
        raise SystemExit(f"{p}: chi {len(w)} cua so")
    return ten, k, w[k]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True, help="thu muc SDUST-Dataset (tim file .mat vong bi o moi cap)")
    ap.add_argument("--out", default="store_sdust")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    tim = {p.stem: p for p in Path(a.goc).rglob("*.mat")}
    L = danh_sach()
    thieu = [x[0] for x in L if x[0] not in tim]
    if thieu:
        raise SystemExit(f"thieu {len(thieu)} file SDUST: {thieu[:5]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man, n = [], 0
    with Pool(a.workers) as pool, open(out / "windows.f32", "wb") as f:
        for (ten, k, w), (_, b, v, t, role) in zip(pool.imap(mot_file, [(tim[x[0]], x) for x in L]), L):
            f.write(w.tobytes())
            lop = LOP[b[:2]]
            man += [(f"sdust/{ten}/{q:05d}", n + i, "sdust", ten, lop, CLASSES.index(lop), f"sdust:{b}", -1, role, float(v), int(q), t)
                    for i, q in enumerate(k)]
            n += len(k)
    m = pd.DataFrame(man, columns=["uid", "row", "dataset", "file", "label", "label_id", "group", "fold", "role", "rpm", "win_idx", "tai"])
    assert m.uid.is_unique and (m.row.values == np.arange(n)).all()
    m.to_csv(out / "manifest.csv", index=False, encoding="utf-8", lineterminator="\n")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    info = {"nguon": "github.com/JRWang-SDUST/SDUST-Dataset", "fs": FS, "win": WIN, "hop": HOP, "n_windows": n, "dtype": "float32",
            "manifest_sha256": sha(out / "manifest.csv"), "windows_sha256": sha(out / "windows.f32")}
    (out / "store_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(m.groupby(["role", "label"]).agg(cua_so=("row", "size"), vong_bi=("group", "nunique"), file=("file", "nunique")).to_string())
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
