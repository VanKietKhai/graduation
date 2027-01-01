"""Ghep cac lan train lai v8 (seed 2027, 2028) voi P3 da khoa va so 3 seed. Chi trong mien, khong cham HUST hay SDUST.

  set AIP491_PIPELINE=<thu muc pipeline>
  python ghep_seed.py --zip <thu muc 1>;<thu muc 2> --goc <result> --store <store_v41> --noise-split <noise_split.json> --out result_seed

  1. Giai nen ket_qua_V8_SEED_{R18,EFF,CNX}.zip (bo best.pt), kiem tra 30 cau hinh giong v8 da khoa, chi khac seed.
  2. Chay lai ban da khoa (seed 2026): du doan tung ban ghi phai trung 100% voi result/p3_p2_v8, sai thi dung.
  3. Ghep tung seed bang p3_giao_thuc2.py, khong doi gi. P3 giu nguyen, chi CNN doi seed.
Luat chot truoc khi train (31/12/2026): bao ca 3 seed, khong chon seed cao nhat; neu trung binh 3 seed thap hon .778 qua 1 diem
thi so chinh trong mien la trung binh 3 seed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import p3_giao_thuc2 as G2
import p3_khoa_ci as K

NHOM = {"R18": "resnet18_cbam1_pre1_bal0_hyb1_v8", "EFF": "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8", "CNX": "convnext_tiny_cbam1_pre1_bal0_hyb1_v8"}
SEEDS = (2027, 2028)
BO_QUA = {"store", "out", "workers", "time_limit_h", "seed", "code_sha256", "torch", "python", "device", "repeat_stats_epoch0", "pipeline"}
THEM = {"ref_rpm": 900.0, "bang_tan": None, "bieu_dien": "morl"}        # tham so them vao train.py sau v8, gia tri mac dinh = nhu v8
KHOA = ["group", "round", "snr", "file", "j"]


def giai_nen(thu_muc: list[Path], out: Path) -> None:
    for ma in NHOM:
        z = sorted((p for t in thu_muc if t.is_dir() for p in t.rglob(f"ket_qua_V8_SEED_{ma}*.zip")), key=lambda p: p.stat().st_mtime)
        if not z:
            raise SystemExit(f"khong thay ket_qua_V8_SEED_{ma}.zip trong: {'; '.join(map(str, thu_muc))}")
        print("giai nen", z[-1])
        with zipfile.ZipFile(z[-1]) as f:
            for n in f.namelist():
                phan = Path(n).parts
                if len(phan) != 3 or not phan[0].startswith("result_seed") or ".." in phan or phan[2].endswith((".pt", "/")):
                    continue
                d = out.joinpath(*phan)
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(f.read(n))


def kiem_cau_hinh(goc: Path, out: Path) -> None:
    for sd in SEEDS:
        for g in NHOM.values():
            for r in range(5):
                d = out / f"result_seed{sd}" / f"{g}_r{r}"
                if not (d / "preds_test_p2.csv.gz").is_file():
                    raise SystemExit(f"thieu {d / 'preds_test_p2.csv.gz'}")
                c, c0 = (json.loads((x / f"{g}_r{r}" / "config.json").read_text(encoding="utf-8")) for x in (d.parent, goc))
                khac = [k for k in sorted(set(c) | set(c0)) if k not in BO_QUA and c.get(k, THEM.get(k)) != c0.get(k, THEM.get(k))]
                if c["seed"] != sd or c0["seed"] != 2026 or khac:
                    raise SystemExit(f"{d.name} seed {sd}: cau hinh khac v8 da khoa o {khac or 'seed'}")
    print("30 cau hinh giong v8 da khoa, chi khac seed")


def ghep(a, runs: Path, out: Path) -> pd.DataFrame:
    if not (out / "p3_p2_ban_ghi_test.csv.gz").is_file():
        cu = Path(a.goc) / "p3_p2_v8" / "cache"                         # dac trung P3 tren test khong phu thuoc CNN
        if cu.is_dir() and not (out / "cache").is_dir():
            shutil.copytree(cu, out / "cache")
        G2.main(["--store", a.store, "--runs", str(runs), "--p3", str(Path(a.goc) / "p3_pilot"), "--noise-split", a.noise_split,
                 "--out", str(out), "--groups", ",".join(NHOM.values())])
    return pd.read_csv(out / "p3_p2_ban_ghi_test.csv.gz", dtype={"snr": str}).sort_values(KHOA).reset_index(drop=True)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="cac thu muc chua 3 file zip, cach nhau bang dau ;")
    ap.add_argument("--goc", required=True, help="thu muc result co 15 lan chay v8, p3_pilot, p3_p2_v8")
    ap.add_argument("--store", required=True)
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--out", default="result_seed")
    a = ap.parse_args(argv)
    goc, out = Path(a.goc), Path(a.out)
    giai_nen([Path(x) for x in a.zip.split(";") if x], out)
    kiem_cau_hinh(goc, out)
    khoa = K.lock_or_verify
    K.lock_or_verify = lambda p3, runs: khoa(p3, goc)                   # khoa P3 gom preds v6 nam o thu muc goc
    D = {2026: ghep(a, goc, out / "p3_p2_seed2026")}
    cu = pd.read_csv(goc / "p3_p2_v8" / "p3_p2_ban_ghi_test.csv.gz", dtype={"snr": str}).sort_values(KHOA).reset_index(drop=True)
    cot = KHOA + ["label_id", "cnn", "p3", "gop"]
    if not D[2026][cot].equals(cu[cot]):
        raise SystemExit("chay lai seed 2026 KHONG trung ket qua da khoa -> dung")
    print("seed 2026: trung 100% ket qua da khoa")
    for sd in SEEDS:
        D[sd] = ghep(a, out / f"result_seed{sd}", out / f"p3_p2_seed{sd}")
        if not D[sd][KHOA + ["label_id", "p3"]].equals(cu[KHOA + ["label_id", "p3"]]):
            raise SystemExit(f"seed {sd}: P3 hoac danh sach ban ghi khac ban da khoa")
    dong = []
    for sd in D:
        R = pd.read_csv(out / f"p3_p2_seed{sd}" / "p3_p2_ket_qua.csv", dtype={"snr": str})
        c = R[R.snr.isin(["clean", "10", "5", "0"])].groupby(["group", "round"])[["cnn_deu", "p3_deu", "gop_deu"]].mean().groupby("group").mean()
        dong += [{"seed": sd, "mo_hinh": k, **c.loc[g].to_dict()} for k, g in NHOM.items()] + [{"seed": sd, "mo_hinh": "TB", **c.mean().to_dict()}]
    T = pd.DataFrame(dong)
    T.to_csv(out / "so_sanh_seed.csv", index=False)
    tb = T[T.mo_hinh == "TB"].set_index("seed")
    print("\n" + T.round(4).to_string(index=False))
    m, goc_so = tb.gop_deu.mean(), tb.gop_deu[2026]
    print(f"\nCNN + P3, TB 3 seed: {m:.4f} (do lech giua seed {np.std(tb.gop_deu, ddof=1):.4f}); CNN rieng {tb.cnn_deu.mean():.4f}")
    print(f"Luat chot truoc: seed 2026 = {goc_so:.4f}, TB thap hon {goc_so - m:+.4f} -> so chinh trong mien "
          + ("DOI thanh TB 3 seed" if goc_so - m > 0.01 else "GIU NGUYEN"))
    print("\nXONG")
    return T


if __name__ == "__main__":
    main()
