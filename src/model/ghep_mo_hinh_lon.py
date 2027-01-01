"""Ghep 3 CNN lon hon (resnet50, efficientnet_b3, convnext_small) voi P3 da khoa va so tung cap voi ban nho. Chi trong mien.

  set AIP491_PIPELINE=<thu muc pipeline>
  python ghep_mo_hinh_lon.py --zip <thu muc 1>;<thu muc 2> --goc <result> --store <store_v41> --noise-split <noise_split.json> --out result_lon

Luat chot truoc khi train: quy_tac_mo_hinh_lon.json. Ghi <out>/so_sanh_mo_hinh_lon.csv, ket_luan.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import p3_giao_thuc2 as G2
import p3_khoa_ci as K
from ghep_seed import BO_QUA, KHOA, THEM

LUAT = json.loads((Path(__file__).parent / "quy_tac_mo_hinh_lon.json").read_text(encoding="utf-8"))
MA = {"resnet50": "R50", "efficientnet_b3": "B3", "convnext_small": "CNS"}
DUOI = "_cbam1_pre1_bal0_hyb1_v8"
SNR, COT = ["clean", "10", "5", "0"], ["cnn", "p3", "gop"]


def giai_nen(thu_muc: list[Path], runs: Path) -> None:
    for bb, ma in MA.items():
        z = sorted((p for t in thu_muc if t.is_dir() for p in t.rglob(f"ket_qua_V8_LON_{ma}*.zip")), key=lambda p: p.stat().st_mtime)
        if not z:
            raise SystemExit(f"khong thay ket_qua_V8_LON_{ma}.zip trong: {'; '.join(map(str, thu_muc))}")
        print("giai nen", z[-1])
        with zipfile.ZipFile(z[-1]) as f:
            for n in f.namelist():
                phan = n.split("/")
                if len(phan) != 3 or phan[0] != "result_lon" or not phan[1].startswith(bb + DUOI + "_r") or not phan[2].endswith((".json", ".csv", ".csv.gz")):
                    continue
                d = runs / phan[1] / phan[2]
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(f.read(n))


def kiem_cau_hinh(goc: Path, runs: Path) -> None:
    bo = (BO_QUA - {"seed"}) | {"backbone", "group", "run_name", "params"}
    for nho, lon in LUAT["cap"].items():
        for r in range(5):
            d, d0 = runs / f"{lon}{DUOI}_r{r}", goc / f"{nho}{DUOI}_r{r}"
            if not (d / "preds_test_p2.csv.gz").is_file():
                raise SystemExit(f"thieu {d / 'preds_test_p2.csv.gz'}")
            c, c0 = (json.loads((x / "config.json").read_text(encoding="utf-8")) for x in (d, d0))
            khac = [k for k in sorted(set(c) | set(c0)) if k not in bo and c.get(k, THEM.get(k)) != c0.get(k, THEM.get(k))]
            if khac or c["backbone"] != lon or c0["backbone"] != nho:
                raise SystemExit(f"{d.name}: cau hinh khac ban nho o {khac or 'backbone'}")
    print("15 cau hinh giong v8 da khoa, chi khac mang CNN")


def bang_dung(d: pd.DataFrame, ban_do: dict, nhom: list[str]) -> dict:
    """(vong, bo) -> (so dung [vong bi, nhom, snr, cot], so ban ghi [vong bi, nhom, snr])."""
    d = d[d.snr.isin(SNR)].copy()
    d["b"] = d.file.map(ban_do)
    if d.b.isna().any():
        raise SystemExit("co file khong thuoc vong bi nao trong files_folds.csv")
    for c in COT:
        d["o_" + c] = (d[c] == d.label_id) * 1.0
    T = {}
    for khoa, x in d.groupby(["round", "dataset"]):
        bs = {b: i for i, b in enumerate(sorted(x.b.unique()))}
        A, N = np.zeros((len(bs), len(nhom), 4, 3)), np.zeros((len(bs), len(nhom), 4))
        for (b, g, s), y in x.groupby(["b", "group", "snr"]):
            i = bs[b], nhom.index(g), SNR.index(s)
            A[i], N[i] = y[["o_" + c for c in COT]].sum(), len(y)
        T[khoa] = A, N
    return T


def diem(T: dict, rng=None) -> np.ndarray:
    """Do chinh xac ban ghi [nhom, cot]: deu bo trong vong, roi deu 4 muc nhieu va 5 vong. Co rng -> lay lai mau theo vong bi."""
    R = {}
    for (r, _), (A, N) in T.items():
        w = np.ones(len(A)) if rng is None else np.bincount(rng.integers(0, len(A), len(A)), minlength=len(A))
        R.setdefault(r, []).append(np.einsum("b,bgsk->gsk", w, A) / np.einsum("b,bgs->gs", w, N)[..., None])
    return np.mean([np.mean(v, 0) for v in R.values()], 0).mean(1)


def do_tre(bb: str, lan: int) -> tuple[float, int]:
    """Trung vi ms CPU de CNN + 53 dac trung doc 1 ban ghi (22 cua so). Khong phu thuoc gia tri trong so nen dung mang khoi tao ngau nhien."""
    import torch
    from mo_hinh_lon import build_model
    m = build_model(bb, True, False, hybrid=True).eval()
    img, x, rpm, t = torch.rand(22, 3, 224, 224), torch.randn(22, 2048), torch.full((22,), 1500.0), []
    with torch.no_grad():
        for i in range(lan + 1):
            t0 = time.perf_counter()
            m(img, x, rpm)
            t += [time.perf_counter() - t0] if i else []
    return 1000 * float(np.median(t)), sum(p.numel() for p in m.parameters())


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="cac thu muc chua 3 file zip, cach nhau bang dau ;")
    ap.add_argument("--goc", required=True, help="thu muc result co 15 lan chay v8, p3_pilot, p3_p2_v8")
    ap.add_argument("--store", required=True)
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--out", default="result_lon")
    ap.add_argument("--lan-do-tre", type=int, default=10)
    a = ap.parse_args(argv)
    goc, out = Path(a.goc), Path(a.out)
    runs, gop = out / "result_lon", out / "p3_p2_lon"
    giai_nen([Path(x) for x in a.zip.split(";") if x], runs)
    kiem_cau_hinh(goc, runs)
    nho, lon = ([b + DUOI for b in x] for x in (LUAT["cap"], LUAT["cap"].values()))
    if not (gop / "p3_p2_ban_ghi_test.csv.gz").is_file():
        cu = goc / "p3_p2_v8" / "cache"                                 # dac trung P3 tren test khong phu thuoc CNN
        if cu.is_dir() and not (gop / "cache").is_dir():
            shutil.copytree(cu, gop / "cache")
        khoa = K.lock_or_verify
        K.lock_or_verify = lambda p3, _: khoa(p3, goc)                  # khoa P3 gom preds v6 nam o thu muc goc
        try:
            G2.main(["--store", a.store, "--runs", str(runs), "--p3", str(goc / "p3_pilot"), "--noise-split", a.noise_split,
                     "--out", str(gop), "--groups", ",".join(lon)])
        finally:
            K.lock_or_verify = khoa
    D0, D1 = (pd.read_csv(p / "p3_p2_ban_ghi_test.csv.gz", dtype={"snr": str}) for p in (goc / "p3_p2_v8", gop))
    for n, l in zip(nho, lon):                                          # cung ban ghi, cung nhan, cung quyet dinh cua P3
        x, y = (d[d.group == g][KHOA[1:] + ["dataset", "label_id", "p3"]].sort_values(KHOA[1:]).reset_index(drop=True) for d, g in ((D0, n), (D1, l)))
        if not len(x) or not x.equals(y):
            raise SystemExit(f"{l}: ban ghi hoac P3 khac ban da khoa -> dung")
    print("P3 va danh sach ban ghi trung 100% ban da khoa")

    f = pd.read_csv(Path(os.environ["AIP491_PIPELINE"]) / "files_folds.csv", low_memory=False)
    ban_do = dict(zip(f.dataset.str.lower() + "/" + f.file.astype(str).str.replace(r"\.\w+$", "", regex=True), f.dataset + ":" + f.group.astype(str)))
    T = bang_dung(pd.concat([D0[D0.group.isin(nho)], D1]), ban_do, nho + lon)
    p, rng = diem(T), np.random.default_rng(LUAT["seed_bootstrap"])
    B = np.array([diem(T, rng) for _ in range(LUAT["B"])])
    phut = lambda d, g: float(np.mean([json.loads((d / f"{g}_r{r}" / "metrics_test_p2.json").read_text())["minutes"] for r in range(5)]))
    dong, kl = [], {}
    for i, g in enumerate(nho + lon):
        ms, n = do_tre(g[:-len(DUOI)], a.lan_do_tre)
        dong.append({"mo_hinh": g[:-len(DUOI)], "tham_so_trieu": n / 1e6, "cnn": p[i, 0], "p3": p[i, 1], "cnn_p3": p[i, 2],
                     "cpu_ms_ban_ghi": ms, "phut_train_1_vong": phut(goc if i < 3 else runs, g)})
    for i, (n, l) in enumerate(LUAT["cap"].items()):
        kl[f"{l} - {n}"] = x = {}
        for k, c in ((0, "cnn"), (2, "cnn_p3")):
            d = B[:, i + 3, k] - B[:, i, k]
            x[c] = {"chenh": float(p[i + 3, k] - p[i, k]), "ktc95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}
        x["ket_luan"] = "TOT HON" if x["cnn_p3"]["chenh"] >= LUAT["nguong"] and x["cnn_p3"]["ktc95"][0] > 0 else "CHUA CHUNG MINH DUOC tot hon"
    R = pd.DataFrame(dong)
    R.to_csv(out / "so_sanh_mo_hinh_lon.csv", index=False)
    (out / "ket_luan.json").write_text(json.dumps(kl, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + R.round(4).to_string(index=False) + "\n")
    for t, x in kl.items():
        print(f"{t}: " + " | ".join(f"{c} {x[c]['chenh']:+.4f} [{x[c]['ktc95'][0]:+.4f}, {x[c]['ktc95'][1]:+.4f}]" for c in ("cnn", "cnn_p3")) + f" -> {x['ket_luan']}")
    print("\nXONG")
    return kl


if __name__ == "__main__":
    main()
