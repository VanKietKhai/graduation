"""Dong goi mo hinh da khoa (v8 + P3) thanh thu muc demo_models/ cho demo.

Chay mot lan tren may co store va ket qua (khong train lai, khong sua result/):
  set AIP491_PIPELINE=<thu muc pipeline>
  python xuat_mo_hinh_demo.py --store <store_v41> --runs result --p3 result\\p3_pilot ^
         --p3-p2 result\\p3_p2_v8 --noise-split noise_v8\\noise_split.json --out demo_models

Cac buoc (sai buoc nao thi dung):
  1. Nhom CNN = final_groups cua selection_v8.json; 15 best.pt phai khop SHA256 da khoa.
  2. P3: kiem tra P3_KHOA.json, fit lai bien the da chot tung vong (tai lap >= 99,9%), luu mo hinh P3 va nen khoe.
  3. Chep kho nhieu Noise15 de demo tao lai dung cua so nhieu luc cham.
  4. Mau co san: moi vong, moi (bo, lop) trong fold test lay --mau-moi-o ban ghi (chon theo bam, khong theo ket qua);
     HUST lay --hust-moi-vb ban ghi moi vong bi. Kem ket qua tham chieu da khoa (CNN, P3, gop).
  5. Ghi demo_manifest.json (SHA256 moi file) roi suy luan lai de so voi tham chieu.
Khong ghi de goi cu tru khi co --ghi-de.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import suy_luan as SL                                   # noqa: E402  (tim thu muc model + pipeline)
import engine                                           # noqa: E402
import torch                                            # noqa: E402

TIEU_CHI = {"p3_trung": 0.999, "cnn_trung": 0.99, "gop_trung": 0.99}
KEY = ["snr", "file", "j"]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _bam(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"demo2026|{s}".encode(), digest_size=8).digest(), "little")


def nhom_cnn(runs: Path, bo_kiem_sha: bool) -> tuple[dict, dict, list[int]]:
    """{backbone: nhom}, {backbone: thong tin}, cac vong. Kiem tra selection + SHA best.pt."""
    s8 = _json(runs / "selection_v8.json")
    if s8 is None:
        raise SystemExit(f"chua co {runs / 'selection_v8.json'}: demo chi dong goi bo mo hinh da khoa")
    s9 = _json(runs / "selection_v9.json")
    if s9 is not None and list(s9["final_groups"]) != list(s8["final_groups"]):
        raise SystemExit("selection_v9.json chon bo khac v8: demo nay chi dong goi he da bao ve (v8 + P3)")
    cand = {c["group"]: c for c in s8.get("candidates", [])}
    groups, info = {}, {}
    for g in s8["final_groups"]:
        key = g.split("_cbam")[0]
        dirs = {r: runs / f"{g}_r{r}" for r in range(5)}
        miss = [r for r, d in dirs.items() if not (d / "best.pt").is_file()]
        if miss:
            raise SystemExit(f"nhom {g}: thieu best.pt vong {miss}")
        cfg = _json(dirs[0] / "config.json")
        if not cfg.get("hybrid") or cfg.get("fault_feats") or cfg.get("recipe") == "v9":
            raise SystemExit(f"nhom {g}: demo chi ho tro mo hinh hybrid khong v7/v9 (recipe {cfg.get('recipe')})")
        if cfg["backbone"] != key:
            log(f"[canh bao] nhom {g}: kien truc trong config la {cfg['backbone']} (chi gap trong selftest)")
        shas = {str(r): SL.sha_file(d / "best.pt") for r, d in dirs.items()}
        ref = cand.get(g, {}).get("best_pt_sha256")
        if ref is None and not bo_kiem_sha:
            raise SystemExit(f"selection_v8.json khong co SHA best.pt cua {g}: khong dong goi duoc mo hinh chua khoa")
        if ref is not None and any(ref.get(k) != v for k, v in shas.items()):
            raise SystemExit(f"nhom {g}: best.pt KHAC ban da khoa trong selection_v8.json -> dung")
        groups[key] = g
        info[key] = {"arch": cfg["backbone"], "cbam": bool(cfg["cbam"]), "recipe": cfg.get("recipe"), "group": g,
                     "best_pt_sha256": shas, "noise_split_sha256": cfg.get("noise_split_sha256")}
    return groups, info, list(range(5))


def ghi_ty_le_lop(runs: Path, info: dict, rounds, out: Path) -> Path:
    """So cua so train tung lop (config.json cua dung lan chay) -> out/ty_le_lop.json, dung cho hieu chinh tau."""
    d = {}
    for bb, v in info.items():
        n = {str(r): _json(runs / f"{v['group']}_r{r}" / "config.json")["train"]["windows_per_class"] for r in rounds}
        d[bb] = {"group": v["group"], "best_pt_sha256": v["best_pt_sha256"], "windows_per_class": n}
    f = out / SL.TY_LE_LOP
    f.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    return f


def chon_mau(m: pd.DataFrame, rounds, k_mien: int, k_hust: int):
    """Mau trong mien (moi vong, moi (bo, lop): k ban ghi nho nhat theo bam) + mau HUST (moi vong bi k ban ghi)."""
    import p3_pilot as PP
    from dataset import round_split
    metas, rows = [], []
    for r in rounds:
        meta, rw = PP.make_records(m, round_split(m, r)["test"])
        meta = meta.assign(i=np.arange(len(meta)), h=[_bam(f"{f}/{j}") for f, j in zip(meta.file, meta.j)])
        pick = meta.sort_values("h").groupby(["dataset", "label_id"], sort=True).head(k_mien).sort_values(["dataset", "label_id", "h"])
        metas.append(pick.assign(nguon="trong_mien", vong=r)); rows.append(rw[pick.i.values])
    meta, rw = PP.make_records(m, round_split(m, 0)["hust_test"])
    if len(meta):
        meta = meta.assign(i=np.arange(len(meta)), h=[_bam(f"{f}/{j}") for f, j in zip(meta.file, meta.j)])
        pick = meta.sort_values("h").groupby("group", sort=True).head(k_hust).sort_values(["group", "h"])
        metas.append(pick.assign(nguon="hust", vong=-1)); rows.append(rw[pick.i.values])
    M = pd.concat(metas, ignore_index=True).drop(columns=["i", "h"])
    M.insert(0, "rid", np.arange(len(M)))
    M["nhan"] = [SL.TEN_LOP[int(k)] for k in M.label_id]
    return M, np.concatenate(rows, 0)


def tham_chieu(M: pd.DataFrame, groups: dict, runs: Path, p3p2: Path, p3h: Path) -> pd.DataFrame:
    """Ket qua da khoa cho tung (mau, SNR, backbone): l0..l3 = tong log p CNN 22 cua so, p3_ref, gop_ref."""
    import p3_pilot as PP
    lc = PP.LC
    B2 = pd.read_csv(p3p2 / "p3_p2_ban_ghi_test.csv.gz", dtype={"snr": str})
    LA = pd.read_csv(p3h / "p3_hust_logp.csv.gz", dtype={"snr": str}) if (p3h / "p3_hust_logp.csv.gz").is_file() else None
    out = []
    for bb, g in groups.items():
        mien = M[M.nguon == "trong_mien"]
        for r, mr in mien.groupby("vong"):
            V = PP.v6_records(pd.read_csv(runs / f"{g}_r{r}" / "preds_test_p2.csv.gz", dtype={"snr": str}))
            b = B2[(B2.group == g) & (B2["round"] == r)][KEY + ["p3", "gop"]].rename(columns={"p3": "p3_ref", "gop": "gop_ref"})
            x = mr[["rid", "file", "j"]].merge(V, on=["file", "j"]).merge(b, on=KEY)
            out.append(x.assign(backbone=bb))
        hu = M[M.nguon == "hust"]
        if len(hu) and LA is not None:
            f = runs / "hust" / g / "preds_hust_p2.csv.gz"
            if f.is_file():
                d = pd.read_csv(f, dtype={"snr": str})
                d = d.assign(dataset="hust")
                V = PP.v6_records(d)
                x = hu[["rid", "file", "j"]].merge(V, on=["file", "j"]).merge(LA[KEY + SL_LA], on=KEY)
                la = x[SL_LA].to_numpy(float)
                x["p3_ref"] = la.argmax(1)
                x["gop_ref"] = PP.fuse(x[lc].to_numpy(float), la).argmax(1)
                out.append(x.drop(columns=SL_LA).assign(backbone=bb))
    T = pd.concat(out, ignore_index=True)
    return T[["rid", "snr", "backbone"] + lc + ["p3_ref", "gop_ref"]].sort_values(["rid", "snr", "backbone"]).reset_index(drop=True)


SL_LA = [f"la{i}" for i in range(4)]


def chi_ty_le_lop(argv) -> dict:
    """--chi-ty-le-lop --runs result --out demo_models: bo sung ty_le_lop.json cho goi DA CO, khong dung toi mo hinh."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi-ty-le-lop", action="store_true")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mf = _json(Path(a.out) / SL.MANIFEST)
    for bb, v in mf["cnn"].items():
        for r in mf["rounds"]:
            if SL.sha_file(Path(a.runs) / f"{v['group']}_r{r}" / "best.pt") != v["best_pt_sha256"][str(r)]:
                raise SystemExit(f"{bb} vong {r}: best.pt trong --runs khac goi demo -> dung")
    log(f"da ghi {ghi_ty_le_lop(Path(a.runs), mf['cnn'], mf['rounds'], Path(a.out))}")
    return {}


def main(argv=None) -> dict:
    argv = sys.argv[1:] if argv is None else argv
    if "--chi-ty-le-lop" in argv:
        return chi_ty_le_lop(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot", help="thu muc pilot P3 da khoa (P3_KHOA.json)")
    ap.add_argument("--p3-runs", default=None, help="thu muc lan chay v6 trong P3_KHOA.json (mac dinh = --runs)")
    ap.add_argument("--p3-p2", default=None, help="ket qua p3_giao_thuc2.py voi nhom v8 (mac dinh <runs>/p3_p2_v8)")
    ap.add_argument("--p3-hust", default=None, help="thu muc p3_hust.py (mac dinh <runs>/p3_hust)")
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--out", default=str(HERE / "demo_models"))
    ap.add_argument("--mau-moi-o", type=int, default=1, help="so ban ghi mau moi (vong, bo, lop)")
    ap.add_argument("--hust-moi-vb", type=int, default=2, help="so ban ghi mau moi vong bi HUST test")
    ap.add_argument("--ghi-de", action="store_true")
    ap.add_argument("--kiem-tra-snr", default="clean,0")
    ap.add_argument("--kiem-tra-gioi-han", type=int, default=0)
    ap.add_argument("--thiet-bi", default="auto", help="thiet bi de KIEM TRA (auto: GPU neu co)")
    ap.add_argument("--bo-kiem-sha-best", action="store_true", help=argparse.SUPPRESS)       # cho selftest
    a = ap.parse_args(argv)
    from chia_nhieu import load_split
    from cwt_core import SNR_LEVELS
    from dataset import Store, pu_cap_mask, round_split
    from noise import NoisePool
    import p3_dac_trung as P
    import p3_hust as PH
    import p3_pilot as PP
    from hinh_hoc_vong_bi import orders_for_rows
    from p3_khoa_ci import KHOA, lock_or_verify
    runs, p3, out = Path(a.runs), Path(a.p3), Path(a.out)
    p3p2 = Path(a.p3_p2) if a.p3_p2 else runs / "p3_p2_v8"
    p3h = Path(a.p3_hust) if a.p3_hust else runs / "p3_hust"
    if (out / SL.MANIFEST).exists() and not a.ghi_de:
        raise SystemExit(f"{out} da co goi demo: dung lai goi cu, hoac them --ghi-de neu that su can xuat lai")
    if not (p3p2 / "p3_p2_ban_ghi_test.csv.gz").is_file():
        raise SystemExit(f"thieu {p3p2 / 'p3_p2_ban_ghi_test.csv.gz'} (p3_giao_thuc2.py --groups <3 nhom v8> --out ...)")

    log("1. nhom CNN da khoa")
    groups, info, rounds = nhom_cnn(runs, a.bo_kiem_sha_best)
    log("   " + ", ".join(f"{k}: {v}" for k, v in groups.items()))
    log("2. P3: kiem tra khoa + fit lai tung vong")
    if not (p3 / KHOA).is_file():
        raise SystemExit(f"chua co {p3 / KHOA}")
    lock_or_verify(p3, Path(a.p3_runs or a.runs))
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    PP.P_SNR = list(SNR_LEVELS)
    if [int(x) for x in reg["params"]["rounds"].split(",")] != rounds:
        raise SystemExit("pilot P3 khong du 5 vong")
    nsp = load_split(a.noise_split)
    for k, v in info.items():
        if v["noise_split_sha256"] not in (None, nsp["sha256"]):
            raise SystemExit(f"{k}: train voi ban chia nhieu khac {nsp['sha256'][:12]}")
    st = Store(a.store)
    m = st.m
    cap = pu_cap_mask(m)
    old = pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
    if out.exists():
        shutil.rmtree(out)
    for sub in ("cnn", "p3", "nhieu", "mau"):
        (out / sub).mkdir(parents=True)
    tai_lap = {}
    rng = np.random.default_rng(0)
    for r in rounds:
        mdl, cal, tl = PH.refit_round(st, m, r, reg, p3, cap, old)
        z, sd = SL.p3_tu_variant(mdl)
        SL.luu_p3(out / "p3" / f"p3_r{r}", z, sd)
        X = pd.DataFrame(rng.normal(size=(64, P.N_FEAT)) * 3, columns=PP.FC).assign(dataset=list(cal["_info"])[0] if cal["_info"] else "x")
        ok = np.allclose(SL.doc_p3(out / "p3" / f"p3_r{r}").logp(X[PP.FC].to_numpy(float), X.dataset.iloc[0]), mdl.logp(X), atol=1e-6)
        if not ok:
            raise SystemExit(f"vong {r}: P3 doc lai tu goi khac mo hinh vua fit")
        tai_lap[str(r)] = tl
    sp0 = round_split(m, 0)
    ad = sp0["hust_adapt"][m["label_id"].values[sp0["hust_adapt"]] == 0]
    ad_meta, ad_rows = PP.make_records(m, ad)
    if len(ad_meta) >= SL.MIN_NEN:
        Fa = P.features_for_records(lambda i: np.stack([np.asarray(st.w[q], np.float64) for q in ad_rows[i]]),
                                    ad_meta["rpm"].values / 60.0, orders_for_rows(ad_meta.dataset.values, ad_meta.group.values))
        np.save(out / "p3" / "nen_hust_A.npy", Fa)
        log(f"   nen A HUST: {len(ad_meta)} ban ghi normal sach ({', '.join(sorted(set(ad_meta.group)))})")

    log("3. kho nhieu Noise15 (vai tro test)")
    pool = NoisePool.from_bank(st.bank, nsp, "test")
    np.savez(out / "nhieu" / "noise15_test.npz", data=np.asarray(pool.data, np.float32), offsets=pool.offsets, lengths=pool.lengths)
    (out / "nhieu" / "noise15_test.json").write_text(json.dumps({"names": pool.names, "set_of": pool.set_of,
                                                                 "split_sha256": nsp["sha256"]}, ensure_ascii=False), encoding="utf-8")

    log("4. mau co san + tham chieu da khoa")
    M, rows = chon_mau(m, rounds, a.mau_moi_o, a.hust_moi_vb)
    np.save(out / "mau" / "cua_so.npy", np.stack([np.asarray(st.w[rw], np.float32) for rw in rows]))
    uid = np.array(np.asarray(m["uid"].values)[rows].tolist(), dtype=str)
    np.save(out / "mau" / "uid.npy", uid)
    T = tham_chieu(M, groups, runs, p3p2, p3h)
    co = set(T.rid)
    if len(co) < len(M):
        log(f"[canh bao] {len(M) - len(co)} mau khong co tham chieu da khoa (van giu de xem)")
    M.to_csv(out / "mau" / "mau.csv", index=False)
    T.to_csv(out / "mau" / "tham_chieu.csv.gz", index=False)
    log(f"   {int((M.nguon == 'trong_mien').sum())} mau trong mien + {int((M.nguon == 'hust').sum())} mau HUST; "
        f"{len(T)} dong tham chieu")

    log("   chep 15 mo hinh CNN")
    for bb, g in groups.items():
        for r in rounds:
            ck = torch.load(runs / f"{g}_r{r}" / "best.pt", map_location="cpu", weights_only=False)
            torch.save({k: v.detach().clone() for k, v in ck["model"].items()}, out / "cnn" / f"{bb}_r{r}.pt")
    ghi_ty_le_lop(runs, info, rounds, out)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    mf = {"tao_luc": time.strftime("%Y-%m-%d %H:%M:%S"), "he": "CNN v8 + P3 (giao thuc 2)", "groups": groups,
          "cnn": {k: {kk: vv for kk, vv in v.items()} for k, v in info.items()}, "rounds": rounds,
          "n_mau": {"trong_mien": int((M.nguon == "trong_mien").sum()), "hust": int((M.nguon == "hust").sum())},
          "nguon": {"selection_v8_sha256": SL.sha_file(runs / "selection_v8.json"), "p3_khoa_sha256": SL.sha_file(p3 / KHOA),
                    "p3_params_sha": reg["params_sha"], "p3_bien_the": reg["chon"], "p3_tai_lap": tai_lap,
                    "noise_split_sha256": nsp["sha256"], "store_manifest_sha256": st.info["manifest_sha256"]},
          "torch": torch.__version__, "code_sha": engine.code_sha(),
          "sha256": {p.relative_to(out).as_posix(): SL.sha_file(p) for p in files}}
    (out / SL.MANIFEST).write_text(json.dumps(mf, indent=1, ensure_ascii=False), encoding="utf-8")
    mb = sum(p.stat().st_size for p in files) / 2 ** 20
    log(f"5. da ghi {out} ({len(files)} file, {mb:.0f} MB). Kiem tra khop ket qua da khoa (SNR {a.kiem_tra_snr})...")
    goi = SL.GoiDemo(out, thiet_bi=a.thiet_bi)
    res = SL.kiem_tra(goi, [s.strip() for s in a.kiem_tra_snr.split(",")], a.kiem_tra_gioi_han or None, log=log)
    res["tieu_chi"] = TIEU_CHI
    res["dat"] = bool(all(res[k] >= v for k, v in TIEU_CHI.items()))
    (out / "kiem_tra_demo.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"KIEM TRA: CNN trung {res['cnn_trung'] * 100:.2f}% | P3 trung {res['p3_trung'] * 100:.2f}% | "
        f"gop trung {res['gop_trung'] * 100:.2f}% | lech TB log p CNN lon nhat {res['lech_logp_tb_max']:.2e} "
        f"-> {'DAT' if res['dat'] else 'CHUA DAT (xem kiem_tra_demo.json)'}")
    return res


if __name__ == "__main__":
    main()
