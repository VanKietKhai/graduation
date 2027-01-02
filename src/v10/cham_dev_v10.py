"""Cham CNN v10 tren 2 tap duoc phep chon cau hinh: fold val trong mien va HUST 6204/6205 (dev). HUST 6206-6208 bi khoa.

  python cham_dev_v10.py --store <store> --noise-split <json> --moc-v8 <code/result> --chay <run r0> <run r2> --ten buoc1
  them --p3 <demo_models>  de thu cach ghep co cong tren dev (P3 da khoa, chi doc)
Nhieu: v8val (kho val), seed 2026, cung cua so cho moi mo hinh. Diem dev = TB(6205, 6204), accuracy ban ghi 22 cua so.
Kiem do: v8 r0 / r2 phai ra lai 0,7102 / 0,4167 tren dev (tinh tu result_tn/cache/dev_cnn.npz cua 23/12), lech <= 0,02.
Ghi ket_qua_v10/dev_<ten>.json, khong ghi de.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import chung_v10 as C
import engine
import ghep_cong_v10 as G
import khoa_hust_v10 as K

MOC_DEV = {0: 0.7102, 1: 0.5194, 2: 0.4167, 3: 0.4949, 4: 0.5093}
# tieu chi de xuat cho Buoc 1-3 (TB cac vong so voi moc cung vong); nguoi dung duyet truoc khi train
TIEU_CHI = {"dev_sach_0_tang": 0.05, "dev_am10_giam_toi_da": 0.02, "val_f1_giam_toi_da": 0.0, "ball_dev_toi_thieu": 0.0, "moi_vong_khong_giam_qua": 0.02}


def ban_ghi(m, idx):
    """-> (rows [R,22], dong dau tung ban ghi). Chi ban ghi du 22 cua so."""
    import p3_pilot as PP
    meta, rows = PP.make_records(m, np.sort(idx))
    return meta, rows


def chi_so_dev(lp, y, la_6205) -> dict:
    """lp [6,R,4]. Hai phan 6205 / 6204 co trong so bang nhau; 6204 khong co file loi bi."""
    pr, per = lp.argmax(-1), []
    for g in (la_6205, ~la_6205):
        per.append((pr[:, g] == y[g]).mean(1))
    snr = np.mean(per, 0)
    return {"dev_6snr": float(snr.mean()), "dev_sach_0": float(snr[:4].mean()), "dev_am10": float(snr[5]), "theo_snr": snr.round(4).tolist(),
            "6205": float(per[0].mean()), "6204": float(per[1].mean()),
            "recall_sach_0": {c: float((pr[:4][:, y == k] == k).mean()) for k, c in enumerate(G.LOP)},
            "bao_nham": float((pr[:4][:, y == 0] != 0).mean())}


def nap(run: Path, dev):
    """Mo hinh + cau hinh anh cua 1 lan chay v10 hoac v8."""
    import torch
    from anh_v10 import TaoAnh
    from models import build_model
    cfg = json.loads((K.kiem_file(run) / "config.json").read_text(encoding="utf-8"))
    if cfg["backbone"] != "resnet18" or cfg["recipe"] not in ("v8", "v10"):
        raise SystemExit(f"{run}: chi cham ResNet18 v8 / v10")
    if cfg["recipe"] == "v10" and not (run / "xong.json").is_file():
        raise SystemExit(f"{run}: chua train xong")
    md = build_model("resnet18", cfg["cbam"], False, hybrid=True).to(dev)
    md.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=False)["model"])
    return cfg, md.eval(), TaoAnh(cfg.get("anh", "jet"), dev, cfg.get("kenh_b", "cao"))


def cham(run: Path, st, pool, dev, workers) -> dict:
    from dataset import pu_cap_mask
    from train_v10 import du_doan
    cfg, md, tao = nap(run, dev)
    r, m = int(cfg["round"]), st.m
    sp = K.chia_vong(st, r)
    o, nhe = {"ten": run.name, "vong": r}, engine.light_store(st)

    def chay(idx):
        rpm = engine.rpm_table(st, need=idx)
        ld = engine.make_loader(engine.MultiSNRSet(nhe, idx, C.SNRS, "v8val", base_seed=C.SEED, pool=pool), 128, workers, dev)
        P, Y, R, S = du_doan(md, ld, tao, dev, rpm)
        A = np.full((6, len(m), 4), np.nan, np.float32); A[S, R] = P
        return A, Y, S, P
    A, *_ = chay(sp["dev"])
    meta, rows = ban_ghi(m, sp["dev"])
    lp = np.log(np.clip(A[:, rows], 1e-6, 1)).mean(2)
    o["dev"] = chi_so_dev(lp, meta.label_id.values, meta.group.str.contains("6205").values)
    v = sp["val"][pu_cap_mask(m)[sp["val"]]]
    A, Y, S, P = chay(v)
    o["val"] = {"f1_6snr": float(np.mean([engine.macro_f1(Y[S == k], P[S == k].argmax(1)) for k in range(6)])),
                "ball": float(np.mean([engine.recalls(Y[S == k], P[S == k].argmax(1))[3] for k in range(6)]))}
    mt, rw = ban_ghi(m, v)
    d = np.log(np.clip(A[:, rw], 1e-6, 1)).mean(2).argmax(-1) == mt.label_id.values
    bo = np.mean([d[:, (mt.dataset == b).values].mean(1) for b in sorted(set(mt.dataset))], 0)
    o["val"].update(ban_ghi_sach_0=float(bo[:4].mean()), ban_ghi_am10=float(bo[5]))
    o["_P"] = lp
    return o


def dac_trung_p3(st, pool) -> tuple:
    """57 dac trung P3 cua ban ghi dev o 6 muc nhieu, cung cua so voi CNN. Chi doc 6204/6205."""
    import p3_dac_trung as P
    from hinh_hoc_vong_bi import orders_for_rows
    from noise import eval_window_v8
    idx = K.chia_vong(st, 0)["dev"]
    meta, rows = ban_ghi(st.m, idx)
    od, uid = orders_for_rows(meta.dataset.values, meta.group.values), st.m["uid"].values
    F = np.stack([P.features_for_records(lambda i: np.stack([eval_window_v8(np.asarray(st.w[q], np.float64), uid[q], s, "v8val", pool, C.SEED)
                                                             for q in rows[i]]), meta.rpm.values / 60.0, od) for s in C.SNRS])
    return meta, F


def ghep_dev(a_cnn, meta, F, p3: G.P3Khoa, bo_do, ch: G.CauHinh) -> dict:
    """a_cnn [6,R,4]. Nen khoe cua P3 lay tu co vong bi CON LAI (do 6205 thi nen 6204 va nguoc lai)."""
    y, la5 = meta.label_id.values, meta.group.str.contains("6205").values
    b, nh = np.zeros(a_cnn.shape), np.zeros(a_cnn.shape[:2], bool)
    for g in (la5, ~la5):
        nen = F[0][~g & (y == 0)]
        for s in range(6):
            b[s, g], nh[s, g] = p3.logp(F[s][g], nen), bo_do(F[s][g], nen)
    g = G.ghep(a_cnn, b, nh, True, True, ch)
    cb = [G.xac_minh(g["cnn"][s], F[s], ch) for s in range(6)]
    mot = G.lsm(G.lsm(a_cnn) + b)
    return {"cnn": chi_so_dev(a_cnn, y, la5), "p3": chi_so_dev(b, y, la5), "ghep_1_1": chi_so_dev(mot, y, la5), "ghep_cong": chi_so_dev(g["S"], y, la5),
            "theo_cnn": float((g["nhan"] == g["cnn"]).mean()), "w_tb_theo_snr": g["w"].mean(1).round(3).tolist(), "co_nhieu_theo_snr": nh.mean(1).round(3).tolist(),
            "canh_bao_mau_thuan_theo_snr": [round(float(np.mean([x.startswith("mau") for x in c])), 3) for c in cb]}


def so_sanh(moi: list, moc: list) -> dict:
    """Ap TIEU_CHI, so cap cung vong."""
    M = {o["vong"]: o for o in moc}
    d = lambda f: np.array([f(o) - f(M[o["vong"]]) for o in moi])
    dev, am, f1 = d(lambda o: o["dev"]["dev_sach_0"]), d(lambda o: o["dev"]["dev_am10"]), d(lambda o: o["val"]["f1_6snr"])
    ball = float(np.mean([o["dev"]["recall_sach_0"]["ball"] for o in moi]))
    k = TIEU_CHI
    dat = {"dev sach..0 dB tang": bool(dev.mean() >= k["dev_sach_0_tang"]), "khong vong nao tut": bool((dev >= -k["moi_vong_khong_giam_qua"]).all()),
           "dev -10 dB khong tut": bool(am.mean() >= -k["dev_am10_giam_toi_da"]), "val F1 khong giam": bool(f1.mean() >= -k["val_f1_giam_toi_da"]),
           "nhan ra loi bi tren dev": ball > k["ball_dev_toi_thieu"]}
    return {"delta": {"dev_sach_0": dev.round(4).tolist(), "dev_am10": am.round(4).tolist(), "val_f1": f1.round(4).tolist()}, "ball_dev": ball,
            "do_lech_giua_vong": {"moi": float(np.std([o["dev"]["dev_sach_0"] for o in moi])), "moc": float(np.std([M[o["vong"]]["dev"]["dev_sach_0"] for o in moi]))},
            "dat": dat, "ket_luan": "DAT" if all(dat.values()) else "KHONG DAT"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True); ap.add_argument("--noise-split", required=True)
    ap.add_argument("--chay", nargs="+", required=True, help="thu muc lan chay v10 (r0, r2)")
    ap.add_argument("--moc-v8", help="thu muc code/result (ResNet18 v8 cung vong)")
    ap.add_argument("--moc", nargs="*", default=[], help="hoac: lan chay v10 cua buoc truoc lam moc")
    ap.add_argument("--p3", help="thu muc demo_models (chi doc)")
    ap.add_argument("--ten", required=True); ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    a = ap.parse_args(argv)
    import torch
    from chia_nhieu import ensure_pools, load_split
    f = Path(a.out) / f"dev_{a.ten}.json"
    if f.exists():
        raise SystemExit(f"{f} da co: khong ghi de, doi --ten")
    if bool(a.moc_v8) == bool(a.moc):
        raise SystemExit("can dung 1 trong 2: --moc-v8 hoac --moc")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = K.mo_store(a.store)
    pool = ensure_pools(st.bank, load_split(a.noise_split), Path(a.out) / "_noise_v8", roles=("train", "val"))["val"]
    moi = [cham(Path(x), st, pool, dev, a.workers) for x in a.chay]
    moc_d = [Path(x) for x in a.moc] or [Path(a.moc_v8) / f"resnet18_cbam1_pre1_bal0_hyb1_v8_r{o['vong']}" for o in moi]
    moc = [cham(x, st, pool, dev, a.workers) for x in moc_d]
    if a.moc_v8 and st.info["manifest_sha256"].startswith("ad38e16b"):
        for o in moc:
            if abs(o["dev"]["dev_6snr"] - MOC_DEV[o["vong"]]) > 0.02:
                raise SystemExit(f"KIEM DO HONG: v8 r{o['vong']} dev {o['dev']['dev_6snr']:.4f}, phai ~{MOC_DEV[o['vong']]:.4f}. Dung, bao lai.")
    kq = {"so_sanh": so_sanh(moi, moc), "tieu_chi": TIEU_CHI}
    if a.p3:
        meta, F = dac_trung_p3(st, pool)
        p3 = G.P3Khoa(Path(a.p3) / "p3"); bd = G.BoDoNhieu(Path(a.p3) / "bo_do_nhieu.npz", p3)
        tb = lambda ds: np.mean([G.lsm(o["_P"]) for o in ds], 0)
        kq["ghep"] = {"cau_hinh": vars(G.CauHinh()), "moi": ghep_dev(tb(moi), meta, F, p3, bd, G.CauHinh()), "moc": ghep_dev(tb(moc), meta, F, p3, bd, G.CauHinh())}
    kq.update({k: [{x: v for x, v in o.items() if x[0] != "_"} for o in ds] for k, ds in (("moi", moi), ("moc", moc))})
    f.write_text(json.dumps(kq, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, ds in (("MOC", moc), ("MOI", moi)):
        for o in ds:
            print(f"{k} r{o['vong']}: dev sach..0 {o['dev']['dev_sach_0']:.3f}, -10 dB {o['dev']['dev_am10']:.3f}, ball dev {o['dev']['recall_sach_0']['ball']:.3f} | "
                  f"val F1 {o['val']['f1_6snr']:.3f}, ball val {o['val']['ball']:.3f}")
    print(json.dumps(kq["so_sanh"], indent=1, ensure_ascii=False)); print("da ghi", f)
    return kq


if __name__ == "__main__":
    main()
