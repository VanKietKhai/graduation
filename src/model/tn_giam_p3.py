"""Giam phieu P3 chi khi nhieu gan -10 dB, tren he chinh thuc (tau 0.5). Khong train mang, khong doc hust_test.
  python tn_giam_p3.py --khoa   ghi luat truoc khi do
  python tn_giam_p3.py --chon   chon tren fold val + 6204/6205
  python tn_giam_p3.py --xuat   ghi bo do da chon vao demo/demo_models/bo_do_nhieu.npz
  python tn_giam_p3.py --test   chi khi --chon DAT: xac nhan 1 lan tren fold test trong mien"""
import sys

from tn_danh_gia import *                                    # noqa: F401,F403
import ghep_ensemble as GE

F_LUAT, F_CHON, F_TEST = OUT / "quy_tac_giam_p3.json", OUT / "giam_p3_chon.json", OUT / "giam_p3_test.json"
LUAT = {
    "he_goc": "lsm(TB log p CNN tau 0.5) + 1.0 * log p P3 (nen A)",
    "he_moi": "nhu tren, phieu P3 = w khi diem nhieu > nguong, con lai = 1",
    "bo_doan": "hoi quy logistic 57 dac trung P3 (fit_nhieu, lam 1e-2), hoc tren fold train; duong = -10 dB, am = sach..-5 dB",
    "nguong": "phan vi q cua diem ban ghi sach..0 dB trong train, cham cheo 5 phan theo vong bi",
    "q": [0.9, 0.95, 0.99], "w": [0.0, 0.25, 0.5], "tau": 0.5, "seed": SEED,
    "may_la": "phieu = TB 5 vong; dac trung chuan hoa theo nen A",
    "chon": "trong cac ung vien dat het rang buoc, acc val -10 dB cao nhat; hoa 0.005 thi w lon hon, q lon hon",
    "rang_buoc": {"val -10 tang >=": 0.02, "val sach..0 giam <=": 0.005, "val -5 giam <=": 0.01, "bao nham val sach..0 <=": 0.10,
                  "dev sach..0 giam <=": 0.01, "dev -5 giam <=": 0.01, "dev -10 giam <=": 0.0},
    "tran": "biet truoc muc -10 dB that, chi tham chieu",
    "ghi_chu": "diem val/dev cua he goc theo SNR da biet truoc khi dat luat; fold test cua he goc cung da biet; 6206-6208 khong dung"}


def nhom_phan(g, k=5):
    u = sorted(set(g)); p = np.random.default_rng(SEED).permutation(len(u)) % k
    return pd.Series(g).map(dict(zip(u, p))).values


def hoc(N, r, cal):
    T = GN.p3_train(N, r); y = (T.snr == "-10").to_numpy(float); X = PP.apply_calib(T, cal); w = GN.can_bang(T, y)
    ph, oof = nhom_phan(T.group.values), np.zeros(len(T))
    for k in range(5):
        a = ph != k
        oof[~a] = GN.doan_nhieu(GN.fit_nhieu(X[a], y[a], w[a]), X[~a])
    nhe = ~T.snr.isin(["-5", "-10"]).values
    return GN.fit_nhieu(X, y, w), {q: float(np.quantile(oof[nhe], q)) for q in LUAT["q"]}, GN.auc(oof[y == 1], oof[nhe])


def do(ncs, phieu):
    """phieu(c) -> [6,R]. Tra acc theo SNR, can bang bo du lieu."""
    o = []
    for c in ncs:
        p = np.stack([(c.a[(b, 0.5)] + phieu(c)[..., None] * c.l3).argmax(-1) for b in BB]); ok = p == c.y
        o.append(np.mean([ok[..., c.ds == d].mean((0, 2)) for d in sorted(set(c.ds))], 0))
    return np.array(o)


def tom(A):
    m = A.mean(0); return {"sach..0": round(float(m[:4].mean()), 4), "-5": round(float(m[4]), 4), "-10": round(float(m[5]), 4)}


def main():
    j = json.loads(json.dumps(LUAT))
    if "--khoa" in sys.argv:
        assert not F_LUAT.exists(); F_LUAT.write_text(json.dumps(dict(j, thoi_diem=time.strftime("%F %T")), indent=1, ensure_ascii=False), encoding="utf-8"); print("da khoa"); return
    old = json.loads(F_LUAT.read_text(encoding="utf-8")); old.pop("thoi_diem"); assert old == j
    N = moi(); mdls = p3_mo_hinh(N); H = {r: hoc(N, r, mdls[r][1]) for r in range(5)}
    mot = lambda c: np.ones(c.l3.shape[:2])
    tran = lambda w: (lambda c: np.where(np.arange(6)[:, None] == 5, w, 1.0) * mot(c))
    if "--chon" in sys.argv:
        assert not F_CHON.exists()
        tm, dev = nap_tm(mdls), nap_dev(N, mdls)
        Z = pickle.loads((CACHE / "trong_mien.pkl").read_bytes())["vong"]; D = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
        for r, c in enumerate(tm):
            c.d = [GN.doan_nhieu(H[r][0], PP.apply_calib(Z[r]["V"], mdls[r][1])).reshape(6, -1)]; c.h = [H[r][1]]
        K0 = dt6(D["K"], D["khoe_meta"])[0]
        for c in dev:
            k = D["khoe_meta"].group.str.contains(FOLD[c.ten][0]).values; c.d, c.h = [], []
            for r in range(5):
                cal = dict(mdls[r][1], hust=PH.base_A(K0[k], mdls[r][1]))
                T = pd.concat([bang(c.meta, c.F[i], s) for i, s in enumerate(SNRS)], ignore_index=True)
                c.d.append(GN.doan_nhieu(H[r][0], PP.apply_calib(T, cal)).reshape(6, -1)); c.h.append(H[r][1])
        ph = lambda w, q: (lambda c: np.mean([np.where(d > h[q], w, 1.0) for d, h in zip(c.d, c.h)], 0))
        co = lambda ncs, q: np.mean([np.mean([(d > h[q]).mean(1) for d, h in zip(c.d, c.h)], 0) for c in ncs], 0)
        g, gd = tom(do(tm, mot)), tom(do(dev, mot)); R = {}
        for w in sorted(LUAT["w"], reverse=True):
            for q in sorted(LUAT["q"], reverse=True):
                a, b, f = tom(do(tm, ph(w, q))), tom(do(dev, ph(w, q))), co(tm, q)
                L = LUAT["rang_buoc"]; e = 1e-9
                ok = {"val -10 tang >=": a["-10"] - g["-10"] >= .02 - e, "val sach..0 giam <=": g["sach..0"] - a["sach..0"] <= .005 + e, "val -5 giam <=": g["-5"] - a["-5"] <= .01 + e,
                      "bao nham val sach..0 <=": f[:4].mean() <= .1 + e, "dev sach..0 giam <=": gd["sach..0"] - b["sach..0"] <= .01 + e, "dev -5 giam <=": gd["-5"] - b["-5"] <= .01 + e, "dev -10 giam <=": gd["-10"] - b["-10"] <= e}
                assert set(ok) == set(L)
                R[f"w={w} q={q}"] = {"w": w, "q": q, "val": a, "dev": b, "co_val": f.round(3).tolist(), "co_dev": co(dev, q).round(3).tolist(), "truot": [k for k, v in ok.items() if not v]}
        dat = {k: v for k, v in R.items() if not v["truot"]}; best = max((v["val"]["-10"] for v in dat.values()), default=None)
        ch = next((k for k, v in dat.items() if v["val"]["-10"] >= best - .005 - 1e-12), None)
        o = {"goc": {"val": g, "dev": gd}, "auc_oof_train": [round(H[r][2], 3) for r in range(5)], "tran": {str(w): {"val": tom(do(tm, tran(w))), "dev": tom(do(dev, tran(w)))} for w in LUAT["w"]}, "ung_vien": R, "chon": ch}
        F_CHON.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")
        for k, v in o.items():
            print(k, *(f"\n   {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else [v])
        return
    if "--xuat" in sys.argv:
        ch = json.loads(F_CHON.read_text(encoding="utf-8")); u = ch["ung_vien"][ch["chon"]]; goi = GOC / "demo/demo_models"
        sha = [hashlib.sha256((goi / f"p3/p3_r{r}.npz").read_bytes()).hexdigest() for r in range(5)]
        np.savez(goi / "bo_do_nhieu.npz", w=u["w"], q=u["q"], nguong=[H[r][1][u["q"]] for r in range(5)], p3_sha256=sha,
                 **{k: np.stack([H[r][0][k] for r in range(5)]) for k in ("mu", "sd", "th")})
        print("da ghi bo_do_nhieu.npz", ch["chon"]); return
    if "--test" in sys.argv:
        import chi_so_ban_ghi as BG, p3_giao_thuc2 as P2
        from dataset import round_split
        ch = json.loads(F_CHON.read_text(encoding="utf-8")); assert ch["chon"] and not F_TEST.exists()
        w, q = (ch["ung_vien"][ch["chon"]][k] for k in ("w", "q")); pi = pi_lop(N); o = []
        for r in range(5):
            cd = next((GOC / "result/p3_p2_v8/cache").glob(f"r{r}_*")); meta, rows = PP.make_records(N.m, round_split(N.m, r)["test"])
            Te = P2.test_p2_features(N.st, meta, rows, None, SNRS, cd); l3 = mdls[r][0].logp(Te)
            fl = GN.doan_nhieu(H[r][0], PP.apply_calib(Te, mdls[r][1])) > H[r][1][q]
            for i, g in enumerate(N.groups):
                D = pd.read_csv(GOC / f"result/{g}_r{r}/preds_test_p2.csv.gz", dtype={"snr": str}); D[BG.PC] = chinh_tau(D[BG.PC].to_numpy(float), pi[i, r], .5)
                A = GE.align(Te, PP.v6_records(D), g)
                for s in map(str, SNRS):
                    m = (Te.snr == s).values
                    o.append({"r": r, "bb": BB[i], "snr": s, "co": fl[m].mean(), "goc": PP.acc_deu(Te[m], (A + l3)[m].argmax(1)), "moi": PP.acc_deu(Te[m], (A + np.where(fl, w, 1.)[:, None] * l3)[m].argmax(1))})
        T = pd.DataFrame(o).groupby("snr")[["goc", "moi", "co"]].mean().loc[[str(s) for s in SNRS]].round(4)
        F_TEST.write_text(json.dumps({"chon": ch["chon"], "bang": T.to_dict()}, indent=1), encoding="utf-8"); print(T)


if __name__ == "__main__":
    main()
