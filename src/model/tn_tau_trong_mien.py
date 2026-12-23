"""Do tau = 0.5 tren fold TEST trong mien (giao thuc 2, Noise15) tu du doan da luu. CHI BAO CAO: tau da chot tren 6204/6205."""
from tn_chung import *                                       # noqa: F401,F403
import p3_giao_thuc2 as P2
import chi_so_ban_ghi as BG
from dataset import round_split

N = moi(); m = N.m; mdls = p3_mo_hinh(N); pi = pi_lop(N); KEY = ["snr", "file", "j"]; dong = []
for r in range(5):
    cd = next((GOC / "result/p3_p2_v8/cache").glob(f"r{r}_*")); meta, rows = PP.make_records(m, round_split(m, r)["test"])
    assert all((cd / f"test_p2_{s}.npz").is_file() for s in SNRS)
    Te = P2.test_p2_features(N.st, meta, rows, None, SNRS, cd); l3 = mdls[r][0].logp(Te)
    for i, g in enumerate(N.groups):
        D = pd.read_csv(GOC / f"result/{g}_r{r}/preds_test_p2.csv.gz", dtype={"snr": str}); p0 = D[BG.PC].to_numpy(float)
        for tau in (0.0, 0.5):
            D[BG.PC] = chinh_tau(p0, pi[i, r], tau)
            M = Te[KEY + ["dataset", "label_id"]].assign(i=np.arange(len(Te))).merge(PP.v6_records(D), on=KEY, how="outer", indicator=True)
            assert (M._merge == "both").all()
            M["p"] = PP.fuse(M[PP.LC].to_numpy(float), l3[M.i.values]).argmax(1)
            for s in map(str, SNRS):
                b = M[M.snr == s]
                dong.append({"bb": BB[i], "r": r, "tau": tau, "snr": s, "deu": PP.acc_deu(b, b.p.values), "n": len(b),
                             **{f"n{k}": int((b.label_id == k).sum()) for k in range(4)}, **{f"d{k}": int(((b.label_id == k) & (b.p == k)).sum()) for k in range(4)}})
R = pd.DataFrame(dong); R.to_csv(OUT / "tau_trong_mien.csv", index=False)
for ten, q in (("sach..0", R[~R.snr.isin(["-5", "-10"])]), ("-5", R[R.snr == "-5"]), ("-10", R[R.snr == "-10"])):
    g = q.groupby(["bb", "tau"]); t = g[["deu"]].mean()
    for k, l in enumerate(("normal", "outer", "inner", "ball")):
        t["R_" + l] = g[f"d{k}"].sum() / g[f"n{k}"].sum()
    t["gop_chung"] = g[[f"d{k}" for k in range(4)]].sum().sum(1) / g["n"].sum()
    print(ten); print(t.round(4).to_string()); print(t.groupby("tau").mean().round(4).to_string())
