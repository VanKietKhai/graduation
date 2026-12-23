"""Demo (tau 0.5) phai cho cung quyet dinh voi lan cham GD7 tren cac mau HUST co san."""
import sys; from tn_chung import *; from tn_quy_tac import *
sys.path.insert(0, str(GOC / "demo")); import suy_luan as SL
goi = SL.GoiDemo(GOC / "demo/demo_models", thiet_bi="auto"); N = moi(); pi = pi_lop(N)
from dataset import round_split
assert all(np.allclose(goi.ty_le[(b, r)], pi[i, r]) for i, b in enumerate(BB) for r in range(5)); print("ty le lop khop")
Z = pickle.loads((OUT / "du_doan_hust.pkl").read_bytes()); idx = round_split(N.m, 0)["hust_test"]; vt = {u: k for k, u in enumerate(N.m.uid.values[idx])}
G = Z["O"][("goc", "")].reshape(3, 5, 6, -1, 4).astype(float); L = pd.read_csv(GOC / "result/p3_hust/p3_hust_logp.csv.gz", dtype={"snr": str}).set_index(["snr", "file", "j"])
n = k = doi = d0 = d5 = 0; lech = 0
H = goi.mau[goi.mau.nguon == "hust"]
for rid in H.index:
    uid = goi.cua_so(rid)[1]; q = [vt[u] for u in uid]; f, w = uid[0].rsplit("/", 1); y = int(H.label_id[rid])
    for s, si in (("clean", 0), (0, 3)):
        l3 = L.loc[(str(s), f, int(w) // 22), ["la0", "la1", "la2", "la3"]].to_numpy(float)
        for i, b in enumerate(BB):
            pw = chinh_tau(G[i][:, si][:, q], pi[i][:, None, :], .5).mean(0); e = SL.gop(SL.tong_log(pw), l3); e0 = SL.gop(SL.tong_log(G[i][:, si][:, q].mean(0)), l3)
            kq = SL.chan_doan_mau(goi, rid, b, s); n += 1; k += kq["lop"] == e.argmax(); doi += e0.argmax() != e.argmax(); d0 += e0.argmax() == y; d5 += kq["lop"] == y; lech = max(lech, np.abs(kq["p_cua_so"] - pw).max())
print(f"{n} truong hop, demo trung GD7: {k}/{n}, lech xs window max {lech:.4f}; dung truoc {d0} -> sau {d5}; doi ket luan {doi}")
