"""GD5 - hieu chinh logit theo ty le lop (tau) + ban ghi 44 cua so (chi bao cao).   python tn_ball.py"""
from tn_danh_gia import *                                    # noqa: F401,F403

UV = {"G0": he_g1(1.0), **{f"tau={t}": he_g1(1.0, t) for t in TAU[1:]}}


def dai_44(N, mdls):
    """Ban ghi 44 cua so (2 ban ghi lien tiep cung file) so voi 22, tren cung doan tin hieu; he G0, -5/-10 dB."""
    z = np.load(CACHE / "dev_cnn.npz"); D = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
    meta, idx = D["meta"], z["idx"]; vt = {int(r): i for i, r in enumerate(idx)}
    pos = np.vectorize(vt.get)(D["rows"]); C = cua_so_44(meta)
    Pw = z["P"].reshape(3, 5, 6, len(idx), 4).astype(float).mean(1)
    K = dt6(D["K"], D["khoe_meta"])[0]
    o = {}
    for ten, (nen, do) in FOLD.items():
        c = C[meta.group.str.contains(do).values[C[:, 0]]]; mt = meta.iloc[c[:, 0]].reset_index(drop=True)
        k = D["khoe_meta"].group.str.contains(nen).values
        for i in (4, 5):
            T = {q: v[c].mean(1) for q, v in D["T"][str(SNRS[i])].items()}
            l44 = p3_logp(mdls, bang(mt, dt_tu_tho(T, mt), SNRS[i]), K[k])
            y = mt.label_id.values; a44, a22 = [], []
            for b in range(3):
                a44.append(((a_tu_cua_so(Pw[b, i:i + 1], pos[c].reshape(len(c), -1))[0] + l44).argmax(1) == y).mean())
                for h in (0, 1):
                    mh = meta.iloc[c[:, h]].reset_index(drop=True)
                    Fh = dt_tu_tho({q: v[c[:, h]] for q, v in D["T"][str(SNRS[i])].items()}, mh)
                    a22.append(((a_tu_cua_so(Pw[b, i:i + 1], pos[c[:, h]])[0] + p3_logp(mdls, bang(mh, Fh, SNRS[i]), K[k])).argmax(1) == y).mean())
            o[f"{ten} {SNRS[i]} dB"] = {"n_44": len(c), "acc_44": float(np.mean(a44)), "acc_22": float(np.mean(a22))}
    return o


if __name__ == "__main__":
    kiem_quy_tac()
    N = moi(); mdls = p3_mo_hinh(N); dev, tm = nap_dev(N, mdls), nap_tm(mdls)
    r = chay(UV, dev, tm, khoa="D1"); in_bang(r, "GD5 tau (chon theo D1)")
    r["cnn_rieng"] = {f"tau={t}": do_dev(lambda c, b, t=t: c.a[(b, t)].argmax(-1), dev) for t in TAU}
    print({k: (round(v["dev"], 3), v["rec"]) for k, v in r["cnn_rieng"].items()})
    r["ban_ghi_44"] = dai_44(N, mdls); print(r["ban_ghi_44"])
    luu("gd5_ball", r)
