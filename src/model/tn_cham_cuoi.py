"""GD7 - cham hust_test (6206-6208) DUNG 1 LAN cho moi bien the da dang ky.
  python tn_cham_cuoi.py --dang-ky     ghi dang_ky_truoc.json (chua dung toi hust_test)
  python tn_cham_cuoi.py --cham        tao khoa, tinh, ghi ket qua
  python tn_cham_cuoi.py --bao-cao     dung lai bang tu du doan da luu (khong tinh lai mo hinh)"""
import sys

from tn_adabn import *                                       # noqa: F401,F403
from tn_adabn import bien_the, chay_bt
from tn_quy_tac import W

DK, KHOA, DD = OUT / "dang_ky_truoc.json", OUT / "TN_HUST_DA_CHAM.lock", OUT / "du_doan_hust.pkl"
THU_TU = ["GD2", "G1", "G2", "FS", "BN", "tau", "2T"]


def doc(t):
    return json.loads((OUT / f"{t}.json").read_text(encoding="utf-8"))


def sha_code():
    return {f.name: PH.sha(f) for f in sorted(GOC.glob("tn_*.py"))}


def dang_ky():
    assert not DK.exists() and not KHOA.exists()
    g2_, g3, g4, g5 = doc("gd2_gop"), doc("gd3_hai_tang"), doc("gd4_adabn"), doc("gd5_ball")
    B = g2_["bang"]; w = max([k for k in B if k.startswith("G1")], key=lambda k: B[k]["dev"])
    bt = {"G0": {"loai": "g1", "w": 1.0}, "G1": {"loai": "g1", "w": float(w.split("=")[1])}, "G2": {"loai": "g2"}}
    nhan, diem = {}, {}
    for k in ("G1", "G2"):
        x, b = B[w if k == "G1" else "G2"], B["G0"]
        nhan[k] = bool(g2_["nhan"] and g2_["chon"] == (w if k == "G1" else "G2")); diem[k] = x["dev"]
    if g3["chon"] != "G0":
        _, n, nen, q = g3["chon"].split()
        bt["2T"] = {"loai": "2t", "t2": n if n in "ab" else ["c", float(n[1:])], "nen": nen, "q": float(q.split("=")[1])}
        nhan["2T"], diem["2T"] = g3["nhan"], g3["bang"][g3["chon"]]["dev"]
    for k in ("FS", "BN"):
        if any(g4[k]["alpha"].values()):
            bt[k] = {"loai": "cnn", "nguon": k, "alpha": dict({b: 0.0 for b in BB}, **g4[k]["alpha"])}
            nhan[k], diem[k] = g4[k]["nhan"], g4[k]["bang"][k]["dev"]
    if g5["chon"] != "G0":
        bt["tau"] = {"loai": "tau", "tau": float(g5["chon"].split("=")[1])}
        nhan["tau"], diem["tau"] = g5["nhan"], g5["bang"][g5["chon"]]["dev"]
    ok = [k for k in THU_TU if nhan.get(k)]
    ct = next(k for k in ok if diem[k] >= max(diem[j] for j in ok) - HOA) if ok else "G0"
    d = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"), "bien_the": bt, "nhan_tren_dev": nhan, "diem_dev": dict(diem, G0=B["G0"]["dev"]),
         "he_chinh_thuc": ct, "tham_chieu": list(THAM_CHIEU), "chi_so": "accuracy ban ghi 22 cua so, TB 3 CNN: TB sach..0 dB (noi tiep 0.730), -5, -10; recall tung lop; bao nham normal",
         "nhieu": "Noise15, kieu p2, seed 42", "khai_bao": QUY_TAC["khai_bao"], "sha_code": sha_code(), "sha_quy_tac": PH.sha(OUT / "quy_tac.json"),
         "sha_ket_qua_dev": {t: PH.sha(OUT / f"{t}.json") for t in ("gd2_gop", "gd3_hai_tang", "gd4_adabn", "gd5_ball")}}
    DK.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: d[k] for k in ("bien_the", "nhan_tren_dev", "diem_dev", "he_chinh_thuc")}, indent=1, ensure_ascii=False))


def he_cua(v):
    return {"g1": lambda: he_g1(v["w"]), "g2": he_g2, "tau": lambda: he_g1(1.0, v["tau"]),
            "2t": lambda: he_2t(tuple(v["t2"]) if isinstance(v["t2"], list) else v["t2"], v["nen"], v["q"]),
            "cnn": lambda: (lambda c, b: (c.a[(b, v["nguon"])] + c.l3).argmax(-1))}[v["loai"]]()


def cham():
    d = json.loads(DK.read_text(encoding="utf-8"))
    assert d["sha_code"] == sha_code() and d["sha_quy_tac"] == PH.sha(OUT / "quy_tac.json"), "code / quy tac da doi sau dang ky"
    assert all(PH.sha(OUT / f"{t}.json") == s for t, s in d["sha_ket_qua_dev"].items())
    if KHOA.exists():
        raise SystemExit("da cham: khong cham lai")
    from dataset import round_split
    from noise import NoisePool
    N = moi(); mdls = p3_mo_hinh(N); models = nap_mo_hinh(N)
    st = pickle.loads((CACHE / "adabn_thong_ke.pkl").read_bytes())
    D = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
    idx = round_split(N.m, 0)["hust_test"]
    assert set(N.m["role"].values[idx]) == {"hust_test"} and not set(N.m["group"].values[idx]) & set(D["meta"].group)
    pool = NoisePool.from_bank(N.st.bank, N.nsp, "test")
    KHOA.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "sha_dang_ky": PH.sha(DK), "sha_dong": sha_dong(N.m, idx)}), encoding="utf-8")
    al = {k: [(k, d["bien_the"][k]["alpha"])] if k in d["bien_the"] else [] for k in ("BN", "FS")}
    bn, fs = bien_the(models, st["T"], al["BN"], al["FS"])
    O = chay_bt(N, models, idx, "p2", pool, 42, bn, fs)
    meta, rows = PP.make_records(N.m, idx); vt = {int(r): i for i, r in enumerate(idx)}; pos = np.vectorize(vt.get)(rows)
    T = {str(s): thong_ke_tho(N.st, N.m["uid"].values, rows, s, "p2", pool, 42) for s in SNRS}
    DD.write_bytes(pickle.dumps({"O": O, "meta": meta, "pos": pos, "T": T}))
    k = json.loads(KHOA.read_text(encoding="utf-8")); k["done"] = time.strftime("%Y-%m-%d %H:%M:%S"); k["sha_du_doan"] = PH.sha(DD)
    KHOA.write_text(json.dumps(k, indent=1), encoding="utf-8")
    bao_cao()


def nc_test(N, mdls, d):
    Z = pickle.loads(DD.read_bytes()); O, meta, pos = Z["O"], Z["meta"], Z["pos"]
    D = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
    K6, F6, pi = dt6(D["K"], D["khoe_meta"]), dt6(Z["T"], meta), pi_lop(N)
    r = lambda x: x.reshape(3, 5, 6, -1, 4).astype(float)
    G = r(O[("goc", "")]); a = {}
    for i, b in enumerate(BB):
        for t in TAU:
            a[(b, t)] = a_tu_cua_so(chinh_tau(G[i], pi[i][:, None, None, :], t).mean(0), pos)
        for k in ("BN", "FS"):
            if (k, k) in O:
                x = r(O[(k, k)])[i]
                a[(b, k)] = a_tu_cua_so(x.mean(0), pos) if np.isfinite(x).all() else a[(b, 0.0)]
    c = NC("T", meta.label_id.values, meta.dataset.values, a, p3_6(mdls, meta, F6, K6[0]), F6, t1_mot_may(K6, F6, [san_t1(q) for _, q in mdls.values()]))
    c.l3B, c.meta = p3_6(mdls, meta, F6, None), meta
    # 44 cua so, he G0
    C = cua_so_44(meta); d44 = {}
    for i in (4, 5):
        mt = meta.iloc[C[:, 0]].reset_index(drop=True); T = {q: v[C].mean(1) for q, v in Z["T"][str(SNRS[i])].items()}
        l = p3_logp(mdls, bang(mt, dt_tu_tho(T, mt), SNRS[i]), K6[0]); y = mt.label_id.values
        x44 = np.mean([((a_tu_cua_so(G[j].mean(0)[i:i + 1], pos[C].reshape(len(C), -1))[0] + l).argmax(1) == y).mean() for j in range(3)])
        p22 = np.stack([(c.a[(b, 0.0)] + c.l3).argmax(-1)[i] == c.y for b in BB])
        d44[str(SNRS[i])] = {"n": len(C), "acc_44": float(x44), "acc_22": float(p22[:, C].mean())}
    return c, d44


def bang_md(R):
    return "\n".join(["| " + " | ".join(R.columns) + " |", "|" + "---|" * len(R.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in R.values.tolist()])


def bao_cao():
    d = json.loads(DK.read_text(encoding="utf-8")); N = moi(); mdls = p3_mo_hinh(N); c, d44 = nc_test(N, mdls, d)
    he = {**{k: he_cua(v) for k, v in d["bien_the"].items()}, **{f"[tc] {k}": THAM_CHIEU[k] for k in d["tham_chieu"]}}
    g = c.meta.group.values; vb = sorted(set(g)); lop = np.array([c.y[g == v][0] for v in vb]); n = np.array([(g == v).sum() for v in vb])
    rng = np.random.default_rng(2026); W_ = np.zeros((2000, len(vb)))
    for k in range(4):
        ix = np.where(lop == k)[0]
        for t in rng.integers(0, len(ix), (len(ix), 2000)):
            np.add.at(W_, (np.arange(2000), ix[t]), 1)
    dong, S = [], {}
    for t, h in he.items():
        p = np.stack([h(c, b) for b in BB]); ok = p == c.y
        s = ok.mean((0, 2)); f = lambda sn: np.array([ok[:, sn][:, :, g == v].sum() / (3 * len(sn)) for v in vb])
        S[t] = f([0, 1, 2, 3]); bs = lambda x: (W_ @ x) / (W_ @ n)
        ci, dl = np.percentile(bs(S[t]), [2.5, 97.5]), np.percentile(bs(S[t] - S["G0"]), [2.5, 97.5])
        f1 = np.mean([engine.macro_f1(c.y, p[b, i]) for b in range(3) for i in range(4)])
        o = {"he": t, "sach..0": s[:4].mean(), "ci_thap": ci[0], "ci_cao": ci[1], "delta_G0": s[:4].mean() - S["G0"].sum() / n.sum(), "d_thap": dl[0], "d_cao": dl[1],
             "-5": s[4], "-10": s[5], "macro_f1": f1, "bao_nham": (p[:, :4][..., c.y == 0] != 0).mean()}
        o.update({f"R_{l}": x for l, x in zip(("normal", "outer", "inner", "ball"), recall(c.y, p[:, :4]))})
        o.update({f"ball_{q}": recall(c.y, p[:, i])[3] for q, i in (("-5", 4), ("-10", 5))}); o.update({f"acc_{b}": ok[i, :4].mean() for i, b in enumerate(BB)})
        dong.append(o)
    R = pd.DataFrame(dong); R.to_csv(OUT / "ket_qua_hust.csv", index=False)
    md = [f"# Cham 6206-6208 (lan xem HUST thu 3), dang ky {d['thoi_diem']}", "", f"He chinh thuc (chot tren dev): **{d['he_chinh_thuc']}** | nhan tren dev: {d['nhan_tren_dev']}", "",
          bang_md(R.round(3)), "", f"44 cua so (G0): {d44}", "", f"n = {len(c.y)} ban ghi/SNR, {len(vb)} vong bi; CI bootstrap theo vong bi, B=2000"]
    (OUT / "ket_qua_hust.md").write_text("\n".join(md), encoding="utf-8"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(R.round(3).to_string()); print(d44); print(f"doi chieu: G0 sach..0 = {R['sach..0'][0]:.4f} (lan cham 18/12: 0.7301)")


if __name__ == "__main__":
    kiem_quy_tac()
    {"--dang-ky": dang_ky, "--cham": cham, "--bao-cao": bao_cao}[sys.argv[1]]()
