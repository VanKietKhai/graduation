"""Ngu canh do (dev D1/D2, trong mien 5 vong) + diem + luat chon. Dung chung cho GD2, GD3, GD5, GD7."""
from tn_chung import *                                       # noqa: F401,F403
from tn_quy_tac import DEV_TANG, HOA, NHAM_TANG, Q, TAU, TM_GIAM


class NC:
    """1 ngu canh: y [R], ds [R], a[(bb,tau)] [6,R,4], l3 [6,R,4], F [6,R,57], t1[nen] = (s [6,R], {q: nguong [R]})."""
    def __init__(self, ten, y, ds, a, l3, F, t1):
        self.ten, self.y, self.ds, self.a, self.l3, self.F, self.t1 = ten, y, ds, a, l3, F, t1


def dt6(T, meta, k=1.0):
    return np.stack([dt_tu_tho(T[str(s)], meta, k) for s in SNRS])


def t1_mot_may(Fk6, F, sans):
    """Fk6 [6,n,57] khoe (hang 0 = sach). sans: danh sach san sd (TB cac vong)."""
    san = np.mean(sans, 0)
    o = {}
    for ten, X in (("S", Fk6[:1]), ("N", Fk6)):
        mu, sd, loo = nen_t1(X[..., T1], san)
        o[ten] = (diem_t1(F, mu, sd), {q: np.full(F.shape[1], np.quantile(loo, q)) for q in Q})
    return o


def cua_so_44(meta):
    """Cap ban ghi (2k, 2k+1) cung file -> chi so [R2,2]."""
    vt = {(f, j): i for i, (f, j) in enumerate(zip(meta.file, meta.j))}
    return np.array([[i, vt[(f, j + 1)]] for (f, j), i in vt.items() if j % 2 == 0 and (f, j + 1) in vt])


def p3_6(mdls, meta, F6, Fn):
    T = pd.concat([bang(meta, F6[i], s) for i, s in enumerate(SNRS)], ignore_index=True)
    return p3_logp(mdls, T, Fn).reshape(6, len(meta), 4)


def nap_dev(N, mdls, k_rpm=1.0, a_thay=None):
    """[NC D1, NC D2]. k_rpm: he so sai rpm cua ban ghi can do (nen khoe van dung rpm dung). a_thay[(fold)][(bb,tau)] thay CNN."""
    z = np.load(CACHE / "dev_cnn.npz"); D = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
    meta, rows, idx = D["meta"], D["rows"], z["idx"]
    vt = {int(r): i for i, r in enumerate(idx)}
    pos = np.vectorize(vt.get)(rows)
    pi = pi_lop(N)
    Pw = z["P"].reshape(3, 5, 6, len(idx), 4).astype(float)
    a_all = {(b, t): a_tu_cua_so(chinh_tau(Pw[i], pi[i][:, None, None, :], t).mean(0), pos) for i, b in enumerate(BB) for t in TAU}
    F6, K6 = dt6(D["T"], meta, k_rpm), dt6(D["K"], D["khoe_meta"])
    out = []
    for ten, (nen, do) in FOLD.items():
        m = meta.group.str.contains(do).values
        k = D["khoe_meta"].group.str.contains(nen).values
        assert not set(meta.group[m]) & set(D["khoe_meta"].group[k]) and k.sum() >= PP.MIN_BASE
        mt = meta[m].reset_index(drop=True)
        a = {q: v[:, m] for q, v in a_all.items()} if a_thay is None else a_thay[ten]
        nc = NC(ten, mt.label_id.values, mt.dataset.values, a, p3_6(mdls, mt, F6[:, m], K6[0][k]), F6[:, m],
                t1_mot_may(K6[:, k], F6[:, m], [san_t1(c) for _, c in mdls.values()]))
        nc.l3B, nc.meta = p3_6(mdls, mt, F6[:, m], None), mt
        out.append(nc)
    return out


def nap_tm(mdls):
    Z = pickle.loads((CACHE / "trong_mien.pkl").read_bytes())
    km, KF = Z["khoe_meta"], Z["KF"]
    out = []
    for r, v in Z["vong"].items():
        V = v["V"]; R = len(V) // 6
        assert (V.snr.values.reshape(6, R)[:, 0] == [str(s) for s in SNRS]).all() and (V.file.values.reshape(6, R) == V.file.values[:R]).all()
        F = V[PP.FC].to_numpy(float).reshape(6, R, -1)
        ds, san = V.dataset.values[:R], san_t1(mdls[r][1])
        t1 = {"S": (np.zeros((6, R)), {q: np.zeros(R) for q in Q}), "N": (np.zeros((6, R)), {q: np.zeros(R) for q in Q})}
        for d in sorted(set(ds)):
            k = v["khoe"] & (km.dataset.values == d)
            if k.sum() < PP.MIN_BASE:
                k = v["khoe"]
            assert not set(km.group[k]) & set(V.group)
            o, s = t1_mot_may(KF[:, k], F[:, ds == d], [san]), ds == d
            for n in o:
                t1[n][0][:, s] = o[n][0]
                for q in Q:
                    t1[n][1][q][s] = o[n][1][q]
        out.append(NC(f"tm{r}", V.label_id.values[:R], ds, {q: x.reshape(6, R, 4) for q, x in v["A"].items()}, v["lp3"].reshape(6, R, 4), F, t1))
    return out


# ---------------------------------------------------------------- he: ham (nc, bb) -> du doan [6,R]
def he_g1(w, tau=0.0):
    return lambda c, b: g1(c.a[(b, tau)], c.l3, w).argmax(-1)


def he_g2():
    return lambda c, b: g2(c.a[(b, 0.0)], c.l3).argmax(-1)


def he_2t(t2, nen, q):
    def f(c, b):
        s, ng = c.t1[nen]
        return np.where(s <= ng[q], 0, tang2(t2, c.a[(b, 0.0)], c.l3, c.F))
    return f


THAM_CHIEU = {"CNN rieng": lambda c, b: c.a[(b, 0.0)].argmax(-1), "P3 A": lambda c, b: c.l3.argmax(-1), "P3 B": lambda c, b: c.l3B.argmax(-1),
              "G0 nen B": lambda c, b: (c.a[(b, 0.0)] + c.l3B).argmax(-1), "Luat vat ly": lambda c, b: P.rule_predict(c.F.reshape(-1, P.N_FEAT)).reshape(6, -1)}


def do_dev(he, dev, bbs=BB):
    o = {}
    for c in dev:
        p = np.stack([he(c, b) for b in bbs])                       # [bb,6,R]
        o[c.ten] = {"acc_snr": (p == c.y).mean(2).mean(0), "rec": recall(c.y, p), "nham": float((p[..., c.y == 0] != 0).mean()),
                    "acc_bb": (p == c.y).mean((1, 2))}
    d = {k: float(v["acc_snr"].mean()) for k, v in o.items()}
    return {"dev": float(np.mean(list(d.values()))), **d, "snr": np.mean([v["acc_snr"] for v in o.values()], 0).round(4).tolist(),
            "nham": float(np.mean([v["nham"] for v in o.values()])), "ball_D1": o["D1"]["rec"][3] if "D1" in o else None,
            "rec": {k: np.round(v["rec"], 3).tolist() for k, v in o.items()}, "bb": np.mean([v["acc_bb"] for v in o.values()], 0).round(4).tolist()}


def do_tm(he, tm, bbs=BB):
    S, B = [], []
    for c in tm:
        p = np.stack([he(c, b) for b in bbs]); ok = p == c.y
        S.append(np.mean([ok[..., c.ds == d].mean(2) for d in sorted(set(c.ds))], 0).mean(0))
        B.append(recall(c.y, p)[3])
    S = np.mean(S, 0)
    return {"tm": float(S.mean()), "tm_snr": S.round(4).tolist(), "tm_ball": float(np.nanmean(B))}


def chay(cands: dict, dev, tm, khoa="dev", bbs=BB) -> dict:
    """cands: ten -> he, xep don gian truoc; phan tu dau = G0. Chon theo quy_tac."""
    R = {}
    for t, h in cands.items():
        R[t] = do_dev(h, dev, bbs)
        if tm is not None:
            R[t].update(do_tm(h, tm, bbs))
        else:
            R[t]["tm"] = 0.0
    return chon(R, khoa)


def chon(R, khoa="dev", g0="G0"):
    b = R[g0]
    dat = [t for t, x in R.items() if x["tm"] >= b["tm"] - TM_GIAM - 1e-9 and x["nham"] <= b["nham"] + NHAM_TANG + 1e-9]
    khac = [t for t in dat if t != g0]
    xet = dat if khac else list(R)
    best = max(R[t][khoa] for t in xet)
    ch = next(t for t in xet if R[t][khoa] >= best - HOA - 1e-12)
    x = R[ch]
    nhan = bool(ch != g0 and x["dev"] >= b["dev"] + DEV_TANG - 1e-9 and ch in dat)
    return {"bang": R, "chon": ch, "nhan": nhan, "dat_rang_buoc": dat,
            "delta": {"dev": x["dev"] - b["dev"], "tm": x["tm"] - b["tm"], "nham": x["nham"] - b["nham"]}}


def in_bang(r, tieu_de):
    print(f"\n== {tieu_de}\n{'he':26s} dev   D1    D2    -5    -10   nham  ballD1 trongmien tm_ball")
    for t, x in r["bang"].items():
        print(f"{t:26s} {x['dev']:.3f} {x.get('D1', 0):.3f} {x.get('D2', 0):.3f} {x['snr'][4]:.3f} {x['snr'][5]:.3f} {x['nham']:.3f} {x['ball_D1']:.3f}  "
              f"{x['tm']:.3f}    {x.get('tm_ball', float('nan')):.3f}{'  *' if t in r['dat_rang_buoc'] else ''}{'  <== chon' if t == r['chon'] else ''}")
    print("chon", r["chon"], "| NHAN" if r["nhan"] else "| KHONG NHAN", {k: round(v, 4) for k, v in r["delta"].items()})


def luu(ten, r):
    f = OUT / f"{ten}.json"
    f.write_text(json.dumps(r, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    log("ghi", f)
