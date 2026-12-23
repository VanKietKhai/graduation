"""GD3 - P3 hai tang + do nhay rpm.   python tn_hai_tang.py"""
from tn_danh_gia import *                                    # noqa: F401,F403
from tn_quy_tac import DELTA_RPM, W

T2 = [("b", "b"), ("a", "a")] + [(f"c{w}", ("c", w)) for w in W[1:]]
UV = {"G0": he_g1(1.0), **{f"2T {n} {nen} q={q}": he_2t(t, nen, q) for n, t in T2 for nen in ("S", "N") for q in (1.0, 0.99, 0.95)}}


def rpm_cong(N, mdls, he: dict):
    o = {}
    for d in [0.0] + DELTA_RPM:
        o[d] = {}
        for dau in ((1,) if d == 0 else (1, -1)):
            dv = nap_dev(N, mdls, 1 + dau * d / 100)
            for t, h in he.items():
                o[d].setdefault(t, []).append(do_dev(h, dv)["dev"])
    return {d: {t: float(np.mean(v)) for t, v in x.items()} for d, x in o.items()}


if __name__ == "__main__":
    kiem_quy_tac()
    N = moi(); mdls = p3_mo_hinh(N); dev, tm = nap_dev(N, mdls), nap_tm(mdls)
    r = chay(UV, dev, tm); in_bang(r, "GD3 hai tang")
    for c in dev:                                            # tang 1 rieng: ty le bao loi theo SNR (khoe / loi)
        for nen in ("S", "N"):
            s, ng = c.t1[nen]
            for q in Q:
                b = s > ng[q]
                r.setdefault("tang1", {})[f"{c.ten} {nen} q={q}"] = {"bao_nham": b[:, c.y == 0].mean(1).round(3).tolist(), "bat_loi": b[:, c.y > 0].mean(1).round(3).tolist()}
    for k, v in r["tang1"].items():
        print(k, v)
    he = {"G0": UV["G0"], "P3 A": THAM_CHIEU["P3 A"], "Luat vat ly": THAM_CHIEU["Luat vat ly"], r["chon"]: UV[r["chon"]]}
    r["rpm"] = rpm_cong(N, mdls, he)
    for d, x in r["rpm"].items():
        print(f"sai rpm {d}%:", {k: round(v, 3) for k, v in x.items()})
    t = r["chon"]
    r["sut_manh_2%"] = bool(r["rpm"][0.0][t] - r["rpm"][2][t] > 0.05)
    print("sut manh o 2%:", r["sut_manh_2%"])
    luu("gd3_hai_tang", r)
