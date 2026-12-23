"""GD2 - sua co che gop (G0/G1/G2), chon tren dev 6204<->6205 + rang buoc trong mien.   python tn_gop.py"""
from tn_danh_gia import *                                    # noqa: F401,F403

UV = {"G0": he_g1(1.0), **{f"G1 w={w}": he_g1(w) for w in (0.75, 0.5, 0.25, 0.0)}, "G2": he_g2()}
if __name__ == "__main__":
    kiem_quy_tac()
    N = moi(); mdls = p3_mo_hinh(N); dev, tm = nap_dev(N, mdls), nap_tm(mdls)
    tc = {k: do_dev(h, dev) for k, h in THAM_CHIEU.items()}
    r = chay(UV, dev, tm); r["tham_chieu"] = tc
    for k, x in tc.items():
        print(f"[tham chieu] {k:12s} dev {x['dev']:.3f} D1 {x['D1']:.3f} D2 {x['D2']:.3f} snr {x['snr']} rec {x['rec']}")
    in_bang(r, "GD2 gop"); luu("gd2_gop", r)
