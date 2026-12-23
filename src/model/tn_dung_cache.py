"""Thay dev_cnn.npz (GD1, tinh 1 lan) bang ban tinh 2 lan doi chieu tu tn_adabn.py --do D1/D2. Ban cu giu lai: dev_cnn_tinh_1_lan.npz."""
from tn_chung import *                                       # noqa: F401,F403

if __name__ == "__main__":
    f, cu = CACHE / "dev_cnn.npz", CACHE / "dev_cnn_tinh_1_lan.npz"
    assert not cu.exists(), "da thay roi"
    z = np.load(f); idx, C = z["idx"], z["P"]; z.close(); vt = {int(r): i for i, r in enumerate(idx)}
    M = np.full_like(C, np.nan)
    for d in FOLD:
        Z = pickle.loads((CACHE / f"adabn_{d}.pkl").read_bytes())
        M[:, :, [vt[int(q)] for q in Z["idx"]]] = Z["O"][("goc", "")]
    assert np.isfinite(M).all()
    e = np.abs(M - C).max(-1)
    print(f"cache cu: {(e > .02).sum()}/{e.size} lech > 0.02 (max {e.max():.3f})")
    f.rename(cu); np.savez(f, P=M, idx=idx)
