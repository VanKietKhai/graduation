"""GD1 - cache dev hust_adapt (6204/6205) va du lieu trong mien (fold val). KHONG doc hust_test.
  python tn_dev_hust.py [--mot-run | --chi-cnn | --chi-p3]"""
import sys

from tn_chung import *                                       # noqa: F401,F403
import ghep_ensemble as GE


def cnn_cua_so(N, models, idx, kind, pool, seed, batch=64, workers=4, gioi_han=None):
    """-> P [n_model, n_snr, n_win, 4]."""
    from cwt_core import MorletCWT, windows_to_images
    cwt = MorletCWT(device=DEV)
    rpm = engine.rpm_table(N.st, need=idx)
    vt = {int(r): i for i, r in enumerate(idx)}
    out = np.full((len(models), len(SNRS), len(idx), 4), np.nan, np.float32)
    dl = torch.utils.data.DataLoader(TapCuaSo(N, idx, SNRS, kind, pool, seed), batch_size=batch, num_workers=workers, pin_memory=True)
    t0 = time.time()
    with torch.no_grad():
        for b, (x, y, r, s) in enumerate(dl):
            if gioi_han and b >= gioi_han:
                break
            xd = x.to(DEV, non_blocking=True)
            img = windows_to_images(xd, cwt, already_normalized=True)
            rp = rpm[r].to(DEV)
            pos = [vt[int(q)] for q in r]
            for i, (_, _, _, mdl) in enumerate(models):
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda" and engine.fp16_duoc(mdl)):
                    lg = mdl(img, xd, rp)
                out[i, s.numpy(), pos] = torch.softmax(lg.float(), 1).cpu().numpy()
            if b % 40 == 0:
                log(f"   lo {b}/{len(dl)}  {time.time() - t0:.0f} s")
    return out


def main():
    kiem_quy_tac()
    CACHE.mkdir(exist_ok=True)
    N = moi()
    pools = N.pools()
    idx = dong_adapt(N.m)
    log(f"dev: {len(idx)} cua so, SHA dong {sha_dong(N.m, idx)[:16]}")
    mot = "--mot-run" in sys.argv
    phan_p3 = "--chi-p3" in sys.argv                          # chay song song 2 phan: --chi-cnn (GPU), --chi-p3 (CPU)
    models = [] if phan_p3 else nap_mo_hinh(N)
    if mot:
        t = time.time(); cnn_cua_so(N, models, idx, "v8val", pools["val"], SEED, gioi_han=12); log(f"12 lo: {time.time() - t:.0f} s"); return
    meta, rows = PP.make_records(N.m, idx)
    f = CACHE / "dev_cnn.npz"
    if not phan_p3 and not f.is_file():
        Pw = cnn_cua_so(N, models, idx, "v8val", pools["val"], SEED)
        assert np.isfinite(Pw).all()
        np.savez(f, P=Pw, idx=idx)
    del models
    if "--chi-cnn" in sys.argv:
        return
    torch.cuda.empty_cache()
    uid = N.m["uid"].values
    f = CACHE / "dev_p3_tho.pkl"
    if not f.is_file():
        T = {str(s): thong_ke_tho(N.st, uid, rows, s, "v8val", pools["val"], SEED) for s in SNRS}
        kh = meta.label_id.values == 0                       # nen khoe tron nhieu kho TRAIN (phuong an N)
        K = {str(s): thong_ke_tho(N.st, uid, rows[kh], s, "v9tr", pools["train"], SEED) for s in SNRS}
        f.write_bytes(pickle.dumps({"meta": meta, "rows": rows, "T": T, "khoe_meta": meta[kh].reset_index(drop=True), "K": K}))
    log("xong P3 dev")
    mdls = p3_mo_hinh(N)
    # ---- trong mien: fold val
    f = CACHE / "trong_mien.pkl"
    if not f.is_file():
        pi = pi_lop(N)
        cv = np.where((N.m["role"].values == "cv") & (N.m["label_id"].values == 0) & N.cap)[0]
        km, kr = PP.make_records(N.m, cv)
        KF = np.stack([dt_tu_tho(thong_ke_tho(N.st, uid, kr, s, "v9tr", pools["train"], SEED), km) for s in SNRS])
        log(f"trong mien: {len(km)} ban ghi khoe cv x 6")
        import chi_so_ban_ghi as BG
        vong = {}
        for r in range(5):
            V = GN.p3_val(N, r)
            tr = set(N.ban_ghi(r, "train")[0].group)
            assert not tr & set(V.group)
            A = {}
            for i, g in enumerate(N.groups):
                D = pd.read_csv(GOC / f"result/ab_phieu_p3/val_cnn/{g}_r{r}.csv.gz", dtype={"snr": str})
                p0 = D[BG.PC].to_numpy(float)
                for tau in QUY_TAC["GD5"]["tau"]:
                    D[BG.PC] = chinh_tau(p0, pi[i, r], tau)
                    A[(BB[i], tau)] = GE.align(V, PP.v6_records(D), g)
            vong[r] = {"V": V, "lp3": mdls[r][0].logp(V), "A": A, "khoe": km.group.isin(tr).values}
        f.write_bytes(pickle.dumps({"vong": vong, "khoe_meta": km, "KF": KF}))
    log("xong GD1")


if __name__ == "__main__":
    main()
