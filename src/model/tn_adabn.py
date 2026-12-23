"""GD4 - AdaBN (BN) va thich nghi feat_mu/feat_sd (FS), tron thong ke nguon/dich theo alpha. Khong doc nhan, khong cap nhat trong so.
  python tn_adabn.py --thong-ke   (GPU)  ->  python tn_adabn.py --do D1 / --do D2 (GPU)  ->  python tn_adabn.py"""
import sys

from tn_danh_gia import *                                    # noqa: F401,F403
from tn_quy_tac import ALPHA

BN = torch.nn.modules.batchnorm._BatchNorm


def lop_bn(mdl):
    return {n: m for n, m in mdl.named_modules() if isinstance(m, BN)}


def tron(ng, di, al):
    """(mean, var) nguon, dich -> thong ke cua hon hop (1-al, al)."""
    (m0, v0), (m1, v1) = ng, di
    return (1 - al) * m0 + al * m1, (1 - al) * v0 + al * v1 + al * (1 - al) * (m0 - m1) ** 2


def dat_bn(mdl, st):
    for n, m in lop_bn(mdl).items():
        m.running_mean.copy_(st[n][0]); m.running_var.copy_(st[n][1])


def lay_bn(mdl):
    return {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in lop_bn(mdl).items()}


def lo_anh(N, idx, kind, pool, seed, xao=False, batch=64, workers=4):
    from cwt_core import MorletCWT, windows_to_images
    cwt, rpm = MorletCWT(device=DEV), engine.rpm_table(N.st, need=idx)
    g = torch.Generator().manual_seed(SEED)
    dl = torch.utils.data.DataLoader(TapCuaSo(N, idx, SNRS, kind, pool, seed), batch_size=batch, num_workers=workers, shuffle=xao, generator=g, drop_last=xao)
    for x, _, r, s in dl:                                    # _ = nhan: khong dung
        xd = x.to(DEV)
        yield chac(lambda: windows_to_images(xd, cwt, already_normalized=True)), xd, rpm[r].to(DEV), r.numpy(), s.numpy()


@torch.no_grad()
def thong_ke(N, models, idx, pool):
    """AdaBN chuan: BN o che do train (momentum=None), con lai eval. Tra ({i: {bn: (mean,var)}}, (mu, sd) dac trung)."""
    ms = {i: m for i, (b, _, _, m) in enumerate(models) if b != "convnext_tiny"}
    goc = {i: lay_bn(m) for i, m in ms.items()}
    for m in ms.values():
        m.eval()
        for l in lop_bn(m).values():
            l.reset_running_stats(); l.momentum = None; l.train()
    X = []
    for img, x, rp, _, _ in lo_anh(N, idx, "v9tr", pool, SEED, xao=True):
        X.append(models[0][3].phys(x, rp).double().cpu())
        for m in ms.values():
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=engine.fp16_duoc(m)):
                m.embed(img)
    out = {i: {n: (a.cpu(), v.cpu()) for n, (a, v) in lay_bn(m).items()} for i, m in ms.items()}
    for i, m in ms.items():
        dat_bn(m, goc[i])
        for l in lop_bn(m).values():
            l.momentum = 0.1; l.eval()
    X = torch.cat(X)
    return out, (X.mean(0).float(), X.var(0).float())


LOI = {"lan": 0, "tinh_lai": 0}


def chac(fn, tol=5e-3, toi_da=6):
    """GPU may nay thinh thoang tra ket qua sai thoang qua khi chay lau (phat hien 23/12): tinh 2 lan, lech thi tinh lai toi khi 2 lan lien tiep khop."""
    a = fn(); LOI["lan"] += 1
    for _ in range(toi_da):
        b = fn()
        if bool(((a - b).abs().max() <= tol).item()):
            return b
        LOI["tinh_lai"] += 1; a = b
    raise SystemExit("GPU khong cho 2 ket qua lien tiep khop nhau")


@torch.no_grad()
def chay_bt(N, models, idx, kind, pool, seed, bn: dict, fs: dict):
    """bn[ten][i] = thong ke BN da tron cua mo hinh i; fs[ten][i] = (mu, sd). Tra {('goc','')|('BN',ten)|('FS',ten): [15,6,n,4]}."""
    vt = {int(r): k for k, r in enumerate(idx)}
    O = {k: np.full((len(models), 6, len(idx), 4), np.nan, np.float32) for k in [("goc", "")] + [("BN", t) for t in bn] + [("FS", t) for t in fs]}
    goc = [lay_bn(m) for *_, m in models]
    t0 = time.time()
    for b, (img, x, rp, r, s) in enumerate(lo_anh(N, idx, kind, pool, seed)):
        pos = [vt[int(q)] for q in r]
        for i, (_, _, _, m) in enumerate(models):
            ten_fs = [t for t in fs if i in fs[t]]

            def nguon():
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=engine.fp16_duoc(m)):
                    e, raw = m.embed(img), m.phys(x, rp)
                    return torch.stack([xs_lop(m, e, m.feat_branch(((raw - mu) / sd).clamp(-10, 10)))
                                        for mu, sd in [(m.feat_mu, m.feat_sd)] + [fs[t][i] for t in ten_fs]])

            def mot_bn():
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=engine.fp16_duoc(m)):
                    return xs_lop(m, m.embed(img), m.feat_branch(m.phys_norm(x, rp)))
            p = chac(nguon).cpu().numpy()
            for k, q in zip([("goc", "")] + [("FS", t) for t in ten_fs], p):
                O[k][i, s, pos] = q
            co = [t for t in bn if i in bn[t]]
            for t in co:
                dat_bn(m, bn[t][i])
                O[("BN", t)][i, s, pos] = chac(mot_bn).cpu().numpy()
            if co:
                dat_bn(m, goc[i])
        if b % 20 == 0:
            log(f"   lo {b}, {time.time() - t0:.0f} s, tinh lai {LOI['tinh_lai']}/{LOI['lan']}")
    return O


def bien_the(models, st, al_bn, al_fs):
    """al_*: danh sach (ten, {backbone: alpha})."""
    bns, (mu1, v1) = st
    bn = {t: {i: {n: tuple(z.to(DEV) for z in tron((a, v), tuple(q.to(DEV) for q in bns[i][n]), al[b])) for n, (a, v) in lay_bn(m).items()}
              for i, (b, _, _, m) in enumerate(models) if b in al and i in bns} for t, al in al_bn}
    fs = {}
    for t, al in al_fs:
        fs[t] = {}
        for i, (b, _, _, m) in enumerate(models):
            mu, v = tron((m.feat_mu, m.feat_sd ** 2), (mu1.to(DEV), v1.to(DEV)), al[b])
            fs[t][i] = (mu, v.sqrt().clamp_min(1e-6))
    return bn, fs


def dong_bo(N, ten):
    i = dong_adapt(N.m); g = N.m["group"].values[i]
    return i[[any(t in x for t in ten) for x in g]]


if __name__ == "__main__":
    kiem_quy_tac()
    N = moi(); pools = N.pools(); f = CACHE / "adabn_thong_ke.pkl"
    if "--thong-ke" in sys.argv:
        models = nap_mo_hinh(N); o = {}
        for ten, bo in {"D1": ["6204"], "D2": ["6205"], "T": ["6204", "6205"]}.items():
            idx = dong_bo(N, bo); o[ten] = thong_ke(N, models, idx, pools["train"]); o[ten + "_sha"] = sha_dong(N.m, idx)
            log("thong ke", ten, len(idx), "cua so")
        f.write_bytes(pickle.dumps(o)); sys.exit()
    if "--do" in sys.argv:
        ten = sys.argv[sys.argv.index("--do") + 1]
        models = nap_mo_hinh(N); st = pickle.loads(f.read_bytes())
        idx = dong_bo(N, [FOLD[ten][1]]); al = [(str(x), {b: x for b in BB}) for x in ALPHA[1:]]
        bn, fs = bien_the(models, st[ten], al, al)
        O = chay_bt(N, models, idx, "v8val", pools["val"], SEED, bn, fs)
        z = np.load(CACHE / "dev_cnn.npz"); vt = {int(r): i for i, r in enumerate(z["idx"])}
        e = np.abs(O[("goc", "")] - z["P"][:, :, [vt[int(q)] for q in idx]]).max(-1)
        log(f"alpha=0 so voi cache GD1: {(e > .02).sum()}/{e.size} cua so lech > 0.02, max {e.max():.3f}; tinh lai {LOI}"); assert (e > .02).mean() < 1e-3
        (CACHE / f"adabn_{ten}.pkl").write_bytes(pickle.dumps({"idx": idx, "O": O})); sys.exit()
    # ---------------- chon alpha
    mdls = p3_mo_hinh(N); dev = nap_dev(N, mdls); rows_all = pickle.loads((CACHE / "dev_p3_tho.pkl").read_bytes())
    ket = {}
    for loai, bbs in (("BN", BB[:2]), ("FS", BB)):
        for c in dev:
            Z = pickle.loads((CACHE / f"adabn_{c.ten}.pkl").read_bytes()); vt = {int(r): i for i, r in enumerate(Z["idx"])}
            m = rows_all["meta"].group.isin(set(c.meta.group)).values
            pos = np.vectorize(vt.get)(rows_all["rows"][m])
            for x in ALPHA[1:]:
                O = Z["O"][(loai, str(x))].reshape(3, 5, 6, -1, 4).astype(float)
                for i, b in enumerate(bbs):
                    c.a[(b, f"{loai}{x}")] = a_tu_cua_so(O[i].mean(0), pos)
        uv = {"G0": he_g1(1.0), **{f"alpha={x}": he_g1(1.0, f"{loai}{x}") for x in ALPHA[1:]}}
        al = {}
        for b in bbs:
            r = chay(uv, dev, None, bbs=[b]); in_bang(r, f"GD4 {loai} {b}")
            r["cnn_rieng"] = {t: do_dev(lambda c, bb, k=k: c.a[(bb, k)].argmax(-1), dev, [b]) for t, k in [("0", 0.0)] + [(str(x), f"{loai}{x}") for x in ALPHA[1:]]}
            print("  CNN rieng:", {k: (round(v["dev"], 3), v["rec"]["D1"]) for k, v in r["cnn_rieng"].items()})
            al[b] = 0.0 if r["chon"] == "G0" else float(r["chon"].split("=")[1]); ket[f"{loai} {b}"] = r
        h = lambda c, b, al=al, loai=loai: (c.a[(b, f"{loai}{al[b]}" if al.get(b) else 0.0)] + c.l3).argmax(-1)
        r = chon({"G0": dict(do_dev(he_g1(1.0), dev), tm=0.0), loai: dict(do_dev(h, dev), tm=0.0)})
        r["alpha"] = al; in_bang(r, f"GD4 {loai}: TB 3 CNN, alpha {al}"); ket[loai] = r
    luu("gd4_adabn", ket)
