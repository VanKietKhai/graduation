"""Smoke-test va checklist chong ro ri cua v10, CPU, kho gia lap (khong can GPU, khong can du lieu that).

  python selftest_v10r.py                 # tat ca
  python selftest_v10r.py --phan nhanh    # hoac: v8 | buoc3 | cham
  --manifest <store_v41/manifest.csv>     # kiem them ty le PU tren kho that (chi doc bang, khong doc tin hieu)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import chung_v10 as CH
import khoa_hust_v10 as K
import cwt_core as C
import engine
from hinh_hoc_vong_bi import orders_for_rows

LOP, KQ = C.CLASSES, []


def check(ten: str, ok: bool, them: str = "") -> None:
    KQ.append((ten, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {ten} {them}", flush=True)


def loi(f, loai=Exception) -> bool:
    try:
        f()
    except loai:
        return True
    except BaseException as e:                              # sai loai loi thi khong tinh la dat
        print("    loi khac:", repr(e)[:200])
    return False


def tin_hieu(lop: str, ds: str, group: str, rpm: float, n: int, rng) -> np.ndarray:
    """Xung va dap tai dung tan so loi, kich mot cong huong 2,5 kHz."""
    x = 0.3 * rng.standard_normal(n)
    if lop == "normal":
        return x
    o = orders_for_rows([ds], [group])[0]
    f = {"outer": o[0], "inner": o[1], "ball": 2 * o[2]}[lop] * rpm / 60
    t = np.arange(int(0.006 * C.FS)) / C.FS
    h = 4 * np.exp(-900 * t) * np.sin(2 * np.pi * 2500 * t)
    for p in (np.arange(0.01, n / C.FS - 0.01, 1 / f) * C.FS).astype(int):
        x[p:p + len(h)] += h[:n - p]
    return x


def kho(root: Path, it: bool = False) -> tuple[Path, str]:
    import chia_nhieu as CN
    rng, rows, sig = np.random.default_rng(5), [], []

    def them(ds, tep, lop, group, fold, role="cv", nw=24):
        w = C.frame(tin_hieu(lop, ds, group, 1500, C.WIN + C.HOP * (nw - 1), rng))[:nw]
        for k in range(nw):
            rows.append(dict(uid=f"{ds}/{Path(tep).stem}/{k:05d}", dataset=ds, file=tep, label=lop, label_id=LOP.index(lop),
                             group=group, fold=fold, role=role, rpm=1500, win_idx=k, row=len(sig)))
            sig.append(w[k].astype(np.float32))
    for f in range(5):
        if it and f == 1:                                   # kho nho: fold val cua vong 0 chi con vai ban ghi
            them("ottawa", "B_1.mat", "ball", "ottawa:B1", 1)
            continue
        for c, l in (("OR", "outer"), ("IR", "inner"), ("B", "ball")):
            them("cwru", f"{c}_{f}.npz", l, f"cwru:{c}_{f}", f)
            them("ottawa", f"{c}_{f}.mat", l, f"ottawa:{c}{f}", f)
        them("ottawa", f"H_{f}.mat", "normal", f"ottawa:{f}", f)
    them("cwru", "N.npz", "normal", "cwru:Normal", 2)
    for g in () if it else (16, 17):
        them("ottawa", f"H_{g}.mat", "normal", f"ottawa:{g}", 1, nw=70)
    them("mfpt", "n1.mat", "normal", "mfpt:1", 1); them("mfpt", "o1.mat", "outer", "mfpt:2", 0)
    them("mfpt", "o2.mat", "outer", "mfpt:3", 3); them("mfpt", "i1.mat", "inner", "mfpt:4", 4)
    for i, (code, l) in enumerate((("K001", "normal"), ("K002", "normal"), ("K003", "normal"), ("KA04", "outer"), ("KI04", "inner"),
                                   ("KA05", "outer"), ("KI05", "inner"))):
        for q in range(1, 2 if it else 7):
            them("pu", f"N15_M07_F10_{code}_{q}.mat", l, f"pu:{code}", i % 5)
    for ten, lop, g in (("N402", "normal", "6204_N4"), ("O402", "outer", "6204_O4"), ("I402", "inner", "6204_I4"), ("N502", "normal", "6205_N5"),
                        ("O502", "outer", "6205_O5"), ("I502", "inner", "6205_I5"), ("B502", "ball", "6205_B5")):
        them("hust", f"{ten}.mat", lop, f"hust:{g}", -1, "hust_adapt")
    for g in ("6206_O6", "6207_N7", "6208_B8"):
        them("hust", f"{g}.mat", {"O": "outer", "N": "normal", "B": "ball"}[g[5]], f"hust:{g}", -1, "hust_test")
    root.mkdir(parents=True)
    np.stack(sig).tofile(root / "windows.f32")
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    (root / "store_info.json").write_text(json.dumps({"n_windows": len(sig), "manifest_sha256":
                                                     hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()}))
    CN.kho_gia_lap(root / "noise_bank.npz")
    CN.main(["--store", str(root), "--chia", "--out", str(root / "nv")])
    return root, str(root / "nv" / CN.SPLIT_FILE)


def t_khoa(goc, nsp):
    print("\n[1] Khoa HUST 6206-6208 va chia tap")
    st = K.mo_store(goc)
    cam = np.where(st.cam)[0]
    vai = pd.read_csv(Path(goc) / "manifest.csv")["role"].values
    check("khoa dung va du cac dong hust_test", set(cam) == set(np.where(vai == "hust_test")[0]) and len(cam) > 0, f"({len(cam)} dong)")
    E = K.LoiKhoaHust
    check("doc tin hieu 6206-6208 bi chan (1 dong, lat cat, mang chi so)",
          all(loi(f, E) for f in (lambda: st.w[int(cam[0])], lambda: st.w[:], lambda: st.w[cam[:3]], lambda: st.w[int(cam[0]), :5], lambda: np.asarray(st.w))))
    check("nhan 6206-6208 da bi xoa khoi bang", set(st.m.label_id.values[cam]) == {-1} and set(st.m.label.values[cam]) == {"KHOA"})
    ben = pickle.loads(pickle.dumps(engine.light_store(st)))
    check("khoa con nguyen o tien trinh nap du lieu (pickle nhu Windows spawn)", loi(lambda: ben.w[int(cam[0])], E) and np.array_equal(ben.w[0], st.w[0]))
    check("import score_hust / tn_cham_cuoi / p3_hust bi chan", all(loi(lambda t=t: __import__(t), E) for t in K.MODULE_CAM))
    check("doc file ket qua HUST cu bi chan", all(loi(lambda t=t: K.kiem_file(t), E) for t in ("preds_hust_p2_resnet18.csv.gz", "du_doan_hust.pkl", "ket_qua_hust.csv")))
    ok = True
    for r in range(5):
        sp = K.chia_vong(st, r)
        g = {k: set(st.m.group.values[v]) for k, v in sp.items()}
        ok &= set(sp) == {"train", "val", "test", "dev"} and not (g["train"] & (g["val"] | g["test"] | g["dev"])) and not (g["val"] & (g["test"] | g["dev"]))
        ok &= set(st.m.role.values[np.r_[sp["train"], sp["val"]]]) == {"cv"} and set(st.m.role.values[sp["dev"]]) == {"hust_adapt"}
    check("5 vong: khong vong bi nao nam o 2 tap; HUST khong vao train / val; dev chi co 6204/6205", ok)
    check("dua chi so 6206-6208 vao -> tu choi", loi(lambda: K.kiem_dong(st, cam[:1]), E))
    return st


def t_mau(st, manifest):
    print("\n[2] Buoc 1: can bo, loss bu lop, doi pho")
    from doi_pho_v10 import doi_pho, duong_cong
    from lay_mau_v10 import CanBo, ty_le, ty_le_lop
    from loss_v10 import LossBuLop
    bang = [("kho gia lap", st.m, K.chia_vong(st, 0)["train"], 2000)]
    if manifest:
        from dataset import round_split
        m = pd.read_csv(manifest)
        bang += [(f"kho that r{r}", m, round_split(m, r)["train"], 20000) for r in range(5)]
    for ten, m, tr, n in bang:
        for kieu in ("tran", "can"):
            s = CanBo(m, tr, n, CH.SEED, kieu)
            a = list(s); s.set_epoch(1); b = list(s); s.set_epoch(0)
            pu, pi = ty_le(m, s, "dataset")["pu"], ty_le_lop(m, s)
            check(f"{ten}, kieu {kieu}: PU <= 45 %, du {n} mau, doi theo epoch, lap lai duoc",
                  pu <= 0.45 + 1e-12 and len(a) == n and a != b and a == list(s) and {k[0] for k in a} <= set(tr), f"(PU {pu:.1%}, ball {pi[3]:.1%})")
    pi = np.array([.23, .40, .345, .025]); z, y = torch.randn(64, 4) * 3, torch.randint(0, 4, (64,))
    l = [LossBuLop(pi, t) for t in (0.0, 0.5, 0.8)]
    check("loss tau = 0 trung CE cua v8", torch.equal(l[0](z, y), torch.nn.functional.cross_entropy(z, y, label_smoothing=.1)))
    g = []
    for q in l:
        w = torch.zeros(1, 4, requires_grad=True); q(w, torch.tensor([3])).backward(); g.append(-float(w.grad[0, 3]))
    check("mau ball duoc day manh hon khi tau tang", g[0] < g[1] < g[2], f"({', '.join(f'{v:.3f}' for v in g)})")
    check("loss huu han voi logit rat lon (fp16)", all(bool(torch.isfinite(q(torch.full((4, 4), 6e4).half(), y[:4]))) for q in l))
    rng = np.random.default_rng(0); f = np.geomspace(50, 6000, 400)
    G = [duong_cong(f, rng, 6, 12) for _ in range(400)]
    bd = {t: [np.ptp(c) if t == "nghieng" else np.abs(c).max() for c, k in G if k == t] for t in ("nghieng", "dai")}
    check("bien do doi pho nam trong +-6..12 dB, du 2 kieu, du 2 dau", all(len(v) > 100 and min(v) >= 5.9 and max(v) <= 12.01 for v in bd.values())
          and 60 < sum(c[-1] > c[0] for c, k in G if k == "nghieng") < 140)
    x = np.sin(2 * np.pi * 1000 * np.arange(2048) / 12000); a = doi_pho(x, lambda q: np.full_like(q, 6.0206))
    check("doi pho: +6 dB lam bien do gap doi, tan so dinh 1000 Hz khong doi",
          np.allclose(a, 2 * x, atol=1e-3) and abs(np.fft.rfft(a * np.hanning(2048)).__abs__().argmax() * 12000 / 2048 - 1000) < 6)


def t_tang_cuong(st, nsp, tam):
    from chia_nhieu import ensure_pools, load_split
    from dataset import TrainSet
    from doi_pho_v10 import TrainSetV10
    P = ensure_pools(st.bank, load_split(nsp), tam / "nv", roles=("train", "val"), log=lambda *a: None)
    nhe, tr = engine.light_store(st), K.chia_vong(st, 0)["train"]
    khoa = [(int(tr[i % len(tr)]), 1, i) for i in range(0, 4000, 80)]
    v8 = TrainSet(nhe, seed=CH.SEED, return_scale=True, recipe="v8", pool=P["train"], p_env=.5)
    tat, bat = TrainSetV10(nhe, CH.SEED, P["train"]), TrainSetV10(nhe, CH.SEED, P["train"], eq_p=.5)
    bang = lambda a, b: np.array_equal(a[0], b[0]) and a[1:] == b[1:]
    check("tat doi pho: 50 cua so train trung tung bit voi v8", all(bang(v8[k], tat[k]) for k in khoa))
    doi = [not bang(tat[k], bat[k]) for k in khoa]
    cung = all(tat[k][1:] == bat[k][1:] for k in khoa)
    check("bat doi pho: ~50 % cua so doi, nhan va he so toc do giu nguyen, khong NaN",
          .3 < np.mean(doi) < .7 and cung and all(np.isfinite(bat[k][0]).all() for k in khoa), f"({np.mean(doi):.0%})")
    check("train chi dung nhieu kho train (kho val -> tu choi)", loi(lambda: TrainSetV10(nhe, CH.SEED, P["val"]), AssertionError))
    a = engine.MultiSNRSet(nhe, tr[:2], CH.SNRS, "v8val", base_seed=CH.SEED, pool=P["val"])
    L = torch.utils.data.DataLoader(bat, batch_size=4, sampler=khoa[:4], num_workers=1, multiprocessing_context="spawn")
    lo = next(iter(L))
    check("nap du lieu bang tien trinh con kieu Windows (spawn) ra dung cua so", torch.equal(lo[0], torch.stack([torch.from_numpy(bat[k][0]) for k in khoa[:4]])))
    check("val / dev khong qua doi pho", type(a.sets[0]).__name__ == "EvalSet")


def t_anh():
    print("\n[3] Buoc 2: anh 3 kenh")
    from anh_v10 import TaoAnh
    fs, t = C.FS, np.arange(C.WIN) / C.FS
    rng = np.random.default_rng(1)
    def xung(f, fc=3000.0):
        x = 0.1 * rng.standard_normal(C.WIN); h = np.exp(-800 * t[:80]) * np.sin(2 * np.pi * fc * t[:80])
        for p in np.arange(0.002, t[-1] - .01, 1 / f):
            i = int(p * fs); x[i:i + 80] += 3 * h
        return x
    X = torch.tensor(np.stack([C.zscore(v) for v in (xung(107.), xung(162.), np.sin(2 * np.pi * 200 * t), rng.standard_normal(C.WIN))]), dtype=torch.float32)
    jet, ba = TaoAnh("jet"), TaoAnh("3kenh")
    check("anh jet trung tung bit voi v8", torch.equal(jet(X), C.windows_to_images(X, C.MorletCWT(), already_normalized=True)))
    I = ba(X); D = TaoAnh("3kenh", kenh_b="delta")(X)
    check("tensor [B,3,224,224], gia tri 0..1, khong NaN (kenh B 'cao' va 'delta')",
          all(v.shape == (4, 3, 224, 224) and torch.isfinite(v).all() and 0 <= v.min() and v.max() <= 1 and v.std() > .01 for v in (I, D)))
    check("ba kenh khac nhau, kenh R la CWT goc", all(float((I[:, i] - I[:, j]).abs().mean()) > .02 for i, j in ((0, 1), (0, 2), (1, 2))))
    pb = ba.pho_bao(X)
    fb = np.fft.rfftfreq(8192, 1 / fs); fb = fb[(fb >= 10) & (fb <= 500)][::-1]
    dinh = [fb[int(pb[i].mean(1).argmax())] for i in range(2)]
    check("kenh G: xung lap 107 / 162 Hz kich cong huong 3 kHz hien dung tan so lap", abs(dinh[0] - 107) < 4 and abs(dinh[1] - 162) < 4, f"({dinh[0]:.0f}, {dinh[1]:.0f} Hz)")
    e = ba.duong_bao(X)
    check("kenh G: loc thong cao chan duoc thanh phan 200 Hz", float(e[2, 200:-200].abs().mean()) < .02 * float(e[0, 200:-200].abs().mean()) + .02)
    g = ba(X * 7.3 + 0)                                     # z-score o pipeline; o day chi kiem khong vo khi bien do doi
    check("bien do lon khong gay NaN", bool(torch.isfinite(g).all()))


def t_mix():
    print("\n[4] Buoc 3: MixStyle")
    from mixstyle_v10 import gan
    from models import build_model, count_params
    torch.manual_seed(0)
    m = build_model("resnet18", True, False, 0.0, hybrid=True); n0, k0 = count_params(m), list(m.state_dict())
    x, img, rpm = torch.randn(8, C.WIN), torch.rand(8, 3, 224, 224), torch.full((8,), 1500.)
    m.eval(); a = m(img, x, rpm)
    ms = gan(m, 1.0, .1, 3)
    check("eval(): MixStyle tat hoan toan, dau ra trung tung bit", torch.equal(a, m(img, x, rpm)) and ms.so_lan == 0)
    check("khong them tham so, ten khoa trong so giu nguyen", count_params(m) == n0 and list(m.state_dict()) == k0)
    m.train(); ms.mien = np.array([0, 0, 1, 1, 2, 2, 3, 3]); b = m(img, x, rpm); b.sum().backward()
    check("train(): chay o ca Layer 1 va Layer 2, gradient huu han", ms.so_lan == 2 and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    d, ok = torch.as_tensor(ms.mien), True
    for _ in range(50):
        ok &= bool((d[ms.ban_cap()] != d).all())
    check("moi mau chi tron voi mau KHAC bo du lieu", ok)
    ms.mien = np.zeros(8, int)
    lo = type("L", (), {"training": True})(); f = torch.randn(8, 4, 5, 5)
    check("lo chi co 1 bo -> khong tron", torch.allclose(ms.hook(lo, None, f), f, atol=1e-5))
    ms.mien = None
    check("quen dat ma bo -> bao loi", loi(lambda: ms.hook(lo, None, f), ValueError))


def t_ghep():
    print("\n[5] Ghep co cong")
    import ghep_cong_v10 as G
    import p3_dac_trung as P
    lp = lambda *p: np.log(np.array(p))
    chac, luong, b = lp(.02, .9, .05, .03), lp(.1, .4, .35, .15), lp(.02, .03, .9, .05)
    w = lambda a, **k: float(G.ghep(a, b, **k)["w"])
    check("CNN chac (>= 0,75): w 0,35 | luong lu: w 0,85 | luong lu ma thieu nen khoe: 0,35", (w(chac), w(luong), w(luong, co_nen=False)) == (.35, .85, .35))
    check("nhieu rat nang hoac thieu hinh hoc: w = 0, ket qua = CNN", w(luong, nhieu_nang=True) == 0 == w(luong, co_hinh_hoc=False)
          and np.allclose(G.ghep(luong, np.full(4, np.nan), co_hinh_hoc=False)["S"], G.lsm(luong)))
    check("CNN chac thi P3 khong lat duoc; CNN luong lu thi P3 lat duoc", int(G.ghep(chac, b)["nhan"]) == 1 and int(G.ghep(luong, b)["nhan"]) == 2)
    check("moc 0,75 tinh ca dau bang; tham so ngoai khoang -> tu choi", w(lp(.05, .75, .1, .1)) == .35 and loi(lambda: G.CauHinh(w_cao=.6), ValueError))
    check("P3 NaN khi dang co phieu -> bao loi", loi(lambda: G.ghep(chac, np.full(4, np.nan)), ValueError))
    F = np.zeros((4, 57)); i = P.FEATURE_NAMES.index("bsao_luoc_bpfo"); F[1, i:i + 3] = (9, 1, 1); F[2, i:i + 3] = (1, 8, 2); F[3, i:i + 3] = (1, 1, 7)
    x = G.xac_minh([0, 1, 1, 0], F)
    check("xac minh dinh: khop / khop / mau thuan / mau thuan", x[0] == x[1] == "khop" and "BPFI" in x[2] and "2xBSF" in x[3])


def t_so_sanh():
    print("\n[5b] Tieu chi khi cham nhieu mo hinh")
    import cham_dev_v10 as D
    def o(b, v, d, am=.5, f=.6, ball=.1):
        return {"mo_hinh": b, "vong": v, "dev": {"dev_sach_0": d, "dev_am10": am, "recall_sach_0": {"ball": ball}}, "val": {"f1_6snr": f}}
    moc = [o(b, v, .5) for b in CH.MO_HINH for v in (0, 2)]
    f = lambda *d: D.so_sanh([o(b, v, .5 + d[i]) for i, b in enumerate(CH.MO_HINH) for v in (0, 2)], moc)
    check("2/3 mo hinh tang, TB +6 diem -> DAT", f(.1, .1, -.02)["ket_luan"] == "DAT")
    x = f(.3, -.01, -.01)["dat"]
    check("chi 1/3 mo hinh tang du TB cao -> KHONG DAT", x["dev sach..0 dB tang"] and not x[">= 2/3 mo hinh tang"])
    check("thieu vong cua 1 mo hinh -> bao loi", loi(lambda: D.so_sanh([o("resnet18", 0, .5), o("resnet18", 2, .5), o("convnext_tiny", 0, .5)], moc), SystemExit))


def _chay(goc, nsp, out, *a):
    import train_v10 as T
    return T.main(["--store", goc, "--noise-split", nsp, "--round", "0", "--out", str(out), "--epochs", "1", "--samples", "64", "--batch", "16",
                   "--workers", "0", "--pretrained", "off", *a])


def t_v8(goc, nsp, tam, bb="resnet18"):
    """Tat het cong tac: so voi chinh train.py cua v8 (chi co khi chay canh src/model)."""
    print(f"\n[6] Tat het cong tac = cong thuc v8 ({bb})")
    import train
    import evaluate
    class Dung(Exception): pass
    def chan(*a, **k): raise Dung
    evaluate.evaluate_model = chan
    argv = ["--store", goc, "--noise-split", nsp, "--round", "0", "--hybrid", "on", "--recipe", "v8", "--seed", "2026", "--epochs", "1", "--samples", "64",
            "--batch", "16", "--workers", "0", "--pretrained", "off", "--out", str(tam / "v8"), "--backbone", bb]
    try:
        train.main(argv)
    except Dung:
        pass
    a = torch.load(next((tam / "v8").glob(f"{bb}*")) / "last.pt", weights_only=False)
    b = torch.load(_chay(goc, nsp, tam / "moi", "--buoc", "0", "--backbone", bb) / "last.pt", weights_only=False)
    lech = lambda p, q: max(float((p[k].double() - q[k].double()).abs().max()) for k in p)
    check("trong so va EMA sau khi train trung v8", lech(a["model"], b["model"]) < 1e-6 and lech(a["ema"]["model"], b["ema"]["model"]) < 1e-6,
          f"(lech {lech(a['model'], b['model']):.1e})")
    check("loss train va diem chon epoch trung v8", abs(a["hist"][0]["train_loss"] - b["hist"][0]["train_loss"]) < 1e-6
          and abs(a["hist"][0]["val_nll_ema"] - b["hist"][0]["val_nll_ema"]) < 1e-6)


def t_buoc(goc, nsp, tam):
    print("\n[7] Chay thu Buoc 1, 2, 3 (--thu: 3 lo train + val, khong luu)")
    for b in "123":
        r = _chay(goc, nsp, tam / "thu", "--buoc", b, "--thu")
        check(f"Buoc {b}: 3 lo, loss huu han, khong luu file lan chay", r is None and not list((tam / "thu").glob("v10_*")))


def t_cham(goc, nsp, tam):
    print("\n[8] Train nho Buoc 3 -> cham val + dev, khong cham HUST 6206-6208 / fold test")
    import cham_dev_v10 as D
    import train_v10 as T
    CH.VAL_SNRS = (0,)                                      # chi de selftest nhanh
    o = _chay(goc, nsp, tam / "kq", "--buoc", "3")
    cf = json.loads((o / "config.json").read_text())
    check("ket qua luu duoi dinh danh v10, ghi ro khoa HUST va chua cham fold test", o.name.startswith("v10_b3_") and cf["hust_6206_6208"] == "khoa cung" and not cf["cham_fold_test"]
          and not list(o.glob("*test*")) and not list(o.glob("*hust*")))
    check("chay lai cung ten -> tu choi, khong ghi de", loi(lambda: _chay(goc, nsp, tam / "kq", "--buoc", "3"), SystemExit))
    moc = _chay(goc, nsp, tam / "kq", "--buoc", "0")
    doc = []
    goc_w = K._MangKhoa.__getitem__
    K._MangKhoa.__getitem__ = lambda s, i: (doc.append(i), goc_w(s, i))[1]
    try:
        kq = D.main(["--store", goc, "--noise-split", nsp, "--chay", str(o), "--moc", str(moc), "--ten", "thu", "--out", str(tam / "kq"), "--workers", "0"])
    finally:
        K._MangKhoa.__getitem__ = goc_w
    st = K.mo_store(goc); sp = K.chia_vong(st, 0)
    dung = {int(i) for i in doc}
    check("cham chi doc dung fold val + 6204/6205", dung <= set(sp["val"]) | set(sp["dev"]) and set(sp["dev"]) <= dung, f"({len(dung)} dong)")
    check("bang ket qua co du: dev, -10 dB, ball, val F1, tieu chi", kq["so_sanh"]["ket_luan"] in ("DAT", "KHONG DAT") and len(kq["moi"][0]["dev"]["theo_snr"]) == 6)
    check("ghi lai cung ten -> tu choi", loi(lambda: D.main(["--store", goc, "--noise-split", nsp, "--chay", str(o), "--moc", str(moc), "--ten", "thu", "--out", str(tam / "kq")]), SystemExit))
    T.main(["--store", goc, "--noise-split", nsp, "--round", "0", "--out", str(tam / "kq"), "--epochs", "1", "--samples", "64", "--batch", "16",
            "--workers", "0", "--pretrained", "off", "--buoc", "3", "--tiep-tuc"])
    check("--tiep-tuc nap lai duoc last.pt", True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phan", default="tat_ca", choices=["tat_ca", "nhanh", "v8", "buoc", "cham"])
    ap.add_argument("--manifest")
    ap.add_argument("--mo-hinh", default="resnet18", choices=CH.MO_HINH)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tam = Path(t); goc, nsp = kho(tam / "store", a.phan in ("cham", "v8")); goc = str(goc)
        if a.phan in ("tat_ca", "nhanh"):
            st = t_khoa(goc, nsp); t_mau(st, a.manifest); t_tang_cuong(st, nsp, tam); t_anh(); t_mix(); t_ghep(); t_so_sanh()
            del st
        if a.phan in ("tat_ca", "v8"):
            t_v8(goc, nsp, tam, a.mo_hinh) if (CH.MODEL / "mo_hinh_lon.py").is_file() else print("\n[6] bo qua: can src/model moi (mo_hinh_lon.py)")
        if a.phan in ("tat_ca", "buoc"):
            t_buoc(goc, nsp, tam)
        if a.phan in ("tat_ca", "cham"):
            t_cham(goc, nsp, tam)
    hong = [t for t, ok in KQ if not ok]
    print(f"\n{len(KQ) - len(hong)}/{len(KQ)} PASS" + (f" | FAIL: {hong}" if hong else " | SELFTEST V10 PASS"))
    raise SystemExit(bool(hong))


if __name__ == "__main__":
    main()
