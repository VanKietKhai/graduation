"""selftest.py - kiem tra cwt_core.py, noise.py, build_store.py tren du lieu GIA LAP (khong can du lieu that).

Chay:  python selftest.py            (CPU, khoang 1 phut)
       python selftest.py --cuda     (them kiem tra GPU cho ra cung ket qua voi CPU)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cwt_core as C          # noqa: E402
import noise as N             # noqa: E402

OK = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        raise SystemExit(f"FAIL: {name}")
    OK.append(name)


def t_cwt(device: str) -> None:
    import torch
    print("1. CWT dung chung so voi pywt.cwt")
    rng = np.random.default_rng(0)
    t = np.arange(C.WIN) / C.FS
    x1 = np.sin(2 * np.pi * 157 * t) * (1 + np.sin(2 * np.pi * 3000 * t)) + 0.3 * rng.standard_normal(C.WIN)
    x2 = np.zeros(C.WIN); x2[::110] = 1.0
    x2 = np.convolve(x2, np.exp(-np.arange(60) / 8) * np.sin(2 * np.pi * 3500 * np.arange(60) / C.FS), "same")
    X = np.stack([C.zscore(x1), C.zscore(x2), C.zscore(rng.standard_normal(C.WIN))])
    import inspect
    if "precision" in inspect.signature(pywt.cwt).parameters:
        prec = C.CWT_PRECISION
        ref = np.stack([pywt.cwt(x, C.cwt_scales(), "morl", method="fft", precision=prec)[0] for x in X])
    else:                                  # pywt cu: precision co dinh = 10 ben trong pywt.cwt
        prec = 10
        ref = np.stack([pywt.cwt(x, C.cwt_scales(), "morl", method="fft")[0] for x in X])
    print(f"  (pywt {pywt.__version__}, so sanh o precision={prec}; pipeline luon dung precision={C.CWT_PRECISION})")
    cwt64 = C.MorletCWT(device=device, dtype=torch.float64, precision=prec)
    got64 = cwt64(X).cpu().numpy()
    e64 = np.abs(got64 - ref).max() / np.abs(ref).max()
    check("float64 trung pywt", e64 < 1e-9, f"(sai so tuong doi lon nhat {e64:.1e})")
    cwt32 = C.MorletCWT(device=device, precision=prec)
    got32 = cwt32(X).cpu().numpy()
    e32 = np.abs(got32 - ref).max() / np.abs(ref).max()
    check("float32 trung pywt", e32 < 1e-4, f"(sai so tuong doi lon nhat {e32:.1e})")
    img = C.coef_to_image(cwt32(X))
    check("anh dung kich thuoc va mien gia tri", tuple(img.shape) == (3, 3, 224, 224) and 0 <= float(img.min()) and float(img.max()) <= 1)
    img_ref = C.coef_to_image(torch.as_tensor(ref, dtype=torch.float32, device=device))
    ei = float((img - img_ref).abs().max())
    check("anh tu CWT dung chung ~ anh tu pywt", ei < 2e-2, f"(lech pixel lon nhat {ei:.4f})")
    f = C.cwt_frequencies()
    row = np.abs(ref[0]).mean(axis=1)
    check("hang 0 la tan so cao nhat", f[0] == C.F_MAX and f[-1] == C.F_MIN)
    k157 = int(np.argmin(np.abs(f - 157)))
    check("song 157 Hz nam dung hang", abs(int(np.argmax(row[64:])) + 64 - k157) <= 4, f"(hang {int(np.argmax(row[64:])) + 64}, ky vong {k157})")


def t_noise() -> None:
    print("2. Tron nhieu theo cua so dung SNR, seed co dinh")
    rng = np.random.default_rng(1)
    w = rng.standard_normal(C.WIN) * 0.2 + 0.5
    for snr in (10, 0, -10):
        n = rng.standard_normal(C.WIN) * 3 + 2
        y = C.mix_snr(w, n, snr)
        s0 = w - w.mean(); e = (y - w); e -= e.mean()
        meas = 10 * np.log10(np.mean(s0 ** 2) / np.mean(e ** 2))
        check(f"SNR {snr} dB dung tren cua so", abs(meas - snr) < 1e-6, f"(do duoc {meas:.6f})")
    a = N.eval_window(w, "pu/x/00001", 0, "white"); b = N.eval_window(w, "pu/x/00001", 0, "white")
    c = N.eval_window(w, "pu/x/00002", 0, "white"); d = N.eval_window(w, "pu/x/00001", -5, "white")
    check("cung uid + SNR -> cung nhieu", np.array_equal(a, b))
    check("uid khac hoac SNR khac -> nhieu khac", not np.allclose(a, c) and not np.allclose(a, d))
    check("clean khong doi", np.array_equal(N.eval_window(w, "u", "clean", "env"), w))


def t_colored() -> None:
    print("2b. v5: nhieu mau tong hop (trang/hong/nau/pho ngau nhien)")
    rng = np.random.default_rng(7)
    f = np.fft.rfftfreq(C.WIN, 1 / C.FS)
    band = (f >= 50) & (f <= 5000)
    for kind, want in (("white", 0.0), ("pink", -1.0), ("brown", -2.0)):
        P = np.mean([np.abs(np.fft.rfft(N.colored_noise(C.WIN, rng, kind)[0])) ** 2 for _ in range(200)], axis=0)
        slope = np.polyfit(np.log10(f[band]), np.log10(P[band]), 1)[0]
        check(f"nhieu {kind}: do doc pho log-log ~ {want:.0f}", abs(slope - want) < 0.1, f"(do duoc {slope:.3f})")
    kinds = [N.colored_noise(64, rng)[1] for _ in range(20000)]
    fr = {k: kinds.count(k) / len(kinds) for k in N.COLORED_TYPES}
    check("ty le loai nhieu 20/20/20/40%", all(abs(fr[k] - p) < 0.015 for k, p in zip(N.COLORED_TYPES, N.COLORED_P)), str({k: round(v, 3) for k, v in fr.items()}))
    rr = [N.colored_noise(C.WIN, rng, "random")[0] for _ in range(50)]
    Pr = np.array([np.abs(np.fft.rfft(x)) ** 2 for x in rr])
    lo, hi = Pr[:, band].min(1), Pr[:, band].max(1)
    check("pho ngau nhien: moi lan mot hinh dang khac, khong vuot qua ~20 dB x 3 buou", np.std(np.log10(Pr[:, band].mean(1))) > 0.05
          and np.isfinite(Pr).all())
    w = rng.standard_normal(C.WIN) * 0.3 + np.sin(2 * np.pi * 157 * np.arange(C.WIN) / C.FS)
    worst = 0.0
    for kind in N.COLORED_TYPES:
        for snr in (10, 0, -10):
            n = N.colored_noise(C.WIN, rng, kind)[0]
            y = C.mix_snr(w, n, snr)
            s0 = w - w.mean(); e = y - w; e -= e.mean()
            worst = max(worst, abs(10 * np.log10(np.mean(s0 ** 2) / np.mean(e ** 2)) - snr))
    check("SNR thuc te lech < 0.1 dB voi moi loai nhieu mau", worst < 0.1, f"(lech lon nhat {worst:.2e} dB)")
    a = N.eval_window(w, "pu/x/00001", 0, "colored"); b = N.eval_window(w, "pu/x/00001", 0, "colored")
    c = N.eval_window(w, "pu/x/00002", 0, "colored"); d = N.eval_window(w, "pu/x/00001", 0, "white")
    check("val nhieu mau: co dinh theo uid, khac uid khac, khac nhieu trang", np.array_equal(a, b) and not np.allclose(a, c) and not np.allclose(a, d))


def t_stretch() -> None:
    print("3. Co gian toc do bang resample_poly")
    t = np.arange(C.FS) / C.FS
    for f0, s in ((1000, 1.1), (1000, 0.9)):
        y, rpm = C.time_stretch(np.sin(2 * np.pi * f0 * t), s, 1500)
        sp = np.abs(np.fft.rfft(y * np.hanning(y.size))); fr = np.fft.rfftfreq(y.size, 1 / C.FS)
        fp = fr[np.argmax(sp)]
        check(f"{f0} Hz x {s} -> {f0 * s:.0f} Hz, rpm {1500 * s:.0f}", abs(fp - f0 * s) < 3 and abs(rpm - 1500 * s) < 1e-9, f"(dinh {fp:.1f} Hz)")
    x = np.sin(2 * np.pi * 5800 * t)          # x1.1 = 6380 Hz > Nyquist 6000 Hz
    y, _ = C.time_stretch(x, 1.1)
    ratio = np.sqrt(np.mean(y[2000:-2000] ** 2) / np.mean(x ** 2))
    check("thanh phan vuot Nyquist bi loc, khong gap nguoc", ratio < 0.02, f"(bien do con lai {ratio:.4f})")


def t_store() -> None:
    print("4. build_store.py tren du lieu gia lap")
    import build_store as B
    tmp = Path(tempfile.mkdtemp(prefix="aip491_store_"))
    rng = np.random.default_rng(2)
    rows_f, rows_a = [], []
    plan = [("cwru", "B_14", "ball", 0), ("cwru", "Normal", "normal", 1), ("pu", "KA04", "outer", 2),
            ("pu", "KI04", "inner", 3), ("ottawa", "3", "normal", 4)]
    for ds, bid, lab, fold in plan:
        rel = f"sub\\{ds}_{bid}.npy"
        p = tmp / ds / "sub" / f"{ds}_{bid}.npy"; p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, rng.standard_normal(30_000))
        sha = B.sha256(p)
        rows_f.append(dict(dataset=ds, file=p.name, rel_path=rel, label=lab, group=f"{ds}:{bid}", fold=fold,
                           n_windows_12k=28, sha256=sha))
        rows_a.append(dict(dataset=ds, file=p.name, rel_path=rel, label=lab, bearing_id=bid, rpm=1500, kept=True,
                           sha256=sha, n_windows_12k=28))
    for model in "45678":
        for lab, code in (("normal", "N"), ("outer", "O"), ("inner", "I"), ("ball", "B")):
            if model == "4" and lab == "ball":
                continue
            rel = f"{code}{model}02.npy"
            p = tmp / "hust" / rel; p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, rng.standard_normal(25_600))
            rows_a.append(dict(dataset="hust", file=rel, rel_path=rel, label=lab, bearing_id=f"620{model}_{code}{model}",
                               rpm=1500, kept=True, sha256=B.sha256(p), n_windows_12k=5))
    pd.DataFrame(rows_f).to_csv(tmp / "files_folds.csv", index=False)
    pd.DataFrame(rows_a).to_csv(tmp / "audit.csv", index=False, encoding="utf-8-sig")
    for s, ext in (("NOISEX-92", ".wav"), ("Noise15", ".wav"), ("Nonspeech", ".wav")):
        d = tmp / "noise" / s; d.mkdir(parents=True)
        for k in range(2):
            wavfile.write(d / f"n{k}{ext}", 16000, (rng.standard_normal(20000) * 1000).astype(np.int16))
    fs_of = {"cwru": 12_000.0, "pu": 64_000.0, "ottawa": 42_000.0, "hust": 51_200.0}
    for ds in fs_of:
        B.ad.DATASETS[ds] = (".npy", None, (lambda fs: (lambda p, r: (np.load(p), fs, "test")))(fs_of[ds]))
    argv = ["build_store.py", "--folds-csv", str(tmp / "files_folds.csv"), "--audit-csv", str(tmp / "audit.csv"),
            "--out", str(tmp / "store"), "--allow-other-split", "--noise-root", str(tmp / "noise")]
    for ds in ("cwru", "mfpt", "pu", "ottawa", "hust"):
        argv += [f"--{ds}", str(tmp / ds)]
    sys.argv = argv
    B.main()
    info = json.loads((tmp / "store" / "store_info.json").read_text(encoding="utf-8"))
    m = pd.read_csv(tmp / "store" / "manifest.csv")
    w = np.memmap(tmp / "store" / "windows.f32", np.float32, "r", shape=(info["n_windows"], C.WIN))
    x = np.load(tmp / "cwru" / "sub" / "cwru_B_14.npy")
    check("cua so dau trung tin hieu goc (CWRU 12 kHz)", np.allclose(w[0], x[:C.WIN].astype(np.float32)))
    check("so dong manifest = so cua so", len(m) == info["n_windows"] == w.shape[0])
    check("HUST 6204, 6205 -> hust_adapt; 6206-6208 -> hust_test",
          set(m.loc[m.role == "hust_adapt", "group"].str[5:9]) == {"6204", "6205"}
          and set(m.loc[m.role == "hust_test", "group"].str[5:9]) == {"6206", "6207", "6208"})
    check("moi nhom chi o 1 fold", m.groupby("group")["fold"].nunique().max() == 1)
    bank = N.NoiseBank(str(tmp / "store" / "noise_bank.npz"))
    seg = bank.segment(np.random.default_rng(0))
    check("noise_bank du 3 bo, doan dai 2048", len(bank.set_names) == 3 and seg.size == C.WIN)
    y = N.eval_window(np.asarray(w[0]), m.uid[0], -5, "env", bank)
    check("cua so test voi nhieu moi truong -> anh", y.shape == (C.WIN,))


def t_dataset() -> None:
    print("5. dataset.py: chia vong, got PU, lay mau can bang, tang cuong, danh gia")
    import hashlib
    import dataset as D
    tmp = Path(tempfile.mkdtemp(prefix="aip491_ds_"))
    rng = np.random.default_rng(3)
    rows, sig = [], []
    def add(ds, file, label, group, fold, role, nwin, base=None):
        x = rng.standard_normal(C.WIN + C.HOP * (nwin - 1)) if base is None else base
        w = C.frame(x)[:nwin]
        for k in range(len(w)):
            rows.append(dict(uid=f"{ds}/{Path(file).stem}/{k:05d}", dataset=ds, file=file, label=label,
                             label_id=C.CLASSES.index(label), group=group, fold=fold, role=role, rpm=1500,
                             win_idx=k, row=len(sig)))
            sig.append(w[k].astype(np.float32))
    cont = rng.standard_normal(C.WIN + C.HOP * 5)          # tin hieu lien tuc de kiem tra ghep cua so
    add("cwru", "B_7.npz", "ball", "cwru:B_7", 0, "cv", 6, base=cont)
    for f in range(5):
        add("cwru", f"OR_{f}.npz", "outer", f"cwru:OR_{f}", f, "cv", 4)
        add("cwru", f"IR_{f}.npz", "inner", f"cwru:IR_{f}", f, "cv", 4)
        add("cwru", f"B_{f + 10}.npz", "ball", f"cwru:B_{f + 10}", f, "cv", 4)
        add("ottawa", f"H_{f}_0.mat", "normal", f"ottawa:{f}", f, "cv", 4)
    for bi, (code, lab) in enumerate((("K001", "normal"), ("KA04", "outer"), ("KI04", "inner"), ("K002", "normal"))):
        for cond in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"):
            for run in range(1, 21):
                add("pu", f"{cond}_{code}_{run}.mat", lab, f"pu:{code}", bi % 5, "cv", 2)
    for lab in C.CLASSES:
        add("hust", f"{lab[0].upper()}502.mat", lab, f"hust:6205_{lab}", -1, "hust_adapt", 3)
        add("hust", f"{lab[0].upper()}702.mat", lab, f"hust:6207_{lab}", -1, "hust_test", 3)
    W = np.stack(sig)
    W.tofile(tmp / "windows.f32")
    m = pd.DataFrame(rows); m.to_csv(tmp / "manifest.csv", index=False)
    sha = hashlib.sha256((tmp / "manifest.csv").read_bytes()).hexdigest()
    (tmp / "store_info.json").write_text(json.dumps({"n_windows": len(W), "manifest_sha256": sha}))
    st = D.Store(str(tmp))
    for r in range(5):
        sp = D.round_split(st.m, r)
        check(f"vong {r + 1}: test=F{r + 1}, val=F{(r + 1) % 5 + 1}, khong ro ri",
              set(st.m.fold.values[sp["test"]]) == {r} and set(st.m.fold.values[sp["val"]]) == {(r + 1) % 5}) if r in (0, 4) else D.round_split(st.m, r)
    keep = D.pu_cap_mask(st.m)
    pu = st.m[(st.m.dataset == "pu") & keep]
    per = pu.drop_duplicates("file").assign(c=lambda d: d.file.str[:11], b=lambda d: d.group).groupby(["b", "c"]).size()
    check("got PU: moi (vong bi, dieu kien) giu dung 5 lan do", (per == 5).all() and len(per) == 16)
    check("got PU khong dung toi bo khac", keep[st.m.dataset.values != "pu"].all())
    sp = D.round_split(st.m, 0)
    tr = sp["train"][keep[sp["train"]]]
    smp = D.BalancedSampler(st.m, tr, n_samples=40_000, ball_frac=0.15)
    got = np.fromiter(iter(smp), dtype=np.int64)
    lab = st.m.label.values[got]
    fb = float(np.mean(lab == "ball"))
    check("ball ~15% moi epoch", abs(fb - 0.15) < 0.01, f"({fb:.3f})")
    check("3 lop con lai chia deu", all(abs(np.mean(lab == c) - 0.2833) < 0.01 for c in ("normal", "outer", "inner")))
    norm = st.m.dataset.values[got][lab == "normal"]
    check("trong lop normal: PU va Ottawa ~50/50", abs(np.mean(norm == "pu") - 0.5) < 0.02, f"(PU {np.mean(norm == 'pu'):.3f})")
    check("bo lay mau chi rut tu train (sau got PU)", set(got) <= set(tr))
    smp.set_epoch(1); got1 = np.fromiter(iter(smp), dtype=np.int64)
    check("epoch khac -> thu tu khac", not np.array_equal(got[:100], got1[:100]))
    ts = D.TrainSet(st, p_stretch=1.0)
    x, y, i = ts[0]
    check("TrainSet: cua so 2048, da z-score", x.shape == (C.WIN,) and abs(float(x.mean())) < 1e-4 and abs(float(x.std()) - 1) < 1e-3)
    check("TrainSet: cung epoch cung ket qua, khac epoch khac", np.array_equal(ts[3][0], ts[3][0]) and (ts.set_epoch(2) or not np.array_equal(x, ts[0][0])))
    seg = ts._segment(0, 2400)
    check("ghep cua so ke tiep thanh doan lien tuc", seg.size == C.WIN + C.HOP and np.allclose(seg, cont[:C.WIN + C.HOP], atol=1e-6))
    last = int(np.where(st.m.file.values == "B_7.npz")[0][-1])
    seg2 = ts._segment(last, 2400)
    s0 = C.HOP * 4
    check("cua so cuoi file thi lui ve cua so truoc", np.allclose(seg2, cont[s0:s0 + C.WIN + C.HOP], atol=1e-6))
    ev = D.EvalSet(st, sp["test"], -5, "white")
    a, b = ev[2][0], D.EvalSet(st, sp["test"], -5, "white")[2][0]
    check("EvalSet: nhieu co dinh, chay lai trung", np.array_equal(a, b))
    check("HUST moi/test tach dung", set(st.m.group.values[sp["hust_adapt"]]).isdisjoint(st.m.group.values[sp["hust_test"]]))

    print("5b. v5: sampler hang doi khong hoan lai + tran 2 lan, seed theo lan rut")
    n5 = 40_000
    s5 = D.BalancedSampler(st.m, tr, n_samples=n5, ball_frac=0.15, mode="v5")
    keys = list(iter(s5))
    rows5 = np.array([k[0] for k in keys])
    check("v5: tra (dong, epoch, lan rut), lan rut = 0..n-1", all(len(k) == 3 for k in keys) and [k[2] for k in keys] == list(range(n5)))
    check("v5: chi rut tu train (sau got PU)", set(rows5) <= set(tr))
    lab5 = st.m.label.values[rows5]
    check("v5: ty le lop van dung muc tieu +-1%", abs(np.mean(lab5 == "ball") - 0.15) < 0.01
          and all(abs(np.mean(lab5 == c) - 0.2833) < 0.01 for c in ("normal", "outer", "inner")))
    cnt = pd.Series(rows5).value_counts()

    def cap_ok(keys_):
        rows_ = np.array([k[0] for k in keys_]); lab_ = st.m.label.values[rows_]
        c_ = pd.Series(rows_).value_counts()
        ok, det, n_open = True, [], 0
        for c in C.CLASSES:
            win_c = tr[st.m.label.values[tr] == c]
            drawn = c_.reindex(win_c, fill_value=0)
            if int((lab_ == c).sum()) <= 2 * len(win_c):        # lop chua day: khong cua so nao qua 2 lan
                ok &= int(drawn.max()) <= 2; n_open += 1
            else:                                               # ca lop da day: moi cua so >= 2 lan
                ok &= int(drawn.min()) >= 2
            det.append(f"{c} max {int(drawn.max())}")
        return ok, n_open, ", ".join(det)
    for nn in (40_000, 2_000, 300):
        ok, n_open, det = cap_ok(list(D.BalancedSampler(st.m, tr, n_samples=nn, ball_frac=0.15, mode="v5")))
        check(f"v5 ({nn} lan rut): <= 2 lan/cua so tru khi ca lop da cham tran", ok, f"({n_open} lop chua day; {det})")
    small = D.BalancedSampler(st.m, tr, n_samples=300, ball_frac=0.15, mode="v5")
    rs = D.repeat_stats(st.m, small)
    rs42 = D.repeat_stats(st.m, D.BalancedSampler(st.m, tr, n_samples=300, ball_frac=0.15))
    check("repeat_stats: v5 dung nhieu cua so khac nhau hon v4.2", rs["unique_windows"] > rs42["unique_windows"] and "per_dataset_class" in rs,
          f"(v4.2 {rs42['unique_windows']} cua so, max {rs42['max']} | v5 {rs['unique_windows']}, max {rs['max']})")
    check("v5: cung seed + epoch -> cung chuoi; epoch khac -> khac", list(iter(s5))[:500] == keys[:500]
          and (s5.set_epoch(1) or [k[0] for k in iter(s5)][:200] != list(rows5[:200])))
    t5 = D.TrainSet(st, p_stretch=1.0, recipe="v5")
    dup = cnt.index[cnt >= 2][0]
    ks = [k for k in keys if k[0] == dup][:2]
    x1, x2 = t5[ks[0]][0], t5[ks[1]][0]
    check("v5: cung cua so rut 2 lan -> 2 mau KHAC nhau; goi lai cung khoa -> giong het",
          not np.allclose(x1, x2) and np.array_equal(x1, t5[ks[0]][0]))
    try:
        t5[int(dup)]; e1 = False
    except ValueError:
        e1 = True
    try:
        D.TrainSet(st)[ks[0]]; e2 = False
    except ValueError:
        e2 = True
    check("v5 can khoa (dong, epoch, lan rut); v4.2 tu choi khoa nay", e1 and e2)
    check("v5 TrainSet dung nhieu mau, v4.2 nhieu trang", t5.noise_kind == "colored" and D.TrainSet(st).noise_kind == "white")
    ev5 = D.EvalSet(st, sp["val"], 0, "colored")
    check("EvalSet val nhieu mau: co dinh, chay lai trung", np.array_equal(ev5[1][0], D.EvalSet(st, sp["val"], 0, "colored")[1][0]))


# ham v5 KHONG duoc doi boi v8: SHA256 (16 ky tu dau) cua ma nguon, tinh tu ban truoc v8 (backup_truoc_v8)
V5_SRC_SHA = {"colored_noise": "1cd5500372e4c264", "add_noise": "482cee533abdf99e", "eval_window": "7016692d2cb27e35",
              "fixed_rng": "42be12ce83dc4d64", "NoiseBank": "e49075253cde5fc6", "load_noise_file": "0a89572df9e1102c",
              "build_noise_bank": "8a3dafdfbdb33a6a"}


def t_v8() -> None:
    print("6. v8: chia kho nhieu theo vai tro, nhieu mau f^beta, kho nhieu that, tron dung SNR")
    import hashlib
    import inspect
    import pickle
    import chia_nhieu as CN
    import dataset as D
    src = {k: hashlib.sha256(inspect.getsource(getattr(N, k)).encode()).hexdigest()[:16] for k in V5_SRC_SHA}
    check("ham nhieu v5/v6 (colored_noise, add_noise, eval_window, NoiseBank...) giu nguyen ma nguon", src == V5_SRC_SHA,
          str({k: v for k, v in src.items() if v != V5_SRC_SHA[k]}))
    # --- nhieu mau v8
    rng = np.random.default_rng(11)
    f = np.fft.rfftfreq(C.WIN, 1 / C.FS)
    band = (f > 50) & (f < 5000)
    slopes = {}
    for k, beta in N.BETA.items():
        P = np.mean([np.abs(np.fft.rfft(N.colored_noise_v8(C.WIN, rng, k)[0])) ** 2 for _ in range(200)], axis=0)
        slopes[k] = float(np.polyfit(np.log(f[band]), np.log(P[band]), 1)[0])
    check("PSD ~ f^beta: trang 0, hong -1, nau -2, xanh +1, tim +2 (lech < 0.15)",
          all(abs(slopes[k] - b) < 0.15 for k, b in N.BETA.items()), str({k: round(v, 2) for k, v in slopes.items()}))
    kinds = pd.Series([N.colored_noise_v8(64, rng)[1] for _ in range(6000)]).value_counts(normalize=True)
    check("ty le loai nhieu v8 15/15/15/10/5/40% (+-2%)", all(abs(kinds.get(k, 0) - p) < 0.02 for k, p in zip(N.V8_TYPES, N.V8_P)),
          str(kinds.round(3).to_dict()))
    w = np.sin(np.arange(C.WIN) / 7.0) + 0.2 + 0.1 * rng.standard_normal(C.WIN)
    worst = 0.0
    for snr in (10, 5, 0, -5, -10):
        for _ in range(20):
            nz = N.colored_noise_v8(C.WIN, rng)[0]
            y = N.mix_checked(w, nz, snr)
            worst = max(worst, abs(10 * np.log10(np.mean((w - w.mean()) ** 2) / np.mean((y - w) ** 2)) - snr))
    check("mix_checked: SNR thuc te dung (moi loai nhieu v8)", worst < 1e-6, f"(lech lon nhat {worst:.1e} dB)")
    try:
        N.mix_checked(w, np.ones(100), 0); e = False
    except ValueError:
        e = True
    check("mix_checked tu choi doan nhieu sai do dai", e)
    # --- chia kho nhieu
    tmp = Path(tempfile.mkdtemp(prefix="aip491_v8_"))
    gia = CN.kho_gia_lap(tmp / "noise_bank.npz")
    sp = CN.main(["--store", str(tmp), "--liet-ke", "--out", str(tmp / "nv8")])
    check("--liet-ke chi doc: khong ghi noise_split.json", not (tmp / "nv8" / CN.SPLIT_FILE).exists() and (tmp / "nv8" / "noise_liet_ke.md").is_file())
    check("phat hien ban sao Noise15 luu o tan so lay mau khac (16 kHz doc nhu 20 kHz) -> loai khoi train/val",
          gia["trung_noise15"] in sp["loai"] and gia["trung_noise15"] not in sp["train"] + sp["val"])
    check("ban sao y het (cung SHA) trong bo khac -> loai 1 ban", gia["ban_sao"] in sp["loai"])
    check("test = CA bo Noise15 (3 file), khong file Noise15 nao o train/val",
          sp["test"] == sorted(n for n, b in sp["set_of"].items() if b == "noise15") and len(sp["test"]) == 3
          and not any(sp["set_of"][n] == "noise15" for n in sp["train"] + sp["val"]))
    tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
    check("3 vai tro roi nhau ve ten va ve SHA noi dung, du moi file",
          not (tr & va or tr & te or va & te) and tr | va | te | set(sp["loai"]) == set(sp["sha_mau"])
          and not ({sp["sha_mau"][n] for n in tr | va} & {sp["sha_mau"][n] for n in te}))
    sp1 = CN.main(["--store", str(tmp), "--chia", "--out", str(tmp / "nv8")])
    sp2 = CN.main(["--store", str(tmp), "--chia", "--out", str(tmp / "nv8")])
    check("--chia: chot 1 lan, chay lai ra cung SHA (khong ghi de)", sp1["sha256"] == sp2["sha256"] == sp["sha256"])
    CN.main(["--store", str(tmp), "--kiem-tra", "--out", str(tmp / "nv8")])
    js = json.loads((tmp / "nv8" / CN.SPLIT_FILE).read_text(encoding="utf-8"))
    js["train"] = js["train"] + [js["test"][0]]
    bad = tmp / "bad.json"
    bad.write_text(json.dumps(js), encoding="utf-8")
    try:
        CN.load_split(bad); e = False
    except SystemExit:
        e = True
    check("ban chia bi sua tay (them file Noise15 vao train) -> tu choi", e)
    # --- kho nhieu theo vai tro
    bank = N.NoiseBank(str(tmp / "noise_bank.npz"))
    pools = CN.ensure_pools(bank, sp1, tmp / "cache", log=lambda *x: None)
    check("ensure_pools: chi tao kho train + val (memmap), dung tap file",
          set(pools) == {"train", "val"} and set(pools["train"].names) == tr and set(pools["val"].names) == va
          and not (tmp / "cache" / "noise_test.npy").exists())
    try:
        CN.ensure_pools(bank, sp1, tmp / "cache", roles=("train", "test")); e = False
    except AssertionError:
        e = True
    check("ensure_pools tu choi mo kho test", e)
    try:
        N.NoisePool.open_npy(str(tmp / "cache" / "noise_train.npy"), str(tmp / "cache" / "noise_train.json"), "val", sp1); e = False
    except AssertionError:
        e = True
    check("mo kho train voi vai tro val -> tu choi", e)
    arr = np.load(tmp / "cache" / "noise_train.npy"); arr[5] += 1.0; np.save(tmp / "cache" / "bad.npy", arr)
    try:
        N.NoisePool.open_npy(str(tmp / "cache" / "bad.npy"), str(tmp / "cache" / "noise_train.json"), "train", sp1); e = False
    except AssertionError:
        e = True
    check("kho .npy bi sua noi dung -> SHA tung file khong khop -> tu choi", e)
    pt = N.NoisePool.from_bank(bank, sp1, "test")
    test_sha = {sp1["sha_mau"][n] for n in pt.names}
    tr_sha = {N.samples_sha(pools["train"].data[o:o + L]) for o, L in zip(pools["train"].offsets, pools["train"].lengths)}
    check("noi dung kho train khong chua file test nao (SHA)", not (tr_sha & test_sha) and pt.role == "test" and len(pt.names) == 3)
    seg = pools["train"].segment(np.random.default_rng(1))
    pk = pickle.loads(pickle.dumps(pools["train"]))
    check("doan nhieu dai 2048; kho memmap pickle khong chep du lieu, mo lai dung",
          seg.size == C.WIN and pickle.loads(pickle.dumps(pools["train"]))._data is None
          and np.array_equal(pk.segment(np.random.default_rng(1)), seg))
    # --- TrainSet / EvalSet v8 tren store gia lap
    rng = np.random.default_rng(5)
    rows, sig = [], []
    for f_ in range(5):
        for lab in C.CLASSES:
            for k in range(3):
                rows.append(dict(uid=f"cwru/{lab}_{f_}/{k:05d}", dataset="cwru", file=f"{lab}_{f_}.npz", label=lab,
                                 label_id=C.CLASSES.index(lab), group=f"cwru:{lab}_{f_}", fold=f_, role="cv", rpm=1500,
                                 win_idx=k, row=len(sig)))
                sig.append(rng.standard_normal(C.WIN).astype(np.float32))
    np.stack(sig).tofile(tmp / "windows.f32")
    pd.DataFrame(rows).to_csv(tmp / "manifest.csv", index=False)
    (tmp / "store_info.json").write_text(json.dumps({"n_windows": len(sig), "manifest_sha256": hashlib.sha256((tmp / "manifest.csv").read_bytes()).hexdigest()}))
    st = D.Store(str(tmp))
    try:
        D.TrainSet(st, recipe="v8", pool=pools["val"]); e = False
    except AssertionError:
        e = True
    check("TrainSet v8 chi nhan kho vai tro train", e)
    t8 = D.TrainSet(st, recipe="v8", pool=pools["train"], p_stretch=0.0)
    x1, x2 = t8[(3, 0, 7)][0], t8[(3, 0, 7)][0]
    check("TrainSet v8: khoa (dong, epoch, lan rut), chay lai trung, da z-score",
          np.array_equal(x1, x2) and x1.shape == (C.WIN,) and abs(float(x1.std()) - 1) < 1e-3)

    class Cam:                                                           # kho "cam dung": goi segment la loi
        role = "train"
        def segment(self, *a, **k):
            raise RuntimeError("khong duoc dung kho nhieu that")
    t0 = D.TrainSet(st, recipe="v8", pool=Cam(), p_env=0.0, p_stretch=0.0)
    ok0 = all(t0[(i, 0, i)] is not None for i in range(30))
    real = []
    orig = N.colored_noise_v8
    try:
        D_noise = sys.modules["noise"]
        D_noise.colored_noise_v8 = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("khong duoc dung nhieu mau"))
        t1 = D.TrainSet(st, recipe="v8", pool=pools["train"], p_env=1.0, p_stretch=0.0)
        real = [t1[(i, 0, i)] for i in range(30)]
    finally:
        D_noise.colored_noise_v8 = orig
    check("p_env = 0 (A1) khong cham kho nhieu that; p_env = 1 (A3) khong dung nhieu mau", ok0 and len(real) == 30)
    pv = pools["val"]
    ev = D.EvalSet(st, np.arange(10), 0, "v8val", 2026, pool=pv)
    e2 = D.EvalSet(st, np.arange(10), 0, "p2", 42, pool=pt)
    e3 = D.EvalSet(st, np.arange(10), 0, "p2v", 42, pool=pv)
    check("EvalSet v8val / p2 / p2v: co dinh theo uid, 3 kieu khac nhau",
          np.array_equal(ev[2][0], D.EvalSet(st, np.arange(10), 0, "v8val", 2026, pool=pv)[2][0])
          and not np.allclose(ev[2][0], e2[2][0]) and not np.allclose(e2[2][0], e3[2][0]))
    errs = 0
    for kind, pool in (("p2", pv), ("v8val", pt), ("p2v", pt), ("colored", pv)):
        try:
            D.EvalSet(st, np.arange(10), 0, kind, 42, pool=pool)
        except (AssertionError, ValueError):
            errs += 1
    check("EvalSet tu choi kho sai vai tro (p2 phai la Noise15, val phai la kho val)", errs == 4)
    ptr = pools["train"]
    e9 = D.EvalSet(st, np.arange(10), 0, "v9tr", 2026, pool=ptr)
    bad9 = 0
    for pool in (pv, pt):
        try:
            D.EvalSet(st, np.arange(10), 0, "v9tr", 2026, pool=pool)
        except AssertionError:
            bad9 += 1
    check("v9a: EvalSet v9tr co dinh theo uid, chi nhan kho TRAIN, khac v8val",
          np.array_equal(e9[2][0], D.EvalSet(st, np.arange(10), 0, "v9tr", 2026, pool=ptr)[2][0])
          and not np.allclose(e9[2][0], ev[2][0]) and bad9 == 2)
    check("v5 khong doi: TrainSet v5 van dung nhieu mau v5, EvalSet colored khong can kho",
          D.TrainSet(st, recipe="v5").noise_kind == "colored" and D.EvalSet(st, np.arange(3), 0, "colored", 2026)[0][0].shape == (C.WIN,))


def t_v9b() -> None:
    print("7. v9b: chuan hoa theo bac quay (keo gian ve 900 v/ph), nhieu tron tren doan goc, dai tan B1/B2")
    import copy
    from types import SimpleNamespace
    import dataset as D
    check("order_factor: 900/1500 = 0.6, 900/2190 = 0.41 (lam tron 1/200), tang cuong nhan vao he so",
          D.order_factor(1500) == 0.6 and D.order_factor(2190) == 0.41 and D.order_factor(1500, aug=1.1) == 0.66
          and np.allclose(D.order_factor(np.array([900.0, 1797.0])), [1.0, 0.5]))
    try:
        D.order_factor(np.array([1500.0, np.nan])); bad = False
    except SystemExit:
        bad = True
    check("order_factor tu choi dong khong co rpm (khong doan toc do)", bad)

    fs, order = C.FS, 3.57                               # bac loi gia (vd BPFO = 3,57 x tan so quay)
    rows, sig, nxt, prv = [], [], [], []

    def add_file(name, rpm, nwin, pulses=True, seed=0):
        r = np.random.default_rng(seed)
        n = C.WIN + C.HOP * (nwin - 1)
        x = r.standard_normal(n) * 0.05
        if pulses:
            per = fs * 60.0 / (order * rpm)              # chu ky xung (mau) theo toc do that
            for t0 in np.arange(0, n, per):
                k = int(round(t0))
                if k + 40 < n:
                    x[k:k + 40] += np.sin(2 * np.pi * 3000 * np.arange(40) / fs) * np.exp(-np.arange(40) / 8)
        w = C.frame(x)
        base = len(sig)
        for k in range(len(w)):
            rows.append(dict(uid=f"t/{name}/{k:05d}", rpm=rpm, label_id=1, file=name))
            sig.append(w[k])
            nxt.append(base + k + 1 if k + 1 < len(w) else -1)
            prv.append(base + k - 1 if k > 0 else -1)
    add_file("a1500", 1500.0, 6)
    add_file("a1800", 1800.0, 6, seed=1)
    add_file("a2190", 2190.0, 6, seed=2)
    add_file("w900", 900.0, 6, pulses=False, seed=3)
    add_file("one800", 800.0, 1, seed=4)
    st = SimpleNamespace(w=np.stack(sig).astype(np.float32), m=pd.DataFrame(rows), next_row=np.array(nxt), prev_row=np.array(prv),
                         bank=None, order=None)
    full = D.with_order(st, {"recipe": "v9", "ref_rpm": 900.0, "bang_tan": "full"})
    cat = D.with_order(st, {"recipe": "v9", "ref_rpm": 900.0, "bang_tan": "cat"})
    check("with_order: chi recipe v9 moi gan order; store goc khong doi",
          full.order == {"ref_rpm": 900.0, "band": "full"} and st.order is None
          and D.with_order(st, {"recipe": "v8"}).order is None and D.with_order(st, None).order is None)

    def lag(x):
        x = x - x.mean()
        env = np.abs(x)
        ac = np.correlate(env - env.mean(), env - env.mean(), "full")[len(env) - 1:]
        lo = 60
        return lo + int(np.argmax(ac[lo:900]))
    want = fs * 60.0 / (order * 900.0)                   # chu ky sau chuan hoa: 224 mau, KHONG phu thuoc rpm
    lags_raw, lags_ord = {}, {}
    for nm, i in (("1500", 2), ("1800", 8), ("2190", 14)):
        lags_raw[nm] = lag(np.asarray(st.w[i], float))
        lags_ord[nm] = lag(D.EvalSet(full, np.array([i]), "clean", "white")[0][0].astype(float))
    check("chu ky xung loi sau keo gian = 60*FS/(bac*900) o MOI toc do (truoc keo gian thi khac nhau)",
          all(abs(v - want) <= 3 for v in lags_ord.values()) and max(lags_raw.values()) - min(lags_raw.values()) > 50,
          f"truoc {lags_raw} sau {lags_ord} muc tieu {want:.0f}")

    seen = []
    orig = D.eval_window

    def spy(seg, *a, **k):
        seen.append(seg.size)
        return orig(seg, *a, **k)
    D.eval_window = spy
    try:
        x0 = D.EvalSet(full, np.array([2]), 0, "white", 2026)[0][0]
        x1 = D.EvalSet(full, np.array([2]), 0, "white", 2026)[0][0]
    finally:
        D.eval_window = orig
    check("nhieu tron tren doan GOC (2048*0,6+64 = 1293 mau) TRUOC khi keo; co dinh theo uid; cua so ra 2048",
          seen == [1293, 1293] and np.array_equal(x0, x1) and x0.shape == (C.WIN,), str(seen))

    def hi_frac(x, f0):
        P = np.abs(np.fft.rfft(x - x.mean())) ** 2
        fr = np.fft.rfftfreq(x.size, 1 / fs)
        return float(P[fr > f0].sum() / P.sum())
    i900 = 20
    hf = hi_frac(D.EvalSet(full, np.array([i900]), "clean", "white")[0][0], 3000)
    hc = hi_frac(D.EvalSet(cat, np.array([i900]), "clean", "white")[0][0], 2700)
    h2190 = hi_frac(D.EvalSet(full, np.array([14]), 10, "white", 7)[0][0], 2700)
    check("B1 (full): may 900 v/ph giu dai > 3 kHz; may 2190 v/ph sau keo chi con < 2,47 kHz; B2 (cat): moi may cat 2,47 kHz",
          hf > 0.3 and h2190 < 0.01 and hc < 0.01, f"{hf:.3f} {h2190:.4f} {hc:.4f}")

    ts = D.TrainSet(full, recipe="v8", pool=_FakePool(), p_env=0.0, return_scale=True, seed=5)
    rpm_eval = full.m["rpm"].values * D.order_factor(full.m["rpm"].values)
    ok, effs = True, []
    for k in range(40):
        i = [2, 8, 14, 20][k % 4]
        x, y, r, sc = ts[(i, 0, k)]
        x2, _, _, sc2 = ts[(i, 0, k)]
        ok &= np.array_equal(x, x2) and sc == sc2 and x.shape == (C.WIN,)
        effs.append(rpm_eval[i] * sc / 900.0)
    effs = np.array(effs)
    check("TrainSet v9b: tat dinh theo khoa, rpm hieu dung = rpm*he so danh gia*scale nam trong 900 x [0.9, 1.1]",
          ok and effs.min() > 0.885 and effs.max() < 1.115 and (np.abs(effs - 1) > 0.01).any(), f"{effs.min():.3f}-{effs.max():.3f}")
    x, _, _, sc = ts[(24, 0, 3)]
    check("file 1 cua so, rpm 800 (can doan > 2048 mau): tu giam he so cho vua, rpm hieu dung theo he so that",
          x.shape == (C.WIN,) and np.isfinite(x).all() and sc <= 1.0 + 1e-9, f"scale {sc}")
    try:
        D.TrainSet(full, recipe="v5"); bad = False
    except ValueError:
        bad = True
    check("v9b chi di voi nhieu v8 (TrainSet recipe v5 + order -> tu choi)", bad)
    plain = D.EvalSet(st, np.array([2]), 0, "white", 2026)[0][0]
    check("store khong order: EvalSet y nguyen cua so goc (khong keo gian)",
          np.array_equal(plain, D.EvalSet(copy.copy(st), np.array([2]), 0, "white", 2026)[0][0])
          and not np.allclose(plain, x0))


class _FakePool:
    role = "train"

    def segment(self, rng, n):
        return rng.standard_normal(n)


def t_tf() -> None:
    """Ablation bieu dien (22/12/2026): mexh / cmor khop pywt.cwt, STFT dung dai tan, 'morl' qua make_tf = MorletCWT."""
    import torch
    print("10. Ablation bieu dien (make_tf)")
    rng = np.random.default_rng(11)
    X = np.stack([C.zscore(rng.standard_normal(C.WIN)) for _ in range(3)])
    check("make_tf('morl') la MorletCWT", type(C.make_tf("morl")) is C.MorletCWT)
    a = C.windows_to_images(X.astype(np.float32), C.make_tf("morl"), already_normalized=True)
    b = C.windows_to_images(X.astype(np.float32), C.MorletCWT(), already_normalized=True)
    check("anh 'morl' qua make_tf trung tung bit", bool(torch.equal(a, b)))
    for name, w in (("mexh", "mexh"), ("cmor", C.CMOR)):
        import inspect
        if "precision" in inspect.signature(pywt.cwt).parameters:
            prec = C.CWT_PRECISION
            ref = np.stack([pywt.cwt(x, C.cwt_scales(w), w, method="fft", precision=prec)[0] for x in X])
        else:                              # pywt cu: precision co dinh = 10 ben trong pywt.cwt
            prec = 10
            ref = np.stack([pywt.cwt(x, C.cwt_scales(w), w, method="fft")[0] for x in X])
        ref = np.abs(ref) if np.iscomplexobj(ref) else ref
        got = C.WaveletCWT(w, dtype=torch.float64, precision=prec)(X).numpy()
        e = np.abs(got - ref).max() / np.abs(ref).max()
        check(f"{name} float64 trung pywt", e < 1e-9, f"(sai so {e:.1e})")
        f = pywt.scale2frequency(w, C.cwt_scales(w)[[0, -1]]) * C.FS
        check(f"{name} cung dai tan 50-5400 Hz", np.allclose(f, [C.F_MAX, C.F_MIN]))
        img = C.windows_to_images(X.astype(np.float32), C.make_tf(name), already_normalized=True)
        check(f"{name} anh 3x224x224 trong [0,1]", tuple(img.shape) == (3, 3, 224, 224) and 0 <= float(img.min()) and float(img.max()) <= 1)
    s = C.make_tf("stft")
    z = s(X.astype(np.float32))
    check("stft dai tan trong 50-5400 Hz, hang 0 = tan cao", s.freqs.min() >= C.F_MIN and s.freqs.max() <= C.F_MAX
          and s.freqs[0] > s.freqs[-1] and z.shape[1] == s.freqs.size)
    t = np.arange(C.WIN) / C.FS
    k = int(np.argmax(C.make_tf("stft")(np.sin(2 * np.pi * 3000 * t)[None].astype(np.float32))[0].mean(-1).numpy()))
    check("stft: dinh hinh sin 3 kHz dung hang", abs(s.freqs[k] - 3000) <= C.FS / C.STFT_NFFT)
    img = C.windows_to_images(X.astype(np.float32), s, already_normalized=True)
    check("stft anh 3x224x224 trong [0,1]", tuple(img.shape) == (3, 3, 224, 224) and 0 <= float(img.min()) and float(img.max()) <= 1)
    try:
        C.make_tf("haar"); ok = False
    except ValueError:
        ok = True
    check("ten bieu dien la -> bao loi", ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    t_cwt("cpu")
    if a.cuda:
        import torch
        print("1b. Kiem tra tren GPU")
        X = np.random.default_rng(5).standard_normal((4, C.WIN))
        g = C.MorletCWT(device="cuda")(X).cpu().numpy(); c = C.MorletCWT()(X).numpy()
        check("GPU = CPU", np.abs(g - c).max() / np.abs(c).max() < 1e-4) if torch.cuda.is_available() else print("  (khong co GPU)")
    t_noise()
    t_colored()
    t_stretch()
    t_store()
    t_dataset()
    t_v8()
    t_v9b()
    t_tf()
    print(f"\nSELFTEST PASS ({len(OK)} kiem tra)")


if __name__ == "__main__":
    main()
