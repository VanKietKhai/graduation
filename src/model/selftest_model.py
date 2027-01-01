"""Kiem tra phan mo hinh tren CPU voi kho du lieu gia lap (khong can GPU hay du lieu that).

  python selftest_model.py            # khoang vai phut tren CPU
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import engine

engine.add_pipeline_path(None)
import torch                      # noqa: E402
import torch.nn as nn             # noqa: E402
import cwt_core as C              # noqa: E402
from cbam import GatedCBAM        # noqa: E402
from mo_hinh_lon import BACKBONES, build_model   # noqa: E402
from models import count_params   # noqa: E402

OK = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'OK' if cond else 'LOI'}] {name} {detail}", flush=True)
    if not cond:
        raise SystemExit(f"SELFTEST THAT BAI: {name}")
    OK.append(name)


def t_models() -> None:
    print("1. build_model: 6 backbone x co/khong CBAM")
    x = torch.rand(2, 3, 224, 224)
    for b in BACKBONES:
        for cb in (True, False):
            m = build_model(b, cb, pretrained=False).eval()
            y = m(x)
            check(f"{b} cbam={cb}: dau ra [2,4]", tuple(y.shape) == (2, 4), f"({count_params(m) / 1e6:.2f} M tham so)")
        check(f"{b}: co 2 khoi CBAM", len(build_model(b, True, False).cbam_gammas()) == 2)


def t_gate() -> None:
    print("2. CBAM co cong: gamma = 0 thi trung mo hinh khong CBAM")
    torch.manual_seed(0)
    x = torch.rand(2, 3, 224, 224)
    for b in BACKBONES:
        m = build_model(b, True, pretrained=False).eval()
        m2 = copy.deepcopy(m)
        for name, mod in list(m2.features.named_children()):
            if isinstance(mod, GatedCBAM):
                m2.features._modules[name] = nn.Identity()
        # so sanh dac trung lop ap chot, sai khac tuong doi (mang khoi tao ngau nhien co kich hoat rat nho)
        rel = lambda a, b: ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()
        with torch.no_grad():
            d0 = rel(m.embed(x), m2.embed(x))
            for mod in m.modules():
                if isinstance(mod, GatedCBAM):
                    mod.gamma.fill_(0.5)
            d1 = rel(m.embed(x), m2.embed(x))
        check(f"{b}: gamma=0 trung khop, gamma=0.5 khac", d0 == 0.0 and d1 > 1e-6, f"(sai khac {d0:.1e} / {d1:.1e})")
    m = build_model("resnet18", True, False)
    new = {id(p) for p in m.new_parameters()}
    n_cbam = sum(p.numel() for mod in m.modules() if isinstance(mod, GatedCBAM) for p in mod.parameters())
    check("new_parameters = CBAM + fc", sum(p.numel() for p in m.parameters() if id(p) in new) == n_cbam + 512 * 4 + 4)


def t_overfit() -> None:
    print("3. Hoc thuoc 16 anh (kiem tra luong gradient qua CBAM)")
    torch.manual_seed(1)
    m = build_model("resnet18", True, pretrained=False)
    x, y = torch.rand(16, 3, 224, 224), torch.arange(16) % 4
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in {id(q) for q in m.new_parameters()}], "lr": 1e-3},
                             {"params": m.new_parameters(), "lr": 1e-2}])
    m.train(); losses = []
    for _ in range(30):
        loss = nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    check("loss giam manh", losses[-1] < 0.3 * losses[0], f"({losses[0]:.3f} -> {losses[-1]:.3f})")
    check("gamma CBAM da roi khoi 0", all(abs(g) > 1e-4 for g in m.cbam_gammas()), f"({m.cbam_gammas()})")


def fake_store(root: Path, nw: int = 3, nw_hust: int = 2, nw_hust_test: int | None = None) -> Path:
    rng = np.random.default_rng(3)
    rows, sig = [], []
    fs = C.FS

    def add(ds, file, label, group, fold, role, nwin):
        t = np.arange(C.WIN + C.HOP * (max(nwin, 4) - 1)) / fs
        f0 = {"normal": 0, "outer": 107, "inner": 162, "ball": 141}[label]
        x = rng.standard_normal(t.size) * 0.3
        if f0:
            x += 3 * (np.sin(2 * np.pi * f0 * t) > 0.995) * np.sin(2 * np.pi * 3000 * t)
        w = C.frame(x)[:nwin]
        for k in range(len(w)):
            rows.append(dict(uid=f"{ds}/{Path(file).stem}/{k:05d}", dataset=ds, file=file, label=label,
                             label_id=C.CLASSES.index(label), group=group, fold=fold, role=role, rpm=1500,
                             win_idx=k, row=len(sig)))
            sig.append(w[k].astype(np.float32))
    for f in range(5):
        add("cwru", f"OR_{f}.npz", "outer", f"cwru:OR_{f}", f, "cv", nw)
        add("cwru", f"IR_{f}.npz", "inner", f"cwru:IR_{f}", f, "cv", nw)
        add("cwru", f"B_{f}.npz", "ball", f"cwru:B_{f}", f, "cv", nw)
        add("ottawa", f"H_{f}_0.mat", "normal", f"ottawa:{f}", f, "cv", nw)
    add("cwru", "Normal_0.npz", "normal", "cwru:Normal", 2, "cv", nw)      # CWRU that: 1 vong bi normal duy nhat
    for bi, (code, lab) in enumerate((("K001", "normal"), ("KA04", "outer"), ("KI04", "inner"))):
        for run in range(1, 8):
            add("pu", f"N15_M07_F10_{code}_{run}.mat", lab, f"pu:{code}", bi, "cv", 1)
    for lab in C.CLASSES:
        add("hust", f"{lab[0].upper()}502.mat", lab, f"hust:6205_{lab}", -1, "hust_adapt", nw_hust)
        add("hust", f"{lab[0].upper()}702.mat", lab, f"hust:6207_{lab}", -1, "hust_test", nw_hust_test or nw_hust)
    root.mkdir(parents=True)
    np.stack(sig).tofile(root / "windows.f32")
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    sha = hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()
    (root / "store_info.json").write_text(json.dumps({"n_windows": len(sig), "manifest_sha256": sha}))
    data = rng.standard_normal(3 * 20000).astype(np.float32)
    np.savez(root / "noise_bank.npz", data=data, offsets=np.array([0, 20000, 40000]), lengths=np.array([20000] * 3),
             set_id=np.array([0, 1, 2]), set_names=np.array(["noisex92", "noise15", "nonspeech"]), names=np.array(["a", "b", "c"]))
    return root


def t_train(tmp: Path) -> Path:
    print("4. train.py tren kho gia lap (5 vong resnet18, tiep tuc tu last.pt)")
    import train
    store = fake_store(tmp / "store")
    runs = tmp / "runs"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5"]
    out = train.main(common + ["--round", "0", "--epochs", "2"])
    h = pd.read_csv(out / "history.csv")
    check("history 2 epoch", len(h) == 2)
    out = train.main(common + ["--round", "0", "--epochs", "3", "--resume", str(out / "last.pt")])
    h = pd.read_csv(out / "history.csv")
    check("resume: tiep tuc den epoch 3", len(h) == 3 and list(h.epoch) == [0, 1, 2])
    for f in ("config.json", "best.pt", "last.pt", "history.csv", "preds_test.csv.gz", "metrics_test.json"):
        check(f"co file {f}", (out / f).is_file())
    p = pd.read_csv(out / "preds_test.csv.gz")
    m = pd.read_csv(store / "manifest.csv")
    ntest = int(((m.role == "cv") & (m.fold == 0)).sum())
    check("preds_test: so dong = so cua so test x 2 SNR", len(p) == 2 * ntest, f"({len(p)})")
    check("preds_test: khong co dong HUST, chi fold test", not p.uid.str.startswith("hust").any()
          and set(m.set_index("uid").loc[p.uid, "fold"]) == {0})
    check("xac suat cong lai = 1", np.allclose(p[[f"p_{c}" for c in C.CLASSES]].sum(axis=1), 1, atol=1e-4))
    met = json.loads((out / "metrics_test.json").read_text())
    check("metrics_test co chi so chinh", 0 <= met["macro_f1_mean_snr"] <= 1 and met["n_snr"] == 2)
    cfg = json.loads((out / "config.json").read_text())
    check("config: train/val/test khong co HUST, co so vong bi ball",
          cfg["test"]["bearings_per_class"]["ball"] == 1 and cfg["group"] == "resnet18_cbam1_pre0_bal1_thu" and out.name.endswith("_r0_thu"))
    for r in range(1, 5):
        train.main(common + ["--round", str(r), "--epochs", "1"])
    return runs


def t_rall(runs: Path, store: Path) -> None:
    print("4b. train.py --round -1 --train-sets cwru (moc doi chung 6.2: train don bo CWRU)")
    import train
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--test-snr", "clean,-5"]
    try:
        train.main(common + ["--round", "-1", "--epochs", "1"]); ran = True
    except SystemExit:
        ran = False
    check("--round -1 voi ca 4 bo bi tu choi", not ran)
    out = train.main(common + ["--round", "-1", "--train-sets", "cwru", "--epochs", "2", "--min-epochs", "1", "--patience", "1"])
    check("ten lan chay _dscwru_rall_thu", out.name == "resnet18_cbam1_pre0_bal1_dscwru_rall_thu", out.name)
    cfg = json.loads((out / "config.json").read_text())
    m = pd.read_csv(store / "manifest.csv")
    check("train = toan bo cv cua CWRU, du 4 lop, khong val",
          cfg["train"]["windows"] == int(((m.role == "cv") & (m.dataset == "cwru")).sum())
          and len(cfg["train"]["windows_per_class"]) == 4 and cfg["val"]["windows"] == 0)
    h = pd.read_csv(out / "history.csv")
    ck = __import__("torch").load(out / "best.pt", map_location="cpu", weights_only=False)
    check("khong val: chay du 2 epoch (khong dung som), best.pt = epoch cuoi", len(h) == 2 and ck["epoch"] == 1)
    p = pd.read_csv(out / "preds_test.csv.gz")
    ds = set(m.set_index("uid").loc[p.uid, "dataset"])
    check("test cheo bo: chi cac bo ngoai CWRU, khong HUST", ds == {"ottawa", "pu"}, str(ds))
    met = json.loads((out / "metrics_test.json").read_text())
    check("metrics: best_val_ma = None, train_sets = [cwru]", met["best_val_ma"] is None and met["train_sets"] == ["cwru"])
    # ban 'chinh thuc' gia (doi config) de kiem tra summarize bo qua va score_hust nhan nhom 1 mo hinh
    dst = runs / "resnet18_cbam1_pre0_bal1_dscwru_rall"
    shutil.copytree(out, dst)
    cfg.update(group="resnet18_cbam1_pre0_bal1_dscwru", epochs=25, samples=20000, trial=False)
    (dst / "config.json").write_text(json.dumps(cfg))


def t_known(tmp: Path) -> None:
    print("4c. cap 1 (--protocol known): vong bi da biet, ban ghi moi")
    import known_split as KS
    import train
    store = fake_store(tmp / "store_known", nw=16)
    m = pd.read_csv(store / "manifest.csv")
    cv = m.role.values == "cv"
    for r in range(5):
        sp = KS.known_split(m, r)
        g = {k: set(m.iloc[v].group) for k, v in sp.items()}
        ok = g["train"] == g["val"] == g["test"] == set(m.loc[cv, "group"])
        hust = set(m.iloc[np.r_[sp["train"], sp["val"], sp["test"]]].role) == {"cv"}
        tr = KS.coverage(m, sp["train"], True)
        ov = KS.overlaps(tr, KS.coverage(m, sp["test"], False)) + KS.overlaps(tr, KS.coverage(m, sp["val"], False)) \
            + KS.overlaps(KS.coverage(m, sp["val"], False), KS.coverage(m, sp["test"], False))
        pu = m.dataset.values == "pu"
        pu_leak = set(m.file.values[sp["test"]][pu[sp["test"]]]) & set(m.file.values[sp["train"]][pu[sp["train"]]])
        check(f"vong {r}: moi vong bi o ca 3 tap, khong HUST, khong doan mau chung, PU test khac lan do train",
              ok and hust and ov == 0 and not pu_leak, f"(ov={ov}, pu_leak={len(pu_leak)})")
    parts = KS.known_parts(m)
    check("moi cua so cv thuoc dung 1 phan hoac bi bo lam khoang dem", set(parts[cv]) <= {-1, 0, 1, 2, 3, 4} and (parts[~cv] == -1).all())
    old = KS.GAP
    KS.GAP = 0
    sp = KS.known_split(m, 1)                      # vong 1: train co khoi 0 sat khoi test 1
    tr0 = KS.coverage(m, sp["train"], True)
    ov0 = KS.overlaps(tr0, KS.coverage(m, sp["test"], False)) + KS.overlaps(tr0, KS.coverage(m, sp["val"], False))
    KS.GAP = old
    check("kiem tra chong lap phat hien duoc khi bo khoang dem (GAP=0)", ov0 > 0, f"({ov0})")
    out = train.main(["--store", str(store), "--out", str(tmp / "runs_known"), "--backbone", "resnet18", "--pretrained", "off",
                      "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
                      "--val-snr", "clean", "--test-snr", "clean", "--round", "1", "--epochs", "1", "--protocol", "known"])
    cfg = json.loads((out / "config.json").read_text())
    check("ten lan chay _known, config protocol=known", out.name == "resnet18_cbam1_pre0_bal1_known_r1_thu" and cfg["protocol"] == "known", out.name)
    p = pd.read_csv(out / "preds_test.csv.gz")
    check("preds cap 1 = dung cac cua so phan test", set(p.uid) == set(m.uid.values[KS.known_split(m, 1)["test"]]))
    import summarize as S
    dst = tmp / "runs_known" / "resnet18_cbam1_pre1_bal1_known_r1"
    shutil.copytree(out, dst)
    c2 = dict(cfg, epochs=25, samples=20000, group="resnet18_cbam1_pre1_bal1_known", trial=False)
    (dst / "config.json").write_text(json.dumps(c2))
    check("summarize bo qua cap 1", "resnet18_cbam1_pre1_bal1_known" not in S.load_runs(tmp / "runs_known"))
    import baseline_dac_trung as B
    res = B.main(["--store", str(store), "--rounds", "1", "--out", str(tmp / "bl"), "--epochs", "2", "--protocol", "known"])
    check("baseline dac trung chay duoc, du 4 bien the", len(res["mean"]) == 4 and all(0 <= v["acc"] <= 1 for v in res["mean"].values()))
    a = train.get_args(["--store", "x", "--round", "0"])
    check("lenh v4.1 cu khong doi ten", train.run_name(a) == "resnet18_cbam1_pre1_bal1_r0")


def t_select(runs: Path) -> None:
    print("5. summarize.py: quy tac chon ghi truoc")
    import summarize as S
    R = lambda b, main, low, ball, params: {"backbone": b, "main": main, "low": low, "ball": ball, "params": params}
    w, _ = S.select([R("a", .80, .5, .3, 10), R("b", .78, .9, .9, 1)])
    check("chenh >= 0.01 thi chon theo chi so chinh", w["backbone"] == "a")
    w, _ = S.select([R("a", .800, .50, .3, 10), R("b", .795, .60, .1, 20)])
    check("hoa -> pha theo 0/-5/-10 dB", w["backbone"] == "b")
    w, _ = S.select([R("a", .800, .600, .30, 10), R("b", .795, .605, .50, 20)])
    check("hoa ca 0/-5/-10 dB -> pha theo recall ball", w["backbone"] == "b")
    w, _ = S.select([R("a", .800, .600, .500, 10), R("b", .795, .605, .505, 5)])
    check("hoa het -> it tham so hon", w["backbone"] == "b")
    # du lieu gia: chep nhom resnet18 thanh 2 nhom khac (diem thap hon) de chay ca quy trinh
    for r in range(5):
        src = runs / f"resnet18_cbam1_pre0_bal1_r{r}_thu"
        dst = runs / f"resnet18_cbam1_pre1_bal1_r{r}"
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("last.pt"))
        cfg = json.loads((dst / "config.json").read_text()); cfg.update(group="resnet18_cbam1_pre1_bal1", pretrained=True, epochs=25, samples=20000)
        (dst / "config.json").write_text(json.dumps(cfg))
        met = json.loads((dst / "metrics_test.json").read_text()); met["macro_f1_mean_snr"] = 0.9
        (dst / "metrics_test.json").write_text(json.dumps(met))
        for b in ("efficientnet_b0", "convnext_tiny"):
            d = runs / f"{b}_cbam1_pre1_bal1_r{r}"
            shutil.copytree(src, d, ignore=shutil.ignore_patterns("last.pt"))
            cfg = json.loads((d / "config.json").read_text()); cfg.update(backbone=b, group=f"{b}_cbam1_pre1_bal1", epochs=25, samples=20000)
            (d / "config.json").write_text(json.dumps(cfg))
            met = json.loads((d / "metrics_test.json").read_text()); met["macro_f1_mean_snr"] = 0.5
            (d / "metrics_test.json").write_text(json.dumps(met))
    sys.argv = ["summarize.py", "--runs", str(runs)]
    S.main()
    sel = json.loads((runs / "selection.json").read_text())
    check("selection.json: resnet18 thang", sel["winner_backbone"] == "resnet18")
    check("lan chay thu (_thu) khong duoc tinh", all(c["group"] != "resnet18_cbam1_pre0_bal1_thu" for c in sel["candidates"])
          and "resnet18_cbam1_pre0_bal1_thu" not in S.load_runs(runs))
    check("summarize bo qua lan chay _rall", "resnet18_cbam1_pre0_bal1_dscwru" not in S.load_runs(runs))
    try:
        S.main(); again = True
    except SystemExit:
        again = False
    check("khong chon lai khi selection.json da co", not again)


def t_hust(runs: Path, store: Path) -> None:
    print("6. score_hust.py: khoa 1 lan")
    import score_hust as H
    base = ["--store", str(store), "--runs", str(runs), "--workers", "0", "--snr", "clean,-5"]
    for args, name in ((base, "thieu --i-confirm-final-hust"),):
        try:
            H.main(args); ran = True
        except SystemExit:
            ran = False
        check(f"tu choi khi {name}", not ran)
    try:
        H.main(base + ["--i-confirm-final-hust", "--groups", "resnet18_cbam1_pre0_bal1_dscwru"]); ran = True
    except SystemExit:
        ran = False
    check("tu choi khi --groups thieu nhom thang", not ran and not (runs / H.LOCK).exists())
    H.main(base + ["--i-confirm-final-hust", "--groups", "resnet18_cbam1_pre1_bal1,resnet18_cbam1_pre0_bal1_dscwru"])
    check("cham HUST ca nhom 1 mo hinh _rall (moc 6.2)", (runs / "hust" / "resnet18_cbam1_pre0_bal1_dscwru" / "metrics_hust.json").is_file())
    check("da ghi lock + ket qua HUST", (runs / H.LOCK).is_file() and (runs / "hust" / "resnet18_cbam1_pre1_bal1" / "metrics_hust.json").is_file())
    p = pd.read_csv(runs / "hust" / "resnet18_cbam1_pre1_bal1" / "preds_hust.csv.gz")
    check("chi cham hust_test (6207), khong cham hust_adapt", set(p.group.str[5:9]) == {"6207"})
    try:
        H.main(base + ["--i-confirm-final-hust"]); ran = True
    except SystemExit:
        ran = False
    check("lan thu 2 bi tu choi", not ran)


def t_hybrid(tmp: Path, store: Path, runs0: Path) -> None:
    print("7. v4.2: dac trung torch, mo hinh hybrid, cham nhieu trang, chon v4.2, cham HUST mo hinh cuoi")
    import evaluate as E
    import score_hust as H
    import summarize as S
    import train
    from dac_trung_torch import N_FEAT, PhysFeatures, numpy_reference
    from dataset import Store, TrainSet
    rng = np.random.default_rng(5)
    t = np.arange(C.WIN) / C.FS
    w = rng.standard_normal((8, C.WIN)) * 0.5 + np.sin(2 * np.pi * 160 * t) * (1 + np.sin(2 * np.pi * 107 * t))
    rpm = np.array([1797, 1500, 900, 2190, np.nan, 1350, 1450, 1772.0])
    ref = numpy_reference(w, rpm)
    got = PhysFeatures()(torch.tensor(w, dtype=torch.float32), torch.tensor(rpm)).numpy()
    check("53 dac trung torch == ban numpy cua baseline", ref.shape == got.shape == (8, N_FEAT) and np.abs(ref - got).max() < 1e-4,
          f"(sai khac lon nhat {np.abs(ref - got).max():.1e})")
    z = (w - w.mean(1, keepdims=True)) / w.std(1, keepdims=True)
    gz = PhysFeatures()(torch.tensor(z, dtype=torch.float32), torch.tensor(rpm)).numpy()
    check("dac trung khong doi khi z-score cua so", np.abs(gz - got).max() < 1e-4)
    for b in ("resnet18", "efficientnet_b0", "convnext_tiny"):
        mh = build_model(b, True, pretrained=False, hybrid=True).eval()
        img, x1 = torch.rand(2, 3, 224, 224), torch.tensor(z[:2], dtype=torch.float32)
        with torch.no_grad():
            out = mh(img, x1, torch.tensor([1500.0, 1800.0]))
        nid = {id(p) for p in mh.new_parameters()}
        check(f"{b} hybrid: dau ra [2,4], nhanh dac trung la tham so moi", out.shape == (2, 4)
              and all(id(p) in nid for p in mh.feat_branch.parameters()) and "feat_mu" in mh.state_dict())
        try:
            mh(img); err = False
        except ValueError:
            err = True
        check(f"{b} hybrid: thieu cua so 1D thi bao loi", err)
    m41 = build_model("resnet18", True, pretrained=False)
    check("hybrid=False: mo hinh giong v4.1 (khong co khoa dac trung, fc 512->4)",
          not any(k.startswith(("feat_", "phys.")) for k in m41.state_dict()) and m41.fc.in_features == 512 and not m41.hybrid)
    st = Store(str(store))
    a, bset = TrainSet(st, seed=1), TrainSet(st, seed=1, return_scale=True)
    same, scales = True, []
    for i in range(0, len(st.m), 7):
        xa, ya, ia = a[i]; xb, yb, ib, sc = bset[i]
        same &= np.array_equal(xa, xb) and ya == yb and ia == ib
        scales.append(float(sc))
    check("TrainSet return_scale: cua so y het v4.1, he so trong [0.9, 1.1], co ca 1.0 va khac 1.0",
          same and min(scales) >= 0.9 - 1e-6 and max(scales) <= 1.1 + 1e-6 and 1.0 in scales and any(s != 1.0 for s in scales))

    runs = tmp / "runs_v42"
    shutil.copytree(runs0, runs, ignore=shutil.ignore_patterns("hust", "HUST_DA_CHAM.lock", "last.pt"))
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--epochs", "1", "--hybrid", "on"]
    out = train.main(common + ["--round", "0"])
    cfg = json.loads((out / "config.json").read_text())
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)["model"]
    met = json.loads((out / "metrics_test.json").read_text())
    check("train --hybrid on: ten _hyb1, config hybrid, chuan hoa dac trung trong best.pt, bao do lon 2 nhanh",
          out.name == "resnet18_cbam1_pre0_bal1_hyb1_r0_thu" and cfg["hybrid"] is True
          and float(ck["feat_sd"].min()) > 0 and float(ck["feat_mu"].abs().sum()) > 0 and set(met["branch_weight_norms"]) == {"anh", "dac_trung"},
          out.name)
    a0 = train.get_args(["--store", "x", "--round", "3", "--backbone", "convnext_tiny", "--hybrid", "on"])
    check("ten nhom chinh thuc v4.2", train.run_name(a0) == "convnext_tiny_cbam1_pre1_bal1_hyb1_r3")
    off = [out / "preds_test.csv.gz", out / "metrics_test.json"]
    sha0 = [hashlib.sha256(f.read_bytes()).hexdigest() for f in off]
    mw = E.main(["--store", str(store), "--run", str(out), "--noise", "white", "--snr", "clean,0,-5", "--workers", "0"])
    check("evaluate --noise white: ghi file _white, KHONG doi file chinh thuc",
          (out / "preds_test_white.csv.gz").is_file() and (out / "metrics_test_white.json").is_file()
          and [hashlib.sha256(f.read_bytes()).hexdigest() for f in off] == sha0)
    check("nhieu trang: muc clean trung voi lan cham chinh thuc", mw["kiem_tra_clean"]["ok"], str(mw["kiem_tra_clean"]))
    pw = pd.read_csv(out / "preds_test_white.csv.gz", dtype={"snr": str})
    pe = pd.read_csv(out / "preds_test.csv.gz", dtype={"snr": str})
    check("nhieu trang khac nhieu moi truong o -5 dB",
          not np.allclose(pw[pw.snr == "-5"].p_normal.values, pe[pe.snr == "-5"].p_normal.values))
    w41 = runs / "resnet18_cbam1_pre1_bal1_r0"
    mw41 = E.main(["--store", str(store), "--run", str(w41), "--noise", "white", "--snr", "clean,-5", "--workers", "0"])
    check("cham nhieu trang mo hinh v4.1: clean trung file chinh thuc", mw41["kiem_tra_clean"]["ok"])
    import chi_so_phu as CS
    r = CS.main(["--runs", str(runs), "--noise", "white", "--groups", "resnet18_cbam1_pre1_bal1"])
    check("chi_so_phu --noise white: co cot kieu v3, ghi file _white",
          "v3_gop" in r["resnet18_cbam1_pre1_bal1"]["mean"] and (runs / "chi_so_phu_white.md").is_file())
    # nhom hybrid 'chinh thuc' gia: convnext cao nhat (0.95) -> thang v4.2 va hon v4.1 (resnet18 0.9) >= 0.01
    for gname, score in (("resnet18", .85), ("efficientnet_b0", .80), ("convnext_tiny", .95)):
        for rr in range(5):
            d = runs / f"{gname}_cbam1_pre1_bal1_hyb1_r{rr}"
            shutil.copytree(out, d, ignore=shutil.ignore_patterns("last.pt"))
            c = dict(cfg, group=f"{gname}_cbam1_pre1_bal1_hyb1", round=rr, epochs=25, samples=20000, trial=False)
            (d / "config.json").write_text(json.dumps(c))
            mm = json.loads((d / "metrics_test.json").read_text()); mm["macro_f1_mean_snr"] = score
            (d / "metrics_test.json").write_text(json.dumps(mm))
    try:
        H.main(["--store", str(store), "--runs", str(runs), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust"]); ran = True
    except SystemExit:
        ran = False
    check("score_hust tu choi khi co lan chay hybrid ma chua co selection_v42.json", not ran and not (runs / H.LOCK).exists())
    sys.argv = ["summarize.py", "--runs", str(runs), "--v42"]
    S.main()
    s42 = json.loads((runs / "selection_v42.json").read_text())
    check("selection_v42: convnext hybrid thang, mo hinh cuoi = convnext hybrid (hon v4.1 >= 0.01), selection.json giu nguyen",
          s42["winner_v42_backbone"] == "resnet18" and s42["winner_v42_group"] == "convnext_tiny_cbam1_pre1_bal1_hyb1"
          and s42["final_group"] == "convnext_tiny_cbam1_pre1_bal1_hyb1"
          and json.loads((runs / "selection.json").read_text())["winner_backbone"] == "resnet18", s42["final_group"])
    check("bang hybrid so voi chi CWT co du 3 backbone", set(s42["hybrid_vs_cwt"]) == {"resnet18", "efficientnet_b0", "convnext_tiny"})
    try:
        S.main(); again = True
    except SystemExit:
        again = False
    check("khong chon lai v4.2", not again)
    H.main(["--store", str(store), "--runs", str(runs), "--workers", "0", "--snr", "clean,-5", "--i-confirm-final-hust"])
    check("score_hust cham mo hinh cuoi v4.2 (hybrid)", (runs / "hust" / "convnext_tiny_cbam1_pre1_bal1_hyb1" / "metrics_hust.json").is_file())


def t_v5(tmp: Path, store: Path) -> None:
    print("8. v5 (--recipe v5): SpecAugment, train, sampler khong can bang, quyet dinh v5, cham HUST ca 3 model")
    import score_hust as H
    import summarize as S
    import train
    g = lambda s_: torch.Generator().manual_seed(s_)
    img = torch.rand(64, 3, 224, 224)
    check("SpecAugment p=0: anh giu nguyen", torch.equal(engine.spec_augment(img, g(1), p=0.0), img))
    a1, a2 = engine.spec_augment(img, g(1)), engine.spec_augment(img, g(1))
    ch = (a1 != img).any(1)                                    # [B,H,W] diem bi che
    rows_hit = ch.all(2).sum(1).float()                        # so hang (tan so) bi che het chieu thoi gian
    cols_hit = ch.all(1).sum(1).float()                        # so cot (thoi gian) bi che het chieu tan so
    n_on = int(ch.flatten(1).any(1).sum())
    check("SpecAugment: tat dinh theo seed, ~50% anh bi che, moi dai <= 10% kich thuoc",
          torch.equal(a1, a2) and 15 <= n_on <= 49 and rows_hit.max() <= 23 and cols_hit.max() <= 23,
          f"({n_on}/64 anh, dai tan so max {int(rows_hit.max())}, dai thoi gian max {int(cols_hit.max())} / 224)")
    k = int(ch.flatten(1).any(1).nonzero()[0])
    check("SpecAugment: lap bang trung binh anh, 3 kenh nhu nhau",
          torch.allclose(a1[k][:, ch[k]], img[k].mean().expand(3, int(ch[k].sum()))) and torch.equal((a1[k] != img[k]).any(0), ch[k]))
    a0 = train.get_args(["--store", "x", "--round", "0", "--backbone", "efficientnet_b0", "--hybrid", "on", "--recipe", "v5"])
    check("ten nhom chinh thuc v5", train.run_name(a0) == "efficientnet_b0_cbam1_pre1_bal1_hyb1_v5_r0", train.run_name(a0))
    check("mac dinh van la v4.2 (khong co _v5)", train.get_args(["--store", "x", "--round", "0"]).recipe == "v42")
    ix = train._IndexSampler(np.arange(100, 150), 40, g(3), mode="v5")
    got = list(ix)
    check("--balance off + v5: rut khong hoan lai, tra (dong, epoch, lan rut)", len({r for r, _, _ in got}) == 40 and got[5][2] == 5)

    runs = tmp / "runs_v42"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--epochs", "2", "--hybrid", "on", "--recipe", "v5"]
    out = train.main(common + ["--round", "0"])
    cfg = json.loads((out / "config.json").read_text())
    h = pd.read_csv(out / "history.csv")
    check("train --recipe v5: ten _hyb1_v5, config ghi recipe, nhieu val, thong ke lap mau",
          out.name == "resnet18_cbam1_pre0_bal1_hyb1_v5_r0_thu" and cfg["recipe"] == "v5" and cfg["val_noise"] == "colored"
          and cfg["repeat_stats_epoch0"]["draws"] == 48 and len(h) == 2 and (out / "preds_test.csv.gz").is_file(), out.name)
    out_b = train.main(common + ["--round", "1", "--balance", "off", "--epochs", "1"])
    check("train --recipe v5 --balance off chay duoc", (out_b / "metrics_test.json").is_file())
    # cham test cua lan chay v5 dung nhieu moi truong y nhu v4.2 (cung ham, cung seed)
    p5 = pd.read_csv(out / "preds_test.csv.gz", dtype={"snr": str})
    check("test v5: cung cua so va cung muc SNR nhu v4.2", set(p5.snr) == {"clean", "-5"})

    for case, scores in (("nhan", (.87, .82, .95)), ("giu", (.85, .81, .95))):
        rd = tmp / f"runs_v5_{case}"
        # khong chep file .pt (tiet kiem o dia): chi nhom v5 (chep tu `out` ben duoi) can best.pt de cham HUST
        shutil.copytree(runs, rd, ignore=shutil.ignore_patterns("hust", "HUST_DA_CHAM.lock", "*.pt"))
        for gname, sc in zip(("resnet18", "efficientnet_b0", "convnext_tiny"), scores):
            for rr in range(5):
                d = rd / f"{gname}_cbam1_pre1_bal1_hyb1_v5_r{rr}"
                shutil.copytree(out, d, ignore=shutil.ignore_patterns("last.pt"))
                c = dict(cfg, group=f"{gname}_cbam1_pre1_bal1_hyb1_v5", round=rr, epochs=25, samples=20000, trial=False)
                (d / "config.json").write_text(json.dumps(c))
                mm = json.loads((d / "metrics_test.json").read_text()); mm["macro_f1_mean_snr"] = sc
                (d / "metrics_test.json").write_text(json.dumps(mm))
        g5 = [f"{b}_cbam1_pre1_bal1_hyb1_v5" for b in ("resnet18", "efficientnet_b0", "convnext_tiny")]
        try:
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g5)]); ran = True
        except SystemExit:
            ran = False
        check(f"[{case}] score_hust tu choi khi co lan chay v5 ma chua co selection_v5.json", not ran and not (rd / H.LOCK).exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v5", "--preview"]
        S.main()
        check(f"[{case}] --v5 --preview khong ghi file", not (rd / "selection_v5.json").exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v5"]
        S.main()
        s5 = json.loads((rd / "selection_v5.json").read_text())
        if case == "nhan":     # TB v4.2 = (.85+.80+.95)/3 = .8667; v5 = .88 >= .8767 -> nhan
            check("[nhan] TB v5 .88 >= v4.2 .8667 + .01 -> NHAN v5 cho ca 3 model",
                  s5["adopt_v5"] and s5["final_groups"] == g5 and s5["final_group"] == g5[2], str(s5["trail"][0]))
            try:
                S.main(); again = True
            except SystemExit:
                again = False
            check("[nhan] khong quyet dinh lai v5", not again)
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g5)])
            check("[nhan] score_hust cham ca 3 model v5 trong 1 lenh",
                  all((rd / "hust" / gg / "metrics_hust.json").is_file() for gg in g5))
        else:                  # v5 = .87 < .8767 -> giu v4.2
            g42 = [x[:-3] for x in g5]
            check("[giu] TB v5 .87 < .8767 -> GIU v4.2 cho ca 3 model",
                  not s5["adopt_v5"] and s5["final_groups"] == g42 and s5["final_group"] == g42[2], str(s5["trail"][0]))
            try:
                H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                        "--groups", ",".join(g5[:2])]); ran = True
            except SystemExit:
                ran = False
            check("[giu] score_hust doi phai co nhom cuoi (convnext v4.2)", not ran)


def t_v6(tmp: Path, store: Path) -> None:
    print("9. v6 (--recipe v6): log-loss can bang, EMA, tat can bang, 2 checkpoint, quyet dinh v6, cham HUST")
    import evaluate as E
    import score_hust as H
    import summarize as S
    import train
    import chi_so_cong_bang as CB
    y = np.array([0, 0, 1])
    pr = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0], [0.5, 0.5, 0, 0]])
    check("log-loss can bang: moi lop co mat trong so bang nhau", abs(engine.balanced_nll(y, pr) - np.log(2) / 2) < 1e-6,
          f"({engine.balanced_nll(y, pr):.4f} vs {np.log(2) / 2:.4f}, khong can bang {np.log(2) / 3:.4f})")
    net = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    ema = engine.Ema(net, 0.999)
    w0 = net[0].weight.detach().clone()
    with torch.no_grad():
        net[0].weight.add_(1.0)
    net.train(); net(torch.randn(4, 3))                       # num_batches_tracked = 1 (buffer so nguyen)
    ema.update(net)
    d = min(0.999, 2 / 11)
    check("EMA: w = d*w_cu + (1-d)*w_moi, d hieu dung = min(0.999, (1+n)/(10+n)); buffer nguyen chep thang",
          torch.allclose(ema.model[0].weight, d * w0 + (1 - d) * (w0 + 1)) and int(ema.model[1].num_batches_tracked) == 1
          and not any(p_.requires_grad for p_ in ema.model.parameters()))
    sd = ema.state_dict(); e2 = engine.Ema(net); e2.load_state_dict(sd)
    check("EMA: luu / nap lai (chay tiep tu last.pt)", e2.n == 1 and torch.equal(e2.model[0].weight, ema.model[0].weight))

    a6 = train.get_args(["--store", "x", "--round", "2", "--backbone", "convnext_tiny", "--hybrid", "on", "--recipe", "v6", "--seed", "2026"])
    check("--recipe v6 tu tat can bang, ten nhom chinh thuc v6, du lieu/sampler = v5",
          a6.balance == "off" and train.run_name(a6) == "convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r2" and train.base_recipe(a6) == "v5",
          train.run_name(a6))
    a5 = train.get_args(["--store", "x", "--round", "0", "--hybrid", "on", "--recipe", "v5"])
    check("v5 khong doi: van can bang, ten _bal1_hyb1_v5", a5.balance == "on" and train.run_name(a5) == "resnet18_cbam1_pre1_bal1_hyb1_v5_r0")

    runs = tmp / "runs_v6"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--hybrid", "on", "--recipe", "v6", "--seed", "2026"]
    out = train.main(common + ["--round", "0", "--epochs", "2"])
    out = train.main(common + ["--round", "0", "--epochs", "3", "--resume", str(out / "last.pt")])
    cfg = json.loads((out / "config.json").read_text())
    h = pd.read_csv(out / "history.csv")
    met = json.loads((out / "metrics_test.json").read_text())
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    ma_ok = np.allclose(h["val_ma"].values, [-h["val_nll_ema"].values[max(0, k - 2):k + 1].mean() for k in range(len(h))])
    check("train v6: ten, config, history co log-loss EMA, val_ma = -TB truot 3 epoch, chay tiep giu EMA",
          out.name == "resnet18_cbam1_pre0_bal0_hyb1_v6_r0_thu" and cfg["recipe"] == "v6" and cfg["balance"] is False
          and cfg["selection_rule"] == "ema_balanced_nll_ma" and cfg["val_noise"] == "colored" and len(h) == 3 and ma_ok
          and ck["ema"]["n"] == 3 * 3, f"{out.name} | ema n {ck['ema']['n']}")
    b = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    bf = torch.load(out / "best_f1.pt", map_location="cpu", weights_only=False)
    check("2 checkpoint: best.pt (quy tac moi) + best_f1.pt (quy tac cu, chi bao cao)",
          b["rule"] == "ema_balanced_nll_ma" and bf["rule"] == "val_f1_ma" and b["epoch"] == met["best_epoch"]
          and bf["epoch"] == met["quytaccu"]["best_epoch"])
    q = json.loads((out / "metrics_test_quytaccu.json").read_text())
    check("cham test ca 2 checkpoint, file quy tac cu tach rieng", (out / "preds_test_quytaccu.csv.gz").is_file()
          and q["chi_de_bao_cao"] and abs(q["macro_f1_mean_snr"] - met["quytaccu"]["macro_f1_mean_snr"]) < 1e-12)
    mw = E.main(["--store", str(store), "--run", str(out), "--noise", "white", "--snr", "clean", "--workers", "0"])
    check("cham lai best.pt (EMA) cho ket qua clean trung file chinh thuc", mw["kiem_tra_clean"]["ok"], str(mw["kiem_tra_clean"]))

    g5 = [f"{x}_cbam1_pre1_bal1_hyb1_v5" for x in ("resnet18", "efficientnet_b0", "convnext_tiny")]
    g6 = [f"{x}_cbam1_pre1_bal0_hyb1_v6" for x in ("resnet18", "efficientnet_b0", "convnext_tiny")]
    for case, sc6 in (("nhan", (.56, .55, .58)), ("giu", (.55, .52, .56))):
        rd = tmp / f"runs_v6_{case}"
        rd.mkdir()
        (rd / "selection.json").write_text(json.dumps({"winner_group": "x", "candidates": []}))
        (rd / "selection_v5.json").write_text(json.dumps({"adopt_v5": True, "final_groups": g5, "final_group": g5[2], "candidates": []}))
        for groups_, scores, with_pt in ((g5, (.55, .51, .55), False), (g6, sc6, True)):
            for gname, sc in zip(groups_, scores):
                for rr in range(5):
                    dd = rd / f"{gname}_r{rr}"
                    shutil.copytree(out, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt", *([] if with_pt else ["*.pt"])))
                    c = dict(cfg, group=gname, round=rr, epochs=25, samples=20000, trial=False)
                    (dd / "config.json").write_text(json.dumps(c))
                    mm = json.loads((dd / "metrics_test.json").read_text()); mm["macro_f1_mean_snr"] = sc
                    (dd / "metrics_test.json").write_text(json.dumps(mm))
        try:
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g6)]); ran = True
        except SystemExit:
            ran = False
        check(f"[{case}] score_hust tu choi khi co lan chay v6 ma chua co selection_v6.json", not ran and not (rd / H.LOCK).exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v6", "--preview"]
        S.main()
        check(f"[{case}] --v6 --preview khong ghi file", not (rd / "selection_v6.json").exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v6"]
        S.main()
        s6 = json.loads((rd / "selection_v6.json").read_text())
        if case == "nhan":     # moc = (.55+.51+.55)/3 = .5367; v6 = .5633 >= .5467 -> nhan
            check("[nhan] TB v6 .5633 >= moc .5367 + .01 -> NHAN v6 cho ca 3 model, co SHA best.pt",
                  s6["adopt_v6"] and s6["final_groups"] == g6 and s6["final_group"] == g6[2] and abs(s6["threshold"] - (1.61 / 3 + .01)) < 1e-9
                  and all(len(v) == 64 for c in s6["candidates"] if c["group"] in g6 for v in c["best_pt_sha256"].values()), str(s6["trail"][0]))
            try:
                S.main(); again = True
            except SystemExit:
                again = False
            check("[nhan] khong quyet dinh lai v6", not again)
            bp = rd / f"{g6[0]}_r1" / "best.pt"
            keep = bp.read_bytes(); bp.write_bytes(keep + b"0")
            try:
                H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                        "--groups", ",".join(g6)]); ran = True
            except SystemExit:
                ran = False
            bp.write_bytes(keep)
            check("[nhan] score_hust tu choi khi best.pt bi doi sau khi khoa (SHA khac)", not ran and not (rd / H.LOCK).exists())
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g6)])
            check("[nhan] score_hust cham ca 3 model v6 trong 1 lenh", all((rd / "hust" / gg / "metrics_hust.json").is_file() for gg in g6))
            R = CB.main(["--runs", str(rd)])
            check("chi_so_cong_bang tu them 3 nhom v6", set(R["group"]) == set(g5 + g6))
        else:                  # v6 = .5433 < .5467 -> giu v5
            check("[giu] TB v6 .5433 < .5467 -> GIU v5 cho ca 3 model",
                  not s6["adopt_v6"] and s6["final_groups"] == g5, str(s6["trail"][0]))


def _impulses(kind: str, rpm: float, orders, rng, n: int = 2048, fs: int = 12000) -> np.ndarray:
    """Tin hieu gia: chuoi xung cong huong 3.5 kHz lap lai o BPFO / BPFI (dieu bien theo truc) / 2 BSF."""
    t = np.arange(n) / fs
    fr = rpm / 60
    f = {"o": orders[0], "i": orders[1], "b": 2 * orders[2]}[kind] * fr
    x = np.zeros(n)
    for k in range(int(n / fs * f) + 2):
        t0 = (k + rng.uniform(-.01, .01)) / f
        amp = 1 + 0.8 * np.cos(2 * np.pi * fr * t0) if kind == "i" else 1.0
        m = t >= t0
        x[m] += amp * np.exp(-(t[m] - t0) * 800) * np.sin(2 * np.pi * 3500 * (t[m] - t0))
    return x + 0.3 * rng.standard_normal(n)


def t_v7(tmp: Path, store: Path) -> None:
    print("10. v7 (--recipe v7): 14 dac trung tan so loi theo hinh hoc vong bi, quyet dinh v7, cham HUST")
    import evaluate as E
    import score_hust as H
    import summarize as S
    import train
    import chi_so_cong_bang as CB
    import hinh_hoc_vong_bi as G
    from dac_trung_torch import (N_FAULT, N_FEAT, N_FEAT_V7, FaultOrderFeatures, PhysFeatures, PhysFeaturesV7,
                                 fault_numpy_reference)
    o = G.fault_orders(*G.GEOMETRY["cwru_6205"][:4])
    check("hinh hoc CWRU 6205: BPFO/BPFI/BSF = 3.585 / 5.415 / 2.357 (tai lieu CWRU)",
          np.allclose(o[:3], (3.5848, 5.4152, 2.3567), atol=1e-3), str(np.round(o, 4)))
    oo = G.orders_for_rows(["cwru", "pu", "ottawa", "mfpt", "hust", "hust", "x"],
                           ["cwru:B_7", "pu:K001", "ottawa:3", "mfpt:a", "hust:6207_B7", "hust:9999_B", "x:1"])
    check("anh xa dong -> hinh hoc (HUST theo ma vong bi trong group), dong chua co hinh hoc = NaN",
          np.isfinite(oo[:5]).all() and np.isnan(oo[5:]).all() and abs(oo[4, 0] - G.fault_orders(*G.GEOMETRY["hust_6207"][:4])[0]) < 1e-5)

    rng = np.random.default_rng(7)
    of = np.array(o, np.float32)
    W = np.stack([_impulses(k, 1750, of, rng) for k in "oibo"]).astype(np.float32)
    R = np.array([1750, 1750, 1750, 1500], np.float32)
    O = np.tile(of, (4, 1))
    fo = FaultOrderFeatures()
    got = fo(torch.tensor(W), torch.tensor(R), torch.tensor(O)).numpy()
    ref = fault_numpy_reference(W, R, O)
    check("14 dac trung tan so loi: torch == ban numpy viet doc lap", got.shape == (4, N_FAULT) and np.abs(got - ref).max() < 1e-3,
          f"(sai khac lon nhat {np.abs(got - ref).max():.1e})")
    check("xung o BPFO -> dinh 1x BPFO noi, log(BPFO/BPFI) > 0; xung o BPFI -> < 0, dai bien BPFI noi; xung o 2BSF -> log(BSF/BPFO) > 0",
          got[0, 10] > 0 and got[0, 0] > 0.5 and got[1, 10] < 0 and got[1, 3] > 0.5 and got[1, 9] > 0.5 and got[2, 11] > 0 and got[2, 6] > 0.5,
          f"(dom1 {got[:3, 10].round(2)}, dom2 {got[:3, 11].round(2)})")
    check("dai cong huong 3.5 kHz duoc chon (dai 5: 2162-4324 Hz)", (got[:, 12] == 5).all(), str(got[:, 12]))
    g5 = fo(torch.tensor(W * 7.0), torch.tensor(R), torch.tensor(O)).numpy()
    check("khong phu thuoc bien do (x7 -> giong)", np.abs(g5 - got).max() < 1e-3)
    bad = fo(torch.tensor(W[:2]), torch.tensor([0.0, 1750.0]), torch.tensor(np.stack([of, [np.nan] * 4]).astype(np.float32))).numpy()
    check("rpm <= 0 hoac thieu hinh hoc -> 14 cot = 0", (bad == 0).all())
    p7 = PhysFeaturesV7()
    rpm5 = torch.tensor(np.c_[R, O])
    f67 = p7(torch.tensor(W), rpm5)
    check("PhysFeaturesV7: 67 cot, 53 cot dau = dac trung v4.2-v6 y nguyen",
          f67.shape == (4, N_FEAT_V7) and torch.allclose(f67[:, :N_FEAT], PhysFeatures()(torch.tensor(W), torch.tensor(R))))
    try:
        p7(torch.tensor(W), torch.tensor(R)); err = False
    except ValueError:
        err = True
    check("mo hinh v7 dua rpm 1 chieu (thieu tan so loi) -> bao loi", err)

    m7 = build_model("resnet18", True, pretrained=False, hybrid=True, fault=True).eval()
    m6 = build_model("resnet18", True, pretrained=False, hybrid=True).eval()
    check("build_model fault=True: nhanh dac trung 67, fault=False giu 53",
          m7.fault and m7.feat_mu.numel() == 67 and m7.feat_branch[0].in_features == 67 and not m6.fault and m6.feat_mu.numel() == 53)
    try:
        build_model("resnet18", True, pretrained=False, hybrid=False, fault=True); err = False
    except ValueError:
        err = True
    m6b = build_model("resnet18", True, pretrained=False, hybrid=True)
    m6b.load_state_dict(m6.state_dict()); m6b.eval()
    try:
        m7.load_state_dict(m6.state_dict()); err2 = False
    except RuntimeError:
        err2 = True
    check("fault khong co hybrid bi tu choi; best.pt v6 nap duoc vao mo hinh v6, khong nap nham vao v7", err and err2)
    img = torch.rand(4, 3, 224, 224)
    with torch.no_grad():
        y7 = m7(img, torch.tensor(W), rpm5)
        y6 = m6(img, torch.tensor(W), torch.tensor(R))
        y6b = m6b(img, torch.tensor(W), torch.tensor(R))
    check("v7 forward [4,4]; mo hinh v6 cho ket qua y het truoc/sau khi nap lai", y7.shape == (4, 4) and torch.equal(y6, y6b))

    from dataset import Store
    st = Store(str(store))
    t5 = engine.rpm_table(st, fault=True)
    t1 = engine.rpm_table(st)
    cv = np.where(st.m["role"].values == "cv")[0]
    check("rpm_table(fault=True): [N,5], cot 0 = rpm cu, dong cv + HUST deu co tan so loi",
          tuple(t5.shape) == (len(st.m), 5) and torch.equal(t5[:, 0], t1) and torch.isfinite(t5).all())
    st2 = Store(str(store)); st2.m = st2.m.copy(); st2.m.loc[cv[0], "dataset"] = "gian_moi"
    try:
        engine.rpm_table(st2, fault=True, need=cv); err = False
    except SystemExit:
        err = True
    engine.rpm_table(st2, fault=True, need=cv[1:])
    check("dong can dung ma chua co hinh hoc -> dung (khong doan); dong khong dung thi khong sao", err)
    sc = torch.tensor([1.1, 0.9])
    s5 = engine.scale_rpm(t5[:2], sc)
    check("co gian thoi gian chi nhan cot rpm, bac loi giu nguyen; ban 1 chieu = rpm x he so",
          torch.allclose(s5[:, 0], t5[:2, 0] * sc) and torch.equal(s5[:, 1:], t5[:2, 1:]) and torch.equal(engine.scale_rpm(t1[:2], sc), t1[:2] * sc))

    a7 = train.get_args(["--store", "x", "--round", "4", "--backbone", "efficientnet_b0", "--hybrid", "on", "--recipe", "v7", "--seed", "2026"])
    check("--recipe v7: tat can bang, ten _bal0_hyb1_v7, du lieu = v5, EMA nhu v6, co dac trung loi",
          a7.balance == "off" and train.run_name(a7) == "efficientnet_b0_cbam1_pre1_bal0_hyb1_v7_r4" and train.base_recipe(a7) == "v5"
          and train.uses_ema(a7) and train.uses_fault(a7), train.run_name(a7))
    a6 = train.get_args(["--store", "x", "--round", "4", "--hybrid", "on", "--recipe", "v6"])
    check("v6 khong doi: khong co dac trung loi, ten _v6", not train.uses_fault(a6) and train.run_name(a6).endswith("_hyb1_v6_r4"))
    try:
        train.get_args(["--store", "x", "--round", "0", "--recipe", "v7"]); err = False
    except SystemExit:
        err = True
    check("--recipe v7 khong co --hybrid on -> tu choi", err)

    runs = tmp / "runs_v7"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "32", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--hybrid", "on", "--recipe", "v7", "--seed", "2026"]
    out = train.main(common + ["--round", "1", "--epochs", "2"])
    cfg = json.loads((out / "config.json").read_text())
    b = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    met = json.loads((out / "metrics_test.json").read_text())
    check("train v7: ten, config fault_feats, chuan hoa 67 dac trung trong best.pt (EMA), 2 checkpoint, cham test",
          out.name == "resnet18_cbam1_pre0_bal0_hyb1_v7_r1_thu" and cfg["fault_feats"] and cfg["recipe"] == "v7"
          and cfg["selection_rule"] == "ema_balanced_nll_ma" and b["model"]["feat_mu"].numel() == 67
          and float(b["model"]["feat_sd"][N_FEAT:].min()) > 0 and (out / "best_f1.pt").is_file() and "quytaccu" in met, out.name)
    mw = E.main(["--store", str(store), "--run", str(out), "--noise", "white", "--snr", "clean", "--workers", "0"])
    check("cham lai best.pt v7 (evaluate.py tu dung bang [N,5]): clean trung file chinh thuc", mw["kiem_tra_clean"]["ok"], str(mw["kiem_tra_clean"]))

    out6 = train.main([*common[:-4], "--recipe", "v6", "--seed", "2026", "--round", "1", "--epochs", "1"])
    g6 = [f"{x}_cbam1_pre1_bal0_hyb1_v6" for x in ("resnet18", "efficientnet_b0", "convnext_tiny")]
    g7 = [f"{x}_cbam1_pre1_bal0_hyb1_v7" for x in ("resnet18", "efficientnet_b0", "convnext_tiny")]
    for case, sc7 in (("nhan", (.58, .575, .565)), ("giu", (.565, .56, .56))):     # TB .5733 >= .5686 ; .5617 < .5686
        rd = tmp / f"runs_v7_{case}"
        rd.mkdir()
        (rd / "selection.json").write_text(json.dumps({"winner_group": "x", "candidates": []}))
        (rd / "selection_v6.json").write_text(json.dumps({"adopt_v6": True, "final_groups": g6, "final_group": g6[0], "candidates": []}))
        for src, groups_, scores in ((out6, g6, (.5604, .5582, .5571)), (out, g7, sc7)):
            c0 = json.loads((src / "config.json").read_text())
            for gname, sc in zip(groups_, scores):
                for rr in range(5):
                    dd = rd / f"{gname}_r{rr}"
                    shutil.copytree(src, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt"))
                    (dd / "config.json").write_text(json.dumps(dict(c0, group=gname, round=rr, epochs=25, samples=20000, trial=False)))
                    mm = json.loads((dd / "metrics_test.json").read_text()); mm["macro_f1_mean_snr"] = sc
                    (dd / "metrics_test.json").write_text(json.dumps(mm))
        try:
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g7)]); ran = True
        except SystemExit:
            ran = False
        check(f"[{case}] score_hust tu choi khi co lan chay v7 ma chua co selection_v7.json", not ran and not (rd / H.LOCK).exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v7", "--preview"]
        S.main()
        check(f"[{case}] --v7 --preview khong ghi file", not (rd / "selection_v7.json").exists())
        sys.argv = ["summarize.py", "--runs", str(rd), "--v7"]
        S.main()
        s7 = json.loads((rd / "selection_v7.json").read_text())
        mb = (.5604 + .5582 + .5571) / 3
        thr_ok = abs(s7["threshold"] - (mb + .01)) < 1e-9
        adopt_exp = np.mean(sc7) >= mb + .01 - 1e-12
        check(f"[{case}] nguong = moc v6 {mb:.4f} + .01; TB v7 {np.mean(sc7):.4f} -> {'NHAN' if adopt_exp else 'GIU v6'} dung quy tac",
              thr_ok and s7["adopt_v7"] == adopt_exp and s7["final_groups"] == (g7 if adopt_exp else g6)
              and all(k in s7["v7_vs_base"]["resnet18"] for k in ("inner_to_outer_v7", "ball_m10_v7")), str(s7["trail"][0]))
        if case == "giu":
            try:
                S.main(); again = True
            except SystemExit:
                again = False
            check("[giu] khong quyet dinh lai v7", not again)
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--groups", ",".join(g6 + g7)])
            check("[giu] score_hust cham 3 model v6 (bo dung tiep) + 3 model v7 (doi chung, bang [N,5]) trong 1 lenh",
                  all((rd / "hust" / gg / "metrics_hust.json").is_file() for gg in g6 + g7))
            R = CB.main(["--runs", str(rd)])
            check("chi_so_cong_bang tu them nhom v6 va v7", set(g6 + g7) <= set(R["group"]))


def t_ban_ghi(tmp: Path) -> None:
    """chi_so_ban_ghi.py: gop 22 cua so thanh 1 ban ghi, bo ban ghi thieu, trung binh deu bo, moc 75%."""
    print("\n[chi_so_ban_ghi] chi so theo ban ghi (moc 75%)")
    import chi_so_ban_ghi as BG
    rd = tmp / "runs_ban_ghi"

    def preds(snrs) -> pd.DataFrame:
        rows = []

        def add(s, ds, f, lab, k, p):
            rows.append({"uid": f"{ds}/{f}/{k:05d}", "row": len(rows), "dataset": ds, "group": f"{ds}:{f}", "label_id": lab,
                         "snr": s, "p_normal": p[0], "p_outer": p[1], "p_inner": p[2], "p_ball": p[3], "pred": int(np.argmax(p))})
        for s in snrs:
            for k in range(50):        # cwru normal: ban ghi 0 dung (12/22 cua so sai), ban ghi 1 sai, k 44..49 bi bo
                p = (.45, .55, 0., 0.) if k < 12 else (.9, .1, 0., 0.) if k < 22 else (.1, .9, 0., 0.)
                add(s, "cwru", "A", 0, k, p)
            for k in range(44):        # pu outer: ban ghi 0 thieu k = 5 -> bi bo; ban ghi 1 dung (sai o -5 dB)
                if k != 5:
                    add(s, "pu", "B", 1, k, (1., 0., 0., 0.) if s == "-5" else (0., 1., 0., 0.))
        return pd.DataFrame(rows)

    snrs = ["clean", "10", "5", "0", "-5"]
    d = preds(snrs)
    rec = BG.records(d)
    one = rec[rec.snr == "clean"].sort_values(["file", "j"])
    check("ban ghi: 3 ban ghi moi muc SNR (cwru 2, pu 1)", len(one) == 3 and (rec.groupby("snr").size() == 3).all())
    a0 = one[(one.file == "cwru/A") & (one.j == 0)].iloc[0]
    check("ban ghi: tong log-xac suat -> dung du 12/22 cua so doan sai", a0.pred == 0 and
          (d[(d.snr == "clean") & d.uid.str.startswith("cwru/A/000")].pred.values[:22] == 1).sum() == 12)
    check("ban ghi: bo phan le cuoi file va ban ghi thieu cua so", set(one.j[one.file == "cwru/A"]) == {0, 1}
          and set(one.j[one.file == "pu/B"]) == {1})
    t, c = BG.run_tables(d)
    tc = t[t.snr != "-5"]
    check("ban ghi: accuracy deu bo = (0.5 + 1.0) / 2, gop = 2/3; -5 dB = 0.25",
          np.allclose(tc.acc_deu, .75) and np.allclose(tc.acc_gop, 2 / 3) and (t.n_bo == 2).all()
          and np.isclose(t[t.snr == "-5"].acc_deu.iloc[0], .25), f"{t.acc_deu.tolist()}")
    for g, nr in (("resnet18_cbam1_pre1_bal0_hyb1_v6", 5), ("resnet18_cbam1_pre1_bal0_hyb1_v7", 4)):
        for r in range(nr):
            run = rd / f"{g}_r{r}"; run.mkdir(parents=True)
            (run / "config.json").write_text(json.dumps({"epochs": 25, "samples": 20000, "round": r}), encoding="utf-8")
            d.to_csv(run / "preds_test.csv.gz", index=False)
    R, S = BG.main(["--runs", str(rd)])
    S = S.set_index("group")
    check("ban ghi: tu tim nhom v6 + v7, ghi md + csv", set(S.index) == {"resnet18_cbam1_pre1_bal0_hyb1_v6", "resnet18_cbam1_pre1_bal0_hyb1_v7"}
          and (rd / "chi_so_ban_ghi.md").is_file() and (rd / "chi_so_ban_ghi.csv").is_file())
    s6, s7 = S.loc["resnet18_cbam1_pre1_bal0_hyb1_v6"], S.loc["resnet18_cbam1_pre1_bal0_hyb1_v7"]
    check("ban ghi: chi so chinh chi tinh sach..0 dB (bo -5 dB), 0.75 -> DAT", abs(s6.chinh_tb - .75) < 1e-12 and s6.dat_moc)
    check("ban ghi: nhom chua du 5 vong khong duoc tinh la dat", s7.n_vong == 4 and not s7.dat_moc)
    try:
        BG.main(["--runs", str(rd), "--noise", "white"]); ran = True
    except SystemExit:
        ran = False
    check("ban ghi: --noise white tu choi khi chua co preds_test_white.csv.gz", not ran)


def t_p3(tmp: Path) -> None:
    """Pilot P3: dac trung pho bao theo bac loi, tao lai cua so test, chon bien the tren val, chot truoc, gop 1:1, quy tac."""
    print("\n[p3] pilot P3 (pho bao chuan hoa theo bac loi + gop voi v6)")
    import chi_so_ban_ghi as BG
    import p3_dac_trung as P
    import p3_pilot as PP
    from dataset import EvalSet, Store, round_split
    from hinh_hoc_vong_bi import orders_for_rows
    o = orders_for_rows(["cwru"], ["cwru:x"])[0]
    fr = 1797 / 60
    rng = np.random.default_rng(0)

    def sig(fault):
        t = np.arange(C.WIN + 21 * C.HOP) / C.FS
        x = rng.standard_normal(t.size) * 0.5
        if fault is not None:
            f = o[fault] * fr * (2 if fault == 2 else 1)
            imp = np.zeros(t.size); imp[(np.arange(0, t[-1], 1 / f) * C.FS).astype(int)] = 1
            ring = np.exp(-np.arange(60) / 8) * np.sin(2 * np.pi * 3500 * np.arange(60) / C.FS)
            x += 4 * np.convolve(imp, ring)[:t.size]
        return np.stack([x[k * C.HOP:k * C.HOP + C.WIN] for k in range(22)])
    F = np.concatenate([P.features_for_records(lambda i, W=sig(f): W, np.array([fr]), o[None]) for f in (None, 0, 1, 2)])
    check("p3: 57 dac trung, huu han", F.shape == (4, 57) == (4, len(P.FEATURE_NAMES)) and np.isfinite(F).all())
    i = P.FEATURE_NAMES.index("bsao_luoc_bpfo")
    L = F[1:, i:i + 3]
    check("p3: loi gia lap outer/inner/ball -> luoc dung bac troi >= 6 dB so voi bac khac",
          all(L[k, k] >= np.delete(L[k], k).max() + 6 for k in range(3)), f"{np.round(L, 1).tolist()}")
    bsi = P.FEATURE_NAMES.index("b_sao")
    check("p3: dai B* chua song mang 3,5 kHz", set(F[1:, bsi].astype(int)) <= {5, 6}, f"{F[1:, bsi]}")
    check("p3: luat vat ly normal/outer/inner/ball", P.rule_predict(F).tolist() == [0, 1, 2, 3])
    lv = np.log(rng.dirichlet(np.ones(4), (30, 22))).sum(1)
    fz = PP.fuse(lv, np.full((30, 4), np.log(.25)))
    a = lv / 22
    check("p3: gop = log_softmax(TB log p v6) + log p_P3; P3 deu -> giu quyet dinh v6",
          (fz.argmax(1) == lv.argmax(1)).all() and np.allclose(np.exp(a - np.log(np.exp(a).sum(1, keepdims=True))).sum(1), 1)
          and np.allclose(np.exp(fz - np.log(.25)).sum(1), 1))

    store = fake_store(tmp / "store_p3", nw=44)
    st = Store(str(store)); m = st.m
    sp = round_split(m, 0)
    meta, rows = PP.make_records(m, sp["test"])
    seen = []
    orig = P.features_for_records
    P.features_for_records = lambda get, fr_, od: (seen.append(get(0)), np.zeros((len(fr_), P.N_FEAT)))[1]
    try:
        PP.P_SNR = list(C.SNR_LEVELS)
        PP.split_features(st, meta, rows, [("t", 5, "test")], 2026, None)
    finally:
        P.features_for_records = orig
    es = EvalSet(st, rows[0], 5, "env", 42)
    check("p3: cua so test tao lai DUNG cua so CNN da cham (env, seed 42)",
          all(np.allclose(C.zscore(seen[0][k]), es[k][0], atol=1e-5) for k in range(22)))

    g = "resnet18_cbam1_pre1_bal0_hyb1_v6"
    rd = tmp / "runs_p3"
    for r in range(5):
        run = rd / f"{g}_r{r}"; run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"epochs": 25, "samples": 20000, "round": r}), encoding="utf-8")
        te, rows_ = round_split(m, r)["test"], []
        for s in BG.SNR_ORDER:
            for i in te:
                p = rng.dirichlet(np.ones(4) * .5); p[m.label_id[i]] += .05; p /= p.sum()
                rows_.append(dict(uid=m.uid[i], row=i, dataset=m.dataset[i], group=m.group[i], label_id=m.label_id[i], snr=s,
                                  p_normal=p[0], p_outer=p[1], p_inner=p[2], p_ball=p[3], pred=int(p.argmax())))
        pd.DataFrame(rows_).to_csv(run / "preds_test.csv.gz", index=False)
    out = tmp / "p3_out"
    base = ["--store", str(store), "--runs", str(rd), "--out", str(out), "--groups", g, "--steps", "60"]
    res = PP.main(base + ["--expect-v6", "off"])
    reg = json.loads((out / "pre_registration_p3.json").read_text(encoding="utf-8"))
    check("p3: chot truoc (pre_registration) khop bien the dung khi cham test, du 5 vong",
          reg["chon"] == {str(r): x["chon"] for r, x in res["vong"].items()} and len(reg["chon"]) == 5
          and (out / "p3_ket_qua.md").is_file() and (out / "p3_ban_ghi_test.csv.gz").is_file())
    check("p3: nen hieu chinh khong chua vong bi test",
          all(not set(x["nen_vong_bi"]) & set(m.group.values[round_split(m, r)["test"]]) for r, x in res["vong"].items()))
    v6 = PP.check_v6(rd, [g], None, range(5))[g]
    check("p3: v6 rieng trong pilot == chi_so_ban_ghi", abs(res["S"].v6.iloc[0] - v6) < 1e-12)
    res2 = PP.main(base + ["--expect-v6", "off"])
    check("p3: chay lai cung tham so -> cung ket qua (dung cache)", np.allclose(res2["S"].gop, res["S"].gop))
    for bad, why in ((["--expect-v6", "off", "--train-copies", "2"], "doi tham so sau khi da chot"),
                     (["--expect-v6", f"resnet18={v6 + .01:.3f}"], "v6 khong khop so da cong bo")):
        try:
            PP.main(base + bad); ok = False
        except SystemExit:
            ok = True
        check(f"p3: tu choi khi {why}", ok)
    rows_ = [{"group": f"g{k}", "round": r, "snr": s, "v6_deu": .7, "p3_deu": .6, "luat_deu": .5, "v6_gop": .7, "gop_gop": .7,
              "gop_deu": .7 + d} for k in range(3) for r in range(5) for s in BG.SNR_CHINH for d in [.045 if r < 4 else -.01]]
    kl = [PP.summarize(pd.DataFrame(rows_).assign(gop_deu=lambda x, a=a: x.v6_deu + (x.gop_deu - x.v6_deu) * a),
                       ["g0", "g1", "g2"], range(5))[1]["ket_luan"].split()[0] for a in (1, .25, -1)]
    check("p3: quy tac DI TIEP / GHI NHAN / DUNG", kl == ["DI", "GHI", "DUNG"], f"{kl}")


def t_p3_ci(tmp: Path) -> None:
    """p3_khoa_ci.py: khoa SHA ket qua P3 + bootstrap ghep cap theo vong bi (dung ket qua pilot gia lap cua t_p3)."""
    print("\n[p3_khoa_ci] khoa ket qua P3 + khoang tin cay bootstrap")
    import p3_khoa_ci as K
    p3, rd, store = tmp / "p3_out", tmp / "runs_p3", tmp / "store_p3"
    args = ["--p3", str(p3), "--runs", str(rd), "--store", str(store), "--nboot", "300"]
    T, info = K.main(args)
    kb = (p3 / K.KHOA).read_bytes()
    check("khoa P3: ghi SHA 5 file ket qua + 5 preds v6 + 2 file code", len(json.loads(kb)["sha256"]) == 12)
    T2, _ = K.main(args)
    check("khoa P3: chay lai -> chi kiem tra, khong ghi de; bootstrap tai lap (seed)",
          (p3 / K.KHOA).read_bytes() == kb and np.allclose(T.ci_thap, T2.ci_thap) and np.allclose(T.ci_cao, T2.ci_cao))
    f = p3 / "p3_ket_qua.md"
    orig = f.read_bytes()
    f.write_bytes(orig + b" ")
    try:
        K.main(args); ok = False
    except SystemExit:
        ok = True
    finally:
        f.write_bytes(orig)
    check("khoa P3: file ket qua bi sua -> tu choi", ok)
    check("bootstrap: diem uoc luong trung p3_ket_qua.csv va nam trong CI 95 %",
          ((T.ci_thap <= T.uoc_luong + 1e-12) & (T.uoc_luong <= T.ci_cao + 1e-12)).all() and info["n_vong_bi"] > 5)
    man = pd.read_csv(store / "manifest.csv", usecols=["uid", "group"])
    rec = K.bearing_table(pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str}), man)
    B, n, corr, groups = K.prepare(rec)
    W = K.draw_weights(B, 50, 1)
    sizes = B.groupby(["round", "dataset"]).indices
    check("bootstrap: rut co hoan lai trong tung tang (vong, bo), giu so vong bi moi tang",
          all((W[:, ix].sum(1) == len(ix)).all() for ix in sizes.values()) and (W.std(0) > 0).any())
    T0, _ = K.bootstrap(rec.assign(gop=rec.v6), 200, 3)
    d = T0[T0.chi_so == "Delta gop - v6"]
    check("bootstrap: gop == v6 -> Delta va CI deu = 0 (ghep cap)", np.allclose(d[["uoc_luong", "ci_thap", "ci_cao"]].to_numpy(), 0))
    try:
        K.bearing_table(rec.assign(file="khong/co"), man); ok = False
    except SystemExit:
        ok = True
    check("bootstrap: ban ghi khong thuoc vong bi nao trong manifest -> tu choi", ok)


def t_v8(tmp: Path) -> None:
    """v8: nhieu that (kho train) + nhieu mau v8, giao thuc 2 (Noise15), chon bien the theo val, quyet dinh v8, HUST p2, P3 p2."""
    print("\n[v8] nhieu that + nhieu mau v8, giao thuc 2 (Noise15), bien the theo val, quyet dinh v8, HUST p2, P3 p2")
    import chi_so_ban_ghi as BG
    import chia_nhieu as CN
    import evaluate as E
    import noise as N
    import p3_dac_trung as P
    import p3_giao_thuc2 as P2
    import score_hust as H
    import summarize as S
    import train
    from dataset import EvalSet, Store, round_split
    store = fake_store(tmp / "store_v8", nw=44)
    CN.kho_gia_lap(store / "noise_bank.npz")                   # kho nhieu gia lap 13 file (co ban sao Noise15 luu 16 kHz)
    nsp = CN.main(["--store", str(store), "--chia", "--out", str(tmp / "nv8")])
    split = str(tmp / "nv8" / CN.SPLIT_FILE)
    base = ["--store", "x", "--hybrid", "on", "--recipe", "v8", "--noise-split", split, "--seed", "2026"]
    a8 = train.get_args(base + ["--round", "1", "--backbone", "efficientnet_b0"])
    a1 = train.get_args(base + ["--round", "0", "--p-env", "0"])
    a3 = train.get_args(base + ["--round", "0", "--p-env", "1"])
    check("--recipe v8: tat can bang, EMA, du lieu/sampler v5, ten nhom _v8 / _v8_env0 (A1) / _v8_env100 (A3)",
          a8.balance == "off" and train.uses_ema(a8) and train.base_recipe(a8) == "v5"
          and train.run_name(a8) == "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r1"
          and train.run_name(a1) == "resnet18_cbam1_pre1_bal0_hyb1_v8_env0_r0"
          and train.run_name(a3) == "resnet18_cbam1_pre1_bal0_hyb1_v8_env100_r0")
    bad = 0
    for args in (["--store", "x", "--round", "0", "--hybrid", "on", "--recipe", "v8"],
                 ["--store", "x", "--round", "0", "--recipe", "v8", "--noise-split", split],
                 ["--store", "x", "--round", "0", "--hybrid", "on", "--recipe", "v6", "--p-env", "0"]):
        try:
            train.get_args(args)
        except SystemExit:
            bad += 1
    check("v8 thieu --noise-split / thieu --hybrid on, hoac --p-env voi v6 -> tu choi", bad == 3)

    runs = tmp / "runs_v8"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "64", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--hybrid", "on", "--seed", "2026"]
    roles, opened = [], []
    ep0, fb0 = CN.ensure_pools, N.NoisePool.from_bank.__func__

    def spy_pools(bank, sp_, cache, roles=("train", "val"), log=print):
        opened_roles = tuple(roles)
        globals_roles.append(opened_roles)
        return ep0(bank, sp_, cache, roles, log)
    globals_roles = roles
    CN.ensure_pools = spy_pools
    N.NoisePool.from_bank = classmethod(lambda cls, bank, sp_, role: (opened.append(role), fb0(cls, bank, sp_, role))[1])
    try:
        out = train.main(common + ["--recipe", "v8", "--noise-split", split, "--round", "0", "--epochs", "2"])
    finally:
        CN.ensure_pools = ep0
        N.NoisePool.from_bank = classmethod(fb0)
    cfg = json.loads((out / "config.json").read_text())
    check("train v8: ten, config (v8val, SHA ban chia, giao thuc 2), file _p2/_p2v/_p2_quytaccu, KHONG ghi file giao thuc 1",
          out.name == "resnet18_cbam1_pre0_bal0_hyb1_v8_r0_thu" and cfg["recipe"] == "v8" and cfg["val_noise"] == "v8val"
          and cfg["noise_split_sha256"] == nsp["sha256"] and cfg["test_protocol"] == "p2_noise15"
          and all((out / f).is_file() for f in ("metrics_test_p2.json", "preds_test_p2.csv.gz", "preds_test_p2v.csv.gz",
                                               "metrics_test_p2_quytaccu.json"))
          and not (out / "metrics_test.json").exists() and not (out / "preds_test.csv.gz").exists(), out.name)
    check("kho test (Noise15) chi mo 1 lan, SAU khi train/val xong; ensure_pools khong nhan vai tro test; khong co noise_test.npy",
          opened and opened[-1] == "test" and opened.count("test") == 1 and roles and all("test" not in r for r in roles)
          and not (runs / "_noise_v8" / "noise_test.npy").exists(), f"{opened} {roles}")
    p2 = pd.read_csv(out / "preds_test_p2.csv.gz", dtype={"snr": str})
    p2v = pd.read_csv(out / "preds_test_p2v.csv.gz", dtype={"snr": str})
    check("giao thuc 2 co clean + -5 dB; bang phu p2v chi muc co nhieu", set(p2.snr) == {"clean", "-5"} and set(p2v.snr) == {"-5"})
    for args, why in ((["--noise", "env"], "cham giao thuc 1 (nhieu train lan vao test)"),
                      (["--noise", "noise15", "--noise-split", split], "ghi de file _p2 da co")):
        try:
            E.main(["--store", str(store), "--run", str(out), "--workers", "0"] + args); ok = False
        except SystemExit:
            ok = True
        check(f"evaluate.py tu choi lan chay v8: {why}", ok)

    o6 = train.main(common + ["--recipe", "v6", "--round", "0", "--epochs", "1"])
    keep = (o6 / "metrics_test.json").read_bytes()
    m2 = E.main(["--store", str(store), "--run", str(o6), "--workers", "0", "--noise", "noise15", "--noise-split", split])
    check("A0: v6 cham lai giao thuc 2 -> file _p2 rieng, muc clean trung giao thuc 1, file giao thuc 1 khong doi",
          m2["kiem_tra_clean"]["ok"] and m2["test_protocol"] == "p2_noise15" and (o6 / "preds_test_p2.csv.gz").is_file()
          and (o6 / "metrics_test.json").read_bytes() == keep)
    E.main(["--store", str(store), "--run", str(o6), "--workers", "0", "--noise", "valpool", "--noise-split", split])
    check("bang phu valpool: 5 muc co nhieu, file _p2v",
          set(pd.read_csv(o6 / "preds_test_p2v.csv.gz", dtype={"snr": str}).snr) == {"10", "5", "0", "-5", "-10"})
    Ps = pd.read_csv(o6 / "preds_test_p2.csv.gz", dtype={"snr": str})
    good, wrong = Ps.copy(), Ps.copy()
    for k, c in enumerate(BG.LOP):
        good[f"p_{c}"] = np.where(good.label_id == k, .97, .01)
        wrong[f"p_{c}"] = np.where((wrong.label_id + 1) % 4 == k, .97, .01)
    good["pred"], wrong["pred"] = good.label_id, (wrong.label_id + 1) % 4
    good.to_csv(tmp / "p2_dung.csv.gz", index=False); wrong.to_csv(tmp / "p2_sai.csv.gz", index=False)

    bbs = ("resnet18", "efficientnet_b0", "convnext_tiny")
    g6 = [f"{b}_cbam1_pre1_bal0_hyb1_v6" for b in bbs]
    G8 = lambda b, sfx: f"{b}_cbam1_pre1_bal0_hyb1_v8{sfx}"

    def make(rd, gname, src, score, preds, val_f1=None):
        for rr in range(5):
            dd = rd / f"{gname}_r{rr}"
            shutil.copytree(src, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt"))
            c = dict(json.loads((src / "config.json").read_text()), group=gname, round=rr, epochs=25, samples=20000, trial=False)
            (dd / "config.json").write_text(json.dumps(c))
            mm = json.loads((dd / "metrics_test_p2.json").read_text()); mm["macro_f1_mean_snr"] = score
            (dd / "metrics_test_p2.json").write_text(json.dumps(mm))
            shutil.copy(preds, dd / "preds_test_p2.csv.gz")
            if val_f1 is not None:
                pd.DataFrame({"epoch": [0, 1], "val_ma": [-1.0, -1.5], "val_f1_ema": [val_f1, .1], "train_acc": [.9, .95]}).to_csv(dd / "history.csv", index=False)

    def summ(rd, *flags):
        sys.argv = ["summarize.py", "--runs", str(rd), *flags]
        S.main()

    def refused(fn) -> bool:
        try:
            fn(); return False
        except SystemExit:
            return True
    hust = lambda rd, noise: H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean,0", "--i-confirm-final-hust",
                                     "--test-noise", noise] + (["--noise-split", split] if noise == "noise15" else [])
                                    + ["--groups", ",".join(json.loads((rd / "selection_v8.json").read_text())["final_groups"])
                                       if (rd / "selection_v8.json").exists() else ",".join(g6)])
    for case, vals, sc8, pr8 in (("nhan", {"": .40, "_env0": .45, "_env100": .30}, (.60, .58, .59), "p2_dung"),
                                 ("hoa", {"": .40, "_env0": .403, "_env100": .30}, None, "p2_dung"),
                                 ("giu", {"": .40, "_env0": .45, "_env100": .30}, (.60, .58, .59), "p2_sai")):
        rd = tmp / f"runs_v8_{case}"
        rd.mkdir()
        (rd / "selection.json").write_text(json.dumps({"winner_group": "x", "candidates": []}))
        (rd / "selection_v6.json").write_text(json.dumps({"adopt_v6": True, "final_groups": g6, "final_group": g6[0], "candidates": []}))
        for gname, sc in zip(g6, (.55, .55, .56)):
            make(rd, gname, o6, sc, tmp / "p2_dung.csv.gz")
        for sfx, v in vals.items():
            make(rd, G8("resnet18", sfx), out, .60, tmp / f"{pr8}.csv.gz", v)
        check(f"[{case}] --v8 truoc khi chot bien the -> tu choi", refused(lambda: summ(rd, "--v8")))
        summ(rd, "--v8-bien-the", "--preview")
        check(f"[{case}] --v8-bien-the --preview khong ghi file", not (rd / "bien_the_v8.json").exists())
        summ(rd, "--v8-bien-the")
        bt = json.loads((rd / "bien_the_v8.json").read_text())
        want = "" if case == "hoa" else "_env0"
        check(f"[{case}] chon bien the theo val (F1 EMA tai epoch chon; hoa < .005 -> uu tien A2)", bt["bien_the"] == want, str(bt["bien_the"]))
        if case == "hoa":
            check("[hoa] khong chon lai bien the", refused(lambda: summ(rd, "--v8-bien-the")))
            continue
        for b, sc in zip(bbs[1:], sc8[1:]):
            make(rd, G8(b, "_env0"), out, sc, tmp / f"{pr8}.csv.gz")
        check(f"[{case}] score_hust tu choi khi co lan chay v8 ma chua co selection_v8.json", refused(lambda: hust(rd, "noise15"))
              and not (rd / H.LOCK).exists())
        summ(rd, "--v8", "--preview")
        check(f"[{case}] --v8 --preview khong ghi file", not (rd / "selection_v8.json").exists())
        summ(rd, "--v8")
        s8 = json.loads((rd / "selection_v8.json").read_text())
        g8 = [G8(b, "_env0") for b in bbs]
        if case == "nhan":
            check("[nhan] Chi so 1 p2 .59 >= A0 .5533 + .01 va ban ghi khong giam -> NHAN v8 cho ca 3 model, co SHA best.pt",
                  s8["adopt_v8"] and s8["final_groups"] == g8 and s8["test_protocol"] == "p2_noise15"
                  and s8["noise_split_sha256"] == [nsp["sha256"]] and abs(s8["threshold"] - (1.66 / 3 + .01)) < 1e-9
                  and all(len(v) == 64 for c in s8["candidates"] if c["group"] in g8 for v in c["best_pt_sha256"].values()), s8["trail"][0])
            check("[nhan] khong quyet dinh lai v8", refused(lambda: summ(rd, "--v8")))
            check("[nhan] score_hust tu choi giao thuc 1 khi da co v8", refused(lambda: hust(rd, "env")) and not (rd / H.LOCK).exists())
            hust(rd, "noise15")
            lk = json.loads((rd / H.LOCK).read_text())
            check("[nhan] HUST cham 1 lan bang giao thuc 2 cho ca 3 model v8 (file _p2, khoa ghi ban chia)",
                  all((rd / "hust" / g / "metrics_hust_p2.json").is_file() for g in g8) and lk["test_noise"] == "noise15"
                  and lk["noise_split_sha256"] == nsp["sha256"])
            R, _ = BG.main(["--runs", str(rd), "--noise", "noise15"])
            check("chi_so_ban_ghi --noise noise15 doc file _p2, tu them nhom v6 + v8", set(g6 + g8) <= set(R.group)
                  and (rd / "chi_so_ban_ghi_p2.md").is_file())
        else:
            check("[giu] Chi so 1 cao hon nhung accuracy ban ghi giam > .005 -> GIU bo cu", not s8["adopt_v8"] and s8["final_groups"] == g6,
                  s8["trail"][0])

    # P3 giao thuc 2: dung pilot gia lap da khoa (t_p3, t_p3_ci)
    sp3 = tmp / "store_p3b"
    shutil.copytree(tmp / "store_p3", sp3)
    CN.kho_gia_lap(sp3 / "noise_bank.npz")
    ns3 = CN.main(["--store", str(sp3), "--chia", "--out", str(tmp / "nv8b")])
    rd = tmp / "runs_p3"
    g = "resnet18_cbam1_pre1_bal0_hyb1_v6"
    for r in range(5):
        shutil.copy(rd / f"{g}_r{r}" / "preds_test.csv.gz", rd / f"{g}_r{r}" / "preds_test_p2.csv.gz")
    seen, orig = [], P.features_for_records
    P.features_for_records = lambda get, fr_, od: (seen.append(get(0)), orig(get, fr_, od))[1]
    try:
        R = P2.main(["--store", str(sp3), "--runs", str(rd), "--p3", str(tmp / "p3_out"), "--noise-split", str(tmp / "nv8b" / CN.SPLIT_FILE),
                     "--out", str(tmp / "p3_p2"), "--groups", g])
    finally:
        P.features_for_records = orig
    tl = json.loads((tmp / "p3_p2" / "p3_p2_tai_lap.json").read_text())
    check("P3 p2: fit lai bien the da chot -> du doan giao thuc 1 trung 100% ban da khoa, du 5 vong",
          len(tl) == 5 and all(v["ty_le_trung"] == 1.0 for v in tl.values()), str(tl))
    st3 = Store(str(sp3))
    from p3_pilot import make_records
    meta, rows = make_records(st3.m, round_split(st3.m, 0)["test"])
    pt = N.NoisePool.from_bank(st3.bank, ns3, "test")
    es = EvalSet(st3, rows[0], C.SNR_LEVELS[0], "p2", 42, pool=pt)
    check("P3 p2: cua so test tao lai DUNG cua so Noise15 ma CNN cham (p2, seed 42)",
          len(seen) > 0 and all(np.allclose(C.zscore(seen[0][k]), es[k][0], atol=1e-5) for k in range(22)))
    check("P3 p2: co ket qua gop cho du 5 vong x 6 SNR, khoa P3 van nguyen", len(R) == 30 and (tmp / "p3_p2" / "p3_p2_ket_qua.md").is_file())
    return store, split, out


def t_v9a(tmp: Path, store: Path, split: str, out: Path) -> None:
    """v9a: hieu chinh theo nen may khoe tren mo hinh v8 da khoa (chon H theo val, cham p2, quyet dinh)."""
    print("\n[v9a] hieu chinh nen may khoe: toan hoc, chon bien the theo val, cham Noise15, quyet dinh")
    import chia_nhieu as CN
    import evaluate as E
    import hieu_chinh_khoe as HK
    import noise as N
    import summarize as S
    rng = np.random.default_rng(5)
    X = rng.normal(2.0, 3.0, (60, 6)).astype(np.float32)
    ds = np.array(["a"] * 30 + ["b"] * 20 + ["c"] * 10)
    nm = np.r_[np.arange(30) < 15, np.arange(20) < 10, np.zeros(10, bool)]
    st = HK.ref_stats(X, ds, nm)
    Z1, g1 = HK.calib(X, ds, st, "H1")
    Z2, _ = HK.calib(X, ds, st, "H2")
    check("ref_stats/calib: H1 dua TB cua so khoe moi may ve 0, H2 ve TB 0 do lech 1; may thieu moc -> moc gop (dem so cua so)",
          set(st) == {"a", "b", "_gop"} and all(np.allclose(Z1[nm & (ds == d)].mean(0), 0, atol=1e-5) for d in "ab")
          and all(np.allclose(Z2[nm & (ds == d)].std(0), 1, atol=1e-4) for d in "ab")
          and g1 == {"c": 10} and np.allclose(Z1[ds == "c"], X[ds == "c"] - st["_gop"][0], atol=1e-5)
          and np.array_equal(HK.calib(X, ds, st, "H0")[0], X))
    check("chon: hoa < .005 uu tien H1 > H2 > H0; H0 chi thang khi hon ro",
          HK.chon({"H0": .500, "H1": .497, "H2": .40}) == "H1" and HK.chon({"H0": .51, "H1": .50, "H2": .40}) == "H0"
          and HK.chon({"H0": .50, "H1": .45, "H2": .504}) == "H2" and HK.chon({"H0": .5, "H1": .5, "H2": .504}) == "H1")
    y = rng.integers(0, 4, 200)
    F = rng.normal(0, 1, (200, 8)).astype(np.float32); F[np.arange(200), y] += 4
    h = HK.fit_head(F, y)
    check("fit_head (logistic L2, LBFGS): tach duoc du lieu de, tat dinh",
          (HK.head_proba(h, F).argmax(1) == y).mean() > .95 and np.array_equal(HK.fit_head(F, y)["W"], h["W"]))

    g = HK.V8_GROUPS[0]
    rd = tmp / "runs_v9a"
    rd.mkdir()
    rounds = {}
    for r in range(5):
        dd = rd / f"{g}_r{r}"
        shutil.copytree(out, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt", "*_p2*"))
        c = dict(json.loads((out / "config.json").read_text()), group=g, round=r, trial=False)
        (dd / "config.json").write_text(json.dumps(c))
        E.main(["--store", str(store), "--run", str(dd), "--workers", "0", "--noise", "noise15", "--noise-split", split])
        rounds[r] = dd
    row = S.group_row(g, rounds, "_p2")
    row["run_dirs"] = {k: str(v).replace("/", "\\") for k, v in row["run_dirs"].items()}     # duong dan kieu Windows
    sel = {"adopt_v8": True, "final_groups": [g], "candidates": [row]}
    (rd / "selection_v8.json").write_text(json.dumps(sel))
    base = ["--store", str(store), "--runs", str(rd), "--noise-split", split, "--groups", g, "--workers", "0", "--batch", "64"]

    def refused(argv) -> bool:
        try:
            HK.main(argv); return False
        except SystemExit:
            return True
    check("v9a: --cham / --quyet-dinh truoc --chon -> tu choi", refused(base + ["--cham"]) and refused(base + ["--quyet-dinh"]))
    bad = dict(sel, candidates=[dict(row, best_pt_sha256=dict(row["best_pt_sha256"], **{"3": "0" * 64}))])
    (rd / "selection_v8.json").write_text(json.dumps(bad))
    r_sha = refused(base + ["--chon", "--preview"])
    (rd / "selection_v8.json").write_text(json.dumps(dict(sel, adopt_v8=False)))
    r_adopt = refused(base + ["--chon", "--preview"])
    (rd / "selection_v8.json").write_text(json.dumps(sel))
    check("v9a: best.pt khac SHA luc khoa v8, hoac v8 khong duoc nhan -> tu choi", r_sha and r_adopt)

    opened, roles = [], []
    ep0, fb0 = CN.ensure_pools, N.NoisePool.from_bank.__func__
    def spy(bank, sp_, cache, roles=("train", "val"), log=print):
        opened_roles.append(tuple(roles))
        return ep0(bank, sp_, cache, roles, log)
    opened_roles = roles
    CN.ensure_pools = spy
    N.NoisePool.from_bank = classmethod(lambda cls, bank, sp_, role: (opened.append(role), fb0(cls, bank, sp_, role))[1])
    try:
        HK.main(base + ["--chon", "--preview"])
        check("v9a --chon --preview: luu lop cuoi + moc khoe moi vong, KHONG ghi bien_the_v9a.json, khong mo kho Noise15",
              all((rounds[r] / HK.HEADS).is_file() for r in rounds) and not (rd / "bien_the_v9a.json").exists()
              and "test" not in opened and roles and all("test" not in x for x in roles), f"{opened} {roles}")
        HK.main(base + ["--chon"])
    finally:
        CN.ensure_pools = ep0
        N.NoisePool.from_bank = classmethod(fb0)
    bt = json.loads((rd / "bien_the_v9a.json").read_text())
    check("v9a --chon: ghi bien the 1 lan (5 vong, diem val H0/H1/H2), khong chon lai",
          bt["bien_the"] in ("H0", "H1", "H2") and len(bt["tung_lan_chay"]) == 5 and refused(base + ["--chon"]), bt["bien_the"])
    H = dict(np.load(rounds[0] / HK.HEADS))
    from dataset import Store, round_split
    m = Store(str(store)).m
    sp0 = round_split(m, 0)
    ngoai = set(m.dataset.values[np.r_[sp0["train"], sp0["val"]]][m.label.values[np.r_[sp0["train"], sp0["val"]]] == "normal"])
    may = {k[len("moc_trv_"):-3] for k in H if k.startswith("moc_trv_") and k.endswith("_mu")} - {"_gop"}
    check("moc khoe luu theo may (train, train+val) + moc gop, chi tu may co vong bi normal NGOAI fold test; lop cuoi 3 bien the",
          all(f"{b}_W" in H for b in ("H0", "H1", "H2")) and "moc_tr__gop_mu" in H and "moc_trv__gop_mu" in H
          and may and may <= ngoai, f"{may} / {ngoai}")

    HK.main(base + ["--cham"])
    ok = True
    for r, dd in rounds.items():
        a, b = (pd.read_csv(dd / f, dtype={"snr": str}) for f in ("preds_test_p2.csv.gz", HK.PRED))
        mt = json.loads((dd / "metrics_test_p2_v9a.json").read_text())
        ok &= (list(a.row) == list(b.row) and list(a.snr) == list(b.snr) and list(a.label_id) == list(b.label_id)
               and mt["tai_lap_lop_cuoi_goc"] >= HK.TAI_LAP_MIN and mt["bien_the"] == bt["bien_the"])
    check("v9a --cham: cung cua so/SNR/nhan voi preds_test_p2, lop cuoi goc tai lap >= 99,9%, ghi file _p2_v9a", ok)
    check("v9a --cham lan 2 -> tu choi (khong cham lai)", refused(base + ["--cham"]))
    HK.main(base + ["--quyet-dinh", "--preview"])
    check("v9a --quyet-dinh --preview khong ghi file", not (rd / "selection_v9a.json").exists())
    HK.main(base + ["--quyet-dinh"])
    s9 = json.loads((rd / "selection_v9a.json").read_text())
    want = (s9["bien_the"] != "H0" and s9["tb"]["ban_ghi_v9a"] >= s9["tb"]["ban_ghi_v8"] + HK.NGUONG_NHAN
            and s9["tb"]["cs1_v9a"] >= s9["tb"]["cs1_v8"] - HK.SAN_CS1)
    check("v9a --quyet-dinh: quy tac chot truoc (ban ghi >= v8+.02, Chi so 1 >= v8-.005, H0 = loai), khoa 1 lan",
          s9["adopt_v9a"] == want and (rd / "summary_v9a.md").is_file() and refused(base + ["--quyet-dinh"]), str(s9["tb"]))


def t_v9b(tmp: Path, store: Path, split: str, out8: Path) -> None:
    """v9b: --recipe v9 (keo gian ve 900 v/ph truoc CWT), chon dai tan theo val + dieu kien di tiep, quyet dinh v9b, HUST."""
    print("\n[v9b] --recipe v9: chuan hoa theo bac quay, chon B1/B2 theo val, dieu kien di tiep, quyet dinh, HUST")
    import evaluate as E
    import score_hust as H
    import summarize as S
    import train
    from dataset import Store, order_factor, with_order
    base = ["--store", "x", "--hybrid", "on", "--noise-split", split, "--seed", "2026"]
    a9 = train.get_args(base + ["--recipe", "v9", "--bang-tan", "cat", "--round", "2", "--backbone", "convnext_tiny"])
    a9f = train.get_args(base + ["--recipe", "v9", "--bang-tan", "full", "--round", "0"])
    check("--recipe v9: tat can bang, EMA, nhieu v8, ten nhom _v9_cat / _v9_full",
          a9.balance == "off" and train.uses_ema(a9) and train.is_v8(a9) and train.base_recipe(a9) == "v5"
          and train.run_name(a9) == "convnext_tiny_cbam1_pre1_bal0_hyb1_v9_cat_r2"
          and train.run_name(a9f) == "resnet18_cbam1_pre1_bal0_hyb1_v9_full_r0")
    bad = 0
    for args in (base + ["--recipe", "v9", "--round", "0"], base + ["--recipe", "v8", "--bang-tan", "cat", "--round", "0"],
                 ["--store", "x", "--hybrid", "on", "--recipe", "v9", "--bang-tan", "cat", "--round", "0"]):
        try:
            train.get_args(args)
        except SystemExit:
            bad += 1
    check("v9 thieu --bang-tan / --bang-tan voi v8 / v9 thieu --noise-split -> tu choi", bad == 3)

    runs = tmp / "runs_v9"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "64", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--hybrid", "on", "--seed", "2026", "--noise-split", split]
    o9 = train.main(common + ["--recipe", "v9", "--bang-tan", "cat", "--round", "0", "--epochs", "1"])
    cfg = json.loads((o9 / "config.json").read_text())
    check("train v9: ten _v9_cat, config (ref_rpm 900, bang_tan cat, v8val, giao thuc 2), chi ghi file _p2/_p2v",
          o9.name == "resnet18_cbam1_pre0_bal0_hyb1_v9_cat_r0_thu" and cfg["recipe"] == "v9" and cfg["bang_tan"] == "cat"
          and cfg["ref_rpm"] == 900.0 and cfg["val_noise"] == "v8val" and cfg["test_protocol"] == "p2_noise15"
          and (o9 / "preds_test_p2.csv.gz").is_file() and not (o9 / "metrics_test.json").exists(), o9.name)
    st = Store(str(store))
    rp = engine.rpm_table(with_order(st, cfg)).numpy()
    r0 = st.m["rpm"].values
    check("rpm hieu dung cua mo hinh v9 = rpm * he so keo gian (1500 -> 900); lan chay khac giu rpm goc",
          np.allclose(rp, r0 * order_factor(r0)) and np.allclose(engine.rpm_table(with_order(st, {"recipe": "v8"})).numpy(), r0))
    keep = pd.read_csv(o9 / "preds_test_p2v.csv.gz", dtype={"snr": str})
    for f in ("preds_test_p2v.csv.gz", "metrics_test_p2v.json"):
        (o9 / f).unlink()
    E.main(["--store", str(store), "--run", str(o9), "--workers", "0", "--noise", "valpool", "--noise-split", split, "--snr", "-5"])
    again = pd.read_csv(o9 / "preds_test_p2v.csv.gz", dtype={"snr": str})
    same = float((keep["pred"].values == again["pred"].values).mean()) if len(keep) == len(again) else 0.0
    dp = float(np.abs(keep["p_normal"].values - again["p_normal"].values).max()) if len(keep) == len(again) else 1.0
    check("evaluate.py tren lan chay v9 keo gian giong train.py (du doan p2v trung >= 99,9%; xac suat lech < 0.01 do AMP fp16 tren GPU)",
          same >= 0.999 and dp < 0.01, f"trung {same * 100:.2f}% | lech xac suat lon nhat {dp:.2e}")

    bbs = ("resnet18", "efficientnet_b0", "convnext_tiny")
    g8 = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in bbs]
    G9 = lambda b, band: f"{b}_cbam1_pre1_bal0_hyb1_v9_{band}"

    def make(rd, gname, src, score, preds, val_f1=None):
        for rr in range(5):
            dd = rd / f"{gname}_r{rr}"
            shutil.copytree(src, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt"))
            c = dict(json.loads((src / "config.json").read_text()), group=gname, round=rr, epochs=25, samples=20000, trial=False)
            (dd / "config.json").write_text(json.dumps(c))
            mm = json.loads((dd / "metrics_test_p2.json").read_text()); mm["macro_f1_mean_snr"] = score
            (dd / "metrics_test_p2.json").write_text(json.dumps(mm))
            shutil.copy(preds, dd / "preds_test_p2.csv.gz")
            if val_f1 is not None:
                pd.DataFrame({"epoch": [0, 1], "val_ma": [-1.0, -1.5], "val_f1_ema": [val_f1, .1], "train_acc": [.9, .95]}).to_csv(dd / "history.csv", index=False)

    def summ(rd, *flags):
        sys.argv = ["summarize.py", "--runs", str(rd), *flags]
        S.main()

    def refused(fn) -> bool:
        try:
            fn(); return False
        except SystemExit:
            return True
    for case, vals in (("di", {"cat": .41, "full": .413}), ("dung", {"cat": .38, "full": .39}), ("som", {"cat": .41, "full": .413})):
        rd = tmp / f"runs_v9_{case}"
        rd.mkdir()
        (rd / "selection.json").write_text(json.dumps({"winner_group": "x", "candidates": []}))
        (rd / "selection_v8.json").write_text(json.dumps({"adopt_v8": True, "final_groups": g8, "final_group": g8[0], "candidates": []}))
        for g, sc in zip(g8, (.60, .58, .59)):
            make(rd, g, out8, sc, tmp / "p2_sai.csv.gz", .40 if g.startswith("resnet18") else None)
        for band, v in vals.items():
            make(rd, G9("resnet18", band), o9, .62, tmp / "p2_dung.csv.gz", v)
        check(f"[{case}] score_hust tu choi khi co lan chay v9b chua quyet dinh",
              refused(lambda: H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean",
                                      "--i-confirm-final-hust", "--test-noise", "noise15", "--noise-split", split, "--groups", ",".join(g8)])))
        summ(rd, "--v9b-bien-the", "--preview")
        check(f"[{case}] --v9b-bien-the --preview khong ghi file", not (rd / "bien_the_v9b.json").exists())
        summ(rd, "--v9b-bien-the")
        bt = json.loads((rd / "bien_the_v9b.json").read_text())
        if case == "dung":
            check("[dung] val v9b .39 < val ResNet18 v8 .40 -> khong di tiep; --v9 tu choi; khong chon lai",
                  not bt["di_tiep"] and abs(bt["moc_val_v8_resnet18"] - .40) < 1e-9 and refused(lambda: summ(rd, "--v9"))
                  and refused(lambda: summ(rd, "--v9b-bien-the")), str(bt["bien_the"]))
            continue
        check(f"[{case}] hoa < .005 -> uu tien B2 (cat); val .41 >= v8 .40 -> di tiep", bt["bien_the"] == "cat" and bt["di_tiep"])
        if case == "som":
            import p3_hust as PH
            g9r = G9("resnet18", "cat")
            check("[som] --dung-som tu choi khi moc con dat duoc (can .59 < v8 con lai .585 + .02)",
                  refused(lambda: summ(rd, "--v9", "--dung-som")) and not (rd / "selection_v9.json").exists())
            for rr in range(5):
                mf = rd / f"{g9r}_r{rr}" / "metrics_test_p2.json"
                mm = json.loads(mf.read_text()); mm["macro_f1_mean_snr"] = .50; mf.write_text(json.dumps(mm))
            stray = rd / f"{G9('efficientnet_b0', 'cat')}_r0"
            stray.mkdir()
            check("[som] --dung-som tu choi khi EfficientNet/ConvNeXt v9b da co lan chay", refused(lambda: summ(rd, "--v9", "--dung-som")))
            stray.rmdir()
            check("[som] --dung-som khong dung cung --preview", refused(lambda: summ(rd, "--v9", "--dung-som", "--preview")))
            summ(rd, "--v9", "--dung-som")
            s9 = json.loads((rd / "selection_v9.json").read_text())
            check("[som] dung som: can .65 >= .605 -> GIU v8 (adopt false, dung_som, bo dung tiep v8, R18 v9b la doi chung); khong ghi lai",
                  not s9["adopt_v9b"] and s9["dung_som"] and s9["final_groups"] == g8 and s9["final_group"] == g8[0]
                  and abs(s9["can_co_model_con_lai"] - .65) < 1e-9 and g9r in s9["doi_chung_resnet18"]
                  and refused(lambda: summ(rd, "--v9", "--dung-som")), s9["trail"][1])
            check("[som] p3_hust: nhom chinh = v8, doi chung = ResNet18 v9b da chot", PH.default_groups(rd) == (g8, [g9r]))
            H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                    "--test-noise", "noise15", "--noise-split", split, "--groups", ",".join(g8 + [g9r])])
            check("[som] score_hust chap nhan selection_v9 dung som, cham v8 + doi chung v9b",
                  all((rd / "hust" / g / "metrics_hust_p2.json").is_file() for g in g8 + [g9r]))
            continue
        for b in bbs[1:]:
            make(rd, G9(b, "cat"), o9, .63, tmp / "p2_dung.csv.gz")
        summ(rd, "--v9", "--preview")
        check("[di] --v9 --preview khong ghi file", not (rd / "selection_v9.json").exists())
        summ(rd, "--v9")
        s9 = json.loads((rd / "selection_v9.json").read_text())
        g9 = [G9(b, "cat") for b in bbs]
        check("[di] Chi so 1 .627 >= v8 .59 + .01 va ban ghi khong giam -> NHAN v9b cho ca 3 model; khong quyet dinh lai",
              s9["adopt_v9b"] and s9["final_groups"] == g9 and abs(s9["threshold"] - (1.77 / 3 + .01)) < 1e-9
              and refused(lambda: summ(rd, "--v9")), s9["trail"][0])
        H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean,0", "--i-confirm-final-hust",
                "--test-noise", "noise15", "--noise-split", split, "--groups", ",".join(g9)])
        check("[di] HUST cham 1 lan voi 3 nhom v9b (keo gian theo config tung nhom), giao thuc 2",
              all((rd / "hust" / g / "metrics_hust_p2.json").is_file() for g in g9))


def t_p3_hust(tmp: Path, split: str, out8: Path) -> None:
    """p3_hust.py: H1 (P3 tren HUST + chot truoc) -> score_hust (1 lan) -> H3 (gop, cham 1 lan), dung pilot P3 da khoa."""
    print("\n[p3_hust] H1 chot truoc P3 tren HUST -> score_hust -> H3")
    import chia_nhieu as CN
    import p3_hust as PH
    import p3_pilot as PP
    import score_hust as H
    store = fake_store(tmp / "store_p3h", nw=44, nw_hust=110, nw_hust_test=44)          # vung cv trung store_p3 (cache pilot dung lai duoc)
    CN.kho_gia_lap(store / "noise_bank.npz")
    rd = tmp / "runs_p3h"
    rd.mkdir()
    bbs = ("resnet18", "efficientnet_b0", "convnext_tiny")
    g6 = [f"{b}_cbam1_pre1_bal0_hyb1_v6" for b in bbs]
    g8 = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in bbs]
    (rd / "selection.json").write_text(json.dumps({"winner_group": "x", "candidates": []}))
    (rd / "selection_v6.json").write_text(json.dumps({"adopt_v6": True, "final_groups": g6, "final_group": g6[0], "candidates": []}))
    (rd / "selection_v8.json").write_text(json.dumps({"adopt_v8": True, "final_groups": g8, "final_group": g8[0], "candidates": []}))
    for g in g6 + g8:
        for rr in range(5):
            dd = rd / f"{g}_r{rr}"
            shutil.copytree(out8, dd, ignore=shutil.ignore_patterns("last.pt", "best_f1.pt"))
            c = dict(json.loads((out8 / "config.json").read_text()), group=g, round=rr, epochs=25, samples=20000, trial=False)
            (dd / "config.json").write_text(json.dumps(c))

    def refused(fn) -> bool:
        try:
            fn(); return False
        except SystemExit:
            return True
    h1 = ["--chuan-bi", "--store", str(store), "--runs", str(rd), "--p3", str(tmp / "p3_out"), "--p3-runs", str(tmp / "runs_p3"),
          "--noise-split", split]
    hust = lambda: H.main(["--store", str(store), "--runs", str(rd), "--workers", "0", "--snr", "clean", "--i-confirm-final-hust",
                           "--test-noise", "noise15", "--noise-split", split, "--groups", ",".join(g8 + g6)])
    check("p3_hust: --cham truoc H1 -> tu choi", refused(lambda: PH.main(["--cham", "--runs", str(rd)])))
    rg = PH.main(h1)
    out = rd / "p3_hust"
    D = pd.read_csv(out / PH.LOGP, dtype={"snr": str})
    check("H1: nhom chinh = v8 (selection), doi chung = v6; P3 fit lai tai lap 100% ca 5 vong; chua co chi so nao",
          rg["nhom_chinh"] == g8 and rg["nhom_doi_chung"] == g6 and len(rg["tai_lap"]) == 5
          and all(v["ty_le_trung"] == 1.0 for v in rg["tai_lap"].values()) and not (out / "p3_hust_ket_qua.md").exists())
    check("H1: nen A chi tu normal sach hust_adapt (6205), khong vong bi test; log p du 6 SNR, A khac B",
          rg["nen_A"]["vong_bi"] == ["hust:6205_normal"] and not set(rg["nen_A"]["vong_bi"]) & set(rg["vong_bi_test"])
          and D.snr.nunique() == 6 and len(D) == 6 * rg["n_ban_ghi_test"]
          and not np.allclose(D[PH.LA].to_numpy(), D[PH.LB].to_numpy())
          and np.allclose(np.exp(D[PH.LA].to_numpy()).sum(1), 1, atol=1e-6), str(rg["nen_A"]))
    check("H1: lenh H2 liet ke du 6 nhom, giao thuc 2", ",".join(g8 + g6) in rg["lenh_H2"] and "noise15" in rg["lenh_H2"])
    check("H3 truoc khi cham HUST -> tu choi", refused(lambda: PH.main(["--cham", "--runs", str(rd)])))
    hust()
    check("H1 sau khi HUST da cham -> tu choi", refused(lambda: PH.main(h1)))
    f = out / PH.LOGP
    keep = f.read_bytes()
    f.write_bytes(keep + b"x")
    check("H3: file log p P3 bi sua sau khi chot -> tu choi, chua ghi khoa H3",
          refused(lambda: PH.main(["--cham", "--runs", str(rd)])) and not (out / PH.LOCK3).exists())
    f.write_bytes(keep)
    res = PH.main(["--cham", "--runs", str(rd)])
    R = res["R"]
    V = PP.v6_records(pd.read_csv(rd / "hust" / g8[0] / "preds_hust_p2.csv.gz", dtype={"snr": str}))
    M = V.merge(D[["snr", "file", "j", "label_id"]], on=["snr", "file", "j"])
    acc0 = float((M[M.snr == "clean"][PP.LC].to_numpy().argmax(1) == M[M.snr == "clean"].label_id.values).mean())
    r0 = R[(R.group == g8[0]) & (R.snr == "clean")].iloc[0]
    check("H3: CNN ban ghi = argmax tong log p 22 cua so; du 6 nhom (muc SNR score_hust da cham); khong thieu nhom",
          abs(r0.cnn_acc - acc0) < 1e-12 and len(R) == 6 and not res["thieu"])
    ci = pd.read_csv(out / "p3_hust_ci.csv")
    check("H3: bootstrap theo vong bi: uoc luong nam trong CI, co Delta v8 - v6",
          ((ci.ci_thap <= ci.uoc_luong + 1e-12) & (ci.uoc_luong <= ci.ci_cao + 1e-12)).all()
          and "Delta CNN chinh - CNN v6" in set(ci.chi_so) and (out / "p3_hust_ket_qua.md").is_file())
    check("H3: chay lan hai -> tu choi", refused(lambda: PH.main(["--cham", "--runs", str(rd)])))

    # ensemble 3 CNN + P3, dung lai pilot P3 da khoa + ket qua HUST vua cham
    import ghep_ensemble as GE
    T = pd.DataFrame({"snr": ["clean"] * 2, "file": ["f", "g"], "j": [0, 0], "label_id": [1, 2]})
    a1 = np.log(np.array([[.1, .6, .2, .1], [.1, .2, .3, .4]]))
    a2 = np.log(np.array([[.1, .2, .6, .1], [.1, .2, .6, .1]]))
    a3 = np.log(np.array([[.1, .5, .3, .1], [.1, .1, .7, .1]]))
    cb = GE.combine(T, {"a": a1, "b": a2, "c": a3}, np.log(np.full((2, 4), .25)))
    check("ensemble: TB deu 3 log_softmax, P3 deu -> giu quyet dinh ensemble; khac tung mo hinh",
          cb.ens.tolist() == [1, 2] and cb.ens_p3.tolist() == [1, 2] and cb["cnn|b"].tolist() == [2, 2]
          and cb["cnn|a"].tolist() == [1, 3])
    for g in g8:
        for rr in range(5):
            shutil.copy(tmp / "runs_p3" / f"resnet18_cbam1_pre1_bal0_hyb1_v6_r{rr}" / "preds_test.csv.gz",
                        rd / f"{g}_r{rr}" / "preds_test_p2.csv.gz")
    ge = ["--store", str(store), "--runs", str(rd), "--p3", str(tmp / "p3_out"), "--p3-runs", str(tmp / "runs_p3"),
          "--p3-p2", str(tmp / "khong_co"), "--noise-split", split]
    res = GE.main(ge)
    ci = pd.read_csv(rd / "ensemble_v8" / "ensemble_ci.csv")
    d = ci[ci.chi_so.str.startswith("Delta")]
    check("ensemble: 3 CNN giong nhau -> ensemble = tung mo hinh, Delta = 0 (trong mien + HUST); uoc luong trong CI",
          res["H"] is not None and np.allclose(d[["uoc_luong", "ci_thap", "ci_cao"]].to_numpy(), 0)
          and set(ci.phan) == {"trong_mien", "hust_sau_khi_cham"}
          and ((ci.ci_thap <= ci.uoc_luong + 1e-12) & (ci.uoc_luong <= ci.ci_cao + 1e-12)).all()
          and abs(res["s1"]["ens_p3"] - res["s1"][f"gop|{g8[0]}"]) < 1e-12)
    q = rd / "ensemble_v8" / "ensemble_quy_tac.json"
    qq = json.loads(q.read_text()); qq["nhom"] = g8[:2] + g6[:1]; q.write_text(json.dumps(qq))
    check("ensemble: quy tac da chot bi doi -> tu choi", refused(lambda: GE.main(ge)))


def t_gop(tmp: Path, split: str) -> None:
    """gop_theo_nhieu.py: chuan bi (val) -> chon theo tung vong -> cham 1 lan, tren pilot P3 va HUST gia lap cua t_p3_hust."""
    print("\n[gop theo nhieu] phieu P3 theo muc nhieu: cong thuc, chon tren val, cham 1 lan")
    import gop_theo_nhieu as GN
    import p3_giao_thuc2 as P2
    import p3_pilot as PP
    from dataset import EvalSet, round_split
    rng = np.random.default_rng(5)
    lsm = lambda z: z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    a_, z3, q = lsm(rng.normal(size=(500, 4)) * 2), rng.normal(size=(500, 4)) * 3, rng.random(500)
    l3 = lsm(z3)
    check("w_thap = 1 -> trung he 1:1; w = 0 -> CNN rieng; phieu P3 khong bao gio vuot 1",
          (GN.gop(a_, l3, GN.trong_so("B", 1.0, q)) == (a_ + l3).argmax(1)).all()
          and (GN.gop(a_, l3, GN.trong_so("A", 0.0, q)) == a_.argmax(1)).all()
          and all(0 <= GN.trong_so(p_, t_, q).min() and GN.trong_so(p_, t_, q).max() <= 1 for p_ in GN.PA for t_ in GN.ung_vien(p_)))
    check("A: nhiet do T cho P3 cho cung du doan voi w = 1/T",
          all((GN.gop(a_, lsm(z3 / T), np.ones(500)) == GN.gop(a_, l3, np.full(500, 1 / T))).all() for T in (4 / 3, 2.0, 4.0)))
    check("chon w: hoa <= .005 lay w lon hon, hon han thi lay diem cao",
          GN.chon_ts({1.0: .700, .75: .7049, .5: .7050}) == 1.0 and GN.chon_ts({1.0: .690, .75: .698, .5: .702}) == .75)
    check("luat: dat / ghi nhan / khong dat, vi pham dieu kien giu -> khong dat",
          [GN.ket_luan(*x) for x in ((.63, .73, .778), (.60, .73, .778), (.59, .73, .778), (.63, .70, .778), (.63, .73, .76))]
          == ["DAT", "GHI NHAN", "KHONG DAT", "KHONG DAT", "KHONG DAT"])
    X = rng.normal(size=(400, 5)); y = (X[:, 0] > 0).astype(float)
    qh = GN.doan_nhieu(GN.fit_nhieu(X[:300], y[:300], np.ones(300)), X[300:])
    check("bo doan nhieu hoc duoc, AUC dung", GN.auc(qh[y[300:] == 1], qh[y[300:] == 0]) > .95 and GN.auc(np.array([2., 3.]), np.array([1., 2.])) == .875)

    store, rd = tmp / "store_p3h", tmp / "runs_p3h"
    g8 = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in ("resnet18", "efficientnet_b0", "convnext_tiny")]
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    (rd / "selection_v8.json").write_text(json.dumps({"adopt_v8": True, "final_groups": g8, "final_group": g8[0], "candidates": [
        {"group": g, "run_dirs": {str(r): f"result\\{g}_r{r}" for r in range(5)},
         "best_pt_sha256": {str(r): sha(rd / f"{g}_r{r}" / "best.pt") for r in range(5)}} for g in g8]}))
    for g in g8:                                              # du doan CNN gia khac nhau giua 3 mo hinh, xac suat mem
        for r in range(5):
            f = rd / f"{g}_r{r}" / "preds_test_p2.csv.gz"
            d = pd.read_csv(f, dtype={"snr": str})
            p_ = rng.dirichlet(np.ones(4), len(d)) + .5 * np.eye(4)[d.label_id.values]
            d[[f"p_{c}" for c in C.CLASSES]] = p_ / p_.sum(1, keepdims=True)
            d.to_csv(f, index=False)
            (tmp / "runs_p3" / f"{g}_r{r}").mkdir(exist_ok=True)
            shutil.copy(f, tmp / "runs_p3" / f"{g}_r{r}" / f.name)
    pp2 = tmp / "p3_p2_ab"
    P2.main(["--store", str(store), "--runs", str(tmp / "runs_p3"), "--p3", str(tmp / "p3_out"), "--noise-split", split,
             "--out", str(pp2), "--groups", ",".join(g8)])
    base = ["--store", str(store), "--runs", str(rd), "--p3", str(tmp / "p3_out"), "--p3-runs", str(tmp / "runs_p3"),
            "--p3-p2", str(pp2), "--noise-split", split, "--workers", "0", "--batch", "64"]

    def refused(*flags) -> bool:
        try:
            GN.main([*flags, *base]); return False
        except SystemExit:
            return True
    out = rd / "ab_phieu_p3"
    check("--cham truoc --chon, --chon truoc --chuan-bi -> tu choi", refused("--cham") and refused("--chon") and not (out / GN.CHOT_F).exists())
    GN.main(["--chuan-bi", "--mot-run", *base])
    f0 = out / "val_cnn" / f"{g8[0]}_r0.csv.gz"
    N_ = GN.Nen(_ab_args(base))
    D0 = pd.read_csv(f0, dtype={"snr": str})
    e = GN.lech_lich_su(rd / f"{g8[0]}_r0", D0)
    check("--mot-run: chi 1 CNN, macro-F1 val tinh lai khop history.csv o epoch cua best.pt",
          len(list((out / "val_cnn").glob("*.csv.gz"))) == 1 and e < 1e-3, f"(lech {e:.1e})")
    f0.unlink()
    lech, GN.lech_lich_su = GN.lech_lich_su, lambda d, D: 0.5
    check("diem val khong khop lich su train -> dung, khong ghi file", refused("--chuan-bi", "--mot-run") and not f0.is_file())
    cnn = GN.chay_cnn

    def cnn_gia(N, d, idx, batch, workers):
        k = np.random.default_rng(int(d.name[-1]) + len(d.name))
        D = pd.concat([pd.DataFrame({"uid": N.m["uid"].values[idx], "label_id": N.m["label_id"].values[idx], "snr": str(s)}) for s in GN.SNRS], ignore_index=True)
        p_ = k.dirichlet(np.ones(4), len(D)) + .3 * np.eye(4)[D.label_id.values]
        D[[f"p_{c}" for c in C.CLASSES]] = p_ / p_.sum(1, keepdims=True)
        return D
    GN.chay_cnn, GN.lech_lich_su = cnn_gia, lambda d, D: 0.0
    try:
        GN.main(["--chuan-bi", *base])
    finally:
        GN.chay_cnn, GN.lech_lich_su = cnn, lech
    seen, orig = [], GN.P.features_for_records
    GN.P.features_for_records = lambda get, fr_, od: (seen.append(get(0)), orig(get, fr_, od))[1]
    meta, rows = N_.ban_ghi(1, "val")
    GN.dac_trung(N_, meta, rows, [-5] * len(meta), "v8val", N_.pools()["val"], tmp / "ab_thu.npz")
    GN.P.features_for_records = orig
    es = EvalSet(N_.st, rows[0], -5, "v8val", 2026, pool=N_.pools()["val"])
    check("P3 tren val thay DUNG cua so nhieu ma CNN thay (v8val, seed 2026)",
          all(np.allclose(C.zscore(seen[0][k]), es[k][0], atol=1e-5) for k in range(22)))

    doc, rc = [], pd.read_csv
    pd.read_csv = lambda f, *x, **k: (doc.append(str(f)), rc(f, *x, **k))[1]
    auc_min, nham = GN.AUC_MIN, GN.NHAM_MAX
    GN.AUC_MIN = 1.01
    try:
        ch = GN.main(["--chon", *base])
        check("cong dung khong dat -> --cham tu choi", not ch["di_tiep"] and refused("--cham"))
        (out / GN.CHOT_F).unlink()
        GN.AUC_MIN, GN.NHAM_MAX = 0.0, 1.0
        doc.clear()
        ch = GN.main(["--chon", *base])
    finally:
        pd.read_csv, GN.AUC_MIN, GN.NHAM_MAX = rc, auc_min, nham
    val_doc = [Path(f).name for f in doc if "val_cnn" in f]
    check("--chon: moi vong chi dung val cua minh (15 file), khong mo preds_test_p2 hay HUST; da khoa",
          len(val_doc) == 15 and not any("preds_test_p2" in f or "hust" in Path(f).name for f in doc) and refused("--chon"), str(len(doc)))
    v0 = ch["vong"]["0"]
    va_g = set(N_.m["group"].values[round_split(N_.m, 0)["val"]])
    check("--chon: du 4 phuong an moi vong, w trong luoi; val vong 0 la test vong 1 (ly do khong gop 5 vong)",
          all(set(x["chon"]) == set(GN.PA) and x["chon"]["B"] in GN.LUOI for x in ch["vong"].values())
          and va_g == set(N_.m["group"].values[round_split(N_.m, 1)["test"]]), str(v0["chon"]))
    fg = pp2 / "p3_p2_ban_ghi_test.csv.gz"
    keep = fg.read_bytes()
    o = pd.read_csv(fg, dtype={"snr": str}); o["gop"] = (o["gop"] + 1) % 4; o.to_csv(fg, index=False)
    check("w = 1 khong tai lap he 1:1 da cong bo -> dung, chua ghi khoa", refused("--cham") and not (out / GN.KHOA_F).exists())
    fg.write_bytes(keep)
    res = GN.main(["--cham", *base])
    D, H = res["D"], res["H"]
    T = pd.read_csv(out / "ab_ket_qua.csv")
    tay = np.mean([np.mean([PP.acc_deu(b, b[f"B|{g}"].values) for (_, s_), b in D.groupby(["round", "snr"]) if s_ in ("clean", "10", "5", "0")]) for g in g8])
    x = T[(T.phan == "trong_mien") & (T.phuong_an == "B") & (T.vung == "sach..0")].acc.iloc[0]
    check("--cham: diem B trung cach tinh deu bo chinh thuc; co KTC",
          abs(tay - x) < 1e-12 and (out / "ab_ci.csv").is_file(), f"{tay:.4f}/{x:.4f}")
    check("--cham: HUST tinh lai tu file da luu, w = 1 ra dung diem cu; khong cham lai CNN",
          H is not None and set(H.snr) == {"clean"} and "HUST" in (out / "ab_ket_qua.md").read_text())
    check("--cham lan hai -> tu choi", refused("--cham"))


def _ab_args(base):
    import argparse as ap
    g = lambda k: base[base.index(k) + 1]
    return ap.Namespace(runs=g("--runs"), p3=g("--p3"), p3_runs=g("--p3-runs"), p3_p2=g("--p3-p2"), out=None, store=g("--store"),
                        noise_split=g("--noise-split"))


def t_tf(tmp: Path, store: Path, split: str) -> None:
    """Ablation bieu dien: --bieu-dien mexh/cmor tren cong thuc v8, ten nhom _tf-<ten>, evaluate doc lai
    dung bieu dien tu config, score_hust tu choi, ablation_tf.py tinh dung uoc luong diem va KTC ghep cap."""
    print("\n[ablation bieu dien] --bieu-dien, ten nhom, evaluate theo config, ablation_tf.py")
    import ablation_tf as AT
    import evaluate as E
    import train
    base = ["--store", "x", "--hybrid", "on", "--recipe", "v8", "--noise-split", split, "--seed", "2026", "--round", "2"]
    names = {t: train.run_name(train.get_args(base + ["--bieu-dien", t])) for t in ("morl", "mexh", "cmor")}
    check("ten nhom: morl giu nguyen ten v8, bien the them _tf-<ten>",
          names == {"morl": "resnet18_cbam1_pre1_bal0_hyb1_v8_r2", "mexh": "resnet18_cbam1_pre1_bal0_hyb1_v8_tf-mexh_r2",
                    "cmor": "resnet18_cbam1_pre1_bal0_hyb1_v8_tf-cmor_r2"}, str(names))
    check("mac dinh --bieu-dien la morl", train.get_args(base).bieu_dien == "morl")
    bad = 0
    for args in (["--store", "x", "--round", "0", "--hybrid", "on", "--recipe", "v6", "--bieu-dien", "mexh"],
                 ["--store", "x", "--round", "0", "--hybrid", "on", "--recipe", "v9", "--bang-tan", "full", "--noise-split", split,
                  "--bieu-dien", "cmor"],
                 base + ["--bieu-dien", "haar"]):
        try:
            train.get_args(args)
        except SystemExit:
            bad += 1
    check("--bieu-dien khac morl ngoai v8 / ten la -> tu choi", bad == 3)

    runs = tmp / "runs_tf"
    common = ["--store", str(store), "--out", str(runs), "--backbone", "resnet18", "--pretrained", "off",
              "--samples", "48", "--batch", "16", "--eval-batch", "64", "--workers", "0", "--min-epochs", "1",
              "--val-snr", "clean,0", "--test-snr", "clean,-5", "--hybrid", "on", "--seed", "2026", "--noise-split", split,
              "--recipe", "v8", "--round", "0", "--epochs", "1", "--p2v", "off"]
    out = train.main(common + ["--bieu-dien", "cmor"])
    cfg = json.loads((out / "config.json").read_text())
    check("train --bieu-dien cmor: ten _v8_tf-cmor, config ghi bieu_dien, co file giao thuc 2",
          out.name == "resnet18_cbam1_pre0_bal0_hyb1_v8_tf-cmor_r0_thu" and cfg["bieu_dien"] == "cmor"
          and (out / "preds_test_p2.csv.gz").is_file(), out.name)
    cp = tmp / "tf_eval" / out.name
    shutil.copytree(out, cp, ignore=shutil.ignore_patterns("preds_test_p2*", "metrics_test_p2*"))
    E.main(["--store", str(store), "--run", str(cp), "--workers", "0", "--batch", "64", "--noise", "noise15", "--noise-split", split])
    p0 = pd.read_csv(out / "preds_test_p2.csv.gz", dtype={"snr": str})
    p1 = pd.read_csv(cp / "preds_test_p2.csv.gz", dtype={"snr": str})
    pc = [f"p_{c}" for c in C.CLASSES]
    def lech(a_, b_):                             # train chi cham --test-snr (clean,-5); evaluate cham du 6 SNR
        mm = a_.merge(b_, on=["uid", "snr"], suffixes=("", "_b"))
        return float(np.abs(mm[pc].values - mm[[c + "_b" for c in pc]].values).max()) if len(mm) == len(a_) else 1.0
    e1 = lech(p0, p1)
    # CPU fp32 lech ~0; GPU chay AMP fp16 + cudnn.benchmark nen lech ~1e-3..1e-2, vi vay nguong theo thiet bi.
    tol = 2e-2 if torch.cuda.is_available() else 1e-4
    check(f"evaluate.py dung lai bieu dien cmor tu config: xac suat trung lan cham trong train (cung lo 64, nguong {tol:g})",
          e1 < tol, f"(lech {e1:.1e})")
    c2 = json.loads((cp / "config.json").read_text()); c2["bieu_dien"] = "morl"
    (cp / "config.json").write_text(json.dumps(c2))
    for f in ("preds_test_p2.csv.gz", "metrics_test_p2.json"):
        (cp / f).unlink()
    E.main(["--store", str(store), "--run", str(cp), "--workers", "0", "--batch", "64", "--noise", "noise15", "--noise-split", split])
    p2 = pd.read_csv(cp / "preds_test_p2.csv.gz", dtype={"snr": str})
    e2 = lech(p0, p2)
    check("doi bieu_dien trong config -> xac suat doi han (evaluate thuc su doc config)", e2 > max(10 * e1, 3 * tol), f"(lech {e2:.1e}, lech cung config {e1:.1e})")

    # ablation_tf.py: du lieu gia lap 5 vong, uoc luong diem = cach tinh chinh thuc, KTC ghep cap
    rng = np.random.default_rng(3)
    rows = []
    for r in range(5):
        for b in range(8):
            ds = ("pu", "cwru")[b % 2]
            lab = b % 4
            for f in range(2):
                for k in range(22):
                    for snr in AT.SNR_ALL:
                        rows.append((r, f"{ds}/r{r}b{b}f{f}.mat/{k}", snr, ds, f"{ds}:B{r}_{b}", lab))
    d0 = pd.DataFrame(rows, columns=["round", "uid", "snr", "dataset", "group", "label_id"])
    good = rng.random(len(d0)) < 0.7
    d0["pred"] = np.where(good, d0.label_id, (d0.label_id + 1 + rng.integers(0, 3, len(d0))) % 4)
    for k, c in enumerate(C.CLASSES):
        d0[f"p_{c}"] = np.where(d0.pred == k, 0.7, 0.1)
    d0.attrs["noise_sha"] = "x"
    d1 = d0.copy(); d1.attrs["noise_sha"] = "x"
    flip = (rng.random(len(d1)) < 0.15) & (d1.pred != d1.label_id)
    d1.loc[flip, "pred"] = d1.loc[flip, "label_id"]
    for k, c in enumerate(C.CLASSES):
        d1[f"p_{c}"] = np.where(d1.pred == k, 0.7, 0.1)
    T, info = AT.analyse({"morl": d0, "mexh": d1, "cmor": d0.copy()}, nboot=200, seed=1)
    c1 = np.mean([np.mean([engine.macro_f1(g.label_id.values, g.pred.values) for _, g in x.groupby("snr")])
                  for _, x in d0.groupby("round")])
    import chi_so_ban_ghi as BG
    deu = np.mean([BG.run_tables(x)[0].set_index("snr").loc[BG.SNR_CHINH, "acc_deu"].mean() for _, x in d0.groupby("round")])
    v = T.set_index(["bien_the", "chi_so"])["uoc_luong"]
    check("ablation_tf: Chi so 1 va ban ghi deu bo (W = 1) trung cach tinh chinh thuc",
          abs(v[("morl", "chi_so_1")] - c1) < 1e-12 and abs(v[("morl", "ban_ghi_deu_bo")] - deu) < 1e-12,
          f"{v[('morl', 'chi_so_1')]:.4f}/{c1:.4f} {v[('morl', 'ban_ghi_deu_bo')]:.4f}/{deu:.4f}")
    t = T.set_index(["bien_the", "chi_so"])
    check("ablation_tf: bien the tot hon -> Delta > 0, KTC > 0; bien the y het -> Delta = 0, tuong duong",
          t.loc[("mexh", "chi_so_1"), "delta_vs_T0"] > 0.01 and t.loc[("mexh", "chi_so_1"), "ci_thap"] > 0
          and t.loc[("mexh", "chi_so_1"), "ket_luan"] == "tot hon" and t.loc[("cmor", "chi_so_1"), "delta_vs_T0"] == 0
          and t.loc[("cmor", "ban_ghi_deu_bo"), "ket_luan"] == "tuong duong" and info["n_vong_bi"] == 40)
    try:
        AT.analyse({"morl": d0, "mexh": d1.iloc[:-1].copy()}, nboot=10); ok = False
    except SystemExit:
        ok = True
    check("ablation_tf: cua so test khac T0 -> tu choi (khong ghep cap)", ok)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="aip491_model_"))
    try:
        t_models(); t_gate(); t_overfit()
        t_ban_ghi(tmp)
        t_p3(tmp)
        t_p3_ci(tmp)
        runs = t_train(tmp)
        t_rall(runs, tmp / "store")
        t_known(tmp)
        t_select(runs)
        t_hybrid(tmp, tmp / "store", runs)
        t_v5(tmp, tmp / "store")
        t_v6(tmp, tmp / "store")
        t_v7(tmp, tmp / "store")
        v8 = t_v8(tmp)
        t_tf(tmp, v8[0], v8[1])
        t_v9b(tmp, *v8)
        t_v9a(tmp, *v8)
        t_p3_hust(tmp, v8[1], v8[2])
        t_gop(tmp, v8[1])
        t_hust(runs, tmp / "store")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSELFTEST MODEL PASS ({len(OK)} kiem tra)")


if __name__ == "__main__":
    main()
