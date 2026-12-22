"""train.py - huan luyen 1 mo hinh x 1 vong (moi phien Kaggle 1 lan chay), roi cham fold test.

Vi du:
  python train.py --store /kaggle/input/aip491-store/store_v41 --backbone resnet18 --round 0
  python train.py --store ... --backbone efficientnet_b0 --round 3 --cbam off      # doi chung khong CBAM
  python train.py --store ... --backbone resnet18 --round 0 --epochs 2 --samples 2000   # dot 0: do toc do

Vong r (0-4): test = fold r, val = fold r+1, train = 3 fold con lai (pipeline/dataset.round_split).
Vong -1 (moc doi chung "train don bo", ke hoach 6.2): --round -1 --train-sets cwru -> train TOAN BO cua so cv cua
cac bo duoc chon, KHONG co val (giu epoch cuoi, khong dung som), test = cua so cv cua cac bo KHONG duoc chon
(kiem tra cheo bo). Ten lan chay: <nhom>_dscwru_rall. Chi so so sanh chinh cua moc nay la HUST (score_hust.py).
Vong 0-4 voi --train-sets con (vd cwru,mfpt,ottawa): chi loc train/val; fold test giu nguyen 4 bo de so duoc voi mo hinh chinh.
--protocol known (CAP 1, "vong bi da biet, ban ghi moi"): chia theo known_split.py (PU theo lan do, bo khac theo
khoi thoi gian); moi vong bi co mat o ca train/val/test. Ten lan chay co duoi _known; KHONG dung de chon mo hinh.
--hybrid on (v4.2): mo hinh hybrid = anh CWT + 53 dac trung vat ly (dac_trung_torch.py) tinh tu CHINH cua so 1D dua vao
CWT; rpm hieu dung = rpm * he so co gian. Chuan hoa dac trung tinh tu 20 lo train dau tien (luu trong best.pt).
Ten nhom co them _hyb1 (vd convnext_tiny_cbam1_pre1_bal1_hyb1_r0). --hybrid off (mac dinh) = giu nguyen v4.1.
--recipe v5 (ke hoach v5, chot truoc): giu kien truc, chi doi CACH TRAIN: (1) nhieu mau tong hop (trang/hong/nau 20% moi
loai, pho ngau nhien 40%) thay nhieu trang; (2) val dung cung hon hop nhieu (seed co dinh theo cua so); (3) sampler hang doi
khong hoan lai + tran 2 lan/cua so/epoch; (4) seed tang cuong theo lan rut; (5) SpecAugment tren anh CWT (chi khi train).
Ten nhom them _v5 (vd efficientnet_b0_cbam1_pre1_bal1_hyb1_v5_r0). --recipe v42 (mac dinh) = giu nguyen v4.2.
--recipe v6 (ke hoach v6, chot truoc): = v5 + (A) TAT can bang lop (tu dat --balance off) + (B) chon checkpoint moi:
trong so EMA (decay 0.999) + log-loss val can bang theo lop (engine.balanced_nll), trung binh truot 3 epoch, chon NHO NHAT.
Dung som giu nguyen (min 8 epoch, patience 5) nhung theo tieu chi moi. Van luu best_f1.pt theo QUY TAC CU (F1 val, trong so
thuong) va cham test ca hai (file *_quytaccu) CHI de bao cao tac dung cua (B), khong dung de quyet dinh nhan v6.
Ten nhom: <backbone>_cbam1_pre1_bal0_hyb1_v6. Seed theo ke hoach: --seed 2026.
--recipe v7 (ke hoach v7, chot truoc): = v6 (y nguyen) + 14 dac trung tan so loi theo hinh hoc vong bi (BPFO/BPFI/BSF/FTF,
kurtogram rut gon; dac_trung_torch.FaultOrderFeatures, hinh_hoc_vong_bi.py) -> nhanh dac trung 53 -> 67. Bat buoc --hybrid on.
Dong nao trong train/val/test thieu hinh hoc -> dung (khong doan). Ten nhom: <backbone>_cbam1_pre1_bal0_hyb1_v7. Seed 2026.
--recipe v8 (ke hoach nhieu da dang, chot truoc 2026-12-14): = v6 (y nguyen) + NHIEU MOI khi train/val: moi cua so train
lay nhieu THAT (kho train: NOISEX-92 + Nonspeech, chia theo file bang chia_nhieu.py) voi xac suat --p-env (mac dinh 0.5),
con lai nhieu mau v8 (trang/hong/nau 15%, xanh 10%, tim 5%, pho ngau nhien 40%). Val: 1/2 nhieu that kho VAL + 1/2 nhieu mau,
co dinh theo uid (seed --seed), 10/0/-10 dB. Test = GIAO THUC 2: nhieu chi tu bo Noise15 (khong bao gio vao train/val),
ghi preds_test_p2.csv.gz + metrics_test_p2.json (KHONG ghi metrics_test.json: giao thuc 1 da lan nhieu train).
Bang phu: --p2v on -> cham them fold test voi nhieu that kho val (preds_test_p2v.csv.gz) de do khoang ho mien nhieu.
Bat buoc --hybrid on va --noise-split <noise_v8/noise_split.json>. Ten nhom <backbone>_cbam1_pre1_bal0_hyb1_v8; doi chung
--p-env 0 (A1, chi nhieu mau) -> _v8_env0, --p-env 1 (A3, chi nhieu that) -> _v8_env100.
--recipe v9 (ke hoach v9b, chot truoc 2026-12-17): = v8 (y nguyen, ban A2) + CHUAN HOA THEO BAC QUAY: moi doan tin hieu keo gian
ve --ref-rpm (900) truoc CWT va 53 dac trung (nhieu tron tren doan GOC truoc khi keo; tang cuong +-10% nhan vao he so keo;
nhanh dac trung nhan rpm hieu dung = rpm * he so). --bang-tan full (B1) / cat (B2, loc 2,47 kHz). Ten nhom
<backbone>_cbam1_pre1_bal0_hyb1_v9_full / _v9_cat. Ghi file giao thuc 2 nhu v8.
--bieu-dien mexh|cmor|stft (ablation bieu dien, ke hoach 22/12/2026, SAU HUST, chi bao cao): giu y nguyen --recipe v8, chi thay
buoc cua so -> he so thoi gian-tan so (cwt_core.make_tf). Ten nhom them _tf-<ten> (vd resnet18_cbam1_pre1_bal0_hyb1_v8_tf-mexh).
Mac dinh morl = khong doi gi (ten nhom, anh trung tung bit).
--backbone cnn1d (ablation T4): CNN 1D tren cua so z-score + 53 dac trung, bat buoc --recipe v8 --hybrid on --cbam off
--pretrained off; tu dat bieu dien 'raw' (khong tao anh); SpecAugment thay bang che doan thoi gian (engine.time_mask_1d).
Ten nhom cnn1d_cbam0_pre0_bal0_hyb1_v8.
Code KHONG doc du lieu HUST trong luc train (chi role = cv). HUST cham rieng bang score_hust.py.

Chon checkpoint: diem val moi epoch = macro-F1 tren val (nhieu trang) trung binh o --val-snr;
luu best.pt theo TRUNG BINH TRUOT 3 EPOCH cua diem nay (vong 2 chi co 1 vong bi ball trong val -> diem dao dong).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

import engine


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="thu muc store_v41")
    ap.add_argument("--pipeline", default=None, help="thu muc pipeline (mac dinh ../pipeline)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "efficientnet_b0", "convnext_tiny", "resnet50", "cnn1d"])
    ap.add_argument("--round", type=int, required=True, choices=range(-1, 5),
                    help="0-4: vong CV; -1: train toan bo cv cua --train-sets, khong val (moc doi chung 6.2)")
    ap.add_argument("--train-sets", default="all", help="all hoac danh sach con cua cwru,mfpt,pu,ottawa (vd: cwru)")
    ap.add_argument("--protocol", default="bearing", choices=["bearing", "known"],
                    help="bearing: cap 2 (v4.1, vong bi moi). known: cap 1 (vong bi da biet, ban ghi moi)")
    ap.add_argument("--hybrid", default="off", choices=["on", "off"],
                    help="on: v4.2 hybrid (anh CWT + 53 dac trung vat ly). off: v4.1 chi anh CWT")
    ap.add_argument("--recipe", default="v42", choices=["v42", "v5", "v6", "v7", "v8", "v9"],
                    help="v42: cach train v4.1/v4.2 (mac dinh). v5: nhieu mau + sampler khong lap + seed theo lan rut + SpecAugment")
    ap.add_argument("--noise-split", default=None, help="v8: duong dan noise_split.json (chia_nhieu.py --chia)")
    ap.add_argument("--p-env", type=float, default=0.5, help="v8: ty le cua so train dung nhieu that (A1: 0, A2: 0.5, A3: 1)")
    ap.add_argument("--ref-rpm", type=float, default=900.0, help="v9: toc do chuan (vong/phut) de keo gian truoc CWT")
    ap.add_argument("--bang-tan", default=None, choices=["full", "cat"],
                    help="v9: full = giu dai tan sau keo gian (B1); cat = loc thong thap 2,47 kHz (B2)")
    ap.add_argument("--bieu-dien", default="morl", choices=["morl", "mexh", "cmor", "stft"],
                    help="ablation bieu dien (chi voi --recipe v8): morl = mac dinh (CWT Morlet), mexh/cmor = CWT wavelet khac, stft")
    ap.add_argument("--p2v", default="on", choices=["on", "off"], help="v8: cham them fold test voi nhieu kho val (bang phu)")
    ap.add_argument("--cbam", default="on", choices=["on", "off"])
    ap.add_argument("--pretrained", default="on", choices=["on", "off"])
    ap.add_argument("--balance", default="on", choices=["on", "off"],
                    help="on: got PU + BalancedSampler (ball 15%%). off: doi chung 'gop 4 bo khong can bang'")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--min-epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--ma", type=int, default=3, help="so epoch cua trung binh truot")
    ap.add_argument("--samples", type=int, default=20000, help="so mau moi epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--warmup", type=float, default=1.0, help="so epoch warmup")
    ap.add_argument("--val-snr", default="10,0,-10")
    ap.add_argument("--val-pu-cap", default="on", choices=["on", "off"],
                    help="on: got PU trong val giong train (giu du vong bi va lop, bo lan do lap) de val nhanh hon. Test KHONG got")
    ap.add_argument("--test-snr", default="clean,10,5,0,-5,-10")
    ap.add_argument("--workers", type=int, default=engine.default_workers(),
                    help="so tien trinh nap du lieu (mac dinh 2 tren Windows, 4 tren Linux/Kaggle)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time-limit-h", type=float, default=11.0, help="dung train som de con kip cham test (Kaggle GPU: 12 h)")
    ap.add_argument("--resume", default=None, help="duong dan last.pt cua lan chay bi ngat")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)
    if a.recipe in ("v6", "v7", "v8", "v9") and a.balance != "off":
        print(f"  --recipe {a.recipe}: tu dat --balance off (thay doi A cua ke hoach v6)", flush=True)
        a.balance = "off"
    if a.recipe == "v7" and a.hybrid != "on":
        raise SystemExit("--recipe v7 can --hybrid on (14 dac trung moi nam trong nhanh dac trung)")
    if a.recipe in ("v8", "v9"):
        if a.hybrid != "on":
            raise SystemExit(f"--recipe {a.recipe} = v6 + nhieu moi: can --hybrid on (giong v6)")
        if not a.noise_split:
            raise SystemExit(f"--recipe {a.recipe} can --noise-split <noise_v8/noise_split.json> (chia_nhieu.py --chia)")
        if not 0.0 <= a.p_env <= 1.0:
            raise SystemExit("--p-env phai trong [0, 1]")
    elif a.p_env != 0.5 or a.noise_split:
        raise SystemExit("--p-env / --noise-split chi dung voi --recipe v8 / v9")
    if a.backbone == "cnn1d":
        if a.recipe != "v8" or a.hybrid != "on" or a.cbam != "off" or a.pretrained != "off" or a.bieu_dien != "morl":
            raise SystemExit("--backbone cnn1d (ablation T4) can --recipe v8 --hybrid on --cbam off --pretrained off, khong kem --bieu-dien")
        a.bieu_dien = "raw"                      # cua so 1D, khong tao anh
    if a.bieu_dien != "morl" and a.recipe != "v8":
        raise SystemExit("--bieu-dien khac morl chi dung voi --recipe v8 (ablation bieu dien tren cong thuc v8)")
    if a.recipe == "v9":
        if a.bang_tan is None:
            raise SystemExit("--recipe v9 can --bang-tan full (B1) hoac cat (B2)")
        if not a.ref_rpm > 0:
            raise SystemExit("--ref-rpm phai > 0")
    elif a.bang_tan is not None or a.ref_rpm != 900.0:
        raise SystemExit("--bang-tan / --ref-rpm chi dung voi --recipe v9")
    return a


def base_recipe(a) -> str:
    """Cong thuc du lieu/sampler gui sang pipeline: v6, v7 dung y nguyen du lieu cua v5 (pipeline khong biet v6/v7)."""
    r = getattr(a, "recipe", "v42")
    return "v5" if r in ("v5", "v6", "v7", "v8", "v9") else r


def uses_ema(a) -> bool:
    """v6, v7, v8: trong so EMA + chon checkpoint theo log-loss can bang + luu best_f1.pt doi chung."""
    return getattr(a, "recipe", "v42") in ("v6", "v7", "v8", "v9")


def is_v8(a) -> bool:
    """v8 (va v9 = v8 + chuan hoa bac quay): nhieu that (kho train) + nhieu mau v8; val v8val; test giao thuc 2 (Noise15)."""
    return getattr(a, "recipe", "v42") in ("v8", "v9")


def is_v9(a) -> bool:
    """v9b: v8 + keo gian moi doan ve --ref-rpm truoc CWT (dataset.with_order)."""
    return getattr(a, "recipe", "v42") == "v9"


def env_suffix(a) -> str:
    """v8: ten nhom doi chung theo ty le nhieu that (0.5 = v8 chinh, khong hau to)."""
    p = float(getattr(a, "p_env", 0.5))
    return "" if abs(p - 0.5) < 1e-9 else f"_env{int(round(p * 100))}"


def uses_fault(a) -> bool:
    """v7: them 14 dac trung tan so loi."""
    return getattr(a, "recipe", "v42") == "v7"


EMA_DECAY = 0.999


STANDARD = {"epochs": 25, "samples": 20000}     # cong thuc chinh thuc; khac di thi ten lan chay co hau to _thu


ALL_SETS = ("cwru", "mfpt", "pu", "ottawa")


def train_sets(a) -> tuple[str, ...]:
    if a.train_sets == "all":
        return ALL_SETS
    want = {s.strip().lower() for s in a.train_sets.split(",") if s.strip()}
    bad = want - set(ALL_SETS)
    if bad or not want:
        raise SystemExit(f"--train-sets khong hop le: {sorted(bad) or a.train_sets} (chon trong {ALL_SETS})")
    return tuple(s for s in ALL_SETS if s in want)


def is_trial(a) -> bool:
    return any(getattr(a, k) != v for k, v in STANDARD.items())


def group_base(a) -> str:
    base = f"{a.backbone}_cbam{int(a.cbam == 'on')}_pre{int(a.pretrained == 'on')}_bal{int(a.balance == 'on')}"
    base += "_hyb1" if getattr(a, "hybrid", "off") == "on" else ""
    base += {"v5": "_v5", "v6": "_v6", "v7": "_v7"}.get(getattr(a, "recipe", "v42"), "")
    if is_v9(a):
        ref = float(getattr(a, "ref_rpm", 900.0))
        base += f"_v9_{a.bang_tan}" + ("" if ref == 900.0 else f"_ref{int(round(ref))}") + env_suffix(a)
    elif is_v8(a):
        base += "_v8" + env_suffix(a)
    base += tf_suffix(a)
    sets = train_sets(a)
    return base + ("" if sets == ALL_SETS else "_ds" + "-".join(sets)) + ("_known" if a.protocol == "known" else "")


def tf_suffix(a) -> str:
    """Ablation bieu dien: '' voi morl (mac dinh, giu ten nhom cu), '_tf-<ten>' voi mexh/cmor/stft."""
    t = getattr(a, "bieu_dien", "morl")
    return "" if t in ("morl", "raw") else f"_tf-{t}"            # raw: ten backbone cnn1d da phan biet


def run_name(a) -> str:
    return group_base(a) + ("_rall" if a.round == -1 else f"_r{a.round}") + ("_thu" if is_trial(a) else "")


def make_split(m, a) -> dict:
    """Chi so train/val/test cho vong a.round va cac bo a.train_sets (chi role = cv)."""
    from dataset import round_split
    sets = train_sets(a)
    cv = m["role"].values == "cv"
    ins = np.isin(m["dataset"].values, sets)
    if a.protocol == "known":
        if a.round == -1 or sets != ALL_SETS:
            raise SystemExit("--protocol known chi dung voi --round 0-4 va du 4 bo")
        from known_split import known_split
        return known_split(m, a.round)
    if a.round == -1:
        if sets == ALL_SETS:
            raise SystemExit("--round -1 can --train-sets la tap con (vd cwru): train het 4 bo thi khong con gi de test")
        return {"train": np.where(cv & ins)[0], "val": np.array([], dtype=int), "test": np.where(cv & ~ins)[0]}
    sp = round_split(m, a.round)
    return {"train": sp["train"][ins[sp["train"]]], "val": sp["val"][ins[sp["val"]]], "test": sp["test"]}


def split_stats(m, idx) -> dict:
    s = m.iloc[idx]
    return {"windows": int(len(s)),
            "windows_per_class": {c: int(v) for c, v in s["label"].value_counts().items()},
            "bearings_per_class": {c: int(v) for c, v in s.groupby("label")["group"].nunique().items()}}


def main(argv=None) -> Path:
    a = get_args(argv)
    engine.add_pipeline_path(a.pipeline)
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from cwt_core import make_tf, windows_to_images
    from dataset import BalancedSampler, Store, TrainSet, pu_cap_mask, repeat_stats
    from models import build_model, count_params
    import evaluate as E

    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out = Path(a.out) / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {out.name} | thiet bi {dev} | AMP {amp}", flush=True)

    # ---------------- du lieu
    st = Store(a.store)
    if is_v9(a):                                 # v9b: moi cua so train/val/test keo gian ve ref_rpm (dataset.with_order)
        from dataset import with_order
        st = with_order(st, {"recipe": "v9", "ref_rpm": a.ref_rpm, "bang_tan": a.bang_tan})
        print(f"  v9b: chuan hoa theo bac quay ve {a.ref_rpm:g} v/ph, dai tan {a.bang_tan}", flush=True)
    m = st.m
    sp = make_split(m, a)
    assert set(m["role"].values[np.r_[sp["train"], sp["val"], sp["test"]]]) == {"cv"}, "HUST lot vao train/val/test"
    if a.protocol == "known":
        from known_split import coverage, overlaps
        cov_tr = coverage(m, sp["train"], extend=True)
        assert overlaps(cov_tr, coverage(m, sp["test"], False)) == 0 and overlaps(cov_tr, coverage(m, sp["val"], False)) == 0, \
            "ro ri cap 1: doan mau chung giua train va val/test"
    else:
        assert not set(m["group"].values[sp["train"]]) & set(m["group"].values[sp["test"]]), "ro ri train/test"
    no_val = len(sp["val"]) == 0
    if a.balance == "on":
        if a.protocol == "known":
            from known_split import pu_cap_idx
            tr = pu_cap_idx(m, sp["train"], 5, a.seed)
        else:
            tr = sp["train"][pu_cap_mask(m)[sp["train"]]]
        sampler = BalancedSampler(m, tr, n_samples=a.samples, seed=a.seed, mode=base_recipe(a))
    else:
        tr = sp["train"]
        g = torch.Generator().manual_seed(a.seed)
        sampler = _IndexSampler(tr, a.samples, g, mode=base_recipe(a))
    v5 = base_recipe(a) == "v5"           # v5 va v6: nhieu mau, sampler khong hoan lai, SpecAugment
    v6 = uses_ema(a)                     # v6 va v7: EMA + log-loss can bang (v7 giu y nguyen quy tac v6)
    fault = uses_fault(a)
    rep_stats = repeat_stats(m, sampler)          # thong ke lap mau epoch 0 (khong doi trang thai sampler)
    st_light = engine.light_store(st)           # train/val chi dung nhieu trang: khong chep kho nhieu vao tien trinh con
    hybrid = a.hybrid == "on"
    rpm_rows = engine.rpm_table(st, fault=fault, need=np.r_[sp["train"], sp["val"], sp["test"]])   # v7: [N,5]
    v8 = is_v8(a)
    pools, nsplit = {}, None
    if v8:                                       # kho nhieu train/val (memmap), KHONG BAO GIO mo kho test o day
        from chia_nhieu import ensure_pools, load_split
        nsplit = load_split(a.noise_split)
        pools = ensure_pools(st.bank, nsplit, Path(a.out) / "_noise_v8", roles=("train", "val"))
        assert set(pools) == {"train", "val"} and pools["train"].role == "train" and pools["val"].role == "val"
        assert st_light.bank is None, "v8: tien trinh con khong duoc mang noise_bank (co Noise15)"
        print(f"  v8: ban chia nhieu {nsplit['sha256'][:16]}... | p_env {a.p_env} | train {len(pools['train'].names)} file, "
              f"val {len(pools['val'].names)} file, test (Noise15) {len(nsplit['test'])} file chi dung khi cham", flush=True)
    train_ds = TrainSet(st_light, seed=a.seed, return_scale=hybrid, recipe="v8" if v8 else base_recipe(a),
                        **({"pool": pools["train"], "p_env": a.p_env} if v8 else {}))
    dl = DataLoader(train_ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=False)
    val_snrs = engine.parse_snrs(a.val_snr)
    if a.val_pu_cap == "off":
        val_idx = sp["val"]
    elif a.protocol == "known":
        from known_split import pu_cap_idx
        val_idx = pu_cap_idx(m, sp["val"], 2, a.seed)     # val cap 1 co 4 lan do/dieu kien: giu 2 cho nhanh
    else:
        val_idx = sp["val"][pu_cap_mask(m)[sp["val"]]]
    val_kind = "v8val" if v8 else ("colored" if v5 else "white")
    val_loader = None if no_val else engine.make_loader(
        engine.MultiSNRSet(st_light, val_idx, val_snrs, val_kind, base_seed=a.seed, pool=pools.get("val")),   # v5: val cung hon hop nhieu
        a.eval_batch, a.workers, dev, persistent=True)   # tao 1 lan, dung lai moi epoch
    cwt = make_tf(getattr(a, "bieu_dien", "morl"), device=dev)       # morl = MorletCWT y nguyen
    if getattr(a, "bieu_dien", "morl") != "morl":
        print(f"  ablation bieu dien: {a.bieu_dien} (sau HUST, chi bao cao)", flush=True)

    # ---------------- mo hinh
    model = build_model(a.backbone, a.cbam == "on", a.pretrained == "on", a.dropout, hybrid=hybrid, fault=fault).to(dev)
    if hybrid and not a.resume:
        feat_stats(model, dl, sampler, train_ds, rpm_rows, dev)
    new_ids = {id(p) for p in model.new_parameters()}
    old = [p for p in model.parameters() if id(p) not in new_ids]
    opt = torch.optim.AdamW([{"params": old, "lr": a.lr_backbone}, {"params": model.new_parameters(), "lr": a.lr_head}],
                            weight_decay=a.wd)
    steps_ep = len(dl)
    total, warm = a.epochs * steps_ep, max(1, int(a.warmup * steps_ep))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    cfg = {**vars(a), "recipe": a.recipe, "val_noise": val_kind,
           "noise_split_sha256": nsplit["sha256"] if v8 else None, "test_protocol": "p2_noise15" if v8 else "p1_env",
           "noise_files": {r: len(nsplit[r]) for r in ("train", "val", "test", "loai")} if v8 else None, "repeat_stats_epoch0": rep_stats, "selection_rule": "ema_balanced_nll_ma" if v6 else "val_f1_ma", "ema_decay": EMA_DECAY if v6 else None, "hybrid": hybrid, "fault_feats": fault, "cbam": a.cbam == "on", "pretrained": a.pretrained == "on", "balance": a.balance == "on",
           "run_name": out.name, "group": group_base(a) + ("_thu" if is_trial(a) else ""),
           "train_sets": list(train_sets(a)), "protocol": a.protocol, "trial": is_trial(a), "params": count_params(model),
           "manifest_sha256": st.info.get("manifest_sha256"), "code_sha256": engine.code_sha(),
           "torch": torch.__version__, "python": platform.python_version(),
           "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "train": split_stats(m, tr), "val": split_stats(m, val_idx), "val_full_windows": int(len(sp["val"])), "test": split_stats(m, sp["test"])}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  tham so {cfg['params']:,} | train {len(tr):,} cua so (moi epoch rut {a.samples:,}) | "
          f"val {len(val_idx):,} (truoc got PU {len(sp['val']):,}) | test {len(sp['test']):,}", flush=True)
    print(f"  lap mau epoch 0: trung binh {rep_stats['mean']:.2f} lan/cua so, toi da {rep_stats['max']}, "
          f"{rep_stats['share_windows_over_2'] * 100:.1f}% cua so > 2 lan | recipe {a.recipe}", flush=True)
    print(f"  vong bi ball: train {cfg['train']['bearings_per_class'].get('ball', 0)}, "
          f"val {cfg['val']['bearings_per_class'].get('ball', 0)}, test {cfg['test']['bearings_per_class'].get('ball', 0)}")

    hist, start, best_ma, best_ep, bad = [], 0, float("-inf"), -1, 0      # -inf: v6 so sanh -log-loss (am)
    best_ma_f1, best_ep_f1 = -1.0, -1                      # v6: quy tac cu (F1 val, trong so thuong) -> best_f1.pt
    ema = engine.Ema(model, EMA_DECAY) if v6 else None      # tao SAU feat_stats: EMA giu nguyen feat_mu/feat_sd
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        hist, start, best_ma, best_ep, bad = ck["hist"], ck["epoch"] + 1, ck["best_ma"], ck["best_ep"], ck["bad"]
        if v6:
            ema.load_state_dict(ck["ema"]); best_ma_f1, best_ep_f1 = ck["best_ma_f1"], ck["best_ep_f1"]
        print(f"  tiep tuc tu epoch {start}", flush=True)

    limit = a.time_limit_h * 3600
    for ep in range(start, a.epochs):
        te = time.time()
        sampler.set_epoch(ep); train_ds.set_epoch(ep)
        spec_gen = torch.Generator().manual_seed(a.seed * 1000 + ep) if v5 else None
        model.train()
        loss_sum, n_sum, correct = torch.zeros((), device=dev), 0, torch.zeros((), device=dev, dtype=torch.long)
        for batch in dl:
            x, y, i = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True), batch[2]
            rpm = engine.scale_rpm(rpm_rows[i], batch[3]).to(dev) if hybrid else None     # rpm hieu dung sau co gian
            with torch.no_grad():
                img = windows_to_images(x, cwt, already_normalized=True)
                if v5:
                    img = (engine.time_mask_1d(img, spec_gen) if img.dim() == 3        # cnn1d: che doan thoi gian
                           else engine.spec_augment(img, spec_gen))   # chi khi train; val/test khong che
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = engine.forward(model, img, x, rpm)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            if v6:
                ema.update(model)
            loss_sum += loss.detach().float() * len(y); n_sum += len(y); correct += (logits.argmax(1) == y).sum()
        t_train = time.time() - te

        tv = time.time()
        row = {"epoch": ep, "train_loss": float(loss_sum) / n_sum, "train_acc": int(correct) / n_sum,
               "lr_backbone": opt.param_groups[0]["lr"], "gammas": model.cbam_gammas()}
        f1s = []
        P, Y, _, S = engine.predict(model, val_loader, cwt, dev, amp, rpm_rows) if not no_val else (None, None, None, None)
        for k, s in enumerate([] if no_val else val_snrs):
            g = S == k
            pr = P[g].argmax(1)
            f1 = engine.macro_f1(Y[g], pr)
            row[f"val_f1_{s}"] = f1; row[f"val_ball_recall_{s}"] = engine.recalls(Y[g], pr)[3]
            f1s.append(f1)
        row["val_score"] = float(np.mean(f1s)) if f1s else float("nan")       # F1 val, trong so thuong (quy tac cu)
        if v6 and not no_val:                                                  # quy tac moi: trong so EMA, log-loss can bang
            Pe, Ye, _, Se = engine.predict(ema.model, val_loader, cwt, dev, amp, rpm_rows)
            nll = [engine.balanced_nll(Ye[Se == k], Pe[Se == k]) for k in range(len(val_snrs))]
            row["val_nll_ema"] = float(np.mean(nll))
            row["val_f1_ema"] = float(np.mean([engine.macro_f1(Ye[Se == k], Pe[Se == k].argmax(1)) for k in range(len(val_snrs))]))
            row["val_sel"] = -row["val_nll_ema"]          # lon hon = tot hon (de dung chung logic so sanh)
        else:
            row["val_sel"] = row["val_score"]
        hist.append(row)
        ma = float(np.mean([h["val_sel"] for h in hist[-a.ma:]])) if not no_val else float("nan")
        row["val_ma"] = ma
        if v6 and not no_val:
            ma_f1 = float(np.mean([h["val_score"] for h in hist[-a.ma:]]))
            row["val_ma_f1"] = ma_f1
            if ma_f1 > best_ma_f1 + 1e-6:                 # quy tac cu: chi de doi chung, khong anh huong dung som
                best_ma_f1, best_ep_f1 = ma_f1, ep
                torch.save({"model": model.state_dict(), "epoch": ep, "val_ma": ma_f1, "config": cfg, "rule": "val_f1_ma"},
                           out / "best_f1.pt")
        row["t_train_s"], row["t_val_s"] = t_train, time.time() - tv
        improved = no_val or ma > best_ma + 1e-6        # khong co val: best.pt = epoch moi nhat (cuoi cung)
        if improved:
            best_ma, best_ep, bad = ma, ep, 0
            sel_model = ema.model if v6 else model
            torch.save({"model": sel_model.state_dict(), "epoch": ep, "val_ma": ma, "config": cfg,
                        "rule": cfg["selection_rule"]}, out / "best.pt")
        else:
            bad += 1
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": ep, "hist": hist, "best_ma": best_ma,
              "best_ep": best_ep, "bad": bad}
        if v6:
            ck.update({"ema": ema.state_dict(), "best_ma_f1": best_ma_f1, "best_ep_f1": best_ep_f1})
        torch.save(ck, out / "last.pt")
        _write_hist(out, hist)
        print(f"  ep {ep:2d} | loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | val {row['val_score']:.4f} "
              f"{'nll_ema %.4f ' % row['val_nll_ema'] if 'val_nll_ema' in row else ''}"
              f"ma{a.ma} {ma:.4f}{' *' if improved else ''} | gamma {['%.3f' % g for g in row['gammas']]} | "
              f"{t_train:.0f}s + {row['t_val_s']:.0f}s", flush=True)
        if not no_val and ep + 1 >= a.min_epochs and bad >= a.patience:
            print(f"  dung som: {a.patience} epoch khong tot hon (tot nhat epoch {best_ep})"); break
        elapsed = time.time() - t0
        if elapsed + t_train + 3.5 * row["t_val_s"] > limit:
            print(f"  dung vi sap het {a.time_limit_h} h (tot nhat epoch {best_ep})"); break

    # ---------------- cham fold test bang best.pt (giao thuc 1: Store day du co kho nhieu; v8: giao thuc 2, Noise15)
    del val_loader, dl
    print(f"== cham test (best epoch {best_ep}" + (", khong co val: dung epoch cuoi)" if no_val else f", ma{a.ma} = {best_ma:.4f})")
          + (f" | test = cac bo ngoai {cfg['train_sets']}" if a.round == -1 else ""), flush=True)
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    test_snrs = engine.parse_snrs(a.test_snr)
    if v8:                                       # giao thuc 2: kho test (Noise15) CHI duoc mo o day, sau khi train xong
        from noise import NoisePool
        t_store, t_kind, t_kw, tag = st_light, "p2", {"pool": NoisePool.from_bank(st.bank, nsplit, "test")}, "_p2"
        print(f"   giao thuc 2: nhieu test tu {len(t_kw['pool'].names)} file Noise15 (SHA tung file khop ban chia)", flush=True)
    else:                                        # giao thuc 1 (v4.1-v7): nhieu moi truong tu ca kho 130 file
        t_store, t_kind, t_kw, tag = st, "env", {}, ""
    d = E.evaluate_model(model, t_store, sp["test"], test_snrs, t_kind, cwt, dev, a.eval_batch, a.workers, amp, **t_kw)
    met = E.save(out, d, suffix=tag)
    met.update({"best_epoch": best_ep, "best_val_ma": None if no_val else best_ma, "train_sets": cfg["train_sets"], "protocol": a.protocol, "params": cfg["params"],
                "gammas_best": model.cbam_gammas(), "hybrid": hybrid, "minutes": (time.time() - t0) / 60,
                "test_protocol": cfg["test_protocol"]})
    if hybrid:
        met["branch_weight_norms"] = model.branch_weight_norms()
        print(f"  do lon trong so lop cuoi theo nhanh: {met['branch_weight_norms']}", flush=True)
    met["selection_rule"] = cfg["selection_rule"]
    if v8 and a.p2v == "on":
        # bang phu: cung fold test, cung best.pt, nhieu that tu kho VAL (file chua thay, cung mien) -> khoang ho mien nhieu
        print("== bang phu p2v: fold test voi nhieu that kho val (do khoang ho mien nhieu, CHI bao cao)", flush=True)
        d3 = E.evaluate_model(model, st_light, sp["test"], [s for s in test_snrs if s != "clean"], "p2v", cwt, dev,
                              a.eval_batch, a.workers, amp, pool=pools["val"])
        m3 = E.save(out, d3, suffix="_p2v")
        met["p2v"] = {"macro_f1_mean_noisy": m3["macro_f1_mean_snr"], "chi_de_bao_cao": True}
    if v6 and not no_val and (out / "best_f1.pt").is_file():
        # doi chung trong cung lan chay: checkpoint theo quy tac cu. CHI de bao cao, file rieng *_quytaccu.
        print(f"== cham test doi chung: quy tac cu (F1 val, trong so thuong, best epoch {best_ep_f1})", flush=True)
        model.load_state_dict(torch.load(out / "best_f1.pt", map_location=dev, weights_only=False)["model"])
        d2 = E.evaluate_model(model, t_store, sp["test"], test_snrs, t_kind, cwt, dev, a.eval_batch, a.workers, amp, **t_kw)
        m2 = E.save(out, d2, suffix=tag + "_quytaccu")
        m2.update({"best_epoch": best_ep_f1, "best_val_ma": best_ma_f1, "selection_rule": "val_f1_ma", "chi_de_bao_cao": True})
        (out / f"metrics_test{tag}_quytaccu.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
        met["quytaccu"] = {"best_epoch": best_ep_f1, "macro_f1_mean_snr": m2["macro_f1_mean_snr"]}
        print(f"   quy tac cu: Chi so 1 {m2['macro_f1_mean_snr']:.4f} | quy tac moi (chinh thuc): {met['macro_f1_mean_snr']:.4f}", flush=True)
    met["minutes"] = (time.time() - t0) / 60
    (out / f"metrics_test{tag}.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
    print(f"== xong {out.name} sau {met['minutes']:.1f} phut", flush=True)
    return out


def feat_stats(model, dl, sampler, train_ds, rpm_rows, dev, n_batches: int = 20) -> None:
    """Trung binh / do lech 53 (v7: 67) dac trung tu n_batches lo train dau tien (co tang cuong + nhieu trang, epoch 0).
    Chi dung du lieu TRAIN; ket qua nam trong state_dict (feat_mu, feat_sd) nen test/HUST dung y nguyen."""
    import torch
    sampler.set_epoch(0); train_ds.set_epoch(0)
    F = []
    with torch.no_grad():
        for k, batch in enumerate(dl):
            if k >= n_batches:
                break
            x = batch[0].to(dev)
            F.append(model.phys(x, engine.scale_rpm(rpm_rows[batch[2]], batch[3]).to(dev)).float())
    F = torch.cat(F)
    model.set_feature_stats(F)
    print(f"  chuan hoa dac trung tu {len(F):,} mau train: |mu| tb {model.feat_mu.abs().mean():.3f}, sd tb {model.feat_sd.mean():.3f}", flush=True)


class _IndexSampler:
    """Rut ngau nhien n chi so tu idx, khong can bang (doi chung --balance off).
    v42: co hoan lai, tra chi so dong. v5: KHONG hoan lai (noi cac hoan vi), tra (dong, epoch, lan rut)."""

    def __init__(self, idx, n, gen, mode: str = "v42"):
        self.idx, self.n, self.seed, self.epoch, self.mode = np.asarray(idx), n, int(gen.initial_seed()), 0, mode

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n

    def __iter__(self):
        if self.mode == "v5":
            rng = np.random.default_rng([self.seed, self.epoch, 5])
            reps = -(-self.n // len(self.idx))
            rows = np.concatenate([self.idx[rng.permutation(len(self.idx))] for _ in range(reps)])[:self.n]
            return iter([(int(r), int(self.epoch), k) for k, r in enumerate(rows)])
        rng = np.random.default_rng([self.seed, self.epoch])
        return iter(self.idx[rng.integers(0, len(self.idx), self.n)].tolist())


def _write_hist(out: Path, hist: list[dict]) -> None:
    import pandas as pd
    rows = [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in h.items()} for h in hist]
    pd.DataFrame(rows).to_csv(out / "history.csv", index=False)


if __name__ == "__main__":
    main()
