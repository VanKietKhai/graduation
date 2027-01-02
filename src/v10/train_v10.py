"""Train CNN v10 (mac dinh ResNet18; --backbone efficientnet_b0 | convnext_tiny): cong thuc v8 + cac cong tac cua Buoc 1-3. Moi cong tac tat = dung cong thuc v8.

  Buoc 1: python train_v10.py --store <store> --noise-split <noise_split.json> --round 0 --buoc 1
  Buoc 2: ... --buoc 2      (Buoc 1 + anh 3 kenh)
  Buoc 3: ... --buoc 3      (Buoc 2 + MixStyle)
  Thu nhanh, khong luu gi: them --thu   (3 lo train + 2 lo val, in hinh dang tensor, ty le PU, toc do)
Tat rieng mot thanh phan: --eq-p 0 | --la-tau 0 | --can-bo tat | --anh jet | --mixstyle 0
Train xong la dung: KHONG cham fold test, KHONG doc HUST (6204/6205 cham bang cham_dev_v10.py; 6206-6208 bi khoa).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

import chung_v10 as C
import engine
import khoa_hust_v10 as K

MAC_DINH = {0: dict(can_bo="tat", la_tau=0.0, eq_p=0.0, anh="jet", mixstyle=0.0),
            1: dict(can_bo="tran", la_tau=0.5, eq_p=0.5, anh="jet", mixstyle=0.0),
            2: dict(can_bo="tran", la_tau=0.5, eq_p=0.5, anh="3kenh", mixstyle=0.0),
            3: dict(can_bo="tran", la_tau=0.5, eq_p=0.5, anh="3kenh", mixstyle=0.5)}


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--round", type=int, required=True, choices=range(5))
    ap.add_argument("--buoc", type=int, required=True, choices=range(4), help="0 = v8 y nguyen (doi chung)")
    ap.add_argument("--backbone", default="resnet18", choices=C.MO_HINH)
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--can-bo", choices=["tat", "tran", "can"])
    ap.add_argument("--pu-max", type=float, default=0.45)
    ap.add_argument("--la-tau", type=float, help="tau_train trong [0.5, 0.8]; 0 = tat")
    ap.add_argument("--eq-p", type=float, help="xac suat doi pho 1D; 0 = tat")
    ap.add_argument("--eq-db", default="6,12", help="khoang |G| dB")
    ap.add_argument("--anh", choices=["jet", "3kenh"])
    ap.add_argument("--kenh-b", default="cao", choices=["cao", "delta"])
    ap.add_argument("--mixstyle", type=float, help="xac suat MixStyle moi lop; 0 = tat")
    ap.add_argument("--mix-alpha", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    ap.add_argument("--pretrained", default="on", choices=["on", "off"])
    ap.add_argument("--thu", action="store_true", help="smoke-test: khong luu gi")
    ap.add_argument("--tiep-tuc", action="store_true", help="chay tiep tu last.pt cua lan chay bi ngat")
    a = ap.parse_args(argv)
    for k, v in MAC_DINH[a.buoc].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.eq_db = tuple(float(x) for x in str(a.eq_db).split(","))
    if a.la_tau and not 0.5 <= a.la_tau <= 0.8:
        raise SystemExit("--la-tau phai la 0 hoac trong [0.5, 0.8] (khoang cua ke hoach v10)")
    if a.can_bo != "tat" and not 0 < a.pu_max <= 0.45:
        raise SystemExit("--pu-max phai trong (0, 0.45]")
    if a.mixstyle and a.backbone != "resnet18":
        raise SystemExit("MixStyle v10 moi cai cho ResNet18; mo hinh khac lam o Buoc 3")
    if len(a.eq_db) != 2:
        raise SystemExit("--eq-db can 2 so, vd 6,12")
    return a


def ten_chay(a) -> str:
    """v10_b<buoc>_<cong tac dang bat>_r<vong>. Khong trung ten v8 hay nhanh v10 cu (..._v10-...)."""
    p = [f"v10_b{a.buoc}", a.backbone]
    if a.can_bo != "tat":
        p.append(f"{a.can_bo}{round(a.pu_max * 100)}")
    if a.la_tau:
        p.append(f"la{round(a.la_tau * 100)}")
    if a.eq_p:
        p.append(f"eq{a.eq_db[0]:g}-{a.eq_db[1]:g}p{round(a.eq_p * 100)}")
    if a.anh != "jet":
        p.append(f"3kenh-{a.kenh_b}")
    if a.mixstyle:
        p.append(f"mix{round(a.mixstyle * 100)}a{a.mix_alpha:g}")
    if (a.epochs, a.samples, a.batch, a.pretrained) != (25, 20000, 64, "on"):
        p.append("thunho")
    return "_".join(p) + f"_r{a.round}"


def sha_code() -> str:
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sorted(C.HERE.glob("*.py")))).hexdigest()


def du_doan(model, loader, tao_anh, dev, rpm_rows, toi_da=None):
    """Nhu engine.predict nhung dung bo tao anh v10. -> (P [N,4], nhan, dong, so thu tu SNR)."""
    import torch
    model.eval()
    P, Y, R, S = [], [], [], []
    with torch.no_grad():
        for b, (x, y, r, s) in enumerate(loader):
            if toi_da and b >= toi_da:
                break
            x = x.to(dev, non_blocking=True)
            img = tao_anh(x)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda" and engine.fp16_duoc(model)):
                z = model(img, x, rpm_rows[r].to(dev))
            P.append(torch.softmax(z.float(), 1).cpu().numpy())
            Y.append(y.numpy()); R.append(r.numpy()); S.append(s.numpy())
    return tuple(np.concatenate(v) for v in (P, Y, R, S))


def main(argv=None):
    a = get_args(argv)
    import torch
    from torch.utils.data import DataLoader
    from anh_v10 import TaoAnh
    from chia_nhieu import ensure_pools, load_split
    from dataset import pu_cap_mask
    from doi_pho_v10 import TrainSetV10
    from lay_mau_v10 import CanBo, ty_le, ty_le_lop
    from loss_v10 import LossBuLop
    from mixstyle_v10 import gan
    from models import build_model, count_params

    t0 = time.time()
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out = Path(a.out) / ten_chay(a)
    if not a.thu:
        if out.exists() and not a.tiep_tuc:
            raise SystemExit(f"{out} da co: khong ghi de. Dung --tiep-tuc neu lan chay bi ngat, hoac doi --out")
        if a.tiep_tuc and not (out / "last.pt").is_file():
            raise SystemExit(f"khong co {out / 'last.pt'} de chay tiep")
    print(f"== {out.name} | {torch.cuda.get_device_name(0) if amp else 'cpu'}{' | CHAY THU, khong luu' if a.thu else ''}", flush=True)

    # ---------------- du lieu (hust_test da bi khoa trong StoreKhoa)
    st = K.mo_store(a.store)
    m, sp = st.m, K.chia_vong(st, a.round)
    tr = sp["train"]
    if a.can_bo == "tat":
        sampler = _TuNhien(tr, a.samples, C.SEED)
    else:
        sampler = CanBo(m, tr, a.samples, C.SEED, a.can_bo, a.pu_max)
    pi, bo = ty_le_lop(m, sampler), ty_le(m, sampler, "dataset", 1)
    nsp = load_split(a.noise_split)
    pools = ensure_pools(st.bank, nsp, Path(a.out) / "_noise_v8", roles=("train", "val"))
    nhe = engine.light_store(st)
    ds = TrainSetV10(nhe, C.SEED, pools["train"], 0.5, a.eq_p, a.eq_db)
    kw = dict(num_workers=a.workers, pin_memory=amp)
    dl = DataLoader(ds, batch_size=a.batch, sampler=sampler, drop_last=True, **kw)
    val_idx = sp["val"][pu_cap_mask(m)[sp["val"]]]                                    # nhu v8
    vl = engine.make_loader(engine.MultiSNRSet(nhe, val_idx, C.VAL_SNRS, "v8val", base_seed=C.SEED, pool=pools["val"]),
                            128, a.workers, dev, persistent=True)
    rpm = engine.rpm_table(st, need=np.r_[tr, sp["val"]])
    tao_anh = TaoAnh(a.anh, dev, a.kenh_b)
    ma_bo = {d: i for i, d in enumerate(sorted(set(m["dataset"].values[tr])))}
    mien = np.array([ma_bo.get(d, -1) for d in m["dataset"].values])

    # ---------------- mo hinh (nhu v8)
    model = build_model(a.backbone, True, a.pretrained == "on", 0.2, hybrid=True).to(dev)
    sampler.set_epoch(0); ds.set_epoch(0)
    with torch.no_grad():
        F = [model.phys(b[0].to(dev), (rpm[b[2]] * b[3]).to(dev)).float() for _, b in zip(range(3 if a.thu else 20), dl)]
    model.set_feature_stats(torch.cat(F))
    new = {id(p) for p in model.new_parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in new], "lr": 1e-4},
                             {"params": model.new_parameters(), "lr": 1e-3}], weight_decay=0.05)
    buoc_ep = len(dl)
    tong, warm = a.epochs * buoc_ep, max(1, buoc_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, tong - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = LossBuLop(pi, a.la_tau).to(dev)
    ema = engine.Ema(model, 0.999)                                                    # tao truoc MixStyle: EMA khong mang hook
    so_ts = count_params(model)
    ms = gan(model, a.mixstyle, a.mix_alpha, C.SEED + a.round) if a.mixstyle else None
    assert count_params(model) == so_ts

    cfg = {**vars(a), "run_name": out.name, "recipe": "v10", "nen": "v8", "seed": C.SEED, "cbam": True, "hybrid": True,
           "params": so_ts, "ty_le_bo_epoch0": bo, "ty_le_lop_sampler": pi.tolist(), "noise_split_sha256": nsp["sha256"],
           "manifest_sha256": st.info.get("manifest_sha256"), "sha_code_v10": sha_code(), "sha_code_model": engine.code_sha(),
           "torch": torch.__version__, "python": platform.python_version(),
           "device": torch.cuda.get_device_name(0) if amp else "cpu", "cham_fold_test": False, "hust_6206_6208": "khoa cung",
           "so_cua_so": {"train": len(tr), "val": len(val_idx)}}
    print("  ty le bo du lieu / epoch: " + ", ".join(f"{k} {v:.1%}" for k, v in bo.items())
          + " | lop: " + ", ".join(f"{c} {v:.1%}" for c, v in zip(("normal", "outer", "inner", "ball"), pi)), flush=True)
    if not a.thu:
        out.mkdir(parents=True, exist_ok=True)
        if not a.tiep_tuc:
            (out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")

    hist, bat_dau, best, best_ep, xau = [], 0, float("-inf"), -1, 0
    if a.tiep_tuc:
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        if json.loads((out / "config.json").read_text(encoding="utf-8"))["sha_code_v10"] != cfg["sha_code_v10"]:
            raise SystemExit("code v10 da doi so voi luc bat dau lan chay nay: khong chay tiep")
        for o, k in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler"), (ema, "ema")):
            o.load_state_dict(ck[k])
        hist, bat_dau, best, best_ep, xau = ck["hist"], ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["xau"]

    for ep in range(bat_dau, 1 if a.thu else a.epochs):
        te = time.time()
        sampler.set_epoch(ep); ds.set_epoch(ep)
        gen = torch.Generator().manual_seed(C.SEED * 1000 + ep)
        model.train()
        tl, n = torch.zeros((), device=dev), 0
        for b, (x, y, i, sc) in enumerate(dl):
            if b == 1:
                t1 = time.time()
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.no_grad():
                img = engine.spec_augment(tao_anh(x), gen)
            if ms is not None:
                ms.mien = mien[i.numpy()]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logit = model(img, x, (rpm[i] * sc).to(dev))
                loss = crit(logit, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            tl += loss.detach().float() * len(y); n += len(y)
            if a.thu:
                print(f"  lo {b}: anh {tuple(img.shape)} [{img.min():.2f}, {img.max():.2f}] | logit {tuple(logit.shape)} | loss {float(loss.detach()):.4f}", flush=True)
                assert torch.isfinite(loss) and torch.isfinite(img).all() and img.shape[1:] == (3, 224, 224)
                if b == 2:
                    break
        if a.thu:
            if amp:
                torch.cuda.synchronize()
            s_lo = (time.time() - t1) / 2
            P, *_ = du_doan(ema.model, vl, tao_anh, dev, rpm, 1)
            tv = time.time(); P, *_ = du_doan(ema.model, vl, tao_anh, dev, rpm, 3); s_v = (time.time() - tv) / 3
            assert np.isfinite(P).all()
            phut = (s_lo * buoc_ep + s_v * len(vl)) / 60
            print(f"  MixStyle da chay {ms.so_lan} lan" if ms else "  MixStyle tat")
            print(f"== CHAY THU DAT. Uoc luong tho: {phut:.1f} phut/epoch, toi da {phut * a.epochs:.0f} phut/vong ({a.epochs} epoch, thuong dung som)")
            return None
        row = {"epoch": ep, "train_loss": float(tl) / n, "t_train_s": time.time() - te}
        if not np.isfinite(row["train_loss"]):
            raise SystemExit("loss NaN/Inf: dung")
        torch.empty((), dtype=torch.int64).random_()                                  # v8 cham val 2 lan/epoch: giu dung chuoi ngau nhien
        P, Y, _, S = du_doan(ema.model, vl, tao_anh, dev, rpm)
        kk = range(len(C.VAL_SNRS))
        row["val_nll_ema"] = float(np.mean([engine.balanced_nll(Y[S == k], P[S == k]) for k in kk]))
        row["val_f1_ema"] = float(np.mean([engine.macro_f1(Y[S == k], P[S == k].argmax(1)) for k in kk]))
        row["val_ball"] = float(np.mean([engine.recalls(Y[S == k], P[S == k].argmax(1))[3] for k in kk]))
        hist.append(row)
        ma = float(np.mean([-h["val_nll_ema"] for h in hist[-3:]]))
        row["val_ma"], tot = ma, ma > best + 1e-6
        if tot:
            best, best_ep, xau = ma, ep, 0
            torch.save({"model": ema.model.state_dict(), "epoch": ep, "val_ma": ma, "config": cfg, "rule": "ema_balanced_nll_ma"}, out / "best.pt")
        else:
            xau += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.state_dict(), "epoch": ep, "hist": hist, "best": best, "best_ep": best_ep, "xau": xau}, out / "last.pt")
        row["t_s"] = time.time() - te
        (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
        print(f"  ep {ep:2d} | loss {row['train_loss']:.4f} | val nll {row['val_nll_ema']:.4f} F1 {row['val_f1_ema']:.4f} ball {row['val_ball']:.3f}"
              f"{' *' if tot else ''} | {row['t_s']:.0f} s", flush=True)
        if ep + 1 >= 8 and xau >= 5:
            print(f"  dung som (tot nhat epoch {best_ep})"); break
    (out / "xong.json").write_text(json.dumps({"best_epoch": best_ep, "phut": round((time.time() - t0) / 60, 1), "fold_test": "chua cham",
                                               "best_pt_sha256": hashlib.sha256((out / "best.pt").read_bytes()).hexdigest()}, indent=1), encoding="utf-8")
    print(f"== xong {out.name}: epoch {best_ep}, {(time.time() - t0) / 60:.1f} phut. Chua cham fold test, chua doc HUST.", flush=True)
    return out


class _TuNhien:
    """Sampler v8 (khong can bo): xao tron khong hoan lai."""

    def __init__(self, idx, n, seed):
        self.idx, self.n, self.seed, self.epoch = np.asarray(idx), n, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch, 5])
        r = np.concatenate([self.idx[rng.permutation(len(self.idx))] for _ in range(-(-self.n // len(self.idx)))])[:self.n]
        return iter([(int(x), int(self.epoch), k) for k, x in enumerate(r)])


if __name__ == "__main__":
    main()
