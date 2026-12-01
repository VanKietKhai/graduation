#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py - training (stage 4) and final test scoring (stage 5).

v3 (2026-11-10):
  --cv-folds cv_folds.csv --fold k : train on folds != k, val = fold k (A1). Run name gets _cv{k}.
  --mixstyle                       : MixStyle after backbone stages 1-2 (A3). Run name gets _ms.
  --supcon 0.2 [--supcon-temp 0.1] : Focal + 0.2 * SupCon, positives = same class, DIFFERENT bearing (A4). Run name gets _sc0.2.
  --phase cvsummary --run-dir r0 r1 r2 r3 r4 : mean +- std over K folds + pooled out-of-fold results per bearing.
  valreport also saves val_probs.npz (per-window probabilities) for cvsummary and seq_pool.py (A5).

  --phase train (default): reads ONLY the train_val store.
      Each epoch: WeightedRandomSampler (~1:1:1:1) + SpecAugment + Focal Loss, AMP fp16, 2x T4 via DataParallel.
      Prints accuracy, per-class F1 and macro-F1 for train and val, and the val confusion matrix.
      Early stopping on val macro-F1 (val = held-out bearings, clean + white noise). Saves best.pt.
  --phase test : loads best.pt and opens the test store (clean + environmental noise) EXACTLY ONCE,
      reports accuracy / F1 per SNR (clean -> -10 dB) and per dataset, confusion matrices as CSV + heatmap.
      Writes TEST_DONE.json; reruns are blocked (unless --force-retest) so the test set cannot be probed.

Kaggle examples:
    !python train.py --data-root /kaggle/input/<dataset>/cwt_v2 --dry-run
    !python train.py --data-root /kaggle/input/<dataset>/cwt_v2 --models convnext_tiny
    !python train.py --data-root /kaggle/input/<dataset>/cwt_v2 --models convnext_tiny --cbam none   # ablation
    !python train.py --phase test --data-root /kaggle/input/<dataset>/cwt_v2 \\
        --run-dir /kaggle/working/runs_v2/convnext_tiny_cbam-mid_<timestamp>
    !python train.py --selftest      # whole pipeline on synthetic images (CPU, ~1-2 min)
"""

from __future__ import annotations

import argparse
import os
import csv
import json
import math
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from dataset import Item, build_cross, build_test, build_train_val, class_counts, describe, groups_of, read_cv_map
from loss import SupConLoss, build_loss
from metrics import (METRIC_FIELDS, compute_metrics, format_cm, format_line, metrics_from_cm, metrics_row,
                     confusion_matrix, save_cm_csv, save_cm_heatmap)
from model import BearingFaultModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_and_wrap(model: nn.Module, cfg: C.TrainConfig) -> Tuple[nn.Module, torch.device]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # No channels_last: on Kaggle T4 + newer cuDNN, fp16 channels_last convs can raise
    # "GET was unable to find an engine". NCHW is stable and barely slower on T4.
    if not cfg.cudnn:
        torch.backends.cudnn.enabled = False
    model = model.to(dev)
    n_gpu = torch.cuda.device_count()
    if cfg.multi_gpu and n_gpu > 1:
        print(f"[GPU] DataParallel on {n_gpu} GPUs: {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")
        model = nn.DataParallel(model)
    elif dev.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    else:
        print("[CPU] no GPU - only good for the selftest")
    if dev.type == "cuda" and torch.backends.cudnn.enabled:
        cudnn_probe(model, dev, cfg)
    return model, dev


def cudnn_probe(model: nn.Module, dev: torch.device, cfg: C.TrainConfig) -> None:
    """One fp16 forward + backward on a dummy batch. Some Kaggle T4 + PyTorch/cuDNN combinations raise
    'GET was unable to find an engine to execute this computation' for some conv layers. In that case cuDNN is
    turned off (plain CUDA kernels: slower, same results). Weights are restored after the probe."""
    state = {k: v.detach().clone() for k, v in unwrap(model).state_dict().items()}
    was_training = model.training
    try:
        model.train()
        n = 2 * max(1, torch.cuda.device_count())
        x = torch.randn(n, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev)
        core = unwrap(model)
        f = torch.randn(n, core.phys.net[0].in_features, device=dev) if core.phys is not None else None
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp):
            out = model(x, f) if f is not None else model(x)
        out = out if torch.is_tensor(out) else sum(o.float().sum() for o in out)
        out.float().sum().backward()
        print("[cuDNN] OK")
    except RuntimeError as e:
        if "unable to find an engine" not in str(e) and "CUDNN" not in str(e).upper():
            raise
        torch.backends.cudnn.enabled = False
        print(f"[cuDNN] error '{str(e).splitlines()[0][:80]}' -> cuDNN DISABLED, continuing with plain CUDA kernels.")
    finally:
        unwrap(model).load_state_dict(state)
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def ram_usage() -> str:
    """RAM of the main process + DataLoader workers and free system RAM (to catch OOM / exit 137)."""
    try:
        import psutil
        me = psutil.Process()
        rss = me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True))
        vm = psutil.virtual_memory()
        return f"  | process RAM {rss / 2**30:.1f} GB, free {vm.available / 2**30:.1f}/{vm.total / 2**30:.0f} GB"
    except Exception:
        return ""


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, dev: torch.device, amp: bool,
            with_probs: bool = False) -> Tuple[np.ndarray, ...]:
    """(true labels, predictions, dataset indices[, softmax probs]); indices are used to split by SNR / dataset."""
    model.eval()
    ys, ps, idx, pr = [], [], [], []
    for x, f, y, i in loader:
        x, f = x.to(dev, non_blocking=True), f.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            logits = forward(model, x, f)
        ys.append(y.numpy())
        ps.append(logits.argmax(1).cpu().numpy())
        idx.append(i.numpy())
        if with_probs:
            pr.append(torch.softmax(logits.float(), 1).cpu().numpy())
    out = (np.concatenate(ys), np.concatenate(ps), np.concatenate(idx))
    return out + (np.concatenate(pr),) if with_probs else out


def forward(model: nn.Module, x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """cnn: model(x); hybrid/phys: model(x, physics features). f is empty (B, 0) when input_mode = 'cnn'."""
    return model(x, f) if f.numel() else model(x)


def vote_predictions(items: Sequence[Item], y: np.ndarray, probs: np.ndarray, idx: np.ndarray,
                     n_win: int) -> Tuple[List[Item], np.ndarray, np.ndarray]:
    """Segment-level diagnosis: group n_win consecutive windows of the same file and SNR and average their softmax
    (n_win = 10 ~ 0.94 s of signal at hop 1024, 12 kHz; n_win = 0 -> whole file).
    On the rig the sensor records continuously for seconds, so a decision from ~1 s (many revolutions) is still
    real-time. All windows of a segment come from one file, so nothing leaks between sets. Per-window
    metrics (n_win = 1) are reported alongside."""
    groups: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for k, ii in enumerate(idx):
        it = items[ii]
        stem = Path(it.path).stem
        file_id, win = stem.rsplit("_w", 1)
        groups[(f"{it.dataset}/{file_id}", it.snr)].append((int(win), k))
    rep_items, ys, ps = [], [], []
    for key in sorted(groups):
        members = [k for _, k in sorted(groups[key])]
        size = len(members) if n_win <= 0 else n_win
        chunks = [members[j:j + size] for j in range(0, len(members), size)]
        if len(chunks) > 1 and len(chunks[-1]) < size // 2:      # last segment too short -> merge into the previous one
            last = chunks.pop()
            chunks[-1] = chunks[-1] + last
        for ch in chunks:
            rep_items.append(items[idx[ch[0]]])
            ys.append(y[ch[0]])
            ps.append(int(probs[ch].mean(0).argmax()))
    return rep_items, np.asarray(ys), np.asarray(ps)


def vote_breakdown(items, y, probs, idx, n_win: int, key) -> Dict[str, dict]:
    rep_items, yv, pv = vote_predictions(items, y, probs, idx, n_win)
    return breakdown(rep_items, yv, pv, np.arange(len(rep_items)), key)


def breakdown(items: Sequence[Item], y: np.ndarray, p: np.ndarray, idx: np.ndarray,
              key) -> Dict[str, dict]:
    """Group results by key(item) (e.g. SNR) -> {value: metrics}."""
    cms: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=np.int64))
    for yy, pp, ii in zip(y, p, idx):
        cms[key(items[ii])][yy, pp] += 1
    return {k: metrics_from_cm(v) for k, v in cms.items()}


def lr_lambda(total_steps: int, warmup_steps: int):
    """Linear warmup then cosine to 0, so the first steps (large lr + random head) do not wreck the ImageNet weights."""
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


# Training
def build_model(backbone: str, cbam: str, pretrained: bool, input_mode: str, norm: Optional[dict],
                fusion: str = "concat", mixstyle: bool = False, supcon_dim: int = 0,
                mixstyle_p: float = 0.5, mixstyle_alpha: float = 0.1) -> BearingFaultModel:
    n_phys = int(norm["mean"].numel()) if norm is not None else 0
    return BearingFaultModel(backbone, cbam, pretrained, input_mode=input_mode, n_phys=n_phys, fusion=fusion,
                             mixstyle=mixstyle, mixstyle_p=mixstyle_p, mixstyle_alpha=mixstyle_alpha,
                             supcon_dim=supcon_dim)


def model_from_ckpt(ckpt: dict) -> BearingFaultModel:
    """Rebuild the exact architecture of best.pt (v3 options included; a v2 ckpt without those keys uses defaults)."""
    model = build_model(ckpt["backbone"], ckpt["cbam"], False, ckpt.get("input_mode", "cnn"), ckpt.get("phys_norm"),
                        ckpt.get("fusion", "concat"), ckpt.get("mixstyle", False), ckpt.get("supcon_dim", 0))
    model.load_state_dict(ckpt["model"])
    return model


def run_name(backbone: str, cbam: str, input_mode: str, fusion: str = "concat", cfg: Optional[C.TrainConfig] = None
             ) -> str:
    if input_mode == "phys":
        name = "phys-only"          # no images -> backbone / CBAM are meaningless
    else:
        tag = ("_hybrid" + ("-gate" if fusion == "gate" else "")) if input_mode == "hybrid" else ""
        name = f"{backbone}_cbam-{cbam}{tag}"
    if cfg is not None:
        name += ("_ms" if cfg.mixstyle else "") + (f"_sc{cfg.supcon_weight:g}" if cfg.supcon_weight > 0 else "")
        name += (f"_{cfg.run_tag}" if cfg.run_tag else "") + (f"_cv{cfg.fold}" if cfg.cv_folds else "")
    return name


def train_one(backbone: str, cfg: C.TrainConfig, train_loader: DataLoader, val_loader: DataLoader,
              tr: List[Item], va: List[Item], norm: Optional[dict] = None) -> Path:
    seed_everything(cfg.seed)
    name = run_name(backbone, cfg.cbam, cfg.input_mode, cfg.fusion, cfg)
    run_dir = Path(cfg.out_dir) / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_used.json").write_text(json.dumps({**cfg.to_dict(), "backbone": backbone}, indent=2,
                                                         ensure_ascii=False), encoding="utf-8")
    supcon_dim = cfg.supcon_dim if cfg.supcon_weight > 0 else 0
    model = build_model(backbone, cfg.cbam, cfg.pretrained, cfg.input_mode, norm, cfg.fusion, cfg.mixstyle, supcon_dim,
                        cfg.mixstyle_p, cfg.mixstyle_alpha)
    print(f"\n{'=' * 90}\n{backbone} | input {cfg.input_mode}"
          f"{' (' + cfg.fusion + ')' if cfg.input_mode == 'hybrid' else ''} | CBAM {cfg.cbam} ({model.num_cbam()} blocks) | {model.num_params() / 1e6:.2f}M params"
          f" | pretrained={cfg.pretrained}"
          f"{' | MixStyle' if cfg.mixstyle else ''}{f' | SupCon {cfg.supcon_weight:g} (t={cfg.supcon_temp:g})' if supcon_dim else ''}"
          f"{f' | CV fold {cfg.fold}' if cfg.cv_folds else ''}\n{'=' * 90}")
    model, dev = device_and_wrap(model, cfg)
    use_amp = cfg.amp and dev.type == "cuda"
    criterion = build_loss(cfg.focal_gamma, cfg.focal_alpha, class_counts(tr)).to(dev)
    supcon = SupConLoss(cfg.supcon_temp) if supcon_dim else None
    train_groups = torch.from_numpy(train_loader.dataset.groups)          # block (bearing) id of each train image
    cv_map = read_cv_map(cfg.cv_folds) if cfg.cv_folds else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(cfg.epochs * steps_per_epoch, int(cfg.warmup_epochs * steps_per_epoch)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist_path = run_dir / "history.csv"
    hist_fields = ["epoch", "lr", "train_loss", "train_supcon", *[f"train_{k}" for k in METRIC_FIELDS],
                   *[f"val_{k}" for k in METRIC_FIELDS], "val_macro_f1_by_snr", "time_s"]
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=hist_fields).writeheader()

    best, best_epoch, bad_epochs = -1.0, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, n_seen, sc_sum, sc_n = 0.0, 0, 0.0, 0
        cm_tr = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=np.int64)
        for x, f, y, bi in train_loader:
            x, f = x.to(dev, non_blocking=True), f.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            # Mixup (optional, against per-bearing overfitting): blend 2 CWT images of the batch with weight lam,
            # labels blended the same way. No rotation/flip, which would break the time-frequency axes.
            mix = cfg.mixup_alpha > 0 and float(torch.rand(1)) < cfg.mixup_p
            if mix:
                lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                perm = torch.randperm(x.size(0), device=dev)
                x = lam * x + (1 - lam) * x[perm]
                if f.numel():
                    f = lam * f + (1 - lam) * f[perm]          # blend physics features with the same lam
            if cfg.phys_dropout > 0 and f.numel() and cfg.input_mode == "hybrid":
                # Modality dropout: zero the physics branch for some samples (0 = train mean after scaling)
                # so the CNN branch has to classify on its own.
                keep = (torch.rand(f.size(0), 1, device=dev) >= cfg.phys_dropout).to(f.dtype)
                f = f * keep
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                out = forward(model, x, f)
            logits, z = (out, None) if torch.is_tensor(out) else out
            if mix:
                loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[perm])
            else:
                loss = criterion(logits, y)                   # focal loss in float32
            if supcon is not None and z is not None and not mix:   # Mixup batch: blended labels, no clear positives
                sc = supcon(z, y, train_groups[bi].to(dev, non_blocking=True))
                loss = loss + cfg.supcon_weight * sc
                sc_sum, sc_n = sc_sum + float(sc), sc_n + 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            n_seen += y.size(0)
            cm_tr += confusion_matrix(y.cpu().numpy(), logits.argmax(1).cpu().numpy())
        m_tr = metrics_from_cm(cm_tr)

        y, p, idx = predict(model, val_loader, dev, cfg.amp)
        m_va = compute_metrics(y, p)
        by_snr = breakdown(va, y, p, idx, key=lambda it: it.snr)
        snr_str = " ".join(f"{s.replace('snr_', '')}:{by_snr[s]['macro_f1']:.3f}" for s in C.SNR_LEVELS if s in by_snr)
        dt = time.time() - t0

        print(f"\n[Epoch {epoch:>2}/{cfg.epochs}] lr {sched.get_last_lr()[0]:.2e}  loss {loss_sum / n_seen:.4f}"
              f"{f'  supcon {sc_sum / max(1, sc_n):.4f}' if supcon is not None else ''}  ({dt:.0f}s){ram_usage()}")
        print(format_line(m_tr, "train"))
        print(format_line(m_va, "val"))
        print(f"val macro-F1 by SNR (white noise): {snr_str}")
        by_ds = breakdown(va, y, p, idx, key=lambda it: it.dataset)
        print("val by dataset: " + "  ".join(f"{d} acc {by_ds[d]['acc']:.3f} F1 {by_ds[d]['macro_f1']:.3f}"
                                          for d in C.DATASETS if d in by_ds))
        print("VAL confusion matrix:\n" + format_cm(m_va["cm"]))

        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            row = {"epoch": epoch, "lr": sched.get_last_lr()[0], "train_loss": round(loss_sum / n_seen, 5),
                   "train_supcon": round(sc_sum / max(1, sc_n), 5),
                   "val_macro_f1_by_snr": snr_str, "time_s": round(dt, 1)}
            row.update({f"train_{k}": v for k, v in metrics_row(m_tr).items()})
            row.update({f"val_{k}": v for k, v in metrics_row(m_va).items()})
            csv.DictWriter(f, fieldnames=hist_fields).writerow(row)

        if m_va["macro_f1"] > best:
            best, best_epoch, bad_epochs = m_va["macro_f1"], epoch, 0
            torch.save({"model": unwrap(model).state_dict(), "backbone": backbone, "cbam": cfg.cbam,
                        "classes": C.CLASSES, "epoch": epoch,
                        "input_mode": cfg.input_mode, "phys_norm": norm, "fusion": cfg.fusion, "val_macro_f1": best, "config": cfg.to_dict(),
                        "mixstyle": cfg.mixstyle, "supcon_dim": supcon_dim, "image_mode": cfg.image_mode,
                        "cv_map": cv_map, "fold": cfg.fold if cv_map else -1,
                        "train_val_groups": sorted(groups_of(tr) | groups_of(va))}, run_dir / "best.pt")
            save_cm_csv(m_va["cm"], run_dir / "confusion_val_best.csv")
            print(f"  -> new best.pt (val macro-F1 {best:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"  -> early stopping: no improvement for {cfg.patience} epochs. Best epoch {best_epoch}.")
                break
    print(f"\nDONE {backbone}: best val macro-F1 {best:.4f} at epoch {best_epoch}. Folder: {run_dir}")
    if cfg.cv_folds:
        print(f"Next: python train.py --phase valreport --data-root {cfg.data_root} --run-dir {run_dir}"
              " (then --phase cvsummary once all folds are done)")
    else:
        print(f"Final scoring (ONCE): python train.py --phase test --data-root {cfg.data_root} --run-dir {run_dir}")
    return run_dir


def phase_train(cfg: C.TrainConfig, dry_run: bool) -> List[Path]:
    seed_everything(cfg.seed)
    train_loader, val_loader, tr, va, norm = build_train_val(cfg, cv_map=read_cv_map(cfg.cv_folds) if cfg.cv_folds else None)
    print("Data (the test store is NOT opened in this phase)" + (f", CV fold {cfg.fold} of {cfg.cv_folds}:" if cfg.cv_folds else ":"))
    print(describe(tr, "train"))
    print(describe(va, "val"))
    print(f"each epoch draws {cfg.epoch_samples} train images (WeightedRandomSampler) -> {len(train_loader)} batches")
    if dry_run:
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return []
    if cfg.input_mode == "phys":   # no images -> backbone is irrelevant, train once
        return [train_one(cfg.models[0], cfg, train_loader, val_loader, tr, va, norm)]
    return [train_one(bb, cfg, train_loader, val_loader, tr, va, norm) for bb in cfg.models]


# Final scoring on the test store, per SNR
def phase_valreport(cfg: C.TrainConfig, run_dir: Path) -> None:
    """Diagnosis on the WHOLE val set (never touches the test store, can be run any number of times):
    results per dataset, per SNR and per bearing BLOCK (which bearing is predicted as which class).
    Used to decide what to fix before retraining."""
    va, y, idx, probs, title = _val_probs(cfg, run_dir)
    _val_report(cfg, run_dir, va, y, idx, probs, title)


def _val_probs(cfg: C.TrainConfig, run_dir: Path):
    """Run ONE run over the whole val set, return (items, labels, indices, softmax probs, title)."""
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg.datasets, cfg.val_max_images = ckpt["config"]["datasets"], 0
    cfg.input_mode = ckpt.get("input_mode", "cnn")
    cv_map = ckpt.get("cv_map")
    cfg.fold = ckpt.get("fold", -1)          # CV: rebuild exactly this run's val fold (fold table is stored in best.pt)
    model = model_from_ckpt(ckpt)
    model, dev = device_and_wrap(model, cfg)
    # physics features scaled with the train statistics stored in best.pt
    _, val_loader, _, va, _ = build_train_val(cfg, ckpt.get("phys_norm"), cv_map=cv_map)
    print(describe(va, "val"))
    y, _, idx, probs = predict(model, val_loader, dev, cfg.amp, with_probs=True)
    del model
    torch.cuda.empty_cache()
    return va, y, idx, probs, f"{run_dir.name} (epoch {ckpt['epoch']})"


def phase_valensemble(cfg: C.TrainConfig, run_dirs: List[Path], out_dir: Path) -> None:
    """Val ENSEMBLE: average the softmax of several runs (e.g. 3 backbones), then report like valreport.
    Val only; all runs must share the same val set (same folds.csv), checked by labels and image order."""
    acc = None
    for rd in run_dirs:
        va, y, idx, probs, _ = _val_probs(cfg, rd)
        order = np.argsort(idx)                       # sort by image index so runs line up exactly
        y, idx, probs = y[order], idx[order], probs[order]
        if acc is None:
            va0, y0, idx0, acc = va, y, idx, probs.astype(np.float64)
        else:
            if not (np.array_equal(idx, idx0) and np.array_equal(y, y0)):
                raise SystemExit(f"{rd.name}: val set differs from the first run, cannot ensemble")
            acc += probs
    out_dir.mkdir(parents=True, exist_ok=True)
    title = "ENSEMBLE " + " + ".join(r.name for r in run_dirs)
    _val_report(cfg, out_dir, va0, y0, idx0, (acc / len(run_dirs)).astype(np.float32), title)


def _val_report(cfg: C.TrainConfig, run_dir: Path, va, y, idx, probs, title: str) -> None:
    p = probs.argmax(1)
    print(f"\n=== VAL REPORT {title} ===")
    print(format_line(compute_metrics(y, p), "ALL"))
    by_ds = breakdown(va, y, p, idx, key=lambda it: it.dataset)
    by_ds_snr = breakdown(va, y, p, idx, key=lambda it: f"{it.dataset}|{it.snr}")
    for d in C.DATASETS:
        if d in by_ds:
            print(f"\n--- {d} ---")
            print(format_line(by_ds[d], d))
            print("macro-F1 theo SNR: " + " ".join(f"{s.replace('snr_', '')}:{by_ds_snr[f'{d}|{s}']['macro_f1']:.3f}"
                                                    for s in C.SNR_LEVELS if f"{d}|{s}" in by_ds_snr))
            print(format_cm(by_ds[d]["cm"]))
    print("\n--- Segment diagnosis (mean softmax over consecutive windows), macro-F1 / acc ---")
    summary = []
    for n_win, name in ((1, "1 window (0.17 s)"), (5, "5 windows (~0.5 s)"), (10, "10 windows (~0.9 s)"), (0, "whole file")):
        bd = vote_breakdown(va, y, probs, idx, n_win, key=lambda it: it.dataset)
        al = vote_breakdown(va, y, probs, idx, n_win, key=lambda it: "all")["all"]
        summary += [metrics_row(al, vote=n_win, dataset="all")] + \
                   [metrics_row(bd[d], vote=n_win, dataset=d) for d in C.DATASETS if d in bd]
        print(f"{name:<20} ALL {al['macro_f1']:.3f}/{al['acc']:.3f}  " + "  ".join(
            f"{d} {bd[d]['macro_f1']:.3f}/{bd[d]['acc']:.3f}" for d in C.DATASETS if d in bd))
    rows = []
    by_g = breakdown(va, y, p, idx, key=lambda it: it.group)
    print(f"\n--- Val bearing blocks (predicted: normal/outer/inner/ball) ---")
    for g in sorted(by_g):
        cm = by_g[g]["cm"]
        true_c = int(np.argmax(cm.sum(1)))
        pred = cm.sum(0)
        rows.append({"group": g, "label": C.CLASSES[true_c], "n": int(cm.sum()), "acc": round(by_g[g]["acc"], 4),
                     **{f"pred_{c}": int(v) for c, v in zip(C.CLASSES, pred)}})
        print(f"{g:<28} {C.CLASSES[true_c]:<7} n={int(cm.sum()):>6} acc {by_g[g]['acc']:.3f}  pred: "
              + " ".join(f"{c[:3]} {int(v)}" for c, v in zip(C.CLASSES, pred)))
    out_csv = run_dir / "val_by_group.csv"
    sum_csv = run_dir / "val_summary.csv"      # macro-F1 / acc per vote length (0 = whole file) x dataset
    if not os.access(run_dir, os.W_OK):        # run under /kaggle/input (read-only) -> write to out_dir
        out_csv = Path(cfg.out_dir) / f"{run_dir.name}_val_by_group.csv"
        sum_csv = Path(cfg.out_dir) / f"{run_dir.name}_val_summary.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["vote", "dataset", *METRIC_FIELDS])
        w.writeheader()
        w.writerows(summary)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # per-window probs + ids (dataset, block, SNR, path) for cvsummary OOF pooling and seq_pool.py
    np.savez_compressed(out_csv.with_name(out_csv.name.replace("val_by_group.csv", "val_probs.npz")),
                        y=y, idx=idx, probs=probs.astype(np.float32),
                        path=np.array([va[i].path for i in idx]), dataset=np.array([va[i].dataset for i in idx]),
                        group=np.array([va[i].group for i in idx]), snr=np.array([va[i].snr for i in idx]))
    print(f"\nSaved {out_csv}")


def read_prepare_info(root: str) -> dict:
    p = Path(root) / "prepare_info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def test_datasets(ckpt_datasets: Sequence[str], data_root: str) -> List[str]:
    """Datasets to read from the test store = training datasets + the store's HOLDOUT datasets (stage B: hust is only
    in the test store, not in --datasets at training time). Shared by single-run and ensemble test."""
    return list(dict.fromkeys(list(ckpt_datasets) + list(read_prepare_info(data_root).get("holdout", []))))


def _find_val_file(cfg: C.TrainConfig, rd: Path, name: str) -> Path:
    """val_summary.csv / val_probs.npz are in the run (if writable) or in <out_dir>/<run>_<name> (runs under /kaggle/input)."""
    for c in (rd / name, Path(cfg.out_dir) / f"{rd.name}_{name}"):
        if c.is_file():
            return c
    raise SystemExit(f"{name} of {rd.name} not found: run --phase valreport for this run first")


_CFG_IGNORE = ("fold", "out_dir", "data_root", "extra_roots", "features_dir", "num_workers", "multi_gpu", "cudnn",
               "cv_folds", "val_max_images")


def phase_cvsummary(cfg: C.TrainConfig, run_dirs: List[Path], out_dir: Path) -> None:
    """Pool K CV runs (same recipe, one fold each):
    (1) mean +- std across folds of macro-F1 / acc per vote length and dataset;
    (2) OUT-OF-FOLD pooling: every bearing is scored by the one model that never saw it -> macro-F1 over all bearings
        and a per-bearing table. Hard checks: same config, same cv_folds, no duplicate fold."""
    folds, cfgs, maps, summaries, oof = [], [], [], [], []
    for rd in run_dirs:
        ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        if not ck.get("cv_map"):
            raise SystemExit(f"{rd.name} is not a CV run (no cv_map in best.pt)")
        folds.append(int(ck["fold"]))
        cfgs.append({**{k: v for k, v in ck["config"].items() if k not in _CFG_IGNORE},
                     "n_phys": int(ck["phys_norm"]["mean"].numel()) if ck.get("phys_norm") is not None else 0})
        maps.append(ck["cv_map"])
        with open(_find_val_file(cfg, rd, "val_summary.csv"), newline="", encoding="utf-8") as f:
            summaries.append(list(csv.DictReader(f)))
        z = np.load(_find_val_file(cfg, rd, "val_probs.npz"))
        oof.append({k: z[k] for k in z.files})
    if len(set(folds)) != len(folds):
        raise SystemExit(f"duplicate folds: {folds}")
    for c, rd in zip(cfgs[1:], run_dirs[1:]):
        diff = sorted(k for k in set(c) | set(cfgs[0]) if c.get(k) != cfgs[0].get(k))
        if diff:
            raise SystemExit(f"{rd.name} differs from the first run in {diff}, cannot pool CV")
    if any(m != maps[0] for m in maps):
        raise SystemExit("runs use different cv_folds.csv")
    k_all = sorted(f for f in set(maps[0].values()) if f >= 0)   # negative fold (J0) = excluded block, not a missing fold
    if sorted(folds) != k_all:
        print(f"WARNING: only folds {sorted(folds)} / {k_all} -> results INCOMPLETE")
    # (1) mean +- std across folds
    acc: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for rows in summaries:
        for r in rows:
            for m in ("macro_f1", "acc"):
                acc[(r["vote"], r["dataset"])][m].append(float(r[m]))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []
    print(f"\n=== CV {len(folds)} folds: {run_dirs[0].name.rsplit('_cv', 1)[0]} (evaluated AFTER the test was seen) ===")
    print(f"{'vote':<6}{'set':<8}{'macro-F1 (mean +- sd)':<24}{'acc':<20} per fold (macro-F1)")
    for (vote, ds) in sorted(acc, key=lambda k: (int(k[0]) if int(k[0]) > 0 else 999, k[1] != "all", k[1])):
        v = acc[(vote, ds)]
        f1, ac = np.array(v["macro_f1"]), np.array(v["acc"])
        rows_out.append({"vote": vote, "dataset": ds, "n_folds": len(f1), "macro_f1_mean": round(f1.mean(), 4),
                         "macro_f1_std": round(f1.std(ddof=1) if len(f1) > 1 else 0.0, 4),
                         "acc_mean": round(ac.mean(), 4), "acc_std": round(ac.std(ddof=1) if len(ac) > 1 else 0.0, 4),
                         "per_fold": " ".join(f"{x:.3f}" for x in f1)})
        r = rows_out[-1]
        print(f"{vote:<6}{ds:<8}{r['macro_f1_mean']:.3f} +- {r['macro_f1_std']:.3f}{'':<10}"
              f"{r['acc_mean']:.3f} +- {r['acc_std']:.3f}     {r['per_fold']}")
    with open(out_dir / "cv_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    # (2) out-of-fold pooling
    seen: Dict[str, int] = {}
    items: List[Item] = []
    ys, ps = [], []
    for fo, z in zip(folds, oof):
        for g in set(z["group"].tolist()):
            if g in seen:
                raise AssertionError(f"block {g} is in val of fold {seen[g]} and {fo}")
            seen[g] = fo
        items += [Item(str(pa), int(yy), str(d), str(g), "", str(sn))
                  for pa, yy, d, g, sn in zip(z["path"], z["y"], z["dataset"], z["group"], z["snr"])]
        ys.append(z["y"])
        ps.append(z["probs"])
    y, probs = np.concatenate(ys), np.concatenate(ps)
    idx = np.arange(len(items))
    print("\n--- Out-of-fold pooling (each bearing scored by a model that never saw it), macro-F1 / acc ---")
    for n_win in (1, 10, 0):
        bd = vote_breakdown(items, y, probs, idx, n_win, key=lambda it: it.dataset)
        al = vote_breakdown(items, y, probs, idx, n_win, key=lambda it: "all")["all"]
        print(f"vote {n_win:<3} ALL {al['macro_f1']:.3f}/{al['acc']:.3f}  " + "  ".join(
            f"{d} {bd[d]['macro_f1']:.3f}/{bd[d]['acc']:.3f}" for d in C.DATASETS if d in bd))
    v_items, v_y, v_p = vote_predictions(items, y, probs, idx, 10)
    by_g1 = breakdown(items, y, probs.argmax(1), idx, key=lambda it: it.group)
    by_g10 = breakdown(v_items, v_y, v_p, np.arange(len(v_items)), key=lambda it: it.group)
    g_rows = []
    for g in sorted(by_g1):
        cm = by_g10[g]["cm"]
        true_c = int(np.argmax(cm.sum(1)))
        pred = cm.sum(0)
        g_rows.append({"group": g, "fold": seen[g], "label": C.CLASSES[true_c], "acc_1win": round(by_g1[g]["acc"], 4),
                       "acc_10win": round(by_g10[g]["acc"], 4), **{f"pred10_{c}": int(v) for c, v in zip(C.CLASSES, pred)}})
    with open(out_dir / "cv_oof_by_group.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(g_rows[0]))
        w.writeheader()
        w.writerows(g_rows)
    worst = sorted(g_rows, key=lambda r: r["acc_10win"])[:12]
    print("\nHardest bearings (10-window segment acc):")
    for r in worst:
        print(f"  {r['group']:<26} fold {r['fold']} {r['label']:<7} acc10 {r['acc_10win']:.3f}  pred: "
              + " ".join(f"{c[:3]} {r['pred10_' + c]}" for c in C.CLASSES))
    print(f"\nSaved {out_dir / 'cv_summary.csv'} and {out_dir / 'cv_oof_by_group.csv'}")


def phase_test(cfg: C.TrainConfig, run_dir: Path, force: bool) -> None:
    lock = run_dir / "TEST_DONE.json"
    if lock.is_file() and not force:
        raise SystemExit(f"{run_dir.name} was ALREADY tested at {json.loads(lock.read_text())['time']}. The test set is scored "
                         "once; use --force-retest only if really needed (e.g. I/O error) and note it in the report.")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg.input_mode = ckpt.get("input_mode", "cnn")
    info = read_prepare_info(cfg.data_root)
    cfg.datasets = test_datasets(ckpt["config"]["datasets"], cfg.data_root)                   # + holdout datasets (e.g. hust)
    if ckpt.get("cv_map") and info.get("split_mode") != "cv":
        raise SystemExit("CV runs (v3) may only be scored on the NEW stage B test store (--split-mode cv, e.g. HUST). "
                         "The old test store (13 bearings) was used for decisions and is not scored again.")
    model = model_from_ckpt(ckpt)
    model, dev = device_and_wrap(model, cfg)
    loader, te = build_test(cfg, set(ckpt["train_val_groups"]), ckpt.get("phys_norm"))
    print(describe(te, "test"))
    y, p, idx, probs = predict(model, loader, dev, cfg.amp, with_probs=True)
    out = run_dir / "test"
    out.mkdir(exist_ok=True)
    # save per-window probs so a later test ensemble does not rerun the models on test
    np.savez_compressed(out / "test_probs.npz", y=y, idx=idx, probs=probs.astype(np.float32))
    name = f"{ckpt['backbone']} cbam-{ckpt['cbam']} (epoch {ckpt['epoch']})"
    _test_report(cfg, out, te, y, idx, probs, name, ckpt["backbone"])
    lock.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "n_images": int(len(y)),
                                "macro_f1_all": float(compute_metrics(y, p)["macro_f1"]), "forced": bool(force)},
                               indent=2), encoding="utf-8")


def phase_testensemble(cfg: C.TrainConfig, run_dirs: List[Path], out: Path) -> None:
    """TEST ensemble from the saved test_probs.npz (each run tested exactly once), no model rerun.
    Only valid when the ensemble was chosen on val BEFORE the test was seen."""
    lock = out / "TEST_DONE.json"
    if lock.is_file():
        raise SystemExit(f"ensemble already scored on test at {json.loads(lock.read_text())['time']}; not rerunning.")
    acc, y0, idx0, groups = None, None, None, set()
    for rd in run_dirs:
        f = rd / "test" / "test_probs.npz"
        if not f.is_file():
            raise SystemExit(f"{f} missing: run --phase test for this run first (current code saves test_probs.npz)")
        d = np.load(f)
        o = np.argsort(d["idx"])
        y, idx, pr = d["y"][o], d["idx"][o], d["probs"][o].astype(np.float64)
        if acc is None:
            acc, y0, idx0 = pr, y, idx
        elif not (np.array_equal(idx, idx0) and np.array_equal(y, y0)):
            raise SystemExit(f"{rd.name}: test set differs from the first run, cannot ensemble")
        else:
            acc += pr
        ckpt = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        groups |= set(ckpt["train_val_groups"])
        cfg.datasets = test_datasets(ckpt["config"]["datasets"], cfg.data_root)   # same as phase_test: + holdout datasets
        cfg.input_mode = ckpt.get("input_mode", "cnn")
    _, te = build_test(cfg, groups, ckpt.get("phys_norm"))   # only the image list is needed
    out.mkdir(parents=True, exist_ok=True)
    probs = (acc / len(run_dirs)).astype(np.float32)
    _test_report(cfg, out, te, y0, idx0, probs, "ENSEMBLE " + " + ".join(r.name for r in run_dirs), "ensemble")
    lock.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": [r.name for r in run_dirs],
                                "macro_f1_all": float(compute_metrics(y0, probs.argmax(1))["macro_f1"])},
                               indent=2), encoding="utf-8")


def phase_crossreport(cfg: C.TrainConfig, run_dirs: List[Path], cross: List[str], out: Path,
                      excluded: bool = False) -> None:
    """CROSS-RIG scoring (stage B): CV runs score a dataset never trained on (e.g. Ottawa) in the train_val store, then
    average the runs' softmax (5-fold ensemble). Reported like valreport. Blocked: trained datasets and holdout
    datasets (HUST only goes through --phase test). Once seen, this dataset is a development set, not a test set.
    excluded=True (step J0): score the BLOCKS with a negative fold in the run's cv_map (e.g. the 13 old test bearings
    excluded from training) instead of a whole dataset. All runs must exclude the same blocks."""
    holdout = set(read_prepare_info(cfg.data_root).get("holdout", []))
    bad = sorted(set(cross) & holdout)
    if bad:
        raise SystemExit(f"{bad} is a holdout dataset -> only scored by --phase test (once), not crossreport")
    acc, y0, idx0, items0, excl0 = None, None, None, None, None
    out.mkdir(parents=True, exist_ok=True)
    for rd in run_dirs:
        ckpt = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        groups = None
        if excluded:
            groups = {g for g, f in (ckpt.get("cv_map") or {}).items() if f < 0}
            if not groups:
                raise SystemExit(f"{rd.name}: cv_map has no negative-fold blocks, nothing to score (--cross-excluded)")
            if excl0 is not None and groups != excl0:
                raise SystemExit(f"{rd.name}: excluded blocks differ from the first run, runs do not share cv_folds")
            excl0, cross = groups, list(ckpt["config"]["datasets"])
        else:
            seen = sorted(set(cross) & set(ckpt["config"]["datasets"]))
            if seen:
                raise SystemExit(f"{rd.name} was trained on {seen}, this is not a cross-rig score")
        cfg.datasets, cfg.input_mode = list(cross), ckpt.get("input_mode", "cnn")
        model, dev = device_and_wrap(model_from_ckpt(ckpt), cfg)
        loader, items = build_cross(cfg, set(ckpt["train_val_groups"]), ckpt.get("phys_norm"), groups)
        if items0 is None:
            print(describe(items, "cross-rig"))
        y, p, idx, probs = predict(model, loader, dev, cfg.amp, with_probs=True)
        del model
        torch.cuda.empty_cache()
        o = np.argsort(idx)
        y, idx, probs = y[o], idx[o], probs[o]
        v10 = vote_breakdown(items, y, probs, idx, 10, key=lambda it: "all")["all"]
        print(format_line(compute_metrics(y, probs.argmax(1)), f"fold {ckpt.get('fold', '?')}")
              + f" | vote 10 macro-F1 {v10['macro_f1']:.3f}")
        np.savez_compressed(out / f"{rd.name}_cross_probs.npz", y=y, idx=idx, probs=probs.astype(np.float32))
        if acc is None:
            acc, y0, idx0, items0 = probs.astype(np.float64), y, idx, items
        elif not (np.array_equal(idx, idx0) and np.array_equal(y, y0)):
            raise SystemExit(f"{rd.name}: cross-rig set differs from the first run, cannot ensemble")
        else:
            acc += probs
    what = f"{len(excl0)} BLOCKS EXCLUDED FROM TRAINING" if excluded else "+".join(cross)
    title = f"CROSS-RIG {what} - ENSEMBLE of {len(run_dirs)} runs: " + " + ".join(r.name for r in run_dirs)
    _val_report(cfg, out, items0, y0, idx0, (acc / len(run_dirs)).astype(np.float32), title)


def _test_report(cfg: C.TrainConfig, out: Path, te, y, idx, probs, name: str, short: str) -> None:
    p = probs.argmax(1)
    rows = []
    order = [s for s in C.SNR_LEVELS if any(it.snr == s for it in te)]
    by_snr = breakdown(te, y, p, idx, key=lambda it: it.snr)
    by_snr_ds = breakdown(te, y, p, idx, key=lambda it: f"{it.snr}|{it.dataset}")
    print(f"\n{'=' * 90}\nTEST RESULTS - {name}, environmental noise\n{'=' * 90}")
    for s in order:
        m = by_snr[s]
        rows.append(metrics_row(m, snr=s, dataset="all"))
        print(format_line(m, s))
        save_cm_csv(m["cm"], out / f"confusion_{s}.csv")
        save_cm_heatmap(m["cm"], out / f"confusion_{s}.png", f"{short} | test {s} | factory noise")
        for ds in C.DATASETS:
            if f"{s}|{ds}" in by_snr_ds:
                rows.append(metrics_row(by_snr_ds[f"{s}|{ds}"], snr=s, dataset=ds))
    for r in rows:
        r["vote"] = 1
    vote_rows = []
    if cfg.vote > 1:
        print(f"\n--- {cfg.vote}-window segment diagnosis (~{((cfg.vote - 1) * C.HOP_SAMPLES + C.WINDOW_SAMPLES) / C.FS_HZ:.2f} s), test ---")
        v_snr = vote_breakdown(te, y, probs, idx, cfg.vote, key=lambda it: it.snr)
        v_snr_ds = vote_breakdown(te, y, probs, idx, cfg.vote, key=lambda it: f"{it.snr}|{it.dataset}")
        for s in order:
            print(format_line(v_snr[s], s))
            vote_rows.append({**metrics_row(v_snr[s], snr=s, dataset="all"), "vote": cfg.vote})
            save_cm_csv(v_snr[s]["cm"], out / f"confusion_{s}_vote{cfg.vote}.csv")
            for ds in C.DATASETS:
                if f"{s}|{ds}" in v_snr_ds:
                    vote_rows.append({**metrics_row(v_snr_ds[f"{s}|{ds}"], snr=s, dataset=ds), "vote": cfg.vote})
        v_all = vote_breakdown(te, y, probs, idx, cfg.vote, key=lambda it: "all")["all"]
        vote_rows.append({**metrics_row(v_all, snr="all", dataset="all"), "vote": cfg.vote})
        print(format_line(v_all, "ALL"))
        save_cm_heatmap(v_all["cm"], out / f"confusion_all_vote{cfg.vote}.png",
                        f"{short} | test, {cfg.vote}-window segments")
    m_all = compute_metrics(y, p)
    rows.append({**metrics_row(m_all, snr="all", dataset="all"), "vote": 1})
    print(format_line(m_all, "ALL"))
    print("TEST confusion matrix (all SNR levels):\n" + format_cm(m_all["cm"]))
    save_cm_csv(m_all["cm"], out / "confusion_all.csv")
    save_cm_heatmap(m_all["cm"], out / "confusion_all.png", f"{short} | test, all SNR levels")

    with open(out / "test_by_snr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["vote", "snr", "dataset", *METRIC_FIELDS])
        w.writeheader()
        w.writerows(rows + vote_rows)
    _plot_snr(rows, order, out / "test_by_snr.png", short)
    print(f"\nSaved: {out}/test_by_snr.csv, test_by_snr.png, confusion_<snr>.csv/.png")


def _plot_snr(rows: List[dict], order: List[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=150)
    for ds in ["all", *C.DATASETS]:
        pts = [(i, r["macro_f1"]) for i, s in enumerate(order) for r in rows if r["snr"] == s and r["dataset"] == ds]
        if pts:
            ax.plot(*zip(*pts), marker="o", lw=2.2 if ds == "all" else 1.2, label=ds)
    ax.set_xticks(range(len(order)), [s.replace("snr_", "") for s in order])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Environmental noise level")
    ax.set_ylabel("Macro F1")
    ax.set_title(f"{title} - Macro F1 theo SNR (test)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Selftest: synthetic images in the prepare_data.py format (no GPU / real data needed)
N_FAKE_PHYS = 17   # = number of PHYS_NAMES columns in prepare_data.py


def make_fake_store(root: Path, seed: int = 0) -> None:
    """Each class = horizontal stripes in a different row band on a jet(0) background. Only for testing the code path."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    folds, manifests = [], {"train_val": [], "test": []}
    feats = {"train_val": [], "test": []}
    for ds, classes, n_groups in (("cwru", C.CLASSES, 3), ("pu", C.CLASSES[:3], 3)):
        for li, lab in enumerate(classes):
            for g in range(n_groups):
                split = ("train", "val", "test")[g]
                gid = f"{lab[:2].upper()}_{g}"
                store = "test" if split == "test" else "train_val"
                folds.append({"dataset": ds, "label": lab, "group_id": gid, "split": split, "n_files": 1,
                              "record_ids": gid})
                for snr in ("clean", "snr_m5dB"):
                    d = root / store / snr / ds / lab
                    d.mkdir(parents=True, exist_ok=True)
                    for w in range(6):
                        img = np.zeros((224, 224, 3), dtype=np.uint8)
                        img[..., 2] = 128
                        img[30 + 45 * li: 50 + 45 * li, :, :] = (255, 255, 0)
                        img = np.clip(img + rng.normal(0, 60 if snr != "clean" else 10, img.shape), 0, 255)
                        name = f"{ds}_{gid}_w{w:05d}.png"
                        Image.fromarray(img.astype(np.uint8)).save(d / name)
                        # fake physics features: column 3*li (e.g. bpfo_h1 for outer) much higher than the rest
                        fv = rng.normal(0, 1, N_FAKE_PHYS) + (np.arange(N_FAKE_PHYS) == 3 * li) * 4
                        feats[store].append([f"{snr}/{ds}/{lab}/{name}", *np.round(fv, 4)])
                        manifests[store].append({"path": f"{snr}/{ds}/{lab}/{name}", "dataset": ds, "label": lab,
                                                 "record_id": gid, "group_id": gid, "file_id": f"{ds}_{gid}",
                                                 "split": split, "snr": snr, "noise": "x", "win": w})
    for store, rows in manifests.items():
        with open(root / store / f"manifest_{store}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(root / store / f"features_{store}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", *[f"f{k}" for k in range(N_FAKE_PHYS)]])
            w.writerows(feats[store])
    with open(root / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(folds[0]))
        w.writeheader()
        w.writerows(folds)


def add_fake_holdout(root: Path, ds: str, seed: int = 1, store: str = "test") -> int:
    """Add a dataset that exists only in store `store`: test = holdout like HUST; train_val = cross-rig set like Ottawa
    (split 'train' as in a --split-mode cv store). Returns the number of images added."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    split = "test" if store == "test" else "train"
    man, feats, folds = [], [], []
    for li, lab in enumerate(C.CLASSES):
        gid = f"{lab[:2].upper()}_h"
        folds.append({"dataset": ds, "label": lab, "group_id": gid, "split": split, "n_files": 1, "record_ids": gid})
        for snr in ("clean", "snr_m5dB"):
            d = root / store / snr / ds / lab
            d.mkdir(parents=True, exist_ok=True)
            for w in range(4):
                img = np.zeros((224, 224, 3), dtype=np.uint8)
                img[30 + 45 * li: 50 + 45 * li, :, :] = (255, 255, 0)
                name = f"{ds}_{gid}_w{w:05d}.png"
                Image.fromarray(img).save(d / name)
                feats.append([f"{snr}/{ds}/{lab}/{name}", *np.round(rng.normal(0, 1, N_FAKE_PHYS), 4)])
                man.append({"path": f"{snr}/{ds}/{lab}/{name}", "dataset": ds, "label": lab, "record_id": gid,
                            "group_id": gid, "file_id": f"{ds}_{gid}", "split": split, "snr": snr, "noise": "x", "win": w})
    with open(root / store / f"manifest_{store}.csv", "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(man[0])).writerows(man)
    with open(root / store / f"features_{store}.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(feats)
    with open(root / "folds.csv", "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(folds[0])).writerows(folds)
    return len(man)


def selftest(data_root: Optional[str], modes: Optional[Sequence[str]] = None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(data_root) if data_root else Path(tmp) / "cwt_v2"
        if not data_root:
            make_fake_store(root)
        combos = [(m, "mid", "concat") for m in (modes or ("cnn", "hybrid", "phys"))]
        if not modes:
            combos.append(("hybrid", "all", "gate"))      # CBAM after every stage + gated fusion
        hybrid_runs = []
        for mode, cbam, fusion in combos:
            print(f"\n########## SELFTEST input_mode = {mode}, cbam = {cbam}, fusion = {fusion} ##########")
            cfg = C.TrainConfig(data_root=str(root), out_dir=str(Path(tmp) / "runs"), models=["resnet18"],
                                pretrained=False, epochs=2, patience=2, batch_size=16, epoch_samples=64,
                                num_workers=0, val_max_images=0, train_snr=["clean", "snr_m5dB"],
                                val_snr=["clean", "snr_m5dB"], input_mode=mode, cbam=cbam, fusion=fusion)
            cfg.validate()
            run_dir = phase_train(cfg, dry_run=False)[0]
            phase_valreport(cfg, run_dir)
            phase_test(cfg, run_dir, force=False)
            try:
                phase_test(cfg, run_dir, force=False)
                raise AssertionError("test-once lock does not work")
            except SystemExit:
                pass
            assert (run_dir / "test" / "test_by_snr.csv").is_file() and (run_dir / "test" / "confusion_all.png").is_file()
            ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            assert ck["input_mode"] == mode and (ck["phys_norm"] is None) == (mode == "cnn")
            assert ck["fusion"] == fusion and ck["cbam"] == cbam
            if mode == "hybrid":
                hybrid_runs.append(run_dir)
        if len(hybrid_runs) >= 2:                         # ensemble val (concat + gate)
            print("\n########## SELFTEST ensemble val ##########")
            phase_valensemble(cfg, hybrid_runs, Path(tmp) / "runs" / "ensemble_val")
            assert (Path(tmp) / "runs" / "ensemble_val" / "val_summary.csv").is_file()
            phase_testensemble(cfg, hybrid_runs, Path(tmp) / "runs" / "ensemble_test")
            assert (Path(tmp) / "runs" / "ensemble_test" / "test_by_snr.csv").is_file()
            try:
                phase_testensemble(cfg, hybrid_runs, Path(tmp) / "runs" / "ensemble_test")
                raise AssertionError("ensemble test-once lock does not work")
            except SystemExit:
                pass
        selftest_v3(root, Path(tmp))
        print("\nSELFTEST PASS")


def selftest_v3(root: Path, tmp: Path) -> None:
    """v3: SupCon (positive pair definition), MixStyle (train only), 2-fold CV + valreport + cvsummary."""
    from make_cv_folds import deal, read_groups, write
    from model import mixstyle
    print("\n########## SELFTEST v3: SupCon / MixStyle / CV ##########")
    torch.manual_seed(0)
    sc = SupConLoss(0.1)
    z = torch.nn.functional.normalize(torch.randn(6, 8), dim=1)
    lab, grp = torch.tensor([0, 0, 0, 1, 1, 2]), torch.tensor([0, 0, 1, 2, 3, 4])
    # same-class, different-bearing samples get similar z -> loss must be lower than for random z
    z_good = z.clone()
    z_good[2] = z_good[0]
    z_good[4] = z_good[3]
    assert float(sc(z_good, lab, grp)) < float(sc(z, lab, grp))
    # only same-class SAME-bearing pairs -> no positives -> loss = 0
    assert float(sc(z, torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0, 0, 1, 1, 2, 2]))) == 0.0
    x = torch.randn(8, 4, 5, 5) * torch.arange(1, 9).view(8, 1, 1, 1)
    y_ms = mixstyle(x, p=1.0, alpha=0.1)
    assert y_ms.shape == x.shape and not torch.allclose(y_ms, x)
    m = BearingFaultModel("resnet18", "none", False, input_mode="hybrid", n_phys=N_FAKE_PHYS, mixstyle=True, supcon_dim=16)
    xb, fb = torch.randn(4, 3, 224, 224), torch.randn(4, N_FAKE_PHYS)
    m.train()
    out = m(xb, fb)
    assert isinstance(out, tuple) and out[1].shape == (4, 16) and torch.allclose(out[1].norm(dim=1), torch.ones(4), atol=1e-4)
    m.eval()
    with torch.no_grad():
        a1, a2 = m(xb, fb), m(xb, fb)
    assert torch.is_tensor(a1) and torch.allclose(a1, a2), "eval must be deterministic (MixStyle off)"
    assert m.embed(xb, fb).shape == (4, m.embed_dim)
    # 2-fold CV on the fake store: each (dataset, class) has 2 non-test blocks -> 1 block per fold
    rows = read_groups(root / "folds.csv")
    cv_csv = tmp / "cv_folds.csv"
    write(cv_csv, rows, deal(rows, 2, 42))
    runs = []
    for k in (0, 1):
        cfg = C.TrainConfig(data_root=str(root), out_dir=str(tmp / "runs_cv"), models=["resnet18"], pretrained=False,
                            epochs=2, patience=2, batch_size=16, epoch_samples=64, num_workers=0, val_max_images=0,
                            train_snr=["clean", "snr_m5dB"], val_snr=["clean", "snr_m5dB"], input_mode="hybrid",
                            cbam="none", cv_folds=str(cv_csv), fold=k, mixstyle=True, supcon_weight=0.2,
                            run_tag="f3")
        cfg.validate()
        rd = phase_train(cfg, dry_run=False)[0]
        assert rd.name.startswith("resnet18_cbam-none_hybrid_ms_sc0.2_f3_cv%d_" % k), rd.name
        ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        va_groups = {g for g, f in ck["cv_map"].items() if f == k}
        assert ck["fold"] == k and ck["mixstyle"] and ck["supcon_dim"] == cfg.supcon_dim
        phase_valreport(cfg, rd)
        z = np.load(rd / "val_probs.npz")
        assert set(z["group"].tolist()) == va_groups, (set(z["group"].tolist()), va_groups)
        h = list(csv.DictReader(open(rd / "history.csv", encoding="utf-8")))
        assert float(h[0]["train_supcon"]) > 0, h[0]
        try:
            phase_test(cfg, rd, force=False)
            raise AssertionError("CV runs must not be scored on the old test store")
        except SystemExit:
            pass
        runs.append(rd)
    cfg.fold = -1
    phase_cvsummary(cfg, runs, tmp / "runs_cv" / "cv_summary")
    cs = list(csv.DictReader(open(tmp / "runs_cv" / "cv_summary" / "cv_summary.csv", encoding="utf-8")))
    assert any(r["vote"] == "10" and r["dataset"] == "all" and r["n_folds"] == "2" for r in cs), cs
    og = list(csv.DictReader(open(tmp / "runs_cv" / "cv_summary" / "cv_oof_by_group.csv", encoding="utf-8")))
    assert len(og) == len(rows), (len(og), len(rows))
    try:
        phase_cvsummary(cfg, [runs[0], runs[0]], tmp / "x")
        raise AssertionError("cvsummary must reject duplicate folds")
    except SystemExit:
        pass
    # cross-rig: 'ottawa' only in train_val and not trained on -> 2-fold crossreport
    n_ot = add_fake_holdout(root, "ottawa", seed=2, store="train_val")
    phase_crossreport(cfg, runs, ["ottawa"], tmp / "runs_cv" / "cross_ottawa")
    zc = np.load(tmp / "runs_cv" / "cross_ottawa" / "val_probs.npz")
    assert len(zc["y"]) == n_ot and set(zc["dataset"].tolist()) == {"ottawa"}, (len(zc["y"]), n_ot)
    for bad in (["cwru"], ["hust"]):                         # trained / holdout dataset -> must be rejected
        if bad == ["hust"]:
            (root / "prepare_info.json").write_text(json.dumps({"split_mode": "cv", "holdout": ["hust"]}), encoding="utf-8")
        try:
            phase_crossreport(cfg, runs, bad, tmp / "x_cross")
            raise AssertionError(f"crossreport must reject {bad}")
        except SystemExit:
            pass
    # J0: a negative-fold block stays out of fold 0 train/val; --cross-excluded scores exactly that block
    cvr = list(csv.DictReader(open(cv_csv, encoding="utf-8")))
    drop = next(r for r in cvr if r["fold"] == "1" and r["dataset"] != "ottawa")
    drop["fold"] = "-1"
    cv_j0 = tmp / "cv_folds_j0.csv"
    with open(cv_j0, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cvr[0]))
        w.writeheader()
        w.writerows(cvr)
    key = f"{drop['dataset']}:{drop['group_id']}"
    import dataclasses
    cfg0 = dataclasses.replace(cfg, cv_folds=str(cv_j0), fold=0, run_tag="j0", out_dir=str(tmp / "runs_j0"),
                               datasets=list(ck["config"]["datasets"]), input_mode=ck["config"]["input_mode"])
    cfg0.validate()
    rd0 = phase_train(cfg0, dry_run=False)[0]
    ck0 = torch.load(rd0 / "best.pt", map_location="cpu", weights_only=False)
    assert key not in ck0["train_val_groups"] and ck0["cv_map"][key] == -1, key
    phase_crossreport(cfg0, [rd0], [], tmp / "runs_j0" / "cross_excluded", excluded=True)
    zx = np.load(tmp / "runs_j0" / "cross_excluded" / "val_probs.npz")
    assert set(zx["group"].tolist()) == {key}, set(zx["group"].tolist())
    try:
        phase_crossreport(cfg0, runs[:1], [], tmp / "x_excl", excluded=True)   # normal run: no negative-fold blocks
        raise AssertionError("--cross-excluded must reject a run without excluded blocks")
    except SystemExit:
        pass
    try:
        cfg0.fold = -1
        build_train_val(cfg0, cv_map=read_cv_map(str(cv_j0)))
        raise AssertionError("a negative fold must never be a val fold")
    except SystemExit:
        pass
    # stage B: a split_mode = cv store may be tested (once per fold) + 5-fold ensemble from saved probs
    # real holdout: 'hust' only in the test store and not in the training datasets
    n_hust = add_fake_holdout(root, "hust")
    (root / "prepare_info.json").write_text(json.dumps({"split_mode": "cv", "holdout": ["hust"]}), encoding="utf-8")
    assert "hust" not in ck["config"]["datasets"]
    for rd in runs:
        phase_test(cfg, rd, force=False)
        z = np.load(rd / "test" / "test_probs.npz")
        assert len(z["y"]) > n_hust > 0, (len(z["y"]), n_hust)      # hust images were read too
    phase_testensemble(cfg, runs, tmp / "runs_cv" / "ensemble_test")
    ens = list(csv.DictReader(open(tmp / "runs_cv" / "ensemble_test" / "test_by_snr.csv", encoding="utf-8")))
    assert any(r.get("dataset") == "hust" for r in ens), "ensemble test must include the hust holdout"
    (root / "prepare_info.json").unlink()
    print("SELFTEST v3 PASS")


# CLI
def parse_args(argv=None) -> argparse.Namespace:
    d = C.TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["train", "test", "valreport", "cvsummary", "crossreport"], default="train")
    ap.add_argument("--cross-datasets", nargs="+", default=[], help="(crossreport) cross-rig datasets, e.g. ottawa")
    ap.add_argument("--cross-excluded", action="store_true",
                    help="(crossreport, J0) score the negative-fold blocks of the run's cv_folds instead of --cross-datasets")
    ap.add_argument("--cv-folds", default="", help="(v3 A1) cv_folds.csv from make_cv_folds.py")
    ap.add_argument("--fold", type=int, default=-1, help="(v3 A1) val fold, 0..K-1")
    ap.add_argument("--mixstyle", action="store_true", help="(v3 A3) MixStyle after backbone stages 1-2")
    ap.add_argument("--supcon", type=float, default=0.0, help="(v3 A4) SupCon weight, 0.1-0.5 suggested; 0 = off")
    ap.add_argument("--supcon-temp", type=float, default=0.1)
    ap.add_argument("--run-tag", default="", help="tag added to the run name, e.g. f3 (v3 features)")
    ap.add_argument("--image-mode", choices=list(C.IMAGE_MODES), default="",
                    help="jet | phys3; empty = read prepare_info.json of --data-root")
    ap.add_argument("--data-root", default=d.data_root)
    ap.add_argument("--extra-roots", nargs="*", default=[], help="extra stores, e.g. a CWRU+MFPT store with all windows")
    ap.add_argument("--balance", choices=["class", "dataset_class"], default=d.balance)
    ap.add_argument("--no-cudnn", action="store_true", help="disable cuDNN if the GPU still raises 'unable to find an engine'")
    ap.add_argument("--out-dir", default=d.out_dir)
    ap.add_argument("--run-dir", nargs="+", help="(--phase test) run folder holding best.pt")
    ap.add_argument("--force-retest", action="store_true")
    ap.add_argument("--vote", type=int, default=10, help="(test) consecutive windows per diagnosis segment; 1 = off")
    ap.add_argument("--models", nargs="+", default=d.models)
    ap.add_argument("--cbam", choices=C.CBAM_MODES, default=d.cbam)
    ap.add_argument("--input-mode", choices=["cnn", "hybrid", "phys"], default=d.input_mode,
                    help="cnn = CWT image only | hybrid = image + envelope spectrum | phys = envelope spectrum only (ablation)")
    ap.add_argument("--phys-dropout", type=float, default=d.phys_dropout,
                    help="(hybrid) probability of hiding the physics branch per sample during training; 0.3 suggested")
    ap.add_argument("--balance-power", type=float, default=d.balance_power,
                    help="1 = fully class-balanced (default); 0.7 = fewer ball repeats, more PU weight")
    ap.add_argument("--fusion", choices=["concat", "gate"], default=d.fusion,
                    help="(hybrid) concat = plain concatenation | gate = learned per-branch gate")
    ap.add_argument("--features-dir", default=d.features_dir,
                    help="folder holding <root name>/<store>/features_<store>.csv if the CSVs are not in the data root")
    ap.add_argument("--no-pretrained", action="store_true", help="selftest only; the project requires ImageNet weights")
    ap.add_argument("--datasets", nargs="+", default=d.datasets)
    ap.add_argument("--train-snr", nargs="+", default=d.train_snr)
    ap.add_argument("--val-snr", nargs="+", default=d.val_snr)
    ap.add_argument("--val-max-images", type=int, default=d.val_max_images)
    ap.add_argument("--epoch-samples", type=int, default=d.epoch_samples)
    ap.add_argument("--focal-gamma", type=float, default=d.focal_gamma)
    ap.add_argument("--focal-alpha", action="store_true")
    ap.add_argument("--specaug-p", type=float, default=d.specaug_p)
    ap.add_argument("--mixup", type=float, default=d.mixup_alpha, help="Mixup alpha; 0 = off (0.4 suggested)")
    ap.add_argument("--mixup-p", type=float, default=d.mixup_p, help="probability of Mixup per batch")
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--patience", type=int, default=d.patience)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--ensemble", action="store_true",
                    help="valreport/test: average the probabilities of ALL --run-dir (ensemble); test reads the saved test_probs.npz")
    ap.add_argument("--dry-run", action="store_true", help="print config + image counts, no training")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.selftest:
        if a.no_cudnn:
            torch.backends.cudnn.enabled = False
        selftest(None)
        return
    cfg = C.TrainConfig(
        data_root=a.data_root, extra_roots=a.extra_roots, balance=a.balance, cudnn=not a.no_cudnn, out_dir=a.out_dir, models=a.models, cbam=a.cbam, input_mode=a.input_mode, fusion=a.fusion, phys_dropout=a.phys_dropout, balance_power=a.balance_power, features_dir=a.features_dir, pretrained=not a.no_pretrained,
        datasets=a.datasets, train_snr=a.train_snr, val_snr=a.val_snr, val_max_images=a.val_max_images,
        epoch_samples=a.epoch_samples, focal_gamma=a.focal_gamma, focal_alpha=a.focal_alpha, specaug_p=a.specaug_p, mixup_alpha=a.mixup, mixup_p=a.mixup_p, weight_decay=a.weight_decay,
        epochs=a.epochs, patience=a.patience, batch_size=a.batch_size, lr=a.lr, num_workers=a.num_workers,
        multi_gpu=not a.single_gpu, vote=a.vote, amp=not a.no_amp, seed=a.seed,
        cv_folds=a.cv_folds, fold=a.fold, run_tag=a.run_tag, mixstyle=a.mixstyle, supcon_weight=a.supcon, supcon_temp=a.supcon_temp,
        image_mode=a.image_mode or read_prepare_info(a.data_root).get("image_mode", "jet"))
    if a.phase == "cvsummary":
        if not a.run_dir or len(a.run_dir) < 2:
            raise SystemExit("--phase cvsummary needs --run-dir of >= 2 folds")
        phase_cvsummary(cfg, [Path(r) for r in a.run_dir], Path(a.out_dir) / f"cv_{Path(a.run_dir[0]).name.rsplit('_cv', 1)[0]}")
        return
    cfg.validate()
    if a.phase == "train":
        phase_train(cfg, a.dry_run)
    elif a.phase == "crossreport":
        if not a.run_dir or bool(a.cross_datasets) == a.cross_excluded:
            raise SystemExit("--phase crossreport needs --run-dir (the folds) and ONE of: --cross-datasets (e.g. ottawa)"
                             " or --cross-excluded")
        rds = [Path(r) for r in a.run_dir]
        what = "excluded" if a.cross_excluded else "_".join(a.cross_datasets)
        phase_crossreport(cfg, rds, a.cross_datasets, Path(a.out_dir) /
                          f"cross_{what}_{rds[0].name.rsplit('_cv', 1)[0]}", excluded=a.cross_excluded)
    elif a.phase == "valreport":
        if not a.run_dir:
            raise SystemExit("--phase valreport needs --run-dir")
        if a.ensemble:
            if len(a.run_dir) < 2:
                raise SystemExit("--ensemble needs at least 2 --run-dir")
            phase_valensemble(cfg, [Path(r) for r in a.run_dir], Path(a.out_dir) / "ensemble_val")
        else:
            for rd in a.run_dir:
                phase_valreport(cfg, Path(rd))
    else:
        if not a.run_dir:
            raise SystemExit("--phase test needs --run-dir <folder with best.pt>")
        if a.ensemble:
            phase_testensemble(cfg, [Path(r) for r in a.run_dir], Path(a.out_dir) / "ensemble_test")
            return
        for rd in a.run_dir:
            phase_test(cfg, Path(rd), a.force_retest)


if __name__ == "__main__":
    main(sys.argv[1:])
