# -*- coding: utf-8 -*-
"""Manifest reading, leakage checks, SpecAugment, weighted sampling and DataLoaders.

Splits are made once in prepare_data.py (by bearing) and frozen in folds.csv; this module only reads
them and asserts no group appears in two splits. The test store is opened only by build_test().
"""

from __future__ import annotations

import csv
import gc
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import ImageReadMode, decode_image, read_file

from config import (CLASS_TO_IDX, CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, JET_ZERO_RGB, NUM_CLASSES,
                    SNR_LEVELS, TrainConfig)


class Item(NamedTuple):
    path: str
    label: int
    dataset: str
    group: str       # "<dataset>:<group_id>", the unit of splitting
    record: str
    snr: str


def read_manifest(store_dir: Path, store: str, datasets: Sequence[str], snrs: Sequence[str]) -> Dict[str, List[Item]]:
    """{split: [Item]} from <store_dir>/manifest_<store>.csv, filtered by dataset and SNR."""
    path = store_dir / f"manifest_{store}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. --data-root must contain train_val/ and test/.")
    out: Dict[str, List[Item]] = {}
    ds_ok, snr_ok = set(datasets), set(snrs)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] in ds_ok and r["snr"] in snr_ok:
                out.setdefault(r["split"], []).append(Item(
                    str(store_dir / r["path"]), CLASS_TO_IDX[r["label"]], r["dataset"],
                    f"{r['dataset']}:{r['group_id']}", r["record_id"], r["snr"]))
    return out


def read_frozen_folds(data_root: Path) -> Dict[str, str]:
    with open(data_root / "folds.csv", newline="", encoding="utf-8") as f:
        return {f"{r['dataset']}:{r['group_id']}": r["split"] for r in csv.DictReader(f)}


def groups_of(items: Sequence[Item]) -> Set[str]:
    return {it.group for it in items}


def assert_no_leakage(named: Dict[str, Sequence[Item]], folds: Dict[str, str]) -> None:
    """No group in two splits, and every group sits in the split folds.csv says."""
    names = list(named)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = groups_of(named[a]) & groups_of(named[b])
            if both:
                raise AssertionError(f"LEAK: {len(both)} groups in both {a} and {b}, e.g. {sorted(both)[:3]}")
        wrong = [g for g in groups_of(named[a]) if folds.get(g) != a]
        if wrong:
            raise AssertionError(f"Groups {wrong[:3]} are not '{a}' in folds.csv")


def subsample(items: Sequence[Item], k: int, seed: int) -> List[Item]:
    """Fixed-seed subsample of k items, stratified by (class, SNR)."""
    if k <= 0 or len(items) <= k:
        return list(items)
    rng = random.Random(seed)
    strata: Dict[Tuple[int, str], List[Item]] = {}
    for it in items:
        strata.setdefault((it.label, it.snr), []).append(it)
    out: List[Item] = []
    for key in sorted(strata):
        grp = strata[key]
        out += rng.sample(grp, max(1, round(k * len(grp) / len(items))))
    return out


_JET0 = torch.tensor(JET_ZERO_RGB).view(3, 1, 1)
_ZERO3 = torch.zeros(3, 1, 1)


def spec_augment(img: torch.Tensor, cfg: TrainConfig, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Mask horizontal (frequency) and vertical (time) bands of a (3, H, W) image in [0, 1].

    One mask for all three channels (they encode a single amplitude), filled with the zero-amplitude
    colour, before ImageNet normalisation. No flips: they would reverse the frequency or time axis.
    """
    if torch.rand(1, generator=gen).item() >= cfg.specaug_p:
        return img
    _, h, w = img.shape
    mask = torch.zeros(h, w, dtype=torch.bool)
    for n, max_w, size, axis in ((cfg.freq_masks, cfg.freq_max_width, h, 0),
                                 (cfg.time_masks, cfg.time_max_width, w, 1)):
        for _ in range(n):
            width = int(torch.randint(0, max_w + 1, (1,), generator=gen))
            if width == 0:
                continue
            start = int(torch.randint(0, size - width + 1, (1,), generator=gen))
            if axis == 0:
                mask[start:start + width, :] = True
            else:
                mask[:, start:start + width] = True
    fill = _ZERO3 if cfg.image_mode == "phys3" else _JET0
    return torch.where(mask.unsqueeze(0), fill.to(img.dtype), img)


class CWTDataset(Dataset):
    """Returns (image, physics features, label, index). Images are already 224x224 RGB."""

    def __init__(self, items: Sequence[Item], cfg: TrainConfig, train: bool,
                 feats: Optional[Dict[str, "torch.Tensor"]] = None, norm: Optional[dict] = None):
        # Keep everything in numpy arrays, not lists of Python objects: forked DataLoader workers
        # touch refcounts of Python objects and copy their pages, which ran Kaggle out of RAM (exit 137).
        self.cfg, self.train = cfg, train
        self.paths = np.array([it.path for it in items])
        self.labels = np.array([it.label for it in items], dtype=np.int64)
        gid = {g: k for k, g in enumerate(sorted({it.group for it in items}))}
        self.groups = np.array([gid[it.group] for it in items], dtype=np.int64)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self.empty = torch.zeros(0)
        self.phys = None
        if feats is not None:
            m = torch.stack([feats[it.path] for it in items]) if len(items) else torch.zeros(0, 0)
            self.phys = ((m - norm["mean"]) / norm["std"]).numpy().astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        f = torch.from_numpy(self.phys[i].copy()) if self.phys is not None else self.empty
        y = int(self.labels[i])
        if self.cfg.input_mode == "phys":
            return self.empty, f, y, i
        path = str(self.paths[i])
        img = decode_image(read_file(path), mode=ImageReadMode.RGB)
        if img.shape[-2:] != (IMG_SIZE, IMG_SIZE):
            raise ValueError(f"{path}: size {tuple(img.shape)} is not {IMG_SIZE}x{IMG_SIZE}")
        x = img.float().div_(255.0)
        if self.train:
            x = spec_augment(x, self.cfg)
        return (x - self.mean) / self.std, f, y, i


def class_counts(items: Sequence[Item]) -> List[int]:
    c = Counter(it.label for it in items)
    return [c.get(k, 0) for k in range(NUM_CLASSES)]


def make_weighted_sampler(items: Sequence[Item], num_samples: int, seed: int,
                          balance: str = "class", power: float = 1.0) -> WeightedRandomSampler:
    """Sample num_samples items per epoch with replacement so each class gets ~1/4.

    balance='dataset_class' also splits each class equally between the datasets that have it.
    Without it PU (~40x more images than CWRU) fills normal/outer/inner and the model learns the PU rig.
    power < 1 gives partial balancing (0 = plain random sampling).
    """
    if power < 1:
        a = 1.0 - power
        n_c = Counter(it.label for it in items)
        n_dc = Counter((it.dataset, it.label) for it in items) if balance == "dataset_class" else \
            Counter(("*", it.label) for it in items)
        key = (lambda it: (it.dataset, it.label)) if balance == "dataset_class" else (lambda it: ("*", it.label))
        z_c = sum(v ** a for v in n_c.values())
        z_dc = Counter()
        for (d, lab), v in n_dc.items():
            z_dc[lab] += v ** a
        w = torch.tensor([(n_c[it.label] ** a / z_c) * (n_dc[key(it)] ** a / z_dc[it.label]) / n_dc[key(it)]
                          for it in items], dtype=torch.double)
    elif balance == "dataset_class":
        n_dc = Counter((it.dataset, it.label) for it in items)
        n_ds_per_class = Counter(lab for (_, lab) in n_dc)
        w = torch.tensor([1.0 / (n_ds_per_class[it.label] * n_dc[(it.dataset, it.label)]) for it in items],
                         dtype=torch.double)
    else:
        counts = class_counts(items)
        w = torch.tensor([1.0 / counts[it.label] for it in items], dtype=torch.double)
    return WeightedRandomSampler(w, num_samples=num_samples, replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def _loader(ds: Dataset, cfg: TrainConfig, sampler=None, shuffle=False) -> DataLoader:
    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    if cfg.num_workers > 0:
        # prefetch 2 instead of 4 and no persistent val workers: saves ~2.5 GB RAM on Kaggle
        kw.update(persistent_workers=sampler is not None, prefetch_factor=2)
    gc.collect()
    gc.freeze()
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, shuffle=shuffle, drop_last=False, **kw)


def read_features(root: Path, store: str, cfg: TrainConfig) -> Dict[str, torch.Tensor]:
    """{absolute image path: physics vector} from features_<store>.csv.

    Looks in <root>/<store>/ first, then under cfg.features_dir (features uploaded as a separate dataset).
    """
    cands = [root / store / f"features_{store}.csv"]
    if cfg.features_dir:
        cands.append(Path(cfg.features_dir) / root.name / store / f"features_{store}.csv")
        cands.append(Path(cfg.features_dir) / root.name / f"features_{store}.csv")
    path = next((c for c in cands if c.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No physics features for {root.name}/{store}; tried: {[str(c) for c in cands]}")
    out: Dict[str, torch.Tensor] = {}
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            out[str(root / store / row[0])] = torch.tensor([float(v) for v in row[1:]], dtype=torch.float32)
    return out


def phys_norm(items: Sequence[Item], feats: Dict[str, torch.Tensor]) -> dict:
    """z-score stats from the training items only (saved in best.pt)."""
    m = torch.stack([feats[it.path] for it in items])
    return {"mean": m.mean(0), "std": m.std(0).clamp_min(1e-6)}


def load_store(cfg: TrainConfig, store: str, snrs: Sequence[str]
               ) -> Tuple[Dict[str, List[Item]], Dict[str, str], Optional[Dict[str, torch.Tensor]]]:
    """Read `store` from data_root and extra_roots. A dataset found in a later root replaces the earlier one.

    All roots must share the same folds.csv.
    """
    roots = [Path(cfg.data_root)] + [Path(r) for r in cfg.extra_roots]
    folds = read_frozen_folds(roots[0])
    by_ds: Dict[str, Dict[str, List[Item]]] = {}
    feats: Optional[Dict[str, torch.Tensor]] = {} if cfg.input_mode != "cnn" else None
    for root in roots:
        f2 = read_frozen_folds(root)
        diff = [g for g in f2 if g in folds and f2[g] != folds[g]]
        if diff:
            raise AssertionError(f"{root}/folds.csv differs from {roots[0]}/folds.csv for groups {diff[:3]}")
        parts = read_manifest(root / store, store, cfg.datasets, snrs)
        found: Dict[str, Dict[str, List[Item]]] = {}
        for split, items in parts.items():
            for it in items:
                found.setdefault(it.dataset, {}).setdefault(split, []).append(it)
        by_ds.update(found)
        if feats is not None and found:
            feats.update(read_features(root, store, cfg))
    out: Dict[str, List[Item]] = {}
    for parts in by_ds.values():
        for split, items in parts.items():
            out.setdefault(split, []).extend(items)
    if feats is not None:
        miss = [it.path for items in out.values() for it in items if it.path not in feats]
        if miss:
            raise SystemExit(f"{len(miss)} images have no physics features, e.g. {miss[:2]}")
    return out, folds, feats


def read_cv_map(path: str) -> Dict[str, int]:
    """{'<dataset>:<group_id>': fold} from cv_folds.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return {f"{r['dataset']}:{r['group_id']}": int(r["fold"]) for r in csv.DictReader(f)}


def split_cv(tr_parts: Dict[str, List[Item]], va_parts: Dict[str, List[Item]], cv_map: Dict[str, int],
             fold: int) -> Tuple[List[Item], List[Item]]:
    """val = groups with fold == k, train = the rest. Groups with a negative fold are left out entirely."""
    if fold < 0 or fold not in set(cv_map.values()):
        raise SystemExit(f"fold {fold} not in cv_folds.csv (have {sorted(f for f in set(cv_map.values()) if f >= 0)})")
    tr = [it for items in tr_parts.values() for it in items if 0 <= cv_map.get(it.group, -1) != fold]
    va = [it for items in va_parts.values() for it in items if cv_map.get(it.group) == fold]
    dropped = {it.group for items in tr_parts.values() for it in items if cv_map.get(it.group, 0) < 0}
    if dropped:
        print(f"[CV] dropping {len(dropped)} groups with a negative fold: {', '.join(sorted(dropped))}")
    unknown = {it.group for items in tr_parts.values() for it in items} - set(cv_map)
    if unknown:
        raise SystemExit(f"{len(unknown)} train_val groups are missing from cv_folds.csv, e.g. {sorted(unknown)[:3]}"
                         " -> rebuild cv_folds.csv from this store's folds.csv")
    return tr, va


def build_train_val(cfg: TrainConfig, norm: Optional[dict] = None, cv_map: Optional[Dict[str, int]] = None):
    """Reads only the train_val store. Returns (train_loader, val_loader, train_items, val_items, norm)."""
    tr_parts, folds, feats = load_store(cfg, "train_val", cfg.train_snr)
    va_parts, _, feats_v = load_store(cfg, "train_val", cfg.val_snr)
    if feats is not None:
        feats.update(feats_v)
    if cv_map is not None:
        tr, va = split_cv(tr_parts, va_parts, cv_map, cfg.fold)
    else:
        tr, va = tr_parts.get("train", []), va_parts.get("val", [])
    if not tr or not va:
        raise SystemExit(f"Empty split: train {len(tr)}, val {len(va)} images")
    test_groups = {g for g, s in folds.items() if s == "test"}
    assert not (groups_of(tr) | groups_of(va)) & test_groups, "Test groups found in the train_val store!"
    if cv_map is not None:
        both = groups_of(tr) & groups_of(va)
        if both:
            raise AssertionError(f"LEAK (CV): {sorted(both)[:3]} in both train and val")
    else:
        assert_no_leakage({"train": tr, "val": va}, folds)
    va = subsample(va, cfg.val_max_images, cfg.seed)
    if feats is not None and norm is None:  # norm is passed in when re-scoring a saved run
        norm = phys_norm(tr, feats)
    train_loader = _loader(CWTDataset(tr, cfg, True, feats, norm), cfg,
                           sampler=make_weighted_sampler(tr, cfg.epoch_samples, cfg.seed, cfg.balance, cfg.balance_power))
    val_loader = _loader(CWTDataset(va, cfg, False, feats, norm), cfg)
    return train_loader, val_loader, tr, va, norm


def build_test(cfg: TrainConfig, train_groups: Set[str], norm: Optional[dict] = None):
    """Only for --phase test. norm must come from the training set (best.pt)."""
    parts, folds, feats = load_store(cfg, "test", SNR_LEVELS)
    te = parts.get("test", [])
    if not te:
        raise SystemExit("Test store is empty")
    overlap = groups_of(te) & train_groups
    if overlap:
        raise AssertionError(f"LEAK: test groups used in train/val: {sorted(overlap)[:3]}")
    assert_no_leakage({"test": te}, folds)
    return _loader(CWTDataset(te, cfg, False, feats, norm), cfg), te


def build_cross(cfg: TrainConfig, train_groups: Set[str], norm: Optional[dict] = None,
                groups: Optional[Set[str]] = None):
    """Cross-rig scoring: every train_val image of cfg.datasets regardless of split.

    None of these groups may have been used for training. If `groups` is given, keep only those (all must exist).
    """
    parts, _, feats = load_store(cfg, "train_val", cfg.val_snr)
    items = [it for split_items in parts.values() for it in split_items]
    if groups is not None:
        items = [it for it in items if it.group in groups]
        missing = sorted(groups - groups_of(items))
        if missing:
            raise SystemExit(f"{len(missing)} requested groups are not in the train_val store, e.g. {missing[:3]}")
    if not items:
        raise SystemExit(f"train_val store has no images for {cfg.datasets}")
    overlap = groups_of(items) & train_groups
    if overlap:
        raise AssertionError(f"LEAK: cross-scoring groups used in training: {sorted(overlap)[:3]}")
    return _loader(CWTDataset(items, cfg, False, feats, norm), cfg), items


def describe(items: Sequence[Item], name: str) -> str:
    c = class_counts(items)
    by_ds = Counter(it.dataset for it in items)
    return (f"{name:<6} {len(items):>7} images, {len(groups_of(items)):>3} groups | "
            + " ".join(f"{CLASSES[k]} {c[k]}" for k in range(NUM_CLASSES)) + " | "
            + " ".join(f"{d} {n}" for d, n in sorted(by_ds.items())))
