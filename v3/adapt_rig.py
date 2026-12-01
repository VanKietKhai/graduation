# -*- coding: utf-8 -*-
"""Optional extension: adapt J2 to the 608 rig, scored on bearings it did not adapt on.

The official rig result is the zero-shot score from score_rig.py. This script runs only after that score
exists, and it never changes it. It answers one question: does a short, label-free or head-only
adaptation on some rig bearings help on other bearings of the same rig?

Split by physical bearing, 2-fold swap (fixed in advance; both mounts and both speeds of a bearing stay
on one side):
    A: adapt on b01 b03 b05 b07, score b02 b04 b06 b08
    B: adapt on b02 b04 b06 b08, score b01 b03 b05 b07
Each bearing is scored exactly once (in A or in B), so pooling A and B gives one out-of-fold score per bearing.

Levels, all on the same 15 J2 models (3 backbones x 5 folds), same segments and same scoring as score_rig:
    M0        zero-shot. Recomputed and checked against the score_rig segment file; stops if they differ.
    M1_1file  AdaBN from ONE piezo file of one healthy bearing of the adapt half, no labels.
              BN running stats = ALPHA_1FILE * rig stats + (1 - ALPHA_1FILE) * J2 stats. Physics-feature
              normalisation unchanged. ConvNeXt has LayerNorm only, so it stays at M0.
    M1        AdaBN on all adapt-half windows (ALPHA_FULL), plus the 58 physics features re-standardised on
              the adapt half (replaces phys_norm from best.pt). No labels.
    M2        M1 plus training only the final Linear (head[1]) on the adapt half, with labels.
              Fixed recipe: class-balanced CE, AdamW lr 1e-3, wd 1e-4, 20 epochs, batch 128, seed 42,
              head dropout 0.2 active, no validation, no early stopping. Starts from each run's J2 head.

"Helpful" (fixed in advance): model-only macro-F1 at least HELPFUL_DELTA above M0 in BOTH splits.
Noise-session recordings (nhieu/) are never used to adapt; they are scored only in the split where their
bearing is in the score half. HUST is not touched. Hyperparameters are constants, not CLI flags.

    python adapt_rig.py --models <models_j2> --rig rig_608.json --data <recordings> \
                        --zero-shot <score_rig --out folder> --out <new folder>
    python adapt_rig.py --selftest

Writes adapt_rig_results.md/.json and adapt_rig_segments.csv to --out, plus cache/ (images as uint8, to
resume). Refuses to run if adapt_rig_results.json already exists in --out.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import gc
import hashlib
import json
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import demo_core as core
import prepare_data as pd_
import rig_io
import score_rig as sr
from config import CLASSES, IMAGENET_MEAN, IMAGENET_STD

VERSION = "adapt_rig_v1"
OUT_NAME = "adapt_rig_results"
SEG_CSV = "adapt_rig_segments.csv"
EXPORT_NAME = "adapted_model.pt"          # read by adapted_bank.py for the demo
EXPORT_SPLIT = "A"                        # exported model = split A, so the demo may only show b02 b04 b06 b08

# ---- fixed in advance (2026-11-27), before any rig data was seen; do not tune on rig recordings ----
SPLITS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "A": (("b01", "b03", "b05", "b07"), ("b02", "b04", "b06", "b08")),
    "B": (("b02", "b04", "b06", "b08"), ("b01", "b03", "b05", "b07")),
}
METHODS = ("M0", "M1_1file", "M1", "M2")
METHOD_NAMES = {"M0": "M0 zero-shot", "M1_1file": "M1-1file AdaBN (1 healthy file, alpha 0.5)",
                "M1": "M1 AdaBN + physics re-standardisation", "M2": "M2 = M1 + head-only fine-tune"}
ALPHA_1FILE = 0.5
ALPHA_FULL = 1.0
HEAD_LR = 1e-3
HEAD_WD = 1e-4
HEAD_EPOCHS = 20
HEAD_BATCH = 128
SEED = 42
BN_BATCH = 64              # stats pass; a last batch smaller than BN_BATCH // 2 joins the previous one
EMBED_BATCH = 64
HELPFUL_DELTA = 0.05
M0_TOL = 1e-3              # max |p_recomputed - p_zero_shot| per segment and class (CSV stores 6 decimals)
PHYS_STD_MIN = 1e-6        # same clamp as dataset.phys_norm
# HUST dry run (fixed 2026-11-30, after HUST was scored once; labelled adaptation, reported separately).
# Split unit = bearing size 620x (the digit in the file name, e.g. I500 -> 6205); all loads of a size stay on one side.
HUST_SPLITS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "A": (("4", "6", "8"), ("5", "7")),
    "B": (("5", "7"), ("4", "6", "8")),
}
HUST_SNR = (None, 10.0, 5.0, 0.0, -5.0, -10.0)   # = prepare_data DEFAULT_SNR, the levels of the HUST test store
# Official HUST scores (results/ket_qua_cv_v3.md, 22-23/11/2026): 10-window macro-F1 over all 19 blocks and all
# SNR levels, 5-fold ensemble; per-fold values where the log printed them. M0 must reproduce them.
HUST_OFFICIAL = {"efficientnet_b0": (0.550, (0.535, 0.547, 0.555, 0.535, 0.531)),
                 "convnext_tiny": (0.545, (0.546, 0.543, 0.536, 0.545, 0.499)),
                 "resnet18": (0.526, None)}
HUST_TOL = 0.003           # official numbers are rounded to 3 decimals; GPU vs CPU can flip a few segments
HUST_OUT = "adapt_hust_results"
HUST_CSV = "adapt_hust_segments.csv"
# ------------------------------------------------------------------------------------------------------

_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


class AdaptError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- window store

@dataclass
class FileEntry:
    rec: dict                    # from score_rig.collect
    noise: bool
    offset: int                  # first global window id
    n: int
    chunks: List[List[int]]      # local window indices per 10-window segment, as score_rig
    seg_ev: List[dict]           # per segment: detected, ambiguous, envelope label
    seg_time: List[Tuple[float, float]]
    u8: Optional[np.ndarray] = None   # memmap (n, 3, 224, 224) uint8


@dataclass
class Store:
    files: List[FileEntry]
    feats: np.ndarray            # (N, 58) raw physics features
    labels: np.ndarray           # (N,) class index
    file_of: np.ndarray          # (N,) index into files
    local: np.ndarray            # (N,) window index inside its file

    @property
    def n(self) -> int:
        return int(self.labels.size)

    def ids_of(self, pred) -> np.ndarray:
        return np.concatenate([np.arange(f.offset, f.offset + f.n, dtype=np.int64) for f in self.files if pred(f)] or
                              [np.zeros(0, dtype=np.int64)]).astype(np.int64)

    def images(self, ids: np.ndarray) -> torch.Tensor:
        """Normalised float images, the same operations as demo_core.make_inputs."""
        out = np.empty((len(ids), 3, 224, 224), dtype=np.uint8)
        for j, i in enumerate(ids):
            out[j] = self.files[self.file_of[i]].u8[self.local[i]]
        t = torch.from_numpy(out).float().div_(255.0)
        return (t - _MEAN) / _STD


def _file_key(rec: dict, src: core.Source) -> str:
    return hashlib.sha256(json.dumps({"v": VERSION, "wav": rec["sha_wav"], "fs": rec["fs"], "rpm": rec["rpm"],
                                      "orders": src.orders}, sort_keys=True).encode()).hexdigest()


def rig_loader(geo: str):
    """Rig recording -> (cache stem, Source, 12 kHz signal, cache key). Adds the generic keys unit/name/calib_ok."""
    def load(rec: dict, nz: bool):
        rec.setdefault("unit", rec["bearing"])           # split unit = physical bearing
        rec.setdefault("name", rec["wav"].name)
        rec.setdefault("calib_ok", rec["channel"] == "piezo")
        src = core.source_from_rig(str(rec["wav"]), {**rec["meta"], "label": rec["label"]}, geo, name=rec["wav"].stem)
        return ("noise__" if nz else "") + rec["wav"].stem, src, src.x12k, _file_key(rec, src)
    return load


def build_store(recs: Sequence[dict], noise_flags: Sequence[bool], geo: Optional[str], cache: Path, log=print,
                loader=None) -> Store:
    """CWT images + features once per recording (demo_core.make_inputs), kept on disk as uint8."""
    cache.mkdir(parents=True, exist_ok=True)
    loader = loader or rig_loader(geo)
    files, feats, labels, file_of, local = [], [], [], [], []
    off = 0
    for fi, (rec, nz) in enumerate(zip(recs, noise_flags)):
        stem, src, x, key = loader(rec, nz)
        p_img, p_meta = cache / f"{stem}.u8.npy", cache / f"{stem}.meta.npz"
        ok = p_img.is_file() and p_meta.is_file() and str(np.load(p_meta)["key"]) == key
        if ok:
            z = np.load(p_meta)
            f_raw, idx = z["feats"], z["idx"]
            log(f"[{fi + 1}/{len(recs)}] {stem}: using cache")
        else:
            log(f"[{fi + 1}/{len(recs)}] {stem}: CWT images and features")
            imgs, f_raw, _, idx = core.make_inputs(x, src)
            u8 = torch.round((imgs * _STD[0] + _MEAN[0]) * 255.0).clamp_(0, 255).to(torch.uint8)
            back = (u8.float().div(255.0) - _MEAN[0]) / _STD[0]
            if not torch.equal(back, imgs):
                raise AdaptError(f"{stem}: uint8 round trip changed the images")
            np.save(p_img, u8.numpy())
            np.savez(p_meta, key=key, feats=np.asarray(f_raw, np.float32), idx=idx)
            del imgs, u8, back
            gc.collect()
        if not np.array_equal(idx, np.arange(len(idx), dtype=np.int64)):
            raise AdaptError(f"{stem}: unexpected window indices")
        chunks = core.segment_chunks(len(idx))
        evs, times = [], []
        for c in chunks:
            a, b = int(idx[c[0]]) * pd_.HOP_SIZE, int(idx[c[-1]]) * pd_.HOP_SIZE + pd_.WINDOW_SIZE
            ev = core.envelope_evidence(x[a:b], src.shaft_hz, src.orders)
            evs.append({"detected": ev["detected"], "ambiguous": ev["ambiguous"],
                        "envelope": ev["detected"][0] if ev["detected"] else "normal"})
            times.append((round(a / pd_.TARGET_FS, 4), round(b / pd_.TARGET_FS, 4)))
        fe = FileEntry(rec, nz, off, len(idx), chunks, evs, times, np.load(p_img, mmap_mode="r"))
        del x
        files.append(fe)
        feats.append(np.asarray(f_raw, np.float32))
        labels.append(np.full(len(idx), CLASSES.index(rec["label"]), np.int64))
        file_of.append(np.full(len(idx), fi, np.int64))
        local.append(np.arange(len(idx), dtype=np.int64))
        off += len(idx)
    return Store(files, np.concatenate(feats), np.concatenate(labels), np.concatenate(file_of),
                 np.concatenate(local))


# ----------------------------------------------------------------------------- model pieces

def bn_layers(model: nn.Module) -> List[nn.modules.batchnorm._BatchNorm]:
    return [m for m in model.net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def image_embed(model: nn.Module, store: Store, ids: np.ndarray, device: str) -> torch.Tensor:
    """z = backbone output (before fusion), eval mode, on CPU float32."""
    model.eval()
    out = []
    for a in range(0, len(ids), EMBED_BATCH):
        out.append(model.net(store.images(ids[a:a + EMBED_BATCH]).to(device)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 1)


@torch.no_grad()
def fused(model: nn.Module, z: torch.Tensor, f_norm: torch.Tensor, device: str) -> torch.Tensor:
    """h = [z; PhysMLP(f)] exactly as BearingFaultModel.embed with fusion='concat'."""
    model.eval()
    p = torch.cat([model.phys(f_norm[a:a + 4096].to(device)).float().cpu() for a in range(0, len(f_norm), 4096)])
    return torch.cat([z, p], 1)


@torch.no_grad()
def head_probs(linear: nn.Linear, h: torch.Tensor, device: str) -> np.ndarray:
    linear.eval()
    out = [torch.softmax(linear(h[a:a + 4096].to(device)).float(), 1).cpu() for a in range(0, len(h), 4096)]
    return torch.cat(out).numpy().astype(np.float64)


def _batches(order: np.ndarray, size: int) -> List[np.ndarray]:
    bs = [order[a:a + size] for a in range(0, len(order), size)]
    if len(bs) > 1 and len(bs[-1]) < size // 2:
        last = bs.pop()
        bs[-1] = np.concatenate([bs[-1], last])
    return bs


@torch.no_grad()
def adabn(model: nn.Module, store: Store, ids: np.ndarray, alpha: float, device: str, seed: Sequence[int]
          ) -> nn.Module:
    """Copy of `model` whose BN running stats = alpha * stats on `ids` + (1 - alpha) * J2 stats.

    The pass runs BN in train mode (batch statistics, as in AdaBN) with everything else in eval mode
    (dropout and stochastic depth off). Statistics are the exact pooled mean/var of each BN input over all
    windows, not a momentum average. No weight is changed.
    """
    m = copy.deepcopy(model).eval()
    bns = bn_layers(m)
    if not bns or alpha == 0.0:
        return m
    if len(ids) < 2:
        raise AdaptError("AdaBN needs at least 2 windows")
    old = [(bn.running_mean.clone(), bn.running_var.clone()) for bn in bns]
    acc = [[0.0, 0.0, 0] for _ in bns]

    def hook(i):
        def f(mod, inp):
            x = inp[0].detach().double()
            dims = [d for d in range(x.dim()) if d != 1]
            acc[i][0] = acc[i][0] + x.sum(dims)
            acc[i][1] = acc[i][1] + (x * x).sum(dims)
            acc[i][2] += x.numel() // x.shape[1]
        return f

    hs = [bn.register_forward_pre_hook(hook(i)) for i, bn in enumerate(bns)]
    for bn in bns:
        bn.train()
    rng = np.random.default_rng(list(seed))
    for b in _batches(rng.permutation(ids), BN_BATCH):
        m.net(store.images(np.sort(b)).to(device))
    for h in hs:
        h.remove()
    for bn, (s, sq, n), (mu0, var0) in zip(bns, acc, old):
        mu = s / n
        var = (sq / n - mu * mu).clamp_min(0) * (n / max(n - 1, 1))
        bn.running_mean.copy_((alpha * mu + (1 - alpha) * mu0.double()).to(mu0.dtype))
        bn.running_var.copy_((alpha * var + (1 - alpha) * var0.double()).to(var0.dtype))
        bn.eval()
    return m.eval()


def train_head(model: nn.Module, h: torch.Tensor, y: np.ndarray, device: str, seed: Sequence[int]) -> nn.Linear:
    """Train only head[1] (Linear over feat_dim + 64) on fixed embeddings h. Fixed recipe, no validation."""
    drop = float(model.head[0].p)
    lin = copy.deepcopy(model.head[1]).to(device).train()
    yt = torch.as_tensor(y, dtype=torch.long)
    counts = torch.bincount(yt, minlength=len(CLASSES)).double()
    if (counts == 0).any():
        raise AdaptError("head fine-tune needs all 4 classes in the adapt half")
    w = (counts.sum() / (len(CLASSES) * counts)).float().to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=HEAD_LR, weight_decay=HEAD_WD)
    g = torch.Generator().manual_seed(int(zlib.crc32(json.dumps(list(seed)).encode())))
    hd, yd = h.to(device), yt.to(device)
    for _ in range(HEAD_EPOCHS):
        perm = torch.randperm(len(hd), generator=g)
        for a in range(0, len(perm), HEAD_BATCH):
            b = perm[a:a + HEAD_BATCH].to(device)
            mask = (torch.rand(hd[b].shape, generator=g) >= drop).float().to(device) / (1 - drop)
            loss = F.cross_entropy(lin(hd[b] * mask), yd[b], weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return lin.eval()


def phys_norm_from(feats: np.ndarray) -> dict:
    t = torch.from_numpy(feats).float()
    return {"mean": t.mean(0), "std": t.std(0).clamp_min(PHYS_STD_MIN)}


def _norm(feats: np.ndarray, nm: dict) -> torch.Tensor:
    return (torch.from_numpy(feats).float() - nm["mean"]) / nm["std"]


# ----------------------------------------------------------------------------- split + guards

def check_split(store: Store, splits: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = None
                ) -> Dict[str, dict]:
    """Per split: adapt ids, score ids (main), noise score ids, calibration file. Raises on any violation.

    The split unit is rec["unit"]: the physical bearing on the rig, the bearing size (620x) on HUST.
    """
    splits = splits or SPLITS
    main_units = {f.rec["unit"] for f in store.files if not f.noise}
    known = set(splits["A"][0]) | set(splits["A"][1])
    unknown = sorted(main_units - known)
    if unknown:
        raise AdaptError(f"{unknown} are not in the fixed split {sorted(known)}")
    out = {}
    for name, (adapt_b, score_b) in splits.items():
        if set(adapt_b) & set(score_b):
            raise AdaptError(f"split {name}: adapt and score halves share a unit")
        for half, bs in (("adapt", adapt_b), ("score", score_b)):
            have = {f.rec["label"] for f in store.files if not f.noise and f.rec["unit"] in bs}
            if have != set(CLASSES):
                raise AdaptError(f"split {name}, {half} half {list(bs)}: classes {sorted(have)}, need all 4. "
                                 "Each half must hold at least one bearing per class.")
        adapt = store.ids_of(lambda f: not f.noise and f.rec["unit"] in adapt_b)
        score = store.ids_of(lambda f: not f.noise and f.rec["unit"] in score_b)
        noise = store.ids_of(lambda f: f.noise and f.rec["unit"] in score_b)
        cal = sorted((f for f in store.files if not f.noise and f.rec["unit"] in adapt_b
                      and f.rec["label"] == "normal" and f.rec["calib_ok"]), key=lambda f: f.rec["name"])
        if not cal:
            raise AdaptError(f"split {name}: no healthy file usable for M1-1file in the adapt half")
        cal_f = cal[0]
        cal_ids = np.arange(cal_f.offset, cal_f.offset + cal_f.n, dtype=np.int64)
        noise_any = set(store.ids_of(lambda f: f.noise).tolist())
        assert not (set(adapt.tolist()) & set(score.tolist())), "adapt and score windows overlap"
        assert not (set(adapt.tolist()) & noise_any) and not (set(cal_ids.tolist()) & noise_any), \
            "noise recordings must never be used to adapt"
        assert cal_f.rec["unit"] not in score_b, "calibration file is in the score half"
        sc_units = {store.files[store.file_of[i]].rec["unit"] for i in score[:: max(1, len(score) // 50)]}
        assert sc_units <= set(score_b)
        bear = lambda ids: sorted({store.files[store.file_of[i]].rec["bearing"] for i in ids})
        assert not (set(bear(adapt)) & set(bear(score))), "a bearing is on both sides"
        out[name] = {"adapt": adapt, "score": score, "noise": noise, "calib": cal_ids,
                     "calib_file": cal_f.rec["name"], "adapt_bearings": list(adapt_b),
                     "score_bearings": list(score_b)}
    return out


def load_zero_shot(folder: Path, recs: Sequence[dict], bank: core.ModelBank) -> dict:
    """Read the score_rig result and check it belongs to these recordings and these 15 models."""
    jp = folder / f"{sr.OUT_NAME}.json"
    cp = folder / sr.SEG_CSV
    if not jp.is_file() or not cp.is_file():
        raise AdaptError(f"no zero-shot result in {folder} ({sr.OUT_NAME}.json + {sr.SEG_CSV}). "
                         "Run score_rig.py first: adaptation is only allowed after the zero-shot score exists.")
    zs = json.loads(jp.read_text(encoding="utf-8"))
    if zs.get("segments_csv", {}).get("sha256") != rig_io.sha256_file(cp):
        raise AdaptError(f"{sr.SEG_CSV} does not match the sha256 recorded in {sr.OUT_NAME}.json")
    zs_files = {f["file"]: f["sha256_wav"] for f in zs["main"]["files"]}
    now = {r["wav"].name: r["sha_wav"] for r in recs}
    if zs_files != now:
        diff = sorted(set(zs_files.items()) ^ set(now.items()))
        raise AdaptError(f"recordings differ from the zero-shot run: {diff[:6]}")
    zs_models = sorted(m["sha256"] for m in zs["models"])
    my_models = sorted(rig_io.sha256_file(Path(r.path)) for r in bank.runs)
    if zs_models != my_models:
        raise AdaptError("the 15 models differ from the ones used for the zero-shot score")
    rows = {}
    for name in (sr.SEG_CSV, sr.SEG_CSV.replace(".csv", "_noise.csv")):
        p = folder / name
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows[(name != sr.SEG_CSV, r["file"], int(r["segment"]))] = r
    sha = {"results_json": rig_io.sha256_file(jp), "segments_csv": rig_io.sha256_file(cp)}
    nz = folder / sr.SEG_CSV.replace(".csv", "_noise.csv")
    if nz.is_file():
        sha["segments_noise_csv"] = rig_io.sha256_file(nz)
    return {"rows": rows, "sha256": sha, "time": zs.get("time"), "protocol_lock_date": zs.get("protocol_lock_date"),
            "metrics_j2": zs["main"]["metrics"]["j2"]["macro_f1"]}


def check_m0(store: Store, p0: Dict[str, np.ndarray], zs: dict) -> float:
    """Recomputed zero-shot per segment == score_rig segment file. Returns the max abs difference."""
    worst = 0.0
    n_rows = 0
    for f in store.files:
        for s, c in enumerate(f.chunks):
            key = (f.noise, f.rec["name"], s)
            r = zs["rows"].get(key)
            if r is None:
                if f.noise and not any(k[0] for k in zs["rows"]):
                    continue    # zero-shot had no noise session
                raise AdaptError(f"segment {s} of {f.rec['wav'].name} is not in the zero-shot file")
            n_rows += 1
            ids = np.arange(f.offset, f.offset + f.n, dtype=np.int64)[c]
            for bb in core.BACKBONES:
                mine = p0[bb][ids].mean(0)
                theirs = np.array([float(r[f"p_{bb}_{k}"]) for k in CLASSES])
                worst = max(worst, float(np.abs(mine - theirs).max()))
            if r["envelope"] != f.seg_ev[s]["envelope"]:
                raise AdaptError(f"{f.rec['wav'].name} segment {s}: envelope result differs from the zero-shot file")
    expected = sum(1 for k in zs["rows"] if not k[0])
    got = sum(len(f.chunks) for f in store.files if not f.noise)
    if got != expected:
        raise AdaptError(f"{got} main segments now, {expected} in the zero-shot file")
    if worst > M0_TOL:
        raise AdaptError(f"recomputed M0 differs from the zero-shot score by {worst:.2e} (> {M0_TOL}). Stop: "
                         "find the cause before any adaptation.")
    return worst


# ----------------------------------------------------------------------------- main loop

def _bbs(d) -> List[str]:
    """Backbones present in a bank/dict, in the fixed order."""
    return [bb for bb in core.BACKBONES if bb in d]


@torch.no_grad()
def compute_m0(bank: core.ModelBank, store: Store, log=print, per_fold: Optional[dict] = None
               ) -> Dict[str, np.ndarray]:
    """Zero-shot window probabilities per backbone (mean over 5 folds), as demo_core.predict.

    per_fold: optional dict, filled with {(bb, k): (N, 4)} for the fold-wise HUST check."""
    p0 = {bb: np.zeros((store.n, 4)) for bb in _bbs(bank.models)}
    ids = np.arange(store.n, dtype=np.int64)
    for bb in _bbs(bank.models):
        for k, model in enumerate(bank.models[bb]):
            z = image_embed(model, store, ids, bank.device)
            h = fused(model, z, _norm(store.feats, bank.norms[bb][k]), bank.device)
            pk = head_probs(model.head[1], h, bank.device)
            p0[bb] += pk / core.N_FOLDS
            if per_fold is not None:
                per_fold[(bb, k)] = pk
            del z, h
        log(f"  M0 {core.BACKBONE_NAMES[bb]} done")
    return p0


def adapt_all(bank: core.ModelBank, store: Store, splits: Dict[str, dict], log=print):
    """probs[split][method][bb] -> (N, 4); rows are filled for the score + noise ids of that split."""
    dev = bank.device
    N = store.n
    probs = {s: {m: {bb: np.zeros((N, 4)) for bb in _bbs(bank.models)} for m in METHODS[1:]} for s in splits}
    export = {m: {} for m in METHODS[1:]}     # split EXPORT_SPLIT only: (bb, fold) -> what changes in the model
    t0 = time.time()
    for bb in _bbs(bank.models):
        for k, model in enumerate(bank.models[bb]):
            lin0 = model.head[1]
            f0 = _norm(store.feats, bank.norms[bb][k])
            has_bn = bool(bn_layers(model))
            z0 = None if has_bn else image_embed(model, store, np.arange(N, dtype=np.int64), dev)   # LayerNorm only: z never changes
            for si, (sname, sp) in enumerate(splits.items()):
                seed = (SEED, si, k, zlib.crc32(bb.encode()))
                ev_ids = np.concatenate([sp["score"], sp["noise"]])
                # M1-1file: BN stats from one healthy file, physics normalisation unchanged
                if has_bn:
                    m1f = adabn(model, store, sp["calib"], ALPHA_1FILE, dev, seed)
                    z = image_embed(m1f, store, ev_ids, dev)
                    bn_1f = bn_state(m1f)
                    del m1f
                else:
                    z, bn_1f = z0[ev_ids], None
                probs[sname]["M1_1file"][bb][ev_ids] += head_probs(lin0, fused(model, z, f0[ev_ids], dev),
                                                                   dev) / core.N_FOLDS
                # M1: full AdaBN + physics re-standardised on the adapt half (no labels)
                nm1 = phys_norm_from(store.feats[sp["adapt"]])
                use = np.concatenate([sp["adapt"], ev_ids])
                if has_bn:
                    m1 = adabn(model, store, sp["adapt"], ALPHA_FULL, dev, seed)
                    z1 = image_embed(m1, store, use, dev)
                    bn_1 = bn_state(m1)
                    del m1
                else:
                    z1, bn_1 = z0[use], None
                h1 = fused(model, z1, _norm(store.feats[use], nm1), dev)
                na = len(sp["adapt"])
                probs[sname]["M1"][bb][ev_ids] += head_probs(lin0, h1[na:], dev) / core.N_FOLDS
                # M2: M1 + head-only fine-tune with labels of the adapt half
                lin2 = train_head(model, h1[:na], store.labels[sp["adapt"]], dev, seed)
                probs[sname]["M2"][bb][ev_ids] += head_probs(lin2, h1[na:], dev) / core.N_FOLDS
                if sname == EXPORT_SPLIT:
                    export["M1_1file"][(bb, k)] = {"bn": bn_1f, "phys_norm": None, "head": None}
                    export["M1"][(bb, k)] = {"bn": bn_1, "phys_norm": nm1, "head": None}
                    export["M2"][(bb, k)] = {"bn": bn_1, "phys_norm": nm1,
                                             "head": {kk: v.detach().cpu() for kk, v in lin2.state_dict().items()}}
                del z, z1, h1, lin2
            del z0
            gc.collect()
            log(f"  {core.BACKBONE_NAMES[bb]} fold {k} adapted, {time.time() - t0:.0f} s")
    return probs, export


def bn_state(m: nn.Module) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """BN running stats of the backbone, by module name inside model.net."""
    return {n: (x.running_mean.detach().cpu().clone(), x.running_var.detach().cpu().clone())
            for n, x in m.net.named_modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)}


def choose_export(verdict: dict) -> Optional[str]:
    """Rule fixed in advance: among helpful levels, the largest worst-split gain; ties -> the simpler level."""
    ok = [m for m in METHODS[1:] if verdict[m]["helpful"]]
    if not ok:
        return None
    return max(ok, key=lambda m: (round(min(verdict[m]["delta_macro_f1"].values()), 6), -METHODS.index(m)))


def write_export(path: Path, method: str, export: dict, bank: core.ModelBank, splits: dict, res: dict,
                 results_sha: str) -> dict:
    sp = splits[EXPORT_SPLIT]
    runs = [{"backbone": r.backbone, "fold": r.fold, "run": r.run_name, "sha256": rig_io.sha256_file(Path(r.path)),
             **export[method][(r.backbone, r.fold)]} for r in bank.runs]
    meta = {"version": VERSION, "method": method, "method_name": METHOD_NAMES[method], "split": EXPORT_SPLIT,
            "adapt_bearings": sp["adapt_bearings"], "score_bearings": sp["score_bearings"],
            "calib_file": sp["calib_file"] if method == "M1_1file" else None,
            "delta_macro_f1": res["verdict"][method]["delta_macro_f1"], "helpful": True,
            "results_sha256": results_sha, "time": res["time"]}
    torch.save({**meta, "runs": runs}, path)
    return {**meta, "file": path.name, "sha256": rig_io.sha256_file(path)}


def segment_rows(store: Store, split: str, method: str, probs: Dict[str, np.ndarray], noise: bool,
                 bearings: Sequence[str]) -> List[dict]:
    rows = []
    for f in store.files:
        if f.noise != noise or f.rec["unit"] not in bearings:
            continue
        for s, c in enumerate(f.chunks):
            ids = np.arange(f.offset, f.offset + f.n, dtype=np.int64)[c]
            per_bb = {bb: probs[bb][ids].mean(0) for bb in _bbs(probs)}
            p = np.mean(np.stack(list(per_bb.values())), 0)
            pred, conf = CLASSES[int(p.argmax())], float(p.max())
            comb, _ = core.fuse(pred, conf, f.seg_ev[s])
            r = {"split": split, "method": method, "noise_session": int(noise), "file": f.rec["name"],
                 "bearing": f.rec["bearing"], "rep": f.rec["rep"], "speed": f.rec["speed"], "label": f.rec["label"],
                 "segment": s, "t_start_s": f.seg_time[s][0], "t_end_s": f.seg_time[s][1]}
            r.update({f"p_{k}": round(float(v), 6) for k, v in zip(CLASSES, p)})
            for bb in per_bb:
                r.update({f"p_{bb}_{k}": round(float(v), 6) for k, v in zip(CLASSES, per_bb[bb])})
            r.update({"model": pred, "confidence": round(conf, 6), "envelope": f.seg_ev[s]["envelope"],
                      "combined": comb})
            rows.append(r)
    return rows


def _metrics(rows: Sequence[dict]) -> dict:
    y = [r["label"] for r in rows]
    out = {"model": sr.metrics45(sr.cm45(y, [r["model"] for r in rows])),
           "combined": sr.metrics45(sr.cm45(y, [r["combined"] for r in rows])), "per_backbone": {}}
    for bb in core.BACKBONES:
        if rows and f"p_{bb}_normal" in rows[0]:
            pred = [CLASSES[int(np.argmax([r[f"p_{bb}_{k}"] for k in CLASSES]))] for r in rows]
            out["per_backbone"][bb] = sr.metrics45(sr.cm45(y, pred))["macro_f1"]
    return out


def per_bearing(rows: Sequence[dict]) -> List[dict]:
    g = defaultdict(list)
    for r in rows:
        g[(r["bearing"], r["method"])].append(r)
    out = {}
    for (b, m), rs in sorted(g.items()):
        d = out.setdefault(b, {"bearing": b, "split": rs[0]["split"], "label": rs[0]["label"], "n_segments": len(rs)})
        d[f"correct_{m}"] = round(float(np.mean([r["model"] == r["label"] for r in rs])), 4)
        d[f"most_common_{m}"] = max(CLASSES, key=lambda c: sum(r["model"] == c for r in rs))
    return [out[b] for b in sorted(out)]


def run(models: str, rig: str, data: str, zero_shot: str, out: str, device: str = "cpu", log=print) -> dict:
    out_d, data_d, zs_d = Path(out), Path(data), Path(zero_shot)
    if (out_d / f"{OUT_NAME}.json").exists():
        raise SystemExit(f"{out_d / (OUT_NAME + '.json')} already exists: the adaptation is run once. "
                         "If it must be rerun for a technical fault, use a new --out and log the reason.")
    if out_d.resolve() == zs_d.resolve():
        raise SystemExit("--out must be a new folder, not the zero-shot folder")
    n, d, D = core.load_rig_geometry(rig)
    log_path = data_d / rig_io.LOG_FILE
    rpm_log = rig_io.read_recording_log(log_path) if log_path.is_file() else {}
    recs, errs, notes = sr.collect(data_d, rpm_log)
    nz_recs = []
    if (data_d / sr.NOISE_DIR).is_dir():
        nz_recs, e2, _ = sr.collect(data_d / sr.NOISE_DIR, rpm_log, allow_dup=True)
        errs += [f"{sr.NOISE_DIR}/{e}" for e in e2]
    if errs:
        raise SystemExit("Fix these errors and run again:\n- " + "\n- ".join(errs))
    bank = core.load_bank(models, device=device)
    zs = load_zero_shot(zs_d, recs, bank)
    store = build_store(list(recs) + list(nz_recs), [False] * len(recs) + [True] * len(nz_recs), rig,
                        out_d / "cache", log)
    splits = check_split(store)
    log(f"{store.n} windows ({len(recs)} main + {len(nz_recs)} noise recordings); 15 models on {device}")
    p0 = compute_m0(bank, store, log)
    worst = check_m0(store, p0, zs)          # stop here, before any adaptation, if M0 is not the zero-shot score
    log(f"M0 matches the zero-shot file (max diff {worst:.1e})")
    probs, export = adapt_all(bank, store, splits, log)
    rows, res_splits = [], {}
    for sname, sp in splits.items():
        res_splits[sname] = {"adapt_bearings": sp["adapt_bearings"], "score_bearings": sp["score_bearings"],
                             "calib_file": sp["calib_file"], "n_adapt_windows": int(len(sp["adapt"])),
                             "n_score_windows": int(len(sp["score"])), "main": {}, "noise": {}}
        for m in METHODS:
            pm = p0 if m == "M0" else probs[sname][m]
            for nz in (False, True):
                rs = segment_rows(store, sname, m, pm, nz, sp["score_bearings"])
                if rs:
                    res_splits[sname]["noise" if nz else "main"][m] = _metrics(rs)
                    rows += rs
    verdict = {}
    for m in METHODS[1:]:
        deltas = {s: res_splits[s]["main"][m]["model"]["macro_f1"] - res_splits[s]["main"]["M0"]["model"]["macro_f1"]
                  for s in splits}
        verdict[m] = {"delta_macro_f1": deltas, "helpful": all(v >= HELPFUL_DELTA for v in deltas.values())}
    main_rows = [r for r in rows if not r["noise_session"]]
    pooled = {m: _metrics([r for r in main_rows if r["method"] == m]) for m in METHODS}
    res = {"version": VERSION, "time": dt.datetime.now().isoformat(timespec="seconds"), "device": device,
           "setting": "608 rig, adaptation on other bearings of the same rig (extension; official result = zero-shot)",
           "zero_shot": {"folder": str(zs_d), "sha256": zs["sha256"], "time": zs["time"],
                         "protocol_lock_date": zs["protocol_lock_date"], "m0_max_abs_diff": worst},
           "geometry": {"n_balls": n, "ball_d_mm": d, "pitch_d_mm": D, "sha256": rig_io.sha256_file(Path(rig))},
           "constants": {"SPLITS": SPLITS, "ALPHA_1FILE": ALPHA_1FILE, "ALPHA_FULL": ALPHA_FULL, "HEAD_LR": HEAD_LR,
                         "HEAD_WD": HEAD_WD, "HEAD_EPOCHS": HEAD_EPOCHS, "HEAD_BATCH": HEAD_BATCH, "SEED": SEED,
                         "BN_BATCH": BN_BATCH, "HELPFUL_DELTA": HELPFUL_DELTA, "VOTE": core.VOTE},
           "models": [{"backbone": r.backbone, "fold": r.fold, "run": r.run_name} for r in bank.runs],
           "splits": res_splits, "pooled_oof": pooled, "verdict": verdict, "per_bearing": per_bearing(main_rows),
           "warnings": sr.completeness(recs) + notes}
    out_d.mkdir(parents=True, exist_ok=True)
    res["segments_csv"] = {"file": SEG_CSV, "sha256": sr._write_csv(rows, out_d / SEG_CSV)}
    (out_d / f"{OUT_NAME}.md").write_text(report_md(res), encoding="utf-8")
    (out_d / f"{OUT_NAME}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=sr._jsonable),
                                            encoding="utf-8")
    best = choose_export(verdict)
    if best is not None:
        res["export"] = write_export(out_d / EXPORT_NAME, best, export, bank, splits, res,
                                     rig_io.sha256_file(out_d / f"{OUT_NAME}.json"))
        (out_d / "adapted_model_info.json").write_text(json.dumps(res["export"], ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- HUST dry run

def hust_items(bank: core.ModelBank, hust_dir: str) -> List[dict]:
    """One item per (HUST file, SNR level), exactly the files and levels of the HUST test store."""
    recs = core.scan_catalog({"hust": hust_dir})
    if not recs:
        raise AdaptError(f"no HUST files found in {hust_dir}")
    seen = sorted({core.group_key(r) for r in recs if core.group_key(r) in bank.trained_groups})
    if seen:
        raise AdaptError(f"HUST blocks {seen} were used in training: this is not the J2 HUST holdout")
    items = []
    for r in recs:
        for snr in HUST_SNR:
            tag = pd_.snr_tag(snr)
            items.append({"rec": r, "snr": snr, "label": r.label, "bearing": r.group_id, "unit": str(r.model),
                          "name": f"{r.file_id}@{tag}", "calib_ok": snr is None, "rep": r.file_id, "speed": tag})
    return items


def hust_loader(bank: core.ModelBank, pool: Dict[str, List[str]]):
    """HUST file + SNR -> signal through demo_core.signal_12k (= load_and_mix of the test store, seed 42)."""
    sha: Dict[str, str] = {}
    noise_id = hashlib.sha256(json.dumps({k: [Path(f).name for f in v] for k, v in sorted(pool.items())}).encode()
                              ).hexdigest()

    def load(item: dict, nz: bool):
        r = item["rec"]
        src = core.source_from_record(r, bank)
        if src.fold is not None:
            raise AdaptError(f"{r.file_id} is an OOF block, not unseen")
        x, _ = core.signal_12k(src, item["snr"], pool)
        if r.path not in sha:
            sha[r.path] = rig_io.sha256_file(Path(r.path))
        key = hashlib.sha256(json.dumps({"v": VERSION, "mat": sha[r.path], "snr": item["speed"], "seed": core.SEED,
                                         "noise": noise_id, "orders": src.orders}, sort_keys=True).encode()).hexdigest()
        return "hust__" + pd_._safe(item["name"]), src, x, key
    return load


def vote10_f1(store: Store, p: np.ndarray, files=None) -> float:
    """10-window macro-F1 as train.py vote_predictions: segments per (file, SNR), mean softmax, argmax."""
    y, pred = [], []
    for f in (files if files is not None else store.files):
        ids = np.arange(f.offset, f.offset + f.n, dtype=np.int64)
        for c in f.chunks:
            y.append(f.rec["label"])
            pred.append(CLASSES[int(p[ids[c]].mean(0).argmax())])
    return sr.metrics45(sr.cm45(y, pred))["macro_f1"]


def hust_m0_scores(store: Store, p0: Dict[str, np.ndarray], pf: dict) -> dict:
    return {bb: {"ensemble": vote10_f1(store, p0[bb]),
                 "folds": [vote10_f1(store, pf[(bb, k)]) for k in range(core.N_FOLDS)]} for bb in p0}


def check_m0_hust(scores: dict, official: dict) -> dict:
    """Recomputed zero-shot == official HUST numbers, per backbone and per fold. Stops otherwise."""
    rep_ = {}
    for bb, sc in scores.items():
        ens, folds = official[bb]
        bad = [] if abs(sc["ensemble"] - ens) <= HUST_TOL else [f"ensemble {sc['ensemble']:.4f} vs {ens}"]
        if folds is not None:
            bad += [f"fold {k} {v:.4f} vs {o}" for k, (v, o) in enumerate(zip(sc["folds"], folds))
                    if abs(v - o) > HUST_TOL]
        if bad:
            raise AdaptError(f"{bb}: recomputed M0 does not reproduce the official HUST score ({'; '.join(bad)}). "
                             "Stop: check the HUST folder, the noise folder and the models before any adaptation.")
        rep_[bb] = {"recomputed": round(sc["ensemble"], 4), "official": ens,
                    "folds": [round(v, 4) for v in sc["folds"]], "official_folds": folds}
    return rep_


def hust_preflight(models: str, hust_dir: str, noise_dir: str, out: str,
                   backbones: Sequence[str] = core.BACKBONES, log=print) -> bool:
    """Check every input of the HUST dry run without running any model. Prints OK/FAIL per item."""
    import shutil
    fails: List[str] = []

    def item(ok: bool, text: str, fix: str = "") -> None:
        log(f"[{'OK  ' if ok else 'FAIL'}] {text}" + ("" if ok or not fix else f"\n       -> {fix}"))
        if not ok:
            fails.append(text)

    # 1. Python / GPU
    cuda = torch.cuda.is_available()
    item(True, f"torch {torch.__version__}; GPU: " + (torch.cuda.get_device_name(0) if cuda else "none, will run on CPU (very slow)"))
    # 2. models
    bank = None
    try:
        bank = core.load_bank(models, backbones=list(backbones))
        item(True, f"models: {len(bank.runs)} J2 runs ({', '.join(_bbs(bank.models))}), all 5 folds each")
    except core.DemoError as e:
        item(False, f"models in {models}: {e}", "put the 15 J2 run folders (each with best.pt) in this folder, "
                                                 "see DEMO_GUIDE section 2")
    # 3. noise pool
    pool = pd_.find_noise_pool(noise_dir) if noise_dir and Path(noise_dir).is_dir() else {}
    n_noise = sum(len(v) for v in pool.values())
    item(len(pool) == 3 and n_noise == 130, f"noise pool: {n_noise} files in {sorted(pool)} (expected 130 in 3 sets)",
         "point --noise at the Noises-master folder used to build the store")
    # 4. HUST files
    try:
        recs = core.scan_catalog({"hust": hust_dir}) if hust_dir and Path(hust_dir).is_dir() else []
    except SystemExit as e:
        recs = []
        item(False, f"HUST scan: {e}")
    blocks = sorted({r.group_id for r in recs})
    item(len(recs) == 57 and len(blocks) == 19, f"HUST: {len(recs)} files, {len(blocks)} blocks (official run: 57, 19)",
         "point --hust-dir at the folder that holds the 99 .mat files (IO/IB/OB are skipped)")
    if recs:
        by = defaultdict(set)
        for r in recs:
            by[str(r.model)].add(r.label)
        for size in sorted(by):
            log(f"       620{size}: {', '.join(c for c in CLASSES if c in by[size])}")
        for name, (a, b) in HUST_SPLITS.items():
            for half, sizes in (("adapt", a), ("score", b)):
                have = set().union(*(by.get(z, set()) for z in sizes))
                item(have == set(CLASSES), f"split {name} {half} half 620{'/620'.join(sizes)}: "
                     f"{len(have)}/4 classes", "the fixed size split does not work on this data: send me this output")
        if bank is not None:
            seen = sorted({core.group_key(r) for r in recs if core.group_key(r) in bank.trained_groups})
            item(not seen, "HUST blocks are unseen by the J2 models" if not seen else f"trained on HUST {seen}")
        n_win, bad_fr = 0, []
        for r in recs:
            x, fs = pd_.LOADERS["hust"](r.path)
            n12 = int(round(len(x) * pd_.TARGET_FS / fs))
            n_win += max(0, (n12 - pd_.WINDOW_SIZE) // pd_.HOP_SIZE + 1)
            fr = pd_.shaft_hz(r)
            if not core.SHAFT_RANGE[0] <= fr <= core.SHAFT_RANGE[1]:
                bad_fr.append(f"{r.file_id} {fr:g} Hz")
        item(not bad_fr, "shaft speed read from every file" if not bad_fr else f"shaft speed out of range: {bad_fr[:5]}")
        total = n_win * len(HUST_SNR)
        item(abs(total - 38_400) <= 0.01 * 38_400, f"windows: {total} over {len(HUST_SNR)} SNR levels (official: 38,400)")
    # 5. output folder and disk
    out_d = Path(out)
    item(not (out_d / f"{HUST_OUT}.json").exists(), f"--out {out_d} has no earlier result",
         "use a new, empty folder")
    probe = out_d if out_d.exists() else (out_d.parent if out_d.parent.exists() else Path("."))
    free = shutil.disk_usage(probe).free / 1e9
    item(free >= 10, f"free disk {free:.0f} GB (need about 7 GB for the image cache)", "free some space or use another drive")
    log("READY: run the same command without --check" if not fails else f"NOT READY: {len(fails)} item(s) to fix")
    return not fails


def run_hust(models: str, hust_dir: str, noise_dir: str, out: str, device: str = "cpu",
             backbones: Sequence[str] = core.BACKBONES, log=print, official: Optional[dict] = None) -> dict:
    """Dry run of the same adaptation on HUST, split by bearing size. Labelled adaptation AFTER HUST was scored:
    it never replaces the official HUST result."""
    out_d = Path(out)
    if (out_d / f"{HUST_OUT}.json").exists():
        raise SystemExit(f"{out_d / (HUST_OUT + '.json')} already exists: the HUST dry run is run once. "
                         "If it must be rerun for a technical fault, use a new --out and log the reason.")
    official = official or HUST_OFFICIAL
    bank = core.load_bank(models, backbones=list(backbones), device=device)
    pool = pd_.find_noise_pool(noise_dir) if noise_dir else {}
    if not pool:
        raise AdaptError(f"no noise files found in {noise_dir}: the HUST test store needs the 130-file noise pool")
    items = hust_items(bank, hust_dir)
    store = build_store(items, [False] * len(items), None, out_d / "cache", log, loader=hust_loader(bank, pool))
    splits = check_split(store, HUST_SPLITS)
    log(f"{store.n} windows ({len(items)} file x SNR items, {len({i['bearing'] for i in items})} blocks); "
        f"{sum(len(v) for v in bank.models.values())} models on {device}")
    pf: dict = {}
    p0 = compute_m0(bank, store, log, per_fold=pf)
    m0 = check_m0_hust(hust_m0_scores(store, p0, pf), official)
    log("M0 reproduces the official HUST scores: " + ", ".join(f"{bb} {v['recomputed']:.3f}" for bb, v in m0.items()))
    del pf
    probs, _ = adapt_all(bank, store, splits, log)
    rows, res_splits = [], {}
    for sname, sp in splits.items():
        res_splits[sname] = {"adapt_bearings": sp["adapt_bearings"], "score_bearings": sp["score_bearings"],
                             "calib_file": sp["calib_file"], "n_adapt_windows": int(len(sp["adapt"])),
                             "n_score_windows": int(len(sp["score"])), "main": {}, "noise": {}, "per_snr": {}}
        for m in METHODS:
            rs = segment_rows(store, sname, m, p0 if m == "M0" else probs[sname][m], False, sp["score_bearings"])
            res_splits[sname]["main"][m] = _metrics(rs)
            res_splits[sname]["per_snr"][m] = {t: _metrics([r for r in rs if r["speed"] == t])["model"]["macro_f1"]
                                               for t in [pd_.snr_tag(x) for x in HUST_SNR]}
            rows += rs
    verdict = {}
    for m in METHODS[1:]:
        deltas = {s: res_splits[s]["main"][m]["model"]["macro_f1"] - res_splits[s]["main"]["M0"]["model"]["macro_f1"]
                  for s in splits}
        verdict[m] = {"delta_macro_f1": deltas, "helpful": all(v >= HELPFUL_DELTA for v in deltas.values())}
    res = {"version": VERSION, "mode": "hust", "time": dt.datetime.now().isoformat(timespec="seconds"),
           "device": device,
           "setting": "HUST, labelled adaptation on other bearing sizes, AFTER HUST was scored (dry run; the "
                      "official HUST result is unchanged)",
           "m0_check": m0, "backbones": list(_bbs(bank.models)),
           "constants": {"HUST_SPLITS": HUST_SPLITS, "HUST_SNR": [pd_.snr_tag(x) for x in HUST_SNR],
                         "ALPHA_1FILE": ALPHA_1FILE, "ALPHA_FULL": ALPHA_FULL, "HEAD_LR": HEAD_LR, "HEAD_WD": HEAD_WD,
                         "HEAD_EPOCHS": HEAD_EPOCHS, "HEAD_BATCH": HEAD_BATCH, "SEED": SEED, "BN_BATCH": BN_BATCH,
                         "HELPFUL_DELTA": HELPFUL_DELTA, "VOTE": core.VOTE},
           "models": [{"backbone": r.backbone, "fold": r.fold, "run": r.run_name} for r in bank.runs],
           "splits": res_splits,
           "pooled_oof": {m: _metrics([r for r in rows if r["method"] == m]) for m in METHODS},
           "verdict": verdict, "per_bearing": per_bearing(rows), "warnings": []}
    out_d.mkdir(parents=True, exist_ok=True)
    res["segments_csv"] = {"file": HUST_CSV, "sha256": sr._write_csv(rows, out_d / HUST_CSV)}
    (out_d / f"{HUST_OUT}.md").write_text(report_md(res), encoding="utf-8")
    (out_d / f"{HUST_OUT}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=sr._jsonable),
                                            encoding="utf-8")
    return res


def report_md(res: dict) -> str:
    t = sr._t
    if res.get("mode") == "hust":
        L = ["# HUST dry run: labelled adaptation on other bearing sizes (after HUST was scored)", "",
             "The official HUST result stays the zero-shot J2 score (EfficientNet-B0 0.550). HUST had already been "
             "scored once when this was run, so these numbers only show how the adaptation recipe behaves on a "
             "known unseen rig before the 608 data exists. They are not a new HUST result.", "",
             "Recomputed M0 vs the official 10-window macro-F1: "
             + "; ".join(f"{core.BACKBONE_NAMES[b]} {v['recomputed']:.3f} (official {v['official']})"
                         for b, v in res["m0_check"].items()) + f". Run at {res['time']}.", "",
             f"Split by bearing size: A adapts on 620{'/620'.join(HUST_SPLITS['A'][0])}, scores "
             f"620{'/620'.join(HUST_SPLITS['A'][1])}; B is the reverse. All loads and SNR levels of a bearing stay on "
             f"one side. \"Helpful\": model-only macro-F1 at least +{HELPFUL_DELTA} over M0 in both splits.", ""]
        return _report_body(res, L, hust=True)
    L = ["# 608 rig: adaptation on other bearings of the same rig (extension)", "",
         "The official rig result is the zero-shot score (score_rig.py). This report is a separate extension: "
         "models adapt on some bearings of the rig and are scored on the other bearings. It shows the effect of "
         "a new bearing on a rig the model has seen, not of a new rig.", "",
         f"Zero-shot file sha256 {res['zero_shot']['sha256']['results_json'][:16]}, scored {res['zero_shot']['time']}; "
         f"recomputed M0 matches it (max diff {res['zero_shot']['m0_max_abs_diff']:.1e}). Run at {res['time']}.", "",
         f"\"Helpful\" (fixed in advance): model-only macro-F1 at least +{HELPFUL_DELTA} over M0 in both splits.", ""]
    return _report_body(res, L, hust=False)


def _report_body(res: dict, L: List[str], hust: bool) -> str:
    t = sr._t
    L += ["## Verdict", ""]
    L += t(["level", "delta A", "delta B", "helpful"],
           [[METHOD_NAMES[m], v["delta_macro_f1"]["A"], v["delta_macro_f1"]["B"], "yes" if v["helpful"] else "no"]
            for m, v in res["verdict"].items()])
    for s, sp in res["splits"].items():
        L += [f"## Split {s}: adapt on {' '.join(sp['adapt_bearings'])}, score {' '.join(sp['score_bearings'])}", "",
              f"M1-1file calibration file: {sp['calib_file']} (its bearing is not scored in this split). "
              f"{sp['n_adapt_windows']} adapt windows, {sp['n_score_windows']} score windows.", ""]
        L += t(["level", "model macro-F1", "model acc", *[f"recall {c}" for c in CLASSES], "combined macro-F1",
                "uncertain", *[core.BACKBONE_NAMES[b] for b in core.BACKBONES]],
               [[METHOD_NAMES[m], v["model"]["macro_f1"], v["model"]["acc"],
                 *[v["model"]["recall"].get(c) for c in CLASSES], v["combined"]["macro_f1"],
                 v["combined"]["uncertain_rate"], *[v["per_backbone"].get(b) for b in core.BACKBONES]]
                for m, v in sp["main"].items()])
        if sp.get("per_snr"):
            tags = list(next(iter(sp["per_snr"].values())))
            L += [f"Model macro-F1 per SNR level, split {s}:", ""]
            L += t(["level", *tags], [[METHOD_NAMES[m], *[v[k] for k in tags]] for m, v in sp["per_snr"].items()])
        if sp["noise"]:
            L += [f"Noise session, split {s} only (never used to adapt):", ""]
            L += t(["level", "model macro-F1", "combined macro-F1"],
                   [[METHOD_NAMES[m], v["model"]["macro_f1"], v["combined"]["macro_f1"]] for m, v in sp["noise"].items()])
    L += ["## Pooled A + B (each bearing scored once)", ""]
    L += t(["level", "model macro-F1", "model acc", "combined macro-F1"],
           [[METHOD_NAMES[m], v["model"]["macro_f1"], v["model"]["acc"], v["combined"]["macro_f1"]]
            for m, v in res["pooled_oof"].items()])
    L += ["## Per bearing (share of segments correct, model only)", ""]
    L += t(["bearing", "scored in", "label", "segments", *METHODS, *[f"most common {m}" for m in METHODS]],
           [[d["bearing"], d["split"], d["label"], d["n_segments"], *[d.get(f"correct_{m}") for m in METHODS],
             *[d.get(f"most_common_{m}") for m in METHODS]] for d in res["per_bearing"]])
    L += [("Each class has only a few bearings per half (one per size): one bearing moves a class recall a lot. "
           if hust else "Each class has two bearings, one per split: one bearing moves a class recall a lot. ")
          + "Read the per-bearing table before the averages.", "", "## Validity checks", ""]
    L += [f"- {w}" for w in res["warnings"]] or ["- No warnings."]
    L += ["", f"Per-segment file: {res['segments_csv']['file']} (sha256 {res['segments_csv']['sha256']})."]
    if hust:
        return "\n".join(L) + "\n"
    best = choose_export(res["verdict"])
    L += ["", "## Model for the demo", "",
          (f"{METHOD_NAMES[best]} of split {EXPORT_SPLIT} is saved as {EXPORT_NAME} (rule fixed in advance: helpful "
           "level with the largest worst-split gain). The demo may show it only on bearings "
           f"{' '.join(SPLITS[EXPORT_SPLIT][1])}, labelled as an adapted model, never as the official result."
           if best else "No level is helpful, so no adapted model is saved. The demo stays zero-shot.")]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Adaptation extension for the 608 rig (after the zero-shot score).")
    ap.add_argument("--models", help="folder with the 15 J2 runs (best.pt files)")
    ap.add_argument("--rig", help="verified rig_608.json")
    ap.add_argument("--data", help="the same recordings folder given to score_rig.py")
    ap.add_argument("--zero-shot", dest="zero_shot", help="score_rig.py --out folder (rig_608_results.json)")
    ap.add_argument("--out", help="new results folder")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--hust", action="store_true", help="dry run on HUST (split by bearing size) instead of the rig")
    ap.add_argument("--hust-dir", dest="hust_dir", help="(--hust) HUST folder with the .mat files")
    ap.add_argument("--noise", help="(--hust) Noises-master folder, the 130-file pool of the test store")
    ap.add_argument("--check", action="store_true", help="(--hust) only check the inputs, run no model")
    ap.add_argument("--backbones", nargs="+", default=list(core.BACKBONES), choices=list(core.BACKBONES),
                    help="(--hust) backbones to run; default all three")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if a.hust:
        if not all((a.models, a.hust_dir, a.noise, a.out)):
            ap.error("--hust needs --models, --hust-dir, --noise, --out")
        if a.check:
            ok = hust_preflight(a.models, a.hust_dir, a.noise, a.out, a.backbones)
            raise SystemExit(0 if ok else 1)
        try:
            res = run_hust(a.models, a.hust_dir, a.noise, a.out, sr.pick_device(a.device), a.backbones)
        except (core.DemoError, AdaptError) as e:
            raise SystemExit(f"Stopped: {e}")
        for m, v in res["verdict"].items():
            dd = v["delta_macro_f1"]
            print(f"{METHOD_NAMES[m]}: delta A {dd['A']:+.3f}, B {dd['B']:+.3f} -> helpful: "
                  f"{'yes' if v['helpful'] else 'no'}")
        print(f"Wrote {Path(a.out) / (HUST_OUT + '.md')}, .json and {HUST_CSV}")
        return
    if not all((a.models, a.rig, a.data, a.zero_shot, a.out)):
        ap.error("need --models, --rig, --data, --zero-shot, --out (or --selftest)")
    try:
        res = run(a.models, a.rig, a.data, a.zero_shot, a.out, sr.pick_device(a.device))
    except (core.DemoError, AdaptError) as e:
        raise SystemExit(f"Stopped: {e}")
    for m, v in res["verdict"].items():
        dd = v["delta_macro_f1"]
        print(f"{METHOD_NAMES[m]}: delta A {dd['A']:+.3f}, B {dd['B']:+.3f} -> helpful: {'yes' if v['helpful'] else 'no'}")
    print(f"Wrote {Path(a.out) / (OUT_NAME + '.md')}, .json and {SEG_CSV}")
    if res.get("export"):
        print(f"Saved {res['export']['method_name']} as {Path(a.out) / EXPORT_NAME} for the demo "
              f"(only bearings {' '.join(res['export']['score_bearings'])})")
    else:
        print("No level is helpful: no adapted model saved, the demo stays zero-shot")


# ----------------------------------------------------------------------------- selftest (synthetic data)

def _selftest() -> None:
    import shutil
    import tempfile
    from scipy.io import wavfile
    tmp = Path(tempfile.mkdtemp(prefix="adapt_rig_selftest_"))
    quiet = lambda *a, **k: None
    rng = np.random.default_rng(5)
    sr._fake_runs(tmp / "runs")
    geo = tmp / "rig_608.json"
    geo.write_text(json.dumps({"n_balls": 7, "ball_d_mm": 3.969, "pitch_d_mm": 15.0, "verified": True,
                               "source": "SELFTEST, not a real measurement"}), encoding="utf-8")
    orders = core.orders_from_geometry(7, 3.969, 15.0)
    fs = 20_000
    data = tmp / "data"
    (data / sr.NOISE_DIR).mkdir(parents=True)

    def save(folder: Path, name: str, kind: str, rpm: float, dur: float = 2.2) -> None:
        x = sr._fault_signal(kind, rpm, dur, fs, orders, rng)
        wavfile.write(str(folder / f"{name}.wav"), fs, (x / np.abs(x).max() * 12000).astype(np.int16))
        (folder / f"{name}.json").write_text(json.dumps({"fs": fs, "rpm": rpm, "label": kind}), encoding="utf-8")

    plan = {"b01": "normal", "b02": "normal", "b03": "outer", "b04": "outer",
            "b05": "inner", "b06": "inner", "b07": "ball", "b08": "ball"}
    for b, kind in plan.items():
        save(data, f"{kind}_{b}_lap1_1797rpm_piezo", kind, 1797.0)
    save(data, "normal_b01_lap2_1730rpm_piezo", "normal", 1730.0)
    save(data / sr.NOISE_DIR, "outer_b03_lap1_1797rpm_piezo", "outer", 1797.0)
    save(data / sr.NOISE_DIR, "inner_b06_lap1_1797rpm_piezo", "inner", 1797.0)

    # 1. no zero-shot score yet -> refuse
    try:
        run(str(tmp / "runs"), str(geo), str(data), str(tmp / "zs"), str(tmp / "ad0"), log=quiet)
        raise AssertionError("ran without a zero-shot score")
    except AdaptError as e:
        assert "Run score_rig.py first" in str(e)
    sr.run(str(tmp / "runs"), str(geo), str(data), str(tmp / "zs"), log=quiet)

    # 2. AdaBN mechanics on one model
    bank = core.load_bank(str(tmp / "runs"))
    recs, _, _ = sr.collect(data, {})
    store = build_store(recs, [False] * len(recs), str(geo), tmp / "c1", quiet)
    ids = np.arange(store.n, dtype=np.int64)
    for bb in core.BACKBONES:
        m = bank.models[bb][0]
        before = {k: v.clone() for k, v in m.state_dict().items()}
        same = adabn(m, store, ids[:30], 0.0, "cpu", (1,))
        assert all(torch.equal(before[k], v) for k, v in same.state_dict().items()), "alpha=0 must change nothing"
        a = adabn(m, store, ids[:30], 1.0, "cpu", (1,))
        h = adabn(m, store, ids[:30], 0.5, "cpu", (1,))
        assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()), "AdaBN changed the J2 model"
        if bb == "convnext_tiny":
            assert not bn_layers(m) and all(torch.equal(before[k], v) for k, v in a.state_dict().items())
            continue
        moved = False
        for (n1, v1), (_, v0), (_, vh) in zip(a.state_dict().items(), m.state_dict().items(), h.state_dict().items()):
            if n1.endswith("running_mean") or n1.endswith("running_var"):
                assert torch.allclose(vh, 0.5 * v1 + 0.5 * v0, atol=1e-5), n1
                moved |= not torch.allclose(v1, v0)
            elif not n1.endswith("num_batches_tracked"):
                assert torch.equal(v1, v0), f"AdaBN changed weight {n1}"
        assert moved
        # first BN layer: exact pooled stats of its input over the windows
        bn0 = bn_layers(a)[0]
        cap = []
        hk = bn_layers(m)[0].register_forward_pre_hook(lambda mod, inp: cap.append(inp[0].double()))
        with torch.no_grad():
            m.net(store.images(ids[:30]))
        hk.remove()
        x = cap[0]
        assert torch.allclose(bn0.running_mean.double(), x.mean((0, 2, 3)), atol=1e-4)
        assert torch.allclose(bn0.running_var.double(), x.var((0, 2, 3)), rtol=1e-3, atol=1e-5)
    # fused path == model forward (the M0 used here is the demo's model)
    m = bank.models["resnet18"][1]
    f = _norm(store.feats[:12], bank.norms["resnet18"][1])
    with torch.no_grad():
        ref = torch.softmax(m(store.images(ids[:12]), f), 1).numpy()
    mine = head_probs(m.head[1], fused(m, image_embed(m, store, ids[:12], "cpu"), f, "cpu"), "cpu")
    assert np.abs(ref - mine).max() < 1e-5
    # head fine-tune: only the Linear changes, deterministic, learns separable labels
    hh = torch.randn(200, m.head[1].in_features)
    yy = np.repeat(np.arange(4, dtype=np.int64), 50)
    hh[:, :4] += torch.nn.functional.one_hot(torch.as_tensor(yy, dtype=torch.long), 4).float() * 3
    l1, l2 = train_head(m, hh, yy, "cpu", (7,)), train_head(m, hh, yy, "cpu", (7,))
    assert torch.equal(l1.weight, l2.weight) and not torch.equal(l1.weight, m.head[1].weight)
    assert (head_probs(l1, hh, "cpu").argmax(1) == yy).mean() > 0.95
    try:
        train_head(m, hh[:50], yy[:50], "cpu", (7,))
        raise AssertionError("head fine-tune ran with one class")
    except AdaptError:
        pass

    # 3. split guards
    bad = tmp / "bad"
    bad.mkdir()
    for b, kind in {"b01": "normal", "b03": "normal", "b02": "outer", "b04": "inner", "b05": "outer",
                    "b06": "ball", "b07": "inner", "b08": "ball"}.items():
        save(bad, f"{kind}_{b}_lap1_1797rpm_piezo", kind, 1797.0, dur=0.5)
    br, _, _ = sr.collect(bad, {})
    try:
        check_split(build_store(br, [False] * len(br), str(geo), tmp / "c2", quiet))
        raise AssertionError("half without all 4 classes was accepted")
    except AdaptError as e:
        assert "need all 4" in str(e)
    save(bad, "ball_b09_lap1_1797rpm_piezo", "ball", 1797.0, dur=0.5)
    br, _, _ = sr.collect(bad, {})
    try:
        check_split(build_store(br, [False] * len(br), str(geo), tmp / "c2", quiet))
        raise AssertionError("bearing outside the fixed split was accepted")
    except AdaptError as e:
        assert "b09" in str(e)

    # 4. full run
    res = run(str(tmp / "runs"), str(geo), str(data), str(tmp / "zs"), str(tmp / "ad"), log=quiet)
    assert res["zero_shot"]["m0_max_abs_diff"] < 1e-5
    for s, sp in res["splits"].items():
        assert set(sp["main"]) == set(METHODS)
        assert sp["calib_file"].startswith("normal_") and sp["calib_file"][7:10] in SPLITS[s][0]
    assert res["splits"]["A"]["calib_file"] == "normal_b01_lap1_1797rpm_piezo.wav"
    assert set(res["splits"]["A"]["noise"]) == set(METHODS) and set(res["splits"]["B"]["noise"]) == set(METHODS)
    with open(tmp / "ad" / SEG_CSV, encoding="utf-8") as fcsv:
        seg = list(csv.DictReader(fcsv))
    for r in seg:   # every scored segment belongs to the score half of its split
        assert r["bearing"] in SPLITS[r["split"]][1], r
    zs_rows = {(r["file"], r["segment"]): r for r in csv.DictReader(open(tmp / "zs" / sr.SEG_CSV, encoding="utf-8"))}
    for r in seg:
        if r["method"] == "M0" and r["noise_session"] == "0":
            z = zs_rows[(r["file"], r["segment"])]
            assert abs(float(r["p_outer"]) - float(z["p_outer"])) < 1e-5 and r["model"] == z["j2"]
    # ConvNeXt has no BN: M1-1file == M0 for it
    for r0 in (r for r in seg if r["method"] == "M0"):
        r1 = next(r for r in seg if r["method"] == "M1_1file" and r["split"] == r0["split"]
                  and r["file"] == r0["file"] and r["segment"] == r0["segment"] and r["noise_session"] == r0["noise_session"])
        assert all(abs(float(r1[f"p_convnext_tiny_{k}"]) - float(r0[f"p_convnext_tiny_{k}"])) < 1e-6 for k in CLASSES)
    # pooled = every main bearing exactly once per method
    assert sorted(d["bearing"] for d in res["per_bearing"]) == sorted(plan)
    assert res["pooled_oof"]["M0"]["model"]["n"] == sum(1 for r in seg if r["method"] == "M0" and r["noise_session"] == "0")
    report_md(res)
    # 4b. adapted model for the demo: same probabilities as the M2/M1 rows above, through demo_core.diagnose
    import adapted_bank as ab
    v = {"M1_1file": {"helpful": True, "delta_macro_f1": {"A": .06, "B": .07}},
         "M1": {"helpful": True, "delta_macro_f1": {"A": .20, "B": .06}},
         "M2": {"helpful": False, "delta_macro_f1": {"A": .50, "B": .01}}}
    assert choose_export(v) == "M1_1file"
    v["M1"]["delta_macro_f1"]["B"] = .08
    assert choose_export(v) == "M1" and choose_export({m: {"helpful": False, "delta_macro_f1": {}}
                                                       for m in METHODS[1:]}) is None
    ex = res["export"]
    assert ex["method"] == choose_export(res["verdict"]) and (tmp / "ad" / EXPORT_NAME).is_file(), ex
    assert ex["score_bearings"] == list(SPLITS["A"][1])
    head_before = bank.models["resnet18"][0].head[1].weight.clone()
    abank = ab.load_adapted(bank, str(tmp / "ad" / EXPORT_NAME))
    assert torch.equal(bank.models["resnet18"][0].head[1].weight, head_before), "load_adapted changed the J2 bank"
    rec = next(r for r in recs if r["bearing"] == "b04")
    src = core.source_from_rig(str(rec["wav"]), rec["meta"], str(geo), name=rec["wav"].stem)
    ab.check_source(abank, src)
    dg = core.diagnose(abank, src)
    mine = sorted((r for r in seg if r["method"] == ex["method"] and r["split"] == "A" and r["noise_session"] == "0"
                   and r["file"] == rec["wav"].name), key=lambda r: int(r["segment"]))
    assert len(mine) == len(dg.combined_seg)
    for r, pseg in zip(mine, dg.combined_seg):
        assert max(abs(float(r[f"p_{c}"]) - float(pseg[i])) for i, c in enumerate(CLASSES)) < 1e-4, (r, pseg)
    rec1 = next(r for r in recs if r["bearing"] == "b01")
    src1 = core.source_from_rig(str(rec1["wav"]), rec1["meta"], str(geo), name=rec1["wav"].stem)
    for bad_src in (src1, core.Source("x", "hust", "outer", "hust:x", 30.0, orders)):
        try:
            ab.check_source(abank, bad_src)
            raise AssertionError(f"adapted lock let {bad_src.name} through")
        except core.DemoError:
            pass
    try:
        ab.load_adapted(bank, str(tmp / "missing.pt"))
        raise AssertionError("missing adapted model accepted")
    except core.DemoError:
        pass
    # 5. runs once; tampered zero-shot file is refused; a copied cache gives the same result
    try:
        run(str(tmp / "runs"), str(geo), str(data), str(tmp / "zs"), str(tmp / "ad"), log=quiet)
        raise AssertionError("ran twice into the same --out")
    except SystemExit as e:
        assert "run once" in str(e)
    zs2 = tmp / "zs2"
    shutil.copytree(tmp / "zs", zs2)
    with open(zs2 / sr.SEG_CSV, encoding="utf-8") as fz:
        zrows = list(csv.DictReader(fz))
    zrows[0]["p_resnet18_outer"] = f"{float(zrows[0]['p_resnet18_outer']) + 0.01:.6f}"
    sr._write_csv(zrows, zs2 / sr.SEG_CSV)
    try:
        run(str(tmp / "runs"), str(geo), str(data), str(zs2), str(tmp / "ad2"), log=quiet)
        raise AssertionError("tampered zero-shot file was accepted")
    except AdaptError as e:
        assert "sha256" in str(e)
    j = json.loads((zs2 / f"{sr.OUT_NAME}.json").read_text(encoding="utf-8"))
    j["segments_csv"]["sha256"] = rig_io.sha256_file(zs2 / sr.SEG_CSV)
    (zs2 / f"{sr.OUT_NAME}.json").write_text(json.dumps(j), encoding="utf-8")
    try:
        run(str(tmp / "runs"), str(geo), str(data), str(zs2), str(tmp / "ad2"), log=quiet)
        raise AssertionError("M0 mismatch was not caught")
    except AdaptError as e:
        assert "differs from the zero-shot score" in str(e)
    shutil.copytree(tmp / "ad" / "cache", tmp / "ad3" / "cache")
    logs = []
    res3 = run(str(tmp / "runs"), str(geo), str(data), str(tmp / "zs"), str(tmp / "ad3"),
               log=lambda *a, **k: logs.append(a))
    assert any("using cache" in str(x) for x in logs)
    assert res3["segments_csv"]["sha256"] == res["segments_csv"]["sha256"], "not reproducible"
    _selftest_hust(tmp, quiet)
    print("SELFTEST PASS:", tmp)


def _selftest_hust(tmp: Path, quiet) -> None:
    """HUST mode on fake .mat files named like the real ones (real external_datasets.json regex and geometry)."""
    import scipy.io
    from scipy.io import wavfile
    rng = np.random.default_rng(11)
    runs = tmp / "runs"                  # fake J2 runs: trained groups are CWRU only, so fake HUST is unseen
    hd = tmp / "hust"
    hd.mkdir()
    fs, fr = 51_200, 29.0
    plan = ["N400", "I600", "O800", "B402", "N500", "I700", "O502", "B700"]    # each half: all 4 classes
    for name in plan:
        kind = pd_.EXTERNAL_CONFIG["hust"]["label_map"][name[0]]
        n, d, D = pd_.EXTERNAL_CONFIG["hust"]["geometry"][name[1]]
        orders = core.orders_from_geometry(n, d, D)
        x = sr._fault_signal(kind, fr * 60, 0.75, fs, orders, rng)
        scipy.io.savemat(str(hd / f"{name}.mat"), {"data": x[:, None], "fs": np.array([[fr]])})
    nz = tmp / "noise_pool" / "NOISEX-92"
    nz.mkdir(parents=True)
    wavfile.write(str(nz / "factory1.wav"), 19_980, (rng.standard_normal(19_980 * 2) * 1000).astype(np.int16))
    bank = core.load_bank(str(runs), backbones=["efficientnet_b0", "convnext_tiny"])
    items = hust_items(bank, str(hd))
    assert len(items) == len(plan) * len(HUST_SNR) and {i["unit"] for i in items} == {"4", "5", "6", "7", "8"}
    pool = pd_.find_noise_pool(str(tmp / "noise_pool"))
    # the HUST signal here == the test store signal (load_and_mix, store "test", seed 42)
    it = next(i for i in items if i["snr"] == 0.0)
    _, _, x_mine, _ = hust_loader(bank, pool)(it, False)
    x_store, _ = pd_.load_and_mix(it["rec"], "test", 0.0, pool, core.SEED)
    assert np.array_equal(x_mine, x_store)
    # official numbers for these fake models = what M0 recomputes; a wrong number must stop the run
    st = build_store(items, [False] * len(items), None, tmp / "hust_out" / "cache", quiet,
                     loader=hust_loader(bank, pool))
    sp = check_split(st, HUST_SPLITS)
    assert sp["A"]["calib_file"] == "N400@clean" and sp["B"]["calib_file"] == "N500@clean", sp["A"]["calib_file"]
    pf: dict = {}
    p0 = compute_m0(bank, st, quiet, per_fold=pf)
    sc = hust_m0_scores(st, p0, pf)
    good = {bb: (round(v["ensemble"], 3), tuple(round(f, 3) for f in v["folds"])) for bb, v in sc.items()}
    wrong = {bb: (v[0] + 0.01, None) for bb, v in good.items()}
    try:
        run_hust(str(runs), str(hd), str(tmp / "noise_pool"), str(tmp / "hust_bad"), "cpu",
                 ["efficientnet_b0", "convnext_tiny"], quiet, official=wrong)
        raise AssertionError("HUST M0 mismatch was not caught")
    except AdaptError as e:
        assert "does not reproduce" in str(e)
    res = run_hust(str(runs), str(hd), str(tmp / "noise_pool"), str(tmp / "hust_out"), "cpu",
                   ["efficientnet_b0", "convnext_tiny"], quiet, official=good)
    assert res["backbones"] == ["efficientnet_b0", "convnext_tiny"]
    for s, spl in res["splits"].items():
        assert set(spl["main"]) == set(METHODS) and len(spl["per_snr"]["M0"]) == len(HUST_SNR)
    with open(tmp / "hust_out" / HUST_CSV, encoding="utf-8") as f:
        seg = list(csv.DictReader(f))
    for r in seg:                       # every scored segment comes from a size in the score half
        assert r["bearing"].split("_")[0] in HUST_SPLITS[r["split"]][1], r
    assert sorted({d["bearing"] for d in res["per_bearing"]}) == sorted({i["bearing"] for i in items})
    report_md(res)
    try:
        run_hust(str(runs), str(hd), str(tmp / "noise_pool"), str(tmp / "hust_out"), "cpu",
                 ["efficientnet_b0"], quiet, official=good)
        raise AssertionError("HUST dry run ran twice into the same --out")
    except SystemExit as e:
        assert "run once" in str(e)
    # a half without all 4 classes stops
    (hd / "B700.mat").unlink()
    try:
        bad_items = hust_items(bank, str(hd))
        check_split(build_store(bad_items, [False] * len(bad_items), None, tmp / "hust_out" / "cache", quiet,
                                loader=hust_loader(bank, pool)), HUST_SPLITS)
        raise AssertionError("HUST half without ball was accepted")
    except AdaptError as e:
        assert "need all 4" in str(e)
    logs: List[str] = []
    ok = hust_preflight(str(runs), str(hd), str(tmp / "noise_pool"), str(tmp / "hust_new"),
                        ["efficientnet_b0"], log=logs.append)
    txt = "\n".join(logs)
    assert not ok and "[OK  ] models: 5 J2 runs" in txt and "[FAIL] HUST: 7 files" in txt and "NOT READY" in txt, txt
    print("HUST selftest OK")


if __name__ == "__main__":
    main(sys.argv[1:])
