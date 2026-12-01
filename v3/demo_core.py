# -*- coding: utf-8 -*-
"""Diagnosis pipeline shared by the web demo, the web export and rig scoring.

Every signal step calls the same prepare_data.py functions that built the image stores, so the demo
sees exactly what the models were scored on:
    record -> (optional) environmental noise as in the test store -> 12 kHz -> 2048/1024 windows
    -> CWT jet image + 58 physics features -> 3 backbones x 5 folds -> mean softmax per 10-window segment
    -> envelope-spectrum check -> verdict.

Hard locks (raise DemoError, never guess): runs that are not the J2 recipe or missing folds, files from
bearings used in training, rig recordings without verified 608 geometry or without fs/rpm in the JSON.
"""

from __future__ import annotations

import json
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import butter, hilbert, sosfiltfilt

import prepare_data as pd_
from config import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from model import BearingFaultModel
from texts import DemoError, Msg

BACKBONES = ("efficientnet_b0", "resnet18", "convnext_tiny")
BACKBONE_NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet18", "convnext_tiny": "ConvNeXt-Tiny"}
UNCERTAIN = "uncertain"

# J2 recipe, locked 2026-11-21
J2_RUN_TAG = "J2f3"
J2_CV_FILE = "cv_folds_v3_j0.csv"
N_PHYS_V3 = 58
N_FOLDS = 5
VOTE = 10                       # windows per segment (~0.94 s), as in the official scoring
SEED = 42                       # prepare_data seed of the test store, so added noise is reproducible

# Envelope check. Set before any rig data was seen; do not tune on rig recordings.
ENV_BAND_HZ = (1000.0, 5400.0)
ENV_HARMONICS = 3
ENV_TOL = 0.03
ENV_BG_HALF_HZ = 10.0
ENV_BG_PERCENTILE = 90
ENV_DETECT_DB = 6.0
CONF_THR = 0.5

SHAFT_RANGE = pd_.SHAFT_HZ_RANGE


@dataclass
class RunInfo:
    backbone: str
    fold: int
    path: str
    run_name: str


@dataclass
class ModelBank:
    models: Dict[str, List[torch.nn.Module]]   # backbone -> 5 models, in fold order
    norms: Dict[str, List[dict]]               # backbone -> phys_norm per fold
    runs: List[RunInfo]
    trained_groups: set                        # union of train_val_groups over all runs
    device: str = "cpu"
    cv_map: Dict[str, int] = field(default_factory=dict)


def oof_fold(bank: "ModelBank", group: str) -> Optional[int]:
    """Fold k if the group is the validation set of fold k (so the fold-k models never trained on it)."""
    k = bank.cv_map.get(group)
    return k if k is not None and 0 <= k < N_FOLDS else None


def _check_ckpt(ck: dict, path: Path) -> List[str]:
    cfg = ck.get("config", {})
    errs = []
    if ck.get("input_mode") != "hybrid":
        errs.append(f"input_mode = {ck.get('input_mode')} (expected hybrid)")
    if ck.get("cbam") != "none":
        errs.append(f"cbam = {ck.get('cbam')} (expected none)")
    if ck.get("fusion", "concat") != "concat":
        errs.append(f"fusion = {ck.get('fusion')} (expected concat)")
    n = int(ck["phys_norm"]["mean"].numel()) if ck.get("phys_norm") is not None else 0
    if n != N_PHYS_V3:
        errs.append(f"{n} physics features (expected {N_PHYS_V3})")
    if cfg.get("run_tag") != J2_RUN_TAG:
        errs.append(f"run_tag = {cfg.get('run_tag')} (expected {J2_RUN_TAG})")
    if not str(cfg.get("cv_folds", "")).replace("\\", "/").endswith(J2_CV_FILE):
        errs.append(f"cv_folds = {cfg.get('cv_folds')} (expected ...{J2_CV_FILE})")
    if cfg.get("image_mode", "jet") != "jet":
        errs.append(f"image_mode = {cfg.get('image_mode')} (expected jet)")
    if ck.get("mixstyle") or ck.get("supcon_dim"):
        errs.append("uses MixStyle/SupCon (not part of J2)")
    return [f"{path.parent.name}: {e}" for e in errs]


def find_runs(root: str) -> List[Path]:
    r = Path(root)
    if not r.is_dir():
        raise DemoError("err.models_dir", root=root)
    return sorted(r.rglob("best.pt"))


def load_bank(root: str, backbones: Sequence[str] = BACKBONES, device: str = "cpu") -> ModelBank:
    """Load every best.pt under `root`; require the J2 recipe and all 5 folds per backbone."""
    paths = find_runs(root)
    if not paths:
        raise DemoError("err.no_ckpt", root=root)
    by_key: Dict[Tuple[str, int], List[Tuple[Path, dict]]] = defaultdict(list)
    errs: List[str] = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck.get("backbone") not in backbones:
            continue
        e = _check_ckpt(ck, p)
        if e:
            errs += e
            continue
        by_key[(ck["backbone"], int(ck["config"]["fold"]))].append((p, ck))
    if errs:
        raise DemoError("err.not_j2", errors="\n- ".join(errs))
    models, norms, runs, groups, maps = {}, {}, [], set(), []
    for bb in backbones:
        missing = [k for k in range(N_FOLDS) if (bb, k) not in by_key]
        dup = [k for k in range(N_FOLDS) if len(by_key.get((bb, k), [])) > 1]
        if missing or dup:
            raise DemoError("err.folds", backbone=bb, missing=missing, dup=dup,
                            runs=(" -> " + ", ".join(str(p.parent.name) for k in dup for p, _ in by_key[(bb, k)])
                                  if dup else ""))
        models[bb], norms[bb] = [], []
        for k in range(N_FOLDS):
            p, ck = by_key[(bb, k)][0]
            m = BearingFaultModel(ck["backbone"], ck["cbam"], False, input_mode="hybrid", n_phys=N_PHYS_V3,
                                  fusion=ck.get("fusion", "concat"))
            m.load_state_dict(ck["model"])
            models[bb].append(m.eval().to(device))
            norms[bb].append({"mean": ck["phys_norm"]["mean"].float(), "std": ck["phys_norm"]["std"].float()})
            runs.append(RunInfo(bb, k, str(p), p.parent.name))
            groups |= set(ck.get("train_val_groups", []))
            maps.append(ck.get("cv_map") or {})
            if ck.get("cv_map") and int(ck["config"]["fold"]) != k:
                raise DemoError("err.fold_mismatch", run=p.parent.name, fold=k)
    if not groups:
        raise DemoError("err.no_groups")
    cv_map = maps[0] if maps and all(m == maps[0] for m in maps) and maps[0] else {}
    if maps and maps[0] and not cv_map:
        raise DemoError("err.cv_map")
    return ModelBank(models, norms, runs, groups, device, cv_map)


@dataclass
class Source:
    """One recording. `rec` is set for dataset files, `x12k` for rig recordings."""
    name: str
    dataset: str                     # cwru | mfpt | pu | hust | ottawa | rig608
    label: Optional[str]
    group: str                       # "<dataset>:<group_id>"
    shaft_hz: float
    orders: Dict[str, float]
    rec: Optional[pd_.Record] = None
    x12k: Optional[np.ndarray] = None
    fs_in: float = 0.0
    warnings: List[Msg] = field(default_factory=list)
    fold: Optional[int] = None          # None = unseen bearing (15 models); k = OOF (fold-k models only)


def scan_catalog(dirs: Dict[str, str]) -> List[pd_.Record]:
    """Scan data folders with prepare_data.scan_dataset, so labels and group ids match the stores."""
    recs = []
    for ds, d in dirs.items():
        if d and Path(d).is_dir():
            recs += pd_.scan_dataset(d, ds, "bearing")
    return recs


def group_key(rec: pd_.Record) -> str:
    return f"{rec.dataset}:{rec.group_id}"


def split_catalog(recs: Sequence[pd_.Record], bank: "ModelBank"
                  ) -> Tuple[List[pd_.Record], List[pd_.Record], List[pd_.Record]]:
    """(unseen, OOF, locked). Locked = trained on and not the validation set of any fold."""
    unseen = [r for r in recs if group_key(r) not in bank.trained_groups]
    oof = [r for r in recs if group_key(r) in bank.trained_groups and oof_fold(bank, group_key(r)) is not None]
    ids = {id(r) for r in unseen + oof}
    return unseen, oof, [r for r in recs if id(r) not in ids]


def pick_random(recs: Sequence[pd_.Record], seed: int) -> List[pd_.Record]:
    """One file per class with a fixed seed, so files are not hand-picked."""
    rng = np.random.default_rng(seed)
    out = []
    for c in CLASSES:
        pool = sorted((r for r in recs if r.label == c), key=lambda r: r.path)
        if pool:
            out.append(pool[int(rng.integers(len(pool)))])
    return out


def source_from_record(rec: pd_.Record, bank: "ModelBank") -> Source:
    g, fold = group_key(rec), None
    if g in bank.trained_groups:
        fold = oof_fold(bank, g)
        if fold is None:
            raise DemoError("err.trained_group", file=rec.file_id, group=g)
    fr = pd_.shaft_hz(rec)
    if not SHAFT_RANGE[0] <= fr <= SHAFT_RANGE[1]:
        raise DemoError("err.shaft_range", name=rec.file_id, fr=fr, lo=SHAFT_RANGE[0], hi=SHAFT_RANGE[1])
    return Source(rec.file_id, rec.dataset, rec.label, g, fr, pd_.fault_orders(rec.dataset, rec.model),
                  rec=rec, fold=fold)


def mode_text(src: Source) -> Msg:
    if src.fold is not None:
        return Msg("mode.oof", fold=src.fold)
    return Msg("mode.unseen")


def load_rig_geometry(path: str) -> Tuple[int, float, float]:
    """(n_balls, ball_d_mm, pitch_d_mm) from rig_608.json; only accepted with "verified": true."""
    p = Path(path)
    if not p.is_file():
        raise DemoError("err.no_geometry", name=p.name)
    g = json.loads(p.read_text(encoding="utf-8"))
    if g.get("verified") is not True:
        raise DemoError("err.geometry_unverified", name=p.name)
    n, d, D = int(g["n_balls"]), float(g["ball_d_mm"]), float(g["pitch_d_mm"])
    if not (3 <= n <= 30 and 0 < d < D):
        raise DemoError("err.geometry_bad", name=p.name, n=n, d=d, D=D)
    return n, d, D


def orders_from_geometry(n: int, d: float, D: float) -> Dict[str, float]:
    r = d / D
    return {"bpfo": n / 2 * (1 - r), "bpfi": n / 2 * (1 + r), "bsf2": (D / d) * (1 - r * r), "ftf": 0.5 * (1 - r)}


def source_from_rig(wav_bytes_or_path, meta: dict, geometry_path: str, name: str = "rig") -> Source:
    """608 rig recording: piezo WAV + JSON. fs and rpm come from the JSON and are required."""
    n, d, D = load_rig_geometry(geometry_path)
    for k in ("fs", "rpm"):
        if meta.get(k) in (None, ""):
            raise DemoError("err.json_key", name=name, key=k)
    fs, rpm = float(meta["fs"]), float(meta["rpm"])
    fr = rpm / 60.0
    if not SHAFT_RANGE[0] <= fr <= SHAFT_RANGE[1]:
        raise DemoError("err.rig_shaft_range", name=name, rpm=rpm, fr=fr, lo=SHAFT_RANGE[0], hi=SHAFT_RANGE[1])
    if fs < pd_.TARGET_FS:
        raise DemoError("err.fs_low", name=name, fs=fs)
    fs_hdr, x = wavfile.read(wav_bytes_or_path)
    warns = []
    if abs(fs_hdr - fs) > 1:
        warns.append(Msg("warn.fs_header", hdr=fs_hdr, fs=fs))
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x[:, 0]
        warns.append(Msg("warn.multichannel"))
    sat = float(np.mean((x <= x.min()) | (x >= x.max()))) if x.size else 0.0
    if sat > 0.001:
        warns.append(Msg("warn.saturation", sat=sat))
    label = meta.get("label")
    label = label if label in CLASSES else None
    x12 = pd_.resample_signal(x[np.isfinite(x)], fs)
    return Source(name, "rig608", label, f"rig608:{name}", fr, orders_from_geometry(n, d, D), None, x12, fs, warns)


def signal_12k(src: Source, snr_db: Optional[float], noise_pool: Dict[str, List[str]], seed: int = SEED
               ) -> Tuple[np.ndarray, str]:
    """12 kHz signal, with environmental noise if snr_db is set.

    Dataset files go through pd_.load_and_mix(store="test"), so they match the test store sample for sample.
    """
    if snr_db is not None and not noise_pool:
        raise DemoError("err.no_noise")
    if src.rec is not None:
        return pd_.load_and_mix(src.rec, "test", snr_db, noise_pool, seed)
    x = src.x12k
    if snr_db is None:
        return x, "none"
    tag = pd_.snr_tag(snr_db)
    rng = np.random.default_rng([seed, zlib.crc32(src.name.encode()), zlib.crc32(tag.encode()),
                                 zlib.crc32(b"test")])
    set_name, nf = pd_.choose_noise(noise_pool, rng)
    return pd_.mix_noise_1d(x, pd_.load_noise_12k(nf), snr_db, rng), f"{set_name}/{Path(nf).stem}"


def segment_chunks(n_windows: int, n_win: int = VOTE) -> List[List[int]]:
    """Consecutive segments of n_win windows; a last segment shorter than n_win/2 joins the previous one."""
    members = list(range(n_windows))
    chunks = [members[j:j + n_win] for j in range(0, len(members), n_win)]
    if len(chunks) > 1 and len(chunks[-1]) < n_win // 2:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + last
    return chunks


def make_inputs(x: np.ndarray, src: Source, max_segments: int = 0
                ) -> Tuple[torch.Tensor, np.ndarray, List[np.ndarray], np.ndarray]:
    """(normalised images (W,3,224,224), raw features (W,58), a few scalograms for display, window indices).

    max_segments > 0 keeps only the first segments. Features are still computed on the whole record,
    as in the stores (the 'sk' band uses the CWT of the full record).
    """
    wins = pd_.windowing_and_normalize(x)
    if len(wins) == 0:
        raise DemoError("err.too_short", n=x.size, w=pd_.WINDOW_SIZE)
    idx = np.arange(len(wins))
    if max_segments > 0:
        idx = idx[: max_segments * VOTE]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    imgs, scal = [], []
    for k, i in enumerate(idx):
        s = pd_.apply_cwt(wins[i])
        if k < 3:
            scal.append(s)
        arr = np.array(pd_.scalogram_to_image(s), dtype=np.uint8)  # same pixels as the stored PNG
        t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        imgs.append((t - mean) / std)
    feats = pd_.physics_features(x, idx, src.shaft_hz, src.orders, "v3")
    return torch.stack(imgs), feats, scal, idx


@torch.no_grad()
def predict(bank: ModelBank, imgs: torch.Tensor, feats: np.ndarray, batch: int = 32,
            progress=None, folds: Optional[Sequence[int]] = None) -> Dict[str, np.ndarray]:
    """backbone -> (W, 4) softmax averaged over `folds` (default: all 5, the HUST ensemble)."""
    folds = list(range(N_FOLDS)) if folds is None else list(folds)
    out, total, done = {}, len(folds) * len(bank.models), 0
    f_raw = torch.from_numpy(np.asarray(feats, dtype=np.float32))
    for bb, ms in bank.models.items():
        acc = np.zeros((len(imgs), len(CLASSES)), dtype=np.float64)
        for k, (m, nm) in enumerate(zip(ms, bank.norms[bb])):
            if k not in folds:
                continue
            f = (f_raw - nm["mean"]) / nm["std"]
            for a in range(0, len(imgs), batch):
                logits = m(imgs[a:a + batch].to(bank.device), f[a:a + batch].to(bank.device))
                acc[a:a + batch] += torch.softmax(logits.float(), 1).cpu().numpy()
            done += 1
            if progress:
                progress(done / total, f"{BACKBONE_NAMES.get(bb, bb)} fold {k}")
        out[bb] = acc / len(folds)
    return out


def envelope_evidence(x: np.ndarray, fr: float, orders: Dict[str, float], fs: int = pd_.TARGET_FS) -> dict:
    """Envelope spectrum of the whole segment, independent of the models.

    Score per fault = mean peak-to-background dB over the first 3 harmonics of BPFO / BPFI / 2BSF.
    """
    hi = min(ENV_BAND_HZ[1], 0.45 * fs)
    sos = butter(4, [ENV_BAND_HZ[0], hi], btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(env.size)))
    freqs = np.fft.rfftfreq(env.size, 1 / fs)
    ff = {"fr": fr, "outer": orders["bpfo"] * fr, "inner": orders["bpfi"] * fr, "ball": orders["bsf2"] * fr}
    scores, masked = {}, {}
    for fault in ("outer", "inner", "ball"):
        vals, masked[fault] = [], []
        for k in range(1, ENV_HARMONICS + 1):
            f0 = k * ff[fault]
            if shaft_overlap(f0, fr):
                masked[fault].append(k)
                continue
            pk = (freqs >= f0 * (1 - ENV_TOL)) & (freqs <= f0 * (1 + ENV_TOL))
            bg = (np.abs(freqs - f0) <= ENV_BG_HALF_HZ) & ~pk
            if pk.any() and bg.sum() >= 3:
                vals.append(20 * np.log10(spec[pk].max() / (np.percentile(spec[bg], ENV_BG_PERCENTILE) + 1e-20)
                                          + 1e-20))
        scores[fault] = float(np.mean(vals)) if vals else float("nan")
    det = sorted((f for f, s in scores.items() if np.isfinite(s) and s >= ENV_DETECT_DB), key=lambda f: -scores[f])
    ambiguous = [f for f in ("outer", "inner", "ball") if len(masked[f]) == ENV_HARMONICS]
    return {"freqs_hz": ff, "scores_db": scores, "detected": det, "masked": masked, "ambiguous": ambiguous,
            "spec_f": freqs, "spec": spec}


def shaft_overlap(f0: float, fr: float, tol: float = ENV_TOL) -> bool:
    """True if f0 +- tol contains a shaft harmonic m*fr; such a peak cannot be told apart from misalignment.

    Needed for PU (6203), where BPFO ~ 3.05 fr, 2BSF ~ 3.99 fr and BPFI ~ 4.95 fr.
    """
    m = max(1, round(f0 / fr))
    return abs(f0 - m * fr) <= tol * f0


def fuse(pred: str, conf: float, ev: dict) -> Tuple[str, Msg]:
    """Combine the model verdict with the envelope check. Rule fixed in advance."""
    if conf < CONF_THR:
        return UNCERTAIN, Msg("reason.low_conf", conf=conf, thr=CONF_THR)
    det, amb = ev["detected"], ev.get("ambiguous", [])
    if pred == "normal":
        if det:
            return UNCERTAIN, Msg("reason.normal_but_peak", peak=det[0])
        if amb:
            return "normal", Msg("reason.normal_no_evidence", faults=", ".join(amb))
        return "normal", Msg("reason.clean")
    if pred in amb and not det:
        return pred, Msg("reason.no_evidence")
    if det and det[0] == pred:
        return pred, Msg("reason.consistent", peak=det[0])
    if det:
        return UNCERTAIN, Msg("reason.conflict", peak=det[0])
    return pred, Msg("reason.no_peak")


@dataclass
class Result:
    source: Source
    noise: str
    snr: Optional[float]
    n_windows: int
    per_backbone_win: Dict[str, np.ndarray]   # (W, 4)
    per_backbone_seg: Dict[str, np.ndarray]   # (S, 4)
    combined_seg: np.ndarray                  # (S, 4)
    file_probs: Dict[str, np.ndarray]         # backbone or "combined" -> (4,) mean over segments
    final: str
    final_reason: Msg
    final_conf: float
    envelope: dict
    signal: np.ndarray
    scalograms: List[np.ndarray]

    def to_json(self, lang: str = "en") -> dict:
        seg_pred = [CLASSES[int(p.argmax())] for p in self.combined_seg]
        return {
            "file": self.source.name, "dataset": self.source.dataset, "group": self.source.group,
            "mode": mode_text(self.source).text(lang), "oof_fold": self.source.fold,
            "true_label": self.source.label, "snr_db": self.snr, "noise": self.noise, "seed": SEED,
            "n_windows": self.n_windows, "n_segments": len(self.combined_seg), "vote": VOTE,
            "per_backbone": {BACKBONE_NAMES.get(b, b): {"pred": CLASSES[int(p.argmax())],
                                                        "confidence": round(float(p.max()), 4),
                                                        "probs": [round(float(v), 4) for v in p]}
                             for b, p in self.file_probs.items() if b != "combined"},
            "segment_preds": seg_pred,
            "verdict": self.final, "reason": self.final_reason.text(lang), "confidence": round(self.final_conf, 4),
            "envelope_db": {k: (round(v, 2) if np.isfinite(v) else None) for k, v in self.envelope["scores_db"].items()},
            "masked_harmonics": self.envelope.get("masked", {}),
            "fault_freqs_hz": {k: round(v, 2) for k, v in self.envelope["freqs_hz"].items()},
            "warnings": [w.text(lang) for w in self.source.warnings],
        }


def diagnose(bank: ModelBank, src: Source, snr_db: Optional[float] = None,
             noise_pool: Optional[Dict[str, List[str]]] = None, max_segments: int = 0, progress=None) -> Result:
    x, noise = signal_12k(src, snr_db, noise_pool or {})
    imgs, feats, scal, idx = make_inputs(x, src, max_segments)
    per_win = predict(bank, imgs, feats, progress=progress, folds=None if src.fold is None else [src.fold])
    chunks = segment_chunks(len(idx))
    per_seg = {b: np.stack([p[c].mean(0) for c in chunks]) for b, p in per_win.items()}
    combined = np.mean(np.stack(list(per_seg.values())), 0)
    file_probs = {b: p.mean(0) for b, p in per_seg.items()}
    file_probs["combined"] = combined.mean(0)
    pred = CLASSES[int(file_probs["combined"].argmax())]
    conf = float(file_probs["combined"].max())
    used = x[: int(idx[-1]) * pd_.HOP_SIZE + pd_.WINDOW_SIZE]
    ev = envelope_evidence(used, src.shaft_hz, src.orders)
    final, reason = fuse(pred, conf, ev)
    return Result(src, noise, snr_db, len(idx), per_win, per_seg, combined, file_probs, final, reason, conf, ev,
                  used, scal)


def _selftest() -> None:
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="demo_selftest_"))
    torch.manual_seed(0)
    # fake J2 runs, plus one run with the wrong cv_folds to test the lock
    trained = ["cwru:B_14", "pu:KA04"]
    for bb in BACKBONES:
        for k in range(N_FOLDS):
            m = BearingFaultModel(bb, "none", False, input_mode="hybrid", n_phys=N_PHYS_V3)
            d = tmp / "runs" / f"{bb}_cbam-none_hybrid_J2f3_cv{k}_x"
            d.mkdir(parents=True)
            torch.save({"model": m.state_dict(), "backbone": bb, "cbam": "none", "input_mode": "hybrid",
                        "fusion": "concat", "phys_norm": {"mean": torch.zeros(N_PHYS_V3), "std": torch.ones(N_PHYS_V3)},
                        "config": {"run_tag": "J2f3", "cv_folds": "/k/cv_folds_v3_j0.csv", "fold": k,
                                   "image_mode": "jet"}, "train_val_groups": trained,
                        "cv_map": {"cwru:B_14": 2, "pu:KA04": 0, "cwru:IR_28": -1}}, d / "best.pt")
    bank = load_bank(str(tmp / "runs"))
    assert sum(len(v) for v in bank.models.values()) == 15 and bank.trained_groups == set(trained)
    bad = tmp / "runs" / "efficientnet_b0_cbam-none_hybrid_J2f3_cv1_bad"
    bad.mkdir()
    ck = torch.load(tmp / "runs" / "efficientnet_b0_cbam-none_hybrid_J2f3_cv1_x" / "best.pt", weights_only=False)
    ck["config"] = {**ck["config"], "cv_folds": "/k/cv_folds_v3.csv"}
    torch.save(ck, bad / "best.pt")
    try:
        load_bank(str(tmp / "runs"))
        raise AssertionError("J2 lock let a run with the wrong cv_folds through")
    except DemoError as e:
        assert "cv_folds" in str(e)
    import shutil
    shutil.rmtree(bad)

    # fake CWRU catalog: B_14 was trained on (OOF via fold 2), IR_28 is unseen
    cw = tmp / "cwru"
    cw.mkdir()
    rng = np.random.default_rng(1)
    t = np.arange(12_000 * 3) / 12_000
    for name in ("1730_B_14_DE12", "1730_IR_28_DE12", "1797_B_14_DE12"):
        sig = rng.standard_normal(t.size) + 3 * (np.sin(2 * np.pi * 156 * t) > 0.995)
        np.savez(cw / f"{name}.npz", DE=sig)
    recs = scan_catalog({"cwru": str(cw)})
    ok, oof, locked = split_catalog(recs, bank)
    assert [r.group_id for r in ok] == ["IR_28"] and len(oof) == 2 and not locked, (ok, oof, locked)
    osrc = source_from_record(oof[0], bank)
    assert osrc.fold == 2 and "fold 2" in str(mode_text(osrc))
    calls = []
    for bb in bank.models:
        for k, m in enumerate(bank.models[bb]):
            m.register_forward_pre_hook(lambda mod, inp, k=k: calls.append(k))
    diagnose(bank, osrc, max_segments=1)
    assert calls and set(calls) == {2}, set(calls)
    calls.clear()
    bank.cv_map = {"cwru:B_14": -1}
    _, oof2, locked2 = split_catalog(recs, bank)
    assert not oof2 and len(locked2) == 2
    try:
        source_from_record(locked2[0], bank)
        raise AssertionError("trained-group lock did not fire")
    except DemoError:
        pass
    bank.cv_map = {"cwru:B_14": 2, "pu:KA04": 0, "cwru:IR_28": -1}

    # demo path == store path (same functions, same seed)
    src = source_from_record(ok[0], bank)
    diagnose(bank, src, max_segments=1)
    assert set(calls) == set(range(N_FOLDS)), set(calls)
    calls.clear()
    x_demo, _ = signal_12k(src, None, {})
    x_store, _ = pd_.load_and_mix(ok[0], "test", None, {}, SEED)
    assert np.array_equal(x_demo, x_store)
    w = pd_.windowing_and_normalize(x_store)
    img_store = np.asarray(pd_.scalogram_to_image(pd_.apply_cwt(w[0])))
    png = tmp / "w0.png"
    pd_.scalogram_to_image(pd_.apply_cwt(w[0])).save(png)
    from PIL import Image
    assert np.array_equal(np.asarray(Image.open(png).convert("RGB")), img_store), "PNG differs from in-memory image"

    # full diagnosis with a fake noise pool
    nz = tmp / "noise" / "NOISEX-92"
    nz.mkdir(parents=True)
    wavfile.write(str(nz / "factory1.wav"), 19_980, (rng.standard_normal(19_980 * 2) * 1000).astype(np.int16))
    pool = pd_.find_noise_pool(str(tmp / "noise"))
    res = diagnose(bank, src, snr_db=0.0, noise_pool=pool, max_segments=2)
    assert res.combined_seg.shape[1] == 4 and abs(res.combined_seg.sum(1) - 1).max() < 1e-5
    assert res.n_windows == min(2 * VOTE, len(pd_.windowing_and_normalize(signal_12k(src, 0.0, pool)[0])))
    json.dumps(res.to_json(), ensure_ascii=False)
    json.dumps(res.to_json("vi"), ensure_ascii=False)
    assert segment_chunks(23) == [list(range(10)), list(range(10, 23))]
    assert segment_chunks(26) == [list(range(10)), list(range(10, 20)), list(range(20, 26))]

    # 608 rig: locked until the geometry is verified
    wav = tmp / "outer_b1_lap1_1750rpm_piezo.wav"
    wavfile.write(str(wav), 20_000, (rng.standard_normal(20_000 * 2) * 500).astype(np.int16))
    meta = {"label": "outer", "rpm": 1750, "fs": 20_000}
    geo = tmp / "rig_608.json"
    try:
        source_from_rig(str(wav), meta, str(geo))
        raise AssertionError("608 geometry lock did not fire")
    except DemoError:
        pass
    geo.write_text(json.dumps({"n_balls": 7, "ball_d_mm": 3.969, "pitch_d_mm": 15.0, "verified": False}))
    try:
        source_from_rig(str(wav), meta, str(geo))
        raise AssertionError("verified=false was accepted")
    except DemoError:
        pass
    geo.write_text(json.dumps({"n_balls": 7, "ball_d_mm": 3.969, "pitch_d_mm": 15.0, "verified": True,
                               "source": "SELFTEST, not a real measurement"}))
    rsrc = source_from_rig(str(wav), meta, str(geo), "selftest_rig")
    r2 = diagnose(bank, rsrc, max_segments=1)
    assert r2.final in (*CLASSES, UNCERTAIN)
    try:
        source_from_rig(str(wav), {"label": "outer", "fs": 20_000}, str(geo))
        raise AssertionError("missing rpm was accepted")
    except DemoError:
        pass
    # shaft-harmonic rule: PU 6203 masks all three faults, CWRU 6205 only some harmonics
    pu_orders = {"bpfo": 3.0545, "bpfi": 4.9455, "bsf2": 3.9934, "ftf": 0.38}
    ev = envelope_evidence(rng.standard_normal(12_000 * 2), 25.0, pu_orders)
    assert ev["ambiguous"] == ["outer", "inner", "ball"] and not ev["detected"], ev["masked"]
    assert fuse("inner", 0.85, ev)[1].key == "reason.no_evidence" and fuse("normal", 0.9, ev)[0] == "normal"
    assert not shaft_overlap(5.415 * 29.17, 29.17) and shaft_overlap(2 * 5.415 * 29.17, 29.17)
    print("SELFTEST PASS:", tmp)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Web demo: streamlit run web_demo.py  |  check: python demo_core.py --selftest")
