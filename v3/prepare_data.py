#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_data.py - stage 1: 1D vibration signals -> CWT image stores + physics features.

v3 additions (2026-11-10; all v2 defaults unchanged unless a new option is set):
  --feature-set v3      58 physics features: envelope spectrum in 3 fixed bands (300-1500, 1500-3500,
                        3500-5500 Hz) + 1 band picked by spectral kurtosis of complex Morlet CWT rows (16 most
                        impulsive rows in 300-5400 Hz), envelope spectral entropy, BPFO/BPFI ratio, raw spectral entropy.
                        Only needs --features-only (images are not rebuilt).
  --split-mode cv       Every bearing goes to the train_val store (white noise) for bearing-wise CV (make_cv_folds.py);
                        datasets in --holdout-datasets go to the test store (environmental noise), scored once.
  --image-mode phys3    3-channel physics image instead of jet: R = log(1+|CWT|^2) clipped to a FIXED range (computed
                        on train, saved in phys3_calib.json, frozen), G = same as R after a Teager-Kaiser operator,
                        B = R min-max scaled per image (same contrast as the old images).
  --order-revs N        (optional) order tracking: resample each record so a 2048-sample window holds N revolutions.
  New datasets          'ottawa' (UORED-VAFCLS) and 'hust' (HUST Hanoi): file regex and bearing geometry come from
                        external_datasets.json (EXTERNAL_CONFIG); the script stops if they are missing.

Default (v2) flow:
  1. Input: every 1D vibration record of CWRU, MFPT, PU.
  2. Split BEFORE adding noise, by block (Group_ID = bearing). A block always stays in one of train / val / test.
     The split is saved to folds.csv and frozen; rerunning reads it back (--resplit to split again on purpose).
     train/val get white Gaussian noise, test gets environmental noise. Default --test-noise pool is the 130-file
     pool of NOISEX-92, Noise15 and Nonspeech (pick one set with p = 1/3, then a random file in it);
     --test-noise factory uses only NOISEX-92 factory1/factory2.
  3. Each branch writes its own store:
     resample 12 kHz -> 1D noise at SNR -> window 2048 / hop 1024 -> per-window z-score
     -> Morlet CWT, 128 log scales 50-5400 Hz -> jet -> RGB 224x224 -> PNG.
       <out>/train_val/<snr>/<dataset>/<label>/<file_id>_w00000.png  + manifest_train_val.csv
       <out>/test/<snr>/<dataset>/<label>/<file_id>_w00000.png       + manifest_test.csv
  4-5. train.py reads only train_val while training; test is untouched until final scoring.

Record_ID and Group_ID:
    - PU   : Record_ID = bearing code (KA04, KI03, K001). One PU bearing has many runs (N09_M07_F10_KA04_1..20,
             several operating conditions), all in the same block.
    - CWRU : Record_ID = <rpm>_<fault>_<size> (1730_B_14), channel/Fs token dropped.
             Default Group_ID (--cwru-group bearing) = <fault>_<size> (B_14): CWRU uses the SAME seeded bearing
             for all 4 loads 1730/1750/1772/1797 rpm, so splitting by Record_ID would leak a bearing.
             Exception: CWRU Normal has a single healthy bearing (4 records, 4 loads), so it is split by
             Record_ID (by load). This is a dataset limitation and is stated in the report.
             --cwru-group record: Record_ID as block for every CWRU class (looser).
    - MFPT : Record_ID = file name (OuterRaceFault_vload_3) = block.

Usage:
    python prepare_data.py --selftest
    python prepare_data.py --workers 11
    python prepare_data.py --out-dir D:\\cwt_v2 --max-windows-per-file 20
"""

import os

# one BLAS/FFT thread per process so workers do not fight over CPU
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import logging
import multiprocessing as mp
import re
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pywt
import scipy.io
from matplotlib import colormaps
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly

# Fixed parameters: must match the rig demo (demo_core.py) exactly.
TARGET_FS = 12_000          # Hz
WINDOW_SIZE = 2048          # 170.7 ms at 12 kHz (>= 3 revolutions at CWRU ~1730-1797 rpm)
HOP_SIZE = 1024             # 50% overlap
WAVELET = "morl"            # Morlet
N_SCALES = 128
F_MIN, F_MAX = 50.0, 5400.0 # Hz, thang log (5400 < Nyquist 6000 Hz)
COLORMAP = "jet"
IMG_SIZE = (224, 224)
CLASSES = ("normal", "outer", "inner", "ball")
STORES = ("train_val", "test")
DEFAULT_SNR = ["clean", "10", "5", "0", "-5", "-10"]

# defaults on the team's Windows machine
RAW_ROOT = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data"
NOISE_ROOT = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master"
DIR_PATTERNS = {"cwru": r"cwru", "mfpt": r"mfpt", "pu": r"(^|[_\s-])pu$|paderborn",
                "ottawa": r"ottawa|uored", "hust": r"hust"}
FACTORY_PATTERN = r"factory"
# environmental noise pool for TEST: subfolder pattern and extensions per set
NOISE_SET_PATTERNS = {"noisex92": r"noise[\s_-]?x", "noise15": r"noise[\s_-]?15", "nonspeech": r"non[\s_-]?speech"}
NOISE_SET_EXTS = {"noisex92": (".mat", ".wav"), "noise15": (".raw", ".wav"), "nonspeech": (".wav",)}

# nominal Fs; an Fs stored in the file wins
CWRU_FS = 12_000
CWRU_NORMAL_FS = 48_000     # '<rpm>_Normal.npz' of the CWRU NumPy release is 48 kHz (checked 2026-10-30)
PU_FS = 64_000
NOISEX_FS = 19_980
NOISE15_FS = 20_000
FS_OVERRIDE: Dict[str, int] = {}

# PU: 29 usable bearings (KB23/KB24/KB27 combined faults dropped). K0xx normal, KAxx outer, KIxx inner.
PU_BEARINGS = {
    **{f"K00{i}": "normal" for i in range(1, 7)},
    **{c: "outer" for c in ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
                            "KA04", "KA15", "KA16", "KA22", "KA30")},
    **{c: "inner" for c in ("KI01", "KI03", "KI05", "KI07", "KI08",
                            "KI04", "KI14", "KI16", "KI17", "KI18", "KI21")},
}
PU_EXCLUDED_BEARINGS = {"KB23", "KB24", "KB27"}
PU_BAD_FILES = {"N15_M01_F10_KA08_2.mat"}

# External datasets (v3): Ottawa UORED-VAFCLS, HUST. Values come from external_datasets.json, never guessed;
# the script stops if a required field is empty.
#   file_regex : regex on the file stem, needs (?P<label>...) and (?P<bearing>...);
#                optional (?P<model>...) = bearing model for geometry, (?P<state>...) for Ottawa.
#   label_map  : class code in the name -> normal/outer/inner/ball; unmapped codes (cage, combined) are dropped.
#   keep_states: (Ottawa) states to keep, e.g. {"healthy": "normal", "faulty": None}; None = use label.
#   geometry   : {model or "*": (n balls, ball diameter d, pitch diameter D)}.
#   shaft_hz   : fixed shaft speed (Hz); None = read rpm or shaft_hz from the file.
#   signal_col : column of the vibration signal in a 2D array (Ottawa 420000x5); 2D without it -> stop.
#   shaft_key  : .mat variable holding the SHAFT frequency (HUST: "fs" per the paper; its rpm is the run-up).
#   speed_col  : rpm column in the same array; shaft speed = mean of nonzero values / 60.
# A bearing with both healthy and faulty files (Ottawa H_1_0 / I_1_1) becomes blocks "<bearing>__<class>";
# make_cv_folds.py keeps them in the same fold.
EXTERNAL_CONFIG: Dict[str, dict] = {
    "ottawa": {"fs": 42_000, "exts": (".mat",), "signal_key": None, "file_regex": None, "label_map": {},
               "keep_states": None, "geometry": {}, "shaft_hz": None, "signal_col": None, "speed_col": None, "shaft_key": None},
    "hust": {"fs": 51_200, "exts": (".mat",), "signal_key": "data", "file_regex": None, "label_map": {},
             "keep_states": None, "geometry": {}, "shaft_hz": None, "signal_col": None, "speed_col": None, "shaft_key": None},
}


def _load_external_overrides(path: Optional[str] = None) -> Optional[str]:
    """Fill EXTERNAL_CONFIG from JSON: path from env AIP_EXTERNAL_CONFIG, or external_datasets.json next to
    the script. Spawned workers read the same file, so the config always matches.
    Example: {"hust": {"file_regex": "...", "label_map": {"I": "inner"}, "geometry": {"6204": [8, 7.94, 33.5]}}}"""
    path = path or os.environ.get("AIP_EXTERNAL_CONFIG") or str(Path(__file__).with_name("external_datasets.json"))
    if not Path(path).is_file():
        return None
    for ds, c in json.loads(Path(path).read_text(encoding="utf-8")).items():
        if ds not in EXTERNAL_CONFIG:
            raise SystemExit(f"{path}: dataset '{ds}' not supported (only {list(EXTERNAL_CONFIG)})")
        if "exts" in c:
            c["exts"] = tuple(e.lower() for e in c["exts"])
        if "geometry" in c:
            c["geometry"] = {k: tuple(float(v) for v in g) for k, g in c["geometry"].items()}
        EXTERNAL_CONFIG[ds].update(c)
    return path


_load_external_overrides()

# PU bearings with REAL (accelerated life) damage; the rest are artificial (EDM, drilling, engraving).
# Used to stratify the CV folds so every training fold has real-damage bearings.
PU_REAL_DAMAGE = {"KA04", "KA15", "KA16", "KA22", "KA30", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}

log = logging.getLogger("prepare_data")


# Signal transforms
def cwt_frequencies() -> np.ndarray:
    """128 log-spaced frequencies from 5400 Hz down to 50 Hz, so image row 0 is the highest frequency."""
    return np.geomspace(F_MAX, F_MIN, N_SCALES)


@lru_cache(maxsize=1)
def cwt_scales(fs: int = TARGET_FS) -> np.ndarray:
    """scale = f_c(Morlet) / (f * dt), via pywt.frequency2scale."""
    return pywt.frequency2scale(WAVELET, cwt_frequencies() / fs)


_JET = colormaps[COLORMAP]


def resample_signal(x: np.ndarray, fs_in: float, fs_out: int = TARGET_FS) -> np.ndarray:
    """Polyphase resample to 12 kHz (resample_poly has an anti-aliasing FIR).
    PU 64 kHz, MFPT 97 656 / 48 828 Hz, CWRU Normal 48 kHz and NOISEX 19 980 Hz all go through here."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if fs_in <= 0:
        raise ValueError(f"invalid Fs: {fs_in}")
    if abs(fs_in - fs_out) < 1e-6:
        return x
    ratio = Fraction(int(fs_out), int(fs_in)) if float(fs_in).is_integer() \
        else Fraction(fs_out / fs_in).limit_denominator(10_000)
    return resample_poly(x, ratio.numerator, ratio.denominator)


def mix_noise_1d(signal: np.ndarray, noise: np.ndarray, snr_db: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Mix noise at an SNR over the WHOLE record (before windowing and any nonlinear step):
        SNR = 10 log10(P_s / P_n')  =>  k = sqrt(P_s / (P_n * 10^(SNR/10))),  x = s + k * n
    DC is removed before computing power (piezo sensors have a nonzero midpoint). Shorter noise is looped
    from a random start, so each record sees a different noise segment."""
    s = signal - signal.mean()
    n = np.asarray(noise, dtype=np.float64).ravel()
    n = n - n.mean()
    if n.size == 0:
        raise ValueError("empty noise")
    start = int(rng.integers(0, n.size))
    seg = np.tile(n, int(np.ceil((start + s.size) / n.size)))[start:start + s.size]
    p_s, p_n = np.mean(s ** 2), np.mean(seg ** 2)
    if p_n <= 1e-20 or p_s <= 1e-20:
        raise ValueError("zero signal/noise power, cannot set SNR")
    return s + np.sqrt(p_s / (p_n * 10.0 ** (snr_db / 10.0))) * seg


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """White Gaussian noise (flat 0-6 kHz). Amplitude does not matter, mix_noise_1d rescales it."""
    return rng.standard_normal(n)


def windowing_and_normalize(x: np.ndarray, win: int = WINDOW_SIZE, hop: int = HOP_SIZE,
                            eps: float = 1e-8) -> np.ndarray:
    """(n_windows, 2048), per-window z-score: removes unit/gain differences (g for CWRU, mV for the ESP32 piezo)
    so the model learns signal shape (impacts, periodicity) rather than absolute amplitude."""
    if x.size < win:
        return np.empty((0, win), dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return (frames - frames.mean(1, keepdims=True)) / (frames.std(1, keepdims=True) + eps)


def apply_cwt(window: np.ndarray, fs: int = TARGET_FS) -> np.ndarray:
    """|CWT| Morlet, shape (128, 2048)."""
    coef, _ = pywt.cwt(window, cwt_scales(fs), WAVELET, sampling_period=1.0 / fs, method="fft")
    return np.abs(coef)


def scalogram_to_image(scalogram: np.ndarray) -> Image.Image:
    """Per-image min-max -> jet -> RGB uint8 -> resize 224x224 (bilinear)."""
    lo, hi = scalogram.min(), scalogram.max()
    rgb = (_JET((scalogram - lo) / (hi - lo + 1e-12))[..., :3] * 255.0).astype(np.uint8)
    return Image.fromarray(rgb).resize(IMG_SIZE, Image.BILINEAR)


def tkeo(x: np.ndarray) -> np.ndarray:
    """Teager-Kaiser energy operator: psi[n] = x[n]^2 - x[n-1] x[n+1]. Emphasises short impulses."""
    y = np.empty_like(x)
    y[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    y[0], y[-1] = y[1], y[-2]
    return y


def phys3_planes(window: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unscaled (R, G): R = log(1+|CWT|^2) of the z-scored window; G = same after TKEO (then z-score).
    Windows have unit variance, so R is directly comparable across windows."""
    r = np.log1p(apply_cwt(window) ** 2)
    t = tkeo(window)
    t = (t - t.mean()) / (t.std() + 1e-8)
    return r, np.log1p(apply_cwt(t) ** 2)


def phys3_image(window: np.ndarray, calib: dict) -> Image.Image:
    """R, G: clipped to the FIXED calib range (from train), so strong/weak stays visible across windows
    (a healthy window is not stretched as bright as a fault impact). B: R min-max per image."""
    r, g = phys3_planes(window)
    R = np.clip((r - calib["r"][0]) / (calib["r"][1] - calib["r"][0]), 0, 1)
    G = np.clip((g - calib["g"][0]) / (calib["g"][1] - calib["g"][0]), 0, 1)
    B = (r - r.min()) / (r.max() - r.min() + 1e-12)
    rgb = (np.stack([R, G, B], -1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize(IMG_SIZE, Image.BILINEAR)


def order_resample(x: np.ndarray, fr: float, revs: int) -> Tuple[np.ndarray, float]:
    """Order tracking (speed is constant within a record, so a resample is enough): afterwards each 2048-sample
    window holds `revs` revolutions. Returns (signal, time_scale), time_scale = 12 kHz samples per new sample.
    Structural resonances do not scale with speed, so they shift on the image frequency axis; at low speed
    the signal is downsampled and loses high frequencies (resample_poly anti-aliasing)."""
    if revs <= 0:
        return x, 1.0
    fs_eff = int(round(fr * WINDOW_SIZE / revs))
    return resample_signal(x, TARGET_FS, fs_eff), TARGET_FS / fs_eff


# Loaders
def _fs_override(path: str) -> Optional[int]:
    return FS_OVERRIDE.get(Path(path).name.lower())


def _loadmat(path: str) -> dict:
    return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)


def load_cwru(path: str) -> Tuple[np.ndarray, float]:
    """CWRU NumPy (.npz, key DE) or original .mat (X<n>_DE_time). Drive-end channel."""
    if path.lower().endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        data_keys = [k for k in arrays if arrays[k].size > 1]
        de = [k for k in data_keys if "de" in k.lower()]
        if de:
            pick = de[0]
        elif len(data_keys) == 1:
            pick = data_keys[0]
        else:
            raise KeyError(f"cannot find the DE channel, keys: {list(arrays)}")
        fs = _fs_override(path)
        if fs is None:
            fs_key = next((k for k in arrays if k.lower() in ("fs", "sr", "sample_rate")), None)
            if fs_key:
                fs = float(arrays[fs_key].ravel()[0])
            else:
                stem = Path(path).stem
                m = re.search(r"(?:DE|FE|BA)(12|48)(?![0-9])", stem, re.IGNORECASE)
                fs = int(m.group(1)) * 1000 if m else (
                    CWRU_NORMAL_FS if re.search(r"(^|_)normal($|_)", stem, re.I) else CWRU_FS)
        return np.asarray(arrays[pick], dtype=np.float64).ravel(), fs
    m = _loadmat(path)
    keys = [k for k in m if re.fullmatch(r"X\d+_DE_time", k)]
    if not keys:
        raise KeyError("no *_DE_time variable")
    num = re.findall(r"\d+", Path(path).stem)
    pick = next((k for k in keys if num and int(k[1:].split("_")[0]) == int(num[0])), keys[0])
    return np.asarray(m[pick], dtype=np.float64).ravel(), _fs_override(path) or CWRU_FS


def load_mfpt(path: str) -> Tuple[np.ndarray, float]:
    """MFPT: struct 'bearing', fields gs (acceleration) and sr (Fs stored in the file)."""
    b = _loadmat(path)["bearing"]
    return np.asarray(b.gs, dtype=np.float64).ravel(), _fs_override(path) or float(np.asarray(b.sr).ravel()[0])


def load_pu(path: str) -> Tuple[np.ndarray, float]:
    """PU: struct named like the file, channel Y[Name == 'vibration_1'] (64 kHz)."""
    m = _loadmat(path)
    key = next((k for k in m if not k.startswith("__")), None)
    if key is None:
        raise KeyError("empty PU file")
    for ch in np.atleast_1d(m[key].Y):
        if str(ch.Name).strip().lower() == "vibration_1":
            return np.asarray(ch.Data, dtype=np.float64).ravel(), _fs_override(path) or PU_FS
    raise KeyError("no vibration_1 channel")


def external_cfg(ds: str) -> dict:
    """Config of an external dataset; stops if incomplete (never runs on guessed parameters)."""
    c = EXTERNAL_CONFIG[ds]
    missing = [k for k in ("file_regex", "label_map", "geometry") if not c[k]]
    if missing:
        raise SystemExit(f"dataset '{ds}' has no {missing} in EXTERNAL_CONFIG['{ds}'] (prepare_data.py). "
                         "Fill it from the real folder layout and the dataset documentation; do not guess.")
    return c


def _external_array(path: str, ds: str) -> np.ndarray:
    """Main array of an external file: variable signal_key, or the largest numeric array if not set."""
    c = EXTERNAL_CONFIG[ds]
    m = _loadmat(path)
    if c["signal_key"]:
        return np.asarray(m[c["signal_key"]], dtype=np.float64)
    arrs = [np.asarray(v) for k, v in m.items() if not k.startswith("__") and np.asarray(v).dtype.kind in "fiu"]
    if not arrs:
        raise KeyError("no numeric array in file")
    return max(arrs, key=lambda a: a.size).astype(np.float64)


def _column(a: np.ndarray, col: int, path: str) -> np.ndarray:
    if a.ndim != 2:
        raise ValueError(f"{path}: need a 2D array to take column {col}, got shape {a.shape}")
    if a.shape[0] < a.shape[1]:
        a = a.T
    return a[:, col]


def load_external(path: str, ds: str) -> Tuple[np.ndarray, float]:
    """External .mat: variable signal_key (or largest array); multi-channel arrays use column signal_col."""
    c = EXTERNAL_CONFIG[ds]
    a = _external_array(path, ds)
    if c.get("signal_col") is not None:
        x = _column(a, int(c["signal_col"]), path)
    elif a.ndim == 2 and min(a.shape) > 1:
        raise SystemExit(f"{path}: array {a.shape} has several channels, set 'signal_col' for '{ds}'")
    else:
        x = a.ravel()
    return np.ascontiguousarray(x), _fs_override(path) or float(c["fs"])


LOADERS = {"cwru": load_cwru, "mfpt": load_mfpt, "pu": load_pu,
           "ottawa": lambda p: load_external(p, "ottawa"), "hust": lambda p: load_external(p, "hust")}


def load_noise(path: str) -> Tuple[np.ndarray, float]:
    """Noise file: .wav reads Fs from header; .raw = 20 kHz; .mat (NOISEX-92) = variable fs if present, else 19 980 Hz."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".wav":
        fs, x = wavfile.read(path)
        x = x.astype(np.float64)
        return (x.mean(axis=1) if x.ndim > 1 else x), _fs_override(path) or float(fs)
    if ext == ".raw":
        return np.fromfile(path, dtype="<i2").astype(np.float64), _fs_override(path) or NOISE15_FS
    if ext == ".mat":
        m = _loadmat(path)
        fs = _fs_override(path)
        if fs is None:
            fs_key = next((k for k in m if k.lower() in ("fs", "sr", "sample_rate")), None)
            fs = float(np.asarray(m[fs_key]).ravel()[0]) if fs_key else NOISEX_FS
        data = [np.asarray(m[k]) for k in m if not k.startswith("__") and np.asarray(m[k]).size > 1]
        if not data:
            raise KeyError("no noise array")
        return max(data, key=lambda a: a.size).astype(np.float64).ravel(), fs
    raise ValueError(f"unsupported noise format {ext}")


@lru_cache(maxsize=8)
def load_noise_12k(path: str) -> np.ndarray:
    x, fs = load_noise(path)
    return resample_signal(x, fs)


# File scanning, labels, Record_ID / Group_ID
@dataclass(frozen=True)
class Record:
    path: str
    dataset: str      # cwru | mfpt | pu
    label: str
    file_id: str
    record_id: str
    group_id: str     # split block; images with the same group_id always stay together
    model: str = ""   # (external) bearing model for geometry, e.g. 6204


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.@-]+", "_", s)


def label_cwru(path: Path) -> Optional[str]:
    """CWRU NumPy '<rpm>_<class>_<size>_DE12': Normal/B/IR/OR@x. Keeps only 12 kHz drive-end faults (64 records):
    drops *_FE (fan-end faults) and DE48 (duplicate experiments). Original .mat: label from the folder name."""
    if path.suffix.lower() == ".npz":
        tokens = [t.lower() for t in re.split(r"[_\s]+", path.stem)]
        chan = re.search(r"(DE|FE|BA)(12|48)?$", path.stem, re.IGNORECASE)
        if chan and chan.group(1).upper() != "DE":
            return None
        if "normal" in tokens:
            return "normal"
        for t in tokens:
            lab = {"b": "ball", "ir": "inner"}.get(t) or ("outer" if re.fullmatch(r"or(@\d+)?", t) else None)
            if lab:
                return lab if (chan is None or chan.group(2) in (None, "12")) else None
    s = "/".join(path.parts[-3:]).lower()
    for pat, lab in ((r"normal|baseline", "normal"), (r"ball|(^|[^a-z])b0\d\d", "ball"),
                     (r"inner|(^|[^a-z])ir0\d\d", "inner"), (r"outer|(^|[^a-z])or0\d\d", "outer")):
        if re.search(pat, s):
            return lab
    return None


def ids_cwru(path: Path, label: str, group_mode: str) -> Tuple[str, str]:
    """'1730_B_14_DE12' -> Record_ID '1730_B_14', Group_ID 'B_14' (same bearing at every load).
    '1730_Normal'       -> Record_ID '1730_Normal', Group_ID '1730_Normal' (exception, see module docstring)."""
    stem = _safe(path.stem)
    record_id = re.sub(r"_(DE|FE|BA)(12|48)?$", "", stem, flags=re.IGNORECASE)
    if group_mode == "record" or label == "normal":
        return record_id, record_id
    m = re.match(r"^\d{4}_(.+)$", record_id)
    return record_id, (m.group(1) if m else record_id)


def label_mfpt(path: Path) -> Optional[str]:
    """MFPT: only folders '1 - ...' to '4 - ...' (20 files). baseline -> normal, Outer -> outer, Inner -> inner."""
    if not any(re.match(r"^[1-4]\s*-", part) for part in path.parts[-3:-1]):
        return None
    s = path.stem.lower()
    return "normal" if "baseline" in s else "outer" if "outerrace" in s else "inner" if "innerrace" in s else None


def label_pu(path: Path) -> Optional[str]:
    if path.name in PU_BAD_FILES:
        return None
    m = re.search(r"_(K[AIB]?\d{2,3})_\d+$", path.stem)
    if not m or m.group(1) in PU_EXCLUDED_BEARINGS:
        return None
    return PU_BEARINGS.get(m.group(1))


def scan_external(root: Path, ds: str) -> List[Record]:
    """Ottawa / HUST: label, bearing code (block) and model code from the file name via EXTERNAL_CONFIG."""
    c = external_cfg(ds)
    rx = re.compile(c["file_regex"])
    recs, skipped = [], 0
    for p in sorted(q for q in root.rglob("*") if q.suffix.lower() in c["exts"]):
        m = rx.search(p.stem)
        if not m:
            skipped += 1
            continue
        g = m.groupdict()
        lab = c["label_map"].get(g["label"])
        if c["keep_states"] is not None and "state" in g:
            if g["state"] not in c["keep_states"]:
                skipped += 1
                continue
            lab = c["keep_states"][g["state"]] or lab
        if lab not in CLASSES:
            skipped += 1
            continue
        model = g.get("model") or "*"
        if model not in c["geometry"] and "*" not in c["geometry"]:
            raise SystemExit(f"{ds}: no geometry for bearing '{model}' (EXTERNAL_CONFIG['{ds}']['geometry'])")
        bearing = _safe(f"{model}_{g['bearing']}" if g.get("model") else g["bearing"])
        recs.append(Record(str(p), ds, lab, _safe(p.stem), bearing, bearing, model))
    labs = defaultdict(set)
    for r in recs:
        labs[r.group_id].add(r.label)
    mixed = {b for b, s in labs.items() if len(s) > 1}
    if mixed:                                # same bearing has healthy and faulty files -> one block per class
        recs = [replace(r, record_id=f"{r.group_id}__{r.label}", group_id=f"{r.group_id}__{r.label}")
                if r.group_id in mixed else r for r in recs]
        log.info("%s: %d bearings have several classes -> block '<bearing>__<class>' (make_cv_folds keeps them in one fold)",
                 ds.upper(), len(mixed))
    log.info("%s: %d valid files, %d blocks, %d files skipped", ds.upper(), len(recs),
             len({r.group_id for r in recs}), skipped)
    return recs


def scan_dataset(root: Optional[str], dataset: str, cwru_group: str) -> List[Record]:
    if not root:
        return []
    root_p = Path(root)
    if dataset in EXTERNAL_CONFIG:
        return scan_external(root_p, dataset)
    exts = (".mat", ".npz") if dataset == "cwru" else (".mat",)
    recs, skipped = [], 0
    for p in sorted(q for q in root_p.rglob("*") if q.suffix.lower() in exts):
        lab = {"cwru": label_cwru, "mfpt": label_mfpt, "pu": label_pu}[dataset](p)
        if lab is None:
            skipped += 1
            continue
        file_id = _safe(p.stem)
        if dataset == "cwru":
            rid, gid = ids_cwru(p, lab, cwru_group)
        elif dataset == "pu":
            rid = gid = re.search(r"_(K[AI]?\d{2,3})_\d+$", p.stem).group(1)
        else:
            rid = gid = file_id
        recs.append(Record(str(p), dataset, lab, file_id, rid, gid))
    dup = [k for k, v in Counter((r.dataset, r.file_id) for r in recs).items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate file names in {dataset}: {dup[:5]} -> image names would collide.")
    log.info("%s: %d valid files, %d blocks, %d files skipped", dataset.upper(), len(recs),
             len({r.group_id for r in recs}), skipped)
    return recs


def clean_path(p: Optional[str]) -> Optional[str]:
    """Strip stray quotes/slashes ("C:\\abc\\" on Windows leaks a quote into the argument)."""
    return (p.strip().strip('"').strip("'").rstrip("\\/") or None) if p else None


def find_subdir(root: Optional[str], pattern: str, max_depth: int = 4) -> Optional[str]:
    if not root or not Path(root).is_dir():
        return None
    rx, root_p = re.compile(pattern, re.IGNORECASE), Path(root)
    hits = [d for d in root_p.rglob("*") if d.is_dir() and rx.search(d.name)
            and len(d.relative_to(root_p).parts) <= max_depth]
    return str(min(hits, key=lambda d: (len(d.parts), str(d)))) if hits else None


def find_noise_pool(noise_root: Optional[str]) -> Dict[str, List[str]]:
    """130-file pool: {'noisex92': [...], 'noise15': [...], 'nonspeech': [...]}, found by subfolder name."""
    pool = {}
    for name, pat in NOISE_SET_PATTERNS.items():
        d = find_subdir(noise_root, pat)
        pool[name] = sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in NOISE_SET_EXTS[name]) if d else []
        log.info("noise set %s -> %s (%d files)", name, d, len(pool[name]))
    return {k: v for k, v in pool.items() if v}


def choose_noise(noise_sets: Dict[str, List[str]], rng: np.random.Generator) -> Tuple[str, str]:
    """Pick a noise SET uniformly (1/3 each), then a file uniformly in it. Avoids a bias toward Nonspeech (100 files)."""
    names = sorted(noise_sets)
    name = names[int(rng.integers(len(names)))]
    files = noise_sets[name]
    return name, files[int(rng.integers(len(files)))]


def find_factory_files(noise_root: Optional[str], explicit: Sequence[str]) -> List[str]:
    """Factory noise files: given by --factory-files, or every file named *factory* in noise_root."""
    if explicit:
        files = [clean_path(f) for f in explicit]
    elif noise_root and Path(noise_root).is_dir():
        files = sorted(str(p) for p in Path(noise_root).rglob("*")
                       if p.suffix.lower() in (".mat", ".wav", ".raw") and re.search(FACTORY_PATTERN, p.stem, re.I))
    else:
        files = []
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"factory noise files not found: {missing}")
    return files


# Split blocks into train / val / test and freeze them in folds.csv
FOLD_FIELDS = ["dataset", "label", "group_id", "split", "n_files", "record_ids"]


def assign_folds(records: Sequence[Record], val_frac: float, test_frac: float, seed: int,
                 pin_test: Sequence[str] = (), pin_val: Sequence[str] = ()) -> Dict[Tuple[str, str], str]:
    """Split by BLOCK, stratified by (dataset, class) so every class of every dataset is in all 3 sets when possible.

    For n blocks of one (dataset, class): n_test = max(1, round(n*test_frac)), n_val = max(1, round(n*val_frac)),
    the rest go to train. Needs n >= 3; otherwise the whole class goes to train with a warning.
    pin_test / pin_val: force some blocks (e.g. 'cwru:B_14') so the report can explain the choice.
    """
    by_cls: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for r in records:
        if r.group_id not in by_cls[(r.dataset, r.label)]:
            by_cls[(r.dataset, r.label)].append(r.group_id)
    pins = {**{tuple(p.split(":", 1)): "val" for p in pin_val}, **{tuple(p.split(":", 1)): "test" for p in pin_test}}
    out: Dict[Tuple[str, str], str] = {}
    for (ds, lab), groups in sorted(by_cls.items()):
        groups = sorted(groups)
        n = len(groups)
        if n < 3:
            log.warning("%s/%s has only %d blocks -> all in train (test/val have no %s class here)", ds, lab, n, ds)
            out.update({(ds, g): "train" for g in groups})
            continue
        n_test, n_val = max(1, round(n * test_frac)), max(1, round(n * val_frac))
        if n_test + n_val >= n:
            n_test, n_val = 1, 1
        rng = np.random.default_rng([seed, zlib.crc32(f"{ds}/{lab}".encode())])
        pinned = {g: pins[(ds, g)] for g in groups if (ds, g) in pins}
        free = [groups[i] for i in rng.permutation(n) if groups[i] not in pinned]
        need_test = n_test - sum(v == "test" for v in pinned.values())
        need_val = n_val - sum(v == "val" for v in pinned.values())
        for g, sp in pinned.items():
            out[(ds, g)] = sp
        for g in free:
            if need_test > 0:
                out[(ds, g)], need_test = "test", need_test - 1
            elif need_val > 0:
                out[(ds, g)], need_val = "val", need_val - 1
            else:
                out[(ds, g)] = "train"
    return out


def write_folds(path: Path, records: Sequence[Record], assign: Dict[Tuple[str, str], str]) -> None:
    rows: Dict[Tuple[str, str], dict] = {}
    for r in records:
        row = rows.setdefault((r.dataset, r.group_id), {"dataset": r.dataset, "label": r.label, "group_id": r.group_id,
                                                         "split": assign[(r.dataset, r.group_id)],
                                                         "n_files": 0, "record_ids": set()})
        row["n_files"] += 1
        row["record_ids"].add(r.record_id)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FOLD_FIELDS)
        w.writeheader()
        for k in sorted(rows):
            w.writerow({**rows[k], "record_ids": "|".join(sorted(rows[k]["record_ids"]))})


def read_folds(path: Path) -> Dict[Tuple[str, str], str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["group_id"]): r["split"] for r in csv.DictReader(f)}


def check_folds(records: Sequence[Record], assign: Dict[Tuple[str, str], str]) -> None:
    """Hard checks: every block in exactly one set; every Record_ID in exactly one block."""
    missing = sorted({(r.dataset, r.group_id) for r in records} - set(assign))
    if missing:
        raise SystemExit(f"folds.csv is frozen but new blocks are missing from it: {missing[:5]}. "
                         "The input data changed; rerun with --resplit into a NEW folder.")
    rid_groups: Dict[Tuple[str, str], set] = defaultdict(set)
    for r in records:
        rid_groups[(r.dataset, r.record_id)].add(r.group_id)
    bad = {k: v for k, v in rid_groups.items() if len(v) > 1}
    if bad:
        raise AssertionError(f"Record_ID in several blocks: {list(bad.items())[:3]}")


def summarize_folds(records: Sequence[Record], assign: Dict[Tuple[str, str], str]) -> str:
    cnt: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    seen = set()
    for r in records:
        if (r.dataset, r.group_id) not in seen:
            seen.add((r.dataset, r.group_id))
            cnt[(r.dataset, r.label)][assign[(r.dataset, r.group_id)]] += 1
    lines = [f"{'set':<5} {'class':<7} {'train':>5} {'val':>5} {'test':>5}   (number of bearing/record BLOCKS)"]
    for (ds, lab), c in sorted(cnt.items()):
        lines.append(f"{ds:<5} {lab:<7} {c['train']:>5} {c['val']:>5} {c['test']:>5}")
    return "\n".join(lines)


# Worker: 1 task = (1 file, 1 SNR, 1 store)
MANIFEST_FIELDS = ["path", "dataset", "label", "record_id", "group_id", "file_id", "split",
                   "snr", "noise", "win"]


@dataclass
class Task:
    record: Record
    split: str                         # train | val | test
    store: str                         # train_val | test
    snr_db: Optional[float]
    out_dir: str
    test_noise: Dict[str, List[str]] = field(default_factory=dict)
    seed: int = 42
    max_windows: int = 0
    fs_override: Dict[str, int] = field(default_factory=dict)   # Windows uses 'spawn', pass explicitly
    image_mode: str = "jet"            # v3: jet | phys3
    calib: Optional[dict] = None
    order_revs: int = 0


def snr_tag(snr_db: Optional[float]) -> str:
    return "clean" if snr_db is None else f"snr_{snr_db:+g}dB".replace("+", "p").replace("-", "m")


def _marker(task: Task) -> Path:
    """Done-marker of a task (holds its image list); reruns skip it, so an interrupted run can resume."""
    return (Path(task.out_dir) / task.store / "_tasks" / snr_tag(task.snr_db) / task.record.dataset
            / f"{task.record.file_id}.json")


def load_and_mix(rec: Record, store: str, snr_db: Optional[float], test_noise: Dict[str, List[str]],
                 seed: int) -> Tuple[np.ndarray, str]:
    """(1) read + resample 12 kHz, (2) add 1D noise. Shared by image and feature building so both branches
    see exactly the same noisy signal (seeded by (seed, file, SNR, store), reruns are identical)."""
    tag = snr_tag(snr_db)
    rng = np.random.default_rng([seed, zlib.crc32(rec.path.encode()), zlib.crc32(tag.encode()),
                                 zlib.crc32(store.encode())])
    x, fs = LOADERS[rec.dataset](rec.path)
    x = resample_signal(x[np.isfinite(x)], fs)
    if snr_db is None:
        return x, "none"
    if store == "train_val":
        return mix_noise_1d(x, white_noise(x.size, rng), snr_db, rng), "white"
    set_name, nf = choose_noise(test_noise, rng)
    return mix_noise_1d(x, load_noise_12k(nf), snr_db, rng), f"{set_name}/{Path(nf).stem}"


def process_task(task: Task) -> dict:
    rec, tag = task.record, snr_tag(task.snr_db)
    res = {"path": rec.path, "store": task.store, "snr": tag, "status": "ok", "error": "", "rows": []}
    marker = _marker(task)
    if marker.is_file():
        try:                                   # half-written marker (e.g. disk full) -> redo the task
            rows = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(rows, list) and rows:
                res["rows"], res["status"] = rows, "cached"
                return res
        except (ValueError, OSError):
            pass
    try:
        FS_OVERRIDE.update(task.fs_override)
        x, noise_name = load_and_mix(rec, task.store, task.snr_db, task.test_noise, task.seed)   # (1)(2)
        if task.order_revs > 0:
            x, _ = order_resample(x, shaft_hz(rec), task.order_revs)
        windows = windowing_and_normalize(x)
        if len(windows) == 0:
            raise ValueError(f"signal too short ({x.size} samples < {WINDOW_SIZE})")
        idx = np.arange(len(windows))
        if task.max_windows and len(idx) > task.max_windows:
            idx = np.unique(np.linspace(0, len(idx) - 1, task.max_windows).round().astype(int))
        rel_dir = Path(tag) / rec.dataset / rec.label
        dst = Path(task.out_dir) / task.store / rel_dir
        dst.mkdir(parents=True, exist_ok=True)
        for i in idx:
            name = f"{rec.file_id}_w{i:05d}.png"
            img = phys3_image(windows[i], task.calib) if task.image_mode == "phys3" \
                else scalogram_to_image(apply_cwt(windows[i]))
            img.save(dst / name, optimize=False)
            res["rows"].append({"path": (rel_dir / name).as_posix(), "dataset": rec.dataset, "label": rec.label,
                                "record_id": rec.record_id, "group_id": rec.group_id, "file_id": rec.file_id,
                                "split": task.split, "snr": tag, "noise": noise_name, "win": int(i)})
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(res["rows"]), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 - one bad file must not kill the pool
        res["status"], res["error"] = "error", f"{type(e).__name__}: {e}"
    return res


def run_store(tasks: List[Task], workers: int, out_dir: Path, store: str) -> List[dict]:
    """Run every task of ONE store and write its manifest."""
    rows, errors, t0 = [], [], time.time()
    log.info("[%s] %d task, %d worker", store, len(tasks), workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(process_task, t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:  # worker died (e.g. out of RAM)
                r = {"status": "error", "error": f"Worker crash: {e}", "rows": [], "path": "?", "snr": "?"}
            rows += r["rows"]
            if r["status"] == "error":
                errors.append(r)
                log.warning("error %s (%s): %s", r["path"], r["snr"], r["error"])
            if k % 100 == 0 or k == len(futs):
                log.info("[%s] %d/%d tasks, %d images, %.0fs", store, k, len(futs), len(rows), time.time() - t0)
    rows.sort(key=lambda r: r["path"])
    with open(out_dir / store / f"manifest_{store}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    log.info("[%s] done: %d images, %d failed tasks -> %s", store, len(rows), len(errors),
             out_dir / store / f"manifest_{store}.csv")
    return errors


def calibrate_phys3(records: Sequence[Record], assign: Dict[Tuple[str, str], str], train_snr: List[Optional[float]],
                    seed: int, out: Path, order_revs: int = 0, n_files: int = 80, per_file: int = 5) -> dict:
    """FIXED clip range for phys3 R, G: 1% and 99.5% percentiles over a window sample of the TRAIN set (clean +
    white noise). Saved to phys3_calib.json and frozen like folds.csv (reruns reuse it)."""
    path = out / "phys3_calib.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    tr = [r for r in records if assign[(r.dataset, r.group_id)] == "train"]
    rng = np.random.default_rng(seed)
    rs, gs = [], []
    for k in rng.permutation(len(tr))[:n_files]:
        rec = tr[int(k)]
        snr = train_snr[int(rng.integers(len(train_snr)))]
        x, _ = load_and_mix(rec, "train_val", snr, {}, seed)
        if order_revs > 0:
            x, _ = order_resample(x, shaft_hz(rec), order_revs)
        w = windowing_and_normalize(x)
        for i in rng.permutation(len(w))[:per_file]:
            r, g = phys3_planes(w[int(i)])
            rs.append(rng.choice(r.ravel(), 4000))
            gs.append(rng.choice(g.ravel(), 4000))
    if not rs:
        raise SystemExit("no train windows to calibrate the phys3 scale")
    rs, gs = np.concatenate(rs), np.concatenate(gs)
    calib = {"r": [float(np.percentile(rs, 1)), float(np.percentile(rs, 99.5))],
             "g": [float(np.percentile(gs, 1)), float(np.percentile(gs, 99.5))],
             "n_samples": int(rs.size), "order_revs": order_revs}
    path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    log.info("phys3: fixed scale R %s, G %s -> %s", calib["r"], calib["g"], path)
    return calib


def assign_cv(records: Sequence[Record], holdout: Sequence[str]) -> Dict[Tuple[str, str], str]:
    """--split-mode cv: every block goes to 'train' (train_val store, white noise; folds come from make_cv_folds.py),
    holdout datasets go to 'test' (test store, environmental noise, scored once)."""
    return {(r.dataset, r.group_id): ("test" if r.dataset in holdout else "train") for r in records}


def run_pipeline(records: List[Record], out_dir: str, train_snr: List[Optional[float]],
                 test_snr: List[Optional[float]], test_noise: Dict[str, List[str]], workers: int, seed: int,
                 val_frac: float, test_frac: float, resplit: bool, max_windows: int,
                 cap_datasets: Sequence[str] = ("pu",),
                 pin_test: Sequence[str] = (), pin_val: Sequence[str] = (), split_mode: str = "v2",
                 holdout: Sequence[str] = (), image_mode: str = "jet", order_revs: int = 0) -> Dict[str, List[dict]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds_path = out / "folds.csv"

    if folds_path.is_file() and not resplit:
        assign = read_folds(folds_path)
        log.info("reusing FROZEN folds.csv: %s", folds_path)
    else:
        if folds_path.is_file():
            log.warning("--resplit: OVERWRITING folds.csv. Old results in this folder are no longer comparable.")
        assign = assign_cv(records, holdout) if split_mode == "cv" else \
            assign_folds(records, val_frac, test_frac, seed, pin_test, pin_val)
        write_folds(folds_path, records, assign)
    check_folds(records, assign)
    log.info("block split:\n%s", summarize_folds(records, assign))

    if any(s is not None for s in test_snr) and not test_noise:
        raise SystemExit("test SNR levels are set but no noise files were found (check --noise-root).")
    log.info("TEST noise: %s", {k: len(v) for k, v in test_noise.items()})

    calib = calibrate_phys3(records, assign, train_snr, seed, out, order_revs) if image_mode == "phys3" else None

    tasks: Dict[str, List[Task]] = {s: [] for s in STORES}
    for r in records:
        split = assign[(r.dataset, r.group_id)]
        store = "test" if split == "test" else "train_val"
        for snr in (test_snr if store == "test" else train_snr):
            cap = max_windows if r.dataset in cap_datasets else 0
            tasks[store].append(Task(r, split, store, snr, out_dir, test_noise, seed, cap,
                                     dict(FS_OVERRIDE), image_mode, calib, order_revs))
    errors = {}
    for store in STORES:
        (out / store).mkdir(exist_ok=True)
        if tasks[store]:
            errors[store] = run_store(tasks[store], workers, out, store)
        else:
            errors[store] = []
            log.info("[%s] no records -> skipping this store", store)
    (out / "prepare_info.json").write_text(json.dumps({
        "fs": TARGET_FS, "window": WINDOW_SIZE, "hop": HOP_SIZE, "wavelet": WAVELET, "n_scales": N_SCALES,
        "f_min": F_MIN, "f_max": F_MAX, "colormap": COLORMAP, "img_size": IMG_SIZE, "classes": CLASSES,
        "train_val_snr": [snr_tag(s) for s in train_snr], "train_val_noise": "white_gaussian",
        "test_snr": [snr_tag(s) for s in test_snr], "test_noise": {k: [Path(f).name for f in v] for k, v in test_noise.items()},
        "image_mode": image_mode, "order_revs": order_revs, "split_mode": split_mode, "holdout": list(holdout),
        "seed": seed, "max_windows_per_file": max_windows, "max_windows_datasets": list(cap_datasets), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return errors

# Physics branch: envelope spectrum normalised by fault frequencies (BPFO / BPFI / BSF)
# Geometry and shaft speed from each dataset's documentation:
#   CWRU : SKF 6205-2RS JEM (drive end): 9 balls, d = 0.3126 in, D = 1.537 in, contact angle 0.
#          shaft speed = rpm in the file name (1730/1750/1772/1797).
#   PU   : FAG 6203: 8 balls, d = 6.75 mm, D = 28.55 mm. N15_* = 1500 rpm, N09_* = 900 rpm.
#   MFPT : 8 rollers, d = 0.235 in, D = 1.245 in. Shaft 25 Hz.
BEARING_GEOMETRY = {          # (n rollers, roller diameter d, pitch diameter D), same units
    "cwru": (9, 0.3126, 1.537),
    "pu": (8, 6.75, 28.55),
    "mfpt": (8, 0.235, 1.245),
}
ENV_BAND = (1000.0, 5000.0)   # Hz band-pass before the envelope (impact resonance, < 6 kHz Nyquist)
ENV_CONTEXT = 8192            # ~0.68 s envelope segment centred on the image window
                              # -> 1.46 Hz resolution (a 2048 window only gives 5.9 Hz, too coarse for BPFO ~46-105 Hz)
ENV_TOL = 0.03                # slip and speed error
PHYS_NAMES = [f"{k}_h{h}" for k in ("bpfo", "bpfi", "bsf2") for h in (1, 2, 3)] + \
    ["bpfi_sb_minus", "bpfi_sb_plus", "fr_h1", "fr_h2", "kurt", "crest", "env_kurt"]

# v2 features (2026-11-07): separate tolerance per frequency family.
#  BPFO / BPFI / fr and sidebands: +-1.5%. With PU 6203 geometry BPFI + fr = 5.946 fr and
#  2 BPFO = 6.109 fr are only 2.7% apart, so 3% windows would overlap.
#  Ball family (BSF, 2BSF, 2BSF +- FTF): +-4.5%, balls roll and slip.
#  A half-window is never narrower than one spectral line (900 rpm).
# Note: for CWRU 6205, 2BSF - FTF = 4.316 fr is close to BPFI - fr = 4.415 fr (2.2%), so these may overlap.
TOL_RACE, TOL_BALL = 0.015, 0.045
PHYS_SPEC_V2 = (
    [(f"bpfo_h{h}", (lambda o, fr, h=h: h * o["bpfo"] * fr), TOL_RACE) for h in (1, 2, 3)]
    + [(f"bpfi_h{h}", (lambda o, fr, h=h: h * o["bpfi"] * fr), TOL_RACE) for h in (1, 2, 3)]
    + [("bsf1", lambda o, fr: o["bsf2"] / 2 * fr, TOL_BALL)]
    + [(f"bsf2_h{h}", (lambda o, fr, h=h: h * o["bsf2"] * fr), TOL_BALL) for h in (1, 2, 3)]
    + [("bpfi_sb_minus", lambda o, fr: (o["bpfi"] - 1) * fr, TOL_RACE),
       ("bpfi_sb_plus", lambda o, fr: (o["bpfi"] + 1) * fr, TOL_RACE),
       ("bpfo_sb_minus", lambda o, fr: (o["bpfo"] - 1) * fr, TOL_RACE),
       ("bpfo_sb_plus", lambda o, fr: (o["bpfo"] + 1) * fr, TOL_RACE),
       ("bsf2_ftf_minus", lambda o, fr: (o["bsf2"] - o["ftf"]) * fr, TOL_BALL),
       ("bsf2_ftf_plus", lambda o, fr: (o["bsf2"] + o["ftf"]) * fr, TOL_BALL),
       ("fr_h1", lambda o, fr: fr, TOL_RACE),
       ("fr_h2", lambda o, fr: 2 * fr, TOL_RACE)])
PHYS_NAMES_V2 = [n for n, _, _ in PHYS_SPEC_V2] + ["kurt", "crest", "env_kurt"]


# v3 features (2026-11-10): envelope spectrum in several bands + one band picked by spectral kurtosis.
#  A fixed 1-5 kHz band may miss the resonance of real fatigue damage (PU KA15/KA22/KA30) or of unusual
#  fault sizes (CWRU IR_28). The SK band can be pulled by impulsive noise at low SNR, so its SK is kept too.
ENV_BANDS_V3 = {"lo": (300.0, 1500.0), "mid": (1500.0, 3500.0), "hi": (3500.0, 5500.0)}
SK_WAVELET = "cmor1.5-1.0"          # complex Morlet: |coef| is the band envelope (real 'morl' is not)
SK_FMIN = 300.0                     # skip shaft harmonics
SK_TOP_ROWS = 16
PHYS_SPEC_V3 = (
    [(f"bpfo_h{h}", (lambda o, fr, h=h: h * o["bpfo"] * fr), TOL_RACE) for h in (1, 2, 3)]
    + [(f"bpfi_h{h}", (lambda o, fr, h=h: h * o["bpfi"] * fr), TOL_RACE) for h in (1, 2, 3)]
    + [(f"bsf2_h{h}", (lambda o, fr, h=h: h * o["bsf2"] * fr), TOL_BALL) for h in (1, 2)]
    + [("bpfi_sb_minus", lambda o, fr: (o["bpfi"] - 1) * fr, TOL_RACE),
       ("bpfi_sb_plus", lambda o, fr: (o["bpfi"] + 1) * fr, TOL_RACE),
       ("fr_h1", lambda o, fr: fr, TOL_RACE)])
PHYS_NAMES_V3 = (
    [f"{b}_{n}" for b in (*ENV_BANDS_V3, "sk") for n in [k for k, _, _ in PHYS_SPEC_V3] + ["env_entropy", "env_kurt"]]
    + ["sk_value", "sk_fc_log2", "kurt", "crest", "spec_entropy", "sk_bpfo_bpfi_ratio"])


def phys_names(feature_set: str) -> List[str]:
    return {"v2": PHYS_NAMES_V2, "v3": PHYS_NAMES_V3}.get(feature_set, PHYS_NAMES)


@lru_cache(maxsize=4)
def _band_filter(lo: float, hi: float):
    from scipy.signal import butter
    return butter(4, [lo, hi], btype="bandpass", fs=TARGET_FS, output="sos")


@lru_cache(maxsize=1)
def _sk_rows() -> Tuple[np.ndarray, np.ndarray]:
    """Frequencies (Hz) and scales of the complex CWT rows used for band picking (same 128-row log grid, >= 300 Hz)."""
    f = cwt_frequencies()
    f = f[f >= SK_FMIN]
    return f, pywt.frequency2scale(SK_WAVELET, f / TARGET_FS)


def _env_peak_features(env: np.ndarray, masks: List[np.ndarray], base_band: np.ndarray, hann: np.ndarray,
                       ent_band: np.ndarray) -> List[float]:
    """From one envelope: log(peak / floor) at the fault frequencies + envelope spectral entropy (0..1) + envelope kurtosis."""
    from scipy.stats import kurtosis
    spec = np.abs(np.fft.rfft((env - env.mean()) * hann))
    base = np.median(spec[base_band]) + 1e-12
    vals = [float(np.log(spec[m].max() / base)) if m.any() else 0.0 for m in masks]
    q = spec[ent_band] ** 2
    q = q / (q.sum() + 1e-20)
    ent = float(-(q * np.log(q + 1e-20)).sum() / np.log(q.size))
    return vals + [ent, float(kurtosis(env))]


def physics_features_v3(x: np.ndarray, win_idx: Sequence[int], fr: float, orders: Dict[str, float],
                        time_scale: float = 1.0) -> np.ndarray:
    """(len(win_idx), 58). Per window: an 8192-sample segment (~0.68 s) centred on the image window.
    - 3 fixed bands (lo/mid/hi): 4th-order Butterworth -> Hilbert -> envelope spectrum -> 11 fault peaks + entropy
      + envelope kurtosis.
    - 'sk' band: complex Morlet CWT of the whole record (once); on the 8192 segment, spectral kurtosis per row
      SK = E|c|^4 / (E|c|^2)^2 - 2, the 16 most impulsive rows are pooled as the envelope -> same 13 features; plus
      the mean SK of those rows (reliability) and log2 of their centre frequency.
    - Global (2048 window): kurtosis, crest, power spectral entropy; log BPFO/BPFI ratio of the sk band."""
    from scipy.signal import hilbert, sosfiltfilt
    from scipy.stats import kurtosis
    freqs = np.fft.rfftfreq(ENV_CONTEXT, 1.0 / TARGET_FS)
    df = freqs[1] - freqs[0]
    base_band = (freqs >= 10) & (freqs <= 500)
    ent_band = (freqs >= 5) & (freqs <= 1000)
    hann = np.hanning(ENV_CONTEXT)
    masks = []
    for _, fn, tol in PHYS_SPEC_V3:
        f0 = fn(orders, fr)
        half = max(f0 * tol, df)
        masks.append((freqs >= f0 - half) & (freqs <= f0 + half))
    # complex CWT of the whole record in scale chunks to limit RAM; keep |c| as float32
    sk_f, sk_s = _sk_rows()
    xn = (x - x.mean()) / (x.std() + 1e-12)
    absc = np.empty((sk_s.size, x.size), dtype=np.float32)
    for k in range(0, sk_s.size, 16):
        c, _ = pywt.cwt(xn, sk_s[k:k + 16], SK_WAVELET, sampling_period=1.0 / TARGET_FS, method="fft")
        absc[k:k + 16] = np.abs(c)
    n_band = len(PHYS_SPEC_V3) + 2
    out = np.zeros((len(win_idx), 4 * n_band + 6), dtype=np.float32)
    for row, i in enumerate(win_idx):
        c = int(round((i * HOP_SIZE + WINDOW_SIZE // 2) * time_scale))
        lo = max(0, min(c - ENV_CONTEXT // 2, x.size - ENV_CONTEXT))
        seg = x[lo:lo + ENV_CONTEXT]
        seg = (seg - seg.mean()) / (seg.std() + 1e-12)
        pad = ENV_CONTEXT - seg.size
        if pad > 0:
            seg = np.pad(seg, (0, pad))
        feats: List[float] = []
        for blo, bhi in ENV_BANDS_V3.values():
            env = np.abs(hilbert(sosfiltfilt(_band_filter(blo, bhi), seg)))
            feats += _env_peak_features(env, masks, base_band, hann, ent_band)
        a = absc[:, lo:lo + ENV_CONTEXT].astype(np.float64)
        if pad > 0:
            a = np.pad(a, ((0, 0), (0, pad)))
        p2 = (a ** 2).mean(1) + 1e-20
        sk = (a ** 4).mean(1) / p2 ** 2 - 2.0
        top = np.argsort(sk)[-SK_TOP_ROWS:]
        env = a[top].mean(0)
        sk_feats = _env_peak_features(env, masks, base_band, hann, ent_band)
        feats += sk_feats
        w0 = max(0, min(c - WINDOW_SIZE // 2, x.size - WINDOW_SIZE))
        w = x[w0:w0 + WINDOW_SIZE]
        w = (w - w.mean()) / (w.std() + 1e-12)
        ps = np.abs(np.fft.rfft(w * np.hanning(w.size))) ** 2
        ps = ps / (ps.sum() + 1e-20)
        spec_ent = float(-(ps * np.log(ps + 1e-20)).sum() / np.log(ps.size))
        feats += [float(sk[top].mean()), float(np.log2(np.exp(np.log(sk_f[top]).mean()))),
                  float(kurtosis(w)), float(np.abs(w).max()), spec_ent, sk_feats[0] - sk_feats[3]]
        out[row] = feats
    return out


def fault_orders(dataset: str, model: str = "") -> Dict[str, float]:
    """Multiples of shaft frequency: BPFO = n/2 (1 - d/D), BPFI = n/2 (1 + d/D), 2*BSF = D/d (1 - (d/D)^2)
    (contact angle 0). 2*BSF because a ball defect hits both races once per spin."""
    if dataset in BEARING_GEOMETRY:
        n, d, D = BEARING_GEOMETRY[dataset]
    else:
        geo = external_cfg(dataset)["geometry"]
        n, d, D = geo.get(model) or geo["*"]
    r = d / D
    return {"bpfo": n / 2 * (1 - r), "bpfi": n / 2 * (1 + r), "bsf2": (D / d) * (1 - r * r),
            "ftf": 0.5 * (1 - r)}   # cage frequency (contact angle 0)


OUT_DIR_ALLOWED = {"train_val", "test", "folds.csv", "phys3_calib.json", "prepare_info.json"}


MAX_CLUSTER_BYTES = 64 * 1024


def cluster_bytes(path: Path) -> int:
    """Cluster size of the drive holding `path`; 0 if unknown. Large exFAT drives often use 128 KB - 1 MB clusters,
    and every small file takes a whole cluster, so the image store grows tens of times."""
    try:
        if os.name == "nt":
            import ctypes
            spc, bps, a, b = (ctypes.c_ulong() for _ in range(4))
            root = os.path.splitdrive(str(Path(path).resolve()))[0] + "\\"
            ok = ctypes.windll.kernel32.GetDiskFreeSpaceW(ctypes.c_wchar_p(root), ctypes.byref(spc), ctypes.byref(bps),
                                                          ctypes.byref(a), ctypes.byref(b))
            return int(spc.value * bps.value) if ok else 0
        return int(os.statvfs(path).f_frsize)
    except Exception:  # noqa: BLE001
        return 0


def check_out_dir(out_dir: str, min_free_gb: float) -> None:
    """Checks BEFORE building images: (1) --out-dir is empty or holds only this script's store (resume after an
    interruption), so it never writes into a folder with other data; (2) the drive has enough space.
    The script only writes <out>/train_val/, <out>/test/, folds.csv, phys3_calib.json, prepare_info.json."""
    import shutil
    out = Path(out_dir)
    if out.exists():
        extra = sorted(q.name for q in out.iterdir() if q.name not in OUT_DIR_ALLOWED)
        if extra:
            raise SystemExit(f"--out-dir {out} holds {len(extra)} entries that are not part of an image store, e.g. {extra[:5]}. "
                             "Use a NEW, EMPTY folder (e.g. E:\\cwt_v3).")
    probe = out
    while not probe.exists():
        probe = probe.parent
    cluster = cluster_bytes(probe)
    if cluster and cluster > MAX_CLUSTER_BYTES:
        raise SystemExit(
            f"the drive holding {out} uses {cluster // 1024} KB clusters. Each PNG is only ~65 KB but TAKES "
            f"a whole cluster -> ~380,000 files need ~{380_000 * cluster / 1024 ** 3:.0f} GB instead of ~25 GB. Put "
            "--out-dir on a normal NTFS drive (4 KB clusters, e.g. C:) and rerun.")
    free = shutil.disk_usage(probe).free / 1024 ** 3
    log.info("--out-dir %s: %.1f GB free (minimum %.0f GB)", out, free, min_free_gb)
    if free < min_free_gb:
        raise SystemExit(f"the drive holding {out} has only {free:.1f} GB < {min_free_gb:.0f} GB free. Free some space and rerun "
                         "(or lower --min-free-gb if only finishing the missing part).")


SHAFT_HZ_RANGE = (5.0, 100.0)   # 300-6000 rpm; outside this it is almost surely a wrong variable/unit


def check_external_shaft(records: Sequence["Record"]) -> None:
    """Stop at once if an external dataset's shaft speed is implausible (e.g. 'fs' is really the 51200 sampling
    rate, not the shaft frequency): every physics feature depends on it and would be silently wrong."""
    for ds in sorted({r.dataset for r in records if r.dataset in EXTERNAL_CONFIG}):
        vals = {}
        for r in records:
            if r.dataset == ds:
                vals[r.file_id] = shaft_hz(r)
        bad = {k: v for k, v in vals.items() if not SHAFT_HZ_RANGE[0] <= v <= SHAFT_HZ_RANGE[1]}
        v = np.array(list(vals.values()))
        log.info("%s: shaft frequency of %d files: min %.2f, median %.2f, max %.2f Hz", ds.upper(), len(v),
                 v.min(), float(np.median(v)), v.max())
        if bad:
            ex = ", ".join(f"{k} = {x:g}" for k, x in list(bad.items())[:5])
            raise SystemExit(f"{ds}: {len(bad)}/{len(vals)} files have a shaft frequency outside {SHAFT_HZ_RANGE} Hz ({ex}). "
                             f"Check shaft_key / speed_col / shaft_hz in external_datasets.json; stopping.")


def shaft_hz(rec: "Record") -> float:
    """Shaft frequency (Hz) of a record, from the file name / dataset documentation."""
    if rec.dataset == "cwru":
        m = re.match(r"^(\d{4})_", rec.record_id)
        if not m:
            raise ValueError(f"cannot read CWRU rpm from {rec.record_id}")
        return int(m.group(1)) / 60.0
    if rec.dataset == "pu":
        m = re.match(r"^N(\d{2})_", rec.file_id)
        if not m:
            raise ValueError(f"cannot read PU speed from {rec.file_id}")
        return {"15": 1500, "09": 900}[m.group(1)] / 60.0
    if rec.dataset in EXTERNAL_CONFIG:
        c = external_cfg(rec.dataset)
        if c["shaft_hz"]:
            return float(c["shaft_hz"])
        if c.get("shaft_key"):
            m = _loadmat(rec.path)
            if c["shaft_key"] not in m:
                raise ValueError(f"{rec.path}: no variable '{c['shaft_key']}' (shaft_key)")
            return float(np.nanmean(np.asarray(m[c["shaft_key"]], dtype=np.float64)))
        if c.get("speed_col") is not None:
            v = _column(_external_array(rec.path, rec.dataset), int(c["speed_col"]), rec.path)
            v = v[np.isfinite(v) & (v > 0)]
            if not v.size:
                raise ValueError(f"{rec.path}: speed column {c['speed_col']} has no value > 0")
            return float(v.mean()) / 60.0
        m = _loadmat(rec.path)
        for k in ("shaft_hz", "rpm", "RPM", "speed"):
            if k in m:
                v = float(np.nanmean(np.asarray(m[k], dtype=np.float64)))
                return v if k == "shaft_hz" else v / 60.0
        raise ValueError(f"{rec.path}: no shaft speed in the file and shaft_hz is not set")
    return 25.0


@lru_cache(maxsize=1)
def _env_filter():
    from scipy.signal import butter
    return butter(4, [ENV_BAND[0], ENV_BAND[1]], btype="bandpass", fs=TARGET_FS, output="sos")


def physics_features(x: np.ndarray, win_idx: Sequence[int], fr: float, orders: Dict[str, float],
                     feature_set: str = "v1", time_scale: float = 1.0) -> np.ndarray:
    """(len(win_idx), 17) features per image window:
    - Envelope spectrum amplitude at h*BPFO, h*BPFI, h*2BSF (h = 1..3), BPFI +- fr sidebands (inner-race faults are
      modulated by shaft rotation through the load zone), fr and 2fr. Max within +-3%, divided by the floor (median
      of 10-500 Hz), log -> independent of absolute amplitude / sensor gain.
    - Time statistics of the 2048-sample window: kurtosis, crest factor, envelope kurtosis.
    Normalised by each bearing's own fault frequencies, so the same fault on a different bearing/speed gives
    similar features, which should transfer to unseen bearings better than CWT images alone."""
    if feature_set == "v3":
        return physics_features_v3(x, win_idx, fr, orders, time_scale)
    from scipy.signal import hilbert, sosfiltfilt
    from scipy.stats import kurtosis
    sos = _env_filter()
    freqs = np.fft.rfftfreq(ENV_CONTEXT, 1.0 / TARGET_FS)
    base_band = (freqs >= 10) & (freqs <= 500)
    hann = np.hanning(ENV_CONTEXT)
    df = freqs[1] - freqs[0]
    if feature_set == "v2":
        bands = [(fn(orders, fr), tol) for _, fn, tol in PHYS_SPEC_V2]
    else:
        targets = [h * orders[k] * fr for k in ("bpfo", "bpfi", "bsf2") for h in (1, 2, 3)]
        targets += [orders["bpfi"] * fr - fr, orders["bpfi"] * fr + fr, fr, 2 * fr]
        bands = [(f, ENV_TOL) for f in targets]
    masks = []
    for f, tol in bands:
        half = f * tol if feature_set == "v1" else max(f * tol, df)   # at least 1 spectral line per side
        masks.append((freqs >= f - half) & (freqs <= f + half))
    out = np.zeros((len(win_idx), len(bands) + 3), dtype=np.float32)
    for row, i in enumerate(win_idx):
        c = int(round((i * HOP_SIZE + WINDOW_SIZE // 2) * time_scale))   # != 1 with order tracking
        lo = max(0, min(c - ENV_CONTEXT // 2, x.size - ENV_CONTEXT))
        seg = x[lo:lo + ENV_CONTEXT]
        seg = (seg - seg.mean()) / (seg.std() + 1e-12)
        if seg.size < ENV_CONTEXT:                              # file too short: zero pad
            seg = np.pad(seg, (0, ENV_CONTEXT - seg.size))
        env = np.abs(hilbert(sosfiltfilt(sos, seg)))
        spec = np.abs(np.fft.rfft((env - env.mean()) * hann))
        base = np.median(spec[base_band]) + 1e-12
        for j, band in enumerate(masks):
            out[row, j] = np.log(spec[band].max() / base) if band.any() else 0.0
        w0 = max(0, min(c - WINDOW_SIZE // 2, x.size - WINDOW_SIZE))
        w = x[w0:w0 + WINDOW_SIZE]
        w = (w - w.mean()) / (w.std() + 1e-12)
        we = np.abs(hilbert(sosfiltfilt(sos, w)))
        out[row, -3:] = (kurtosis(w), np.abs(w).max(), kurtosis(we))
    return out


@dataclass
class FeatTask:
    record: Record
    store: str
    snr_db: Optional[float]
    wins: List[int]
    paths: List[str]
    expected_noise: str
    test_noise: Dict[str, List[str]] = field(default_factory=dict)
    seed: int = 42
    fs_override: Dict[str, int] = field(default_factory=dict)
    feature_set: str = "v1"
    time_scale: float = 1.0      # order tracking: image window index -> sample position at 12 kHz


def process_feat_task(t: FeatTask) -> dict:
    res = {"path": t.record.path, "snr": snr_tag(t.snr_db), "status": "ok", "error": "", "rows": [], "noise_ok": True}
    try:
        FS_OVERRIDE.update(t.fs_override)
        x, noise_name = load_and_mix(t.record, t.store, t.snr_db, t.test_noise, t.seed)
        res["noise_ok"] = noise_name == t.expected_noise
        feats = physics_features(x, t.wins, shaft_hz(t.record), fault_orders(t.record.dataset, t.record.model),
                                 t.feature_set, t.time_scale)
        res["rows"] = [[p, *map(lambda v: round(float(v), 5), f)] for p, f in zip(t.paths, feats)]
    except Exception as e:  # noqa: BLE001
        res["status"], res["error"] = "error", f"{type(e).__name__}: {e}"
    return res


def run_features(records: List[Record], out_dir: str, test_noise: Dict[str, List[str]], workers: int,
                 seed: int, feature_set: str = "v1", features_out: str = "") -> Dict[str, dict]:
    """--features-only: no images are rebuilt. Reads each store's manifest, regenerates exactly the same noisy signal
    (same seed, same load_and_mix) and computes physics features for the windows in the manifest.
    Writes <out>/<store>/features_<store>.csv (path column matches the manifest). The regenerated noise file name must
    match the manifest's noise column; a mismatch means the images came from another code version (warning)."""
    out = Path(out_dir)
    # features_out: write <features_out>/<store name>/<store>/features_<store>.csv (the --features-dir layout
    # of train.py) instead of overwriting the CSV inside the image store.
    dst_root = Path(features_out) / out.name if features_out else out
    by_key = {(r.dataset, r.file_id): r for r in records}
    info_path = out / "prepare_info.json"
    order_revs = json.loads(info_path.read_text(encoding="utf-8")).get("order_revs", 0) if info_path.is_file() else 0
    stats = {}
    for store in STORES:
        man = out / store / f"manifest_{store}.csv"
        if not man.is_file():
            log.warning("%s not found, skipping store %s", man, store)
            continue
        groups: Dict[Tuple[str, str, str], dict] = {}
        with open(man, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                g = groups.setdefault((r["dataset"], r["file_id"], r["snr"]),
                                      {"wins": [], "paths": [], "noise": r["noise"]})
                g["wins"].append(int(r["win"]))
                g["paths"].append(r["path"])
        tasks, missing = [], 0
        for (ds, fid, tag), g in groups.items():
            rec = by_key.get((ds, fid))
            if rec is None:
                missing += 1
                continue
            snr = None if tag == "clean" else float(tag[4:-2].replace("p", "").replace("m", "-"))
            ts = TARGET_FS / round(shaft_hz(rec) * WINDOW_SIZE / order_revs) if order_revs > 0 else 1.0
            tasks.append(FeatTask(rec, store, snr, g["wins"], g["paths"], g["noise"], test_noise, seed,
                                  dict(FS_OVERRIDE), feature_set, ts))
        if missing:
            log.warning("[%s] %d manifest groups have no source file (missing --datasets?)", store, missing)
        rows, errors, mism, t0 = [], 0, 0, time.time()
        log.info("[%s] physics features: %d tasks, %d workers", store, len(tasks), workers)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(process_feat_task, t) for t in tasks]
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                rows += r["rows"]
                errors += r["status"] != "ok"
                mism += not r["noise_ok"]
                if r["status"] != "ok":
                    log.warning("error %s (%s): %s", r["path"], r["snr"], r["error"])
                if k % 200 == 0 or k == len(futs):
                    log.info("[%s] %d/%d tasks, %d rows, %.0fs", store, k, len(futs), len(rows), time.time() - t0)
        rows.sort(key=lambda r: r[0])
        dst = dst_root / store / f"features_{store}.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", *phys_names(feature_set)])
            w.writerows(rows)
        stats[store] = {"rows": len(rows), "errors": errors, "noise_mismatch": mism, "tasks": len(tasks)}
        level = log.warning if mism else log.info
        level("[%s] done: %d rows, %d errors, %d/%d tasks with a noise file DIFFERENT from the manifest -> %s", store, len(rows), errors,
              mism, len(tasks), dst)
    return stats


# Selftest on synthetic data (checks the pipeline, not the physics)
def _synthetic(fs: float, seconds: float, impulse_hz: Optional[float], rng: np.random.Generator) -> np.ndarray:
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.05 * rng.standard_normal(n)
    if impulse_hz:
        ring = np.exp(-800 * t[: int(0.01 * fs)]) * np.sin(2 * np.pi * 3000 * t[: int(0.01 * fs)])
        for k in np.arange(0, seconds, 1.0 / impulse_hz):
            i = int(k * fs)
            seg = ring[: max(0, min(ring.size, n - i))]
            x[i:i + seg.size] += seg
    return x


def build_synthetic_tree(root: Path) -> dict:
    rng = np.random.default_rng(0)
    d = {k: root / k for k in ("cwru", "mfpt", "pu", "noise")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    # CWRU: 3 sizes x 2 loads per fault class, Normal at 48 kHz on 3 loads
    for rpm in (1730, 1750):
        cw = d["cwru"] / "Data" / f"{rpm} RPM"
        cw.mkdir(parents=True, exist_ok=True)
        for size in (7, 14, 21):
            for tok, f in (("B", 100), ("IR", 130), ("OR@6", 80)):
                np.savez(cw / f"{rpm}_{tok}_{size}_DE12.npz", DE=_synthetic(12_000, 0.6, f, rng))
        np.savez(cw / f"{rpm}_B_7_FE.npz", DE=_synthetic(12_000, 0.6, 100, rng))   # must be dropped
    for rpm in (1730, 1750, 1772):
        np.savez(d["cwru"] / "Data" / f"{rpm}_Normal.npz", DE=_synthetic(48_000, 0.6, None, rng))
    for folder, stem, sr, f in [("1 - Three Baseline Conditions", "baseline", 97_656, None),
                                ("2 - Three Outer Race Fault Conditions", "OuterRaceFault", 97_656, 80),
                                ("4 - Seven Inner Race Fault Conditions", "InnerRaceFault_vload", 48_828, 120)]:
        (d["mfpt"] / folder).mkdir(exist_ok=True)
        for i in (1, 2, 3):
            scipy.io.savemat(d["mfpt"] / folder / f"{stem}_{i}.mat",
                             {"bearing": {"gs": _synthetic(sr, 0.6, f, rng), "sr": sr}})
    # PU: 3 bearings per class, 2 runs each (both runs must land in the same set)
    for code, f in [("K001", None), ("K002", None), ("K003", None), ("KA01", 80), ("KA03", 80), ("KA05", 80),
                    ("KI01", 120), ("KI03", 120), ("KI05", 120)]:
        (d["pu"] / code).mkdir(exist_ok=True)
        for rep in (1, 2):
            name = f"N15_M07_F10_{code}_{rep}"
            y = np.zeros(2, dtype=[("Name", object), ("Data", object)])
            y[0] = ("force", rng.standard_normal(100))
            y[1] = ("vibration_1", _synthetic(64_000, 0.6, f, rng))
            scipy.io.savemat(d["pu"] / code / f"{name}.mat", {name: {"Y": y}})
    for sub in ("NoiseX-92", "Noise15", "Nonspeech"):
        (d["noise"] / sub).mkdir(exist_ok=True)
    wavfile.write(d["noise"] / "NoiseX-92" / "factory1.wav", 19_980, (rng.standard_normal(19_980 * 2) * 3000).astype(np.int16))
    wavfile.write(d["noise"] / "NoiseX-92" / "babble.wav", 19_980, (rng.standard_normal(19_980 * 2) * 3000).astype(np.int16))
    (rng.standard_normal(20_000 * 2) * 1000).astype("<i2").tofile(d["noise"] / "Noise15" / "n102.raw")
    wavfile.write(d["noise"] / "Nonspeech" / "n80.wav", 16_000, (rng.standard_normal(16_000) * 3000).astype(np.int16))
    return {k: str(v) for k, v in d.items()}


def selftest(workers: int, keep: Optional[str]) -> None:
    s = cwt_scales()
    assert np.allclose(pywt.scale2frequency(WAVELET, s) * TARGET_FS, cwt_frequencies()) and s.size == N_SCALES
    rng = np.random.default_rng(1)
    sig = rng.standard_normal(50_000)
    for snr in (-10, 0, 10):
        mixed = mix_noise_1d(sig, white_noise(sig.size, rng), snr, rng)
        est = 10 * np.log10(np.mean(sig ** 2) / np.mean((mixed - (sig - sig.mean())) ** 2))
        assert abs(est - snr) < 0.05, f"SNR off: {est} vs {snr}"
    w = windowing_and_normalize(rng.standard_normal(12_000) * 7 + 3)
    assert w.shape == ((12_000 - WINDOW_SIZE) // HOP_SIZE + 1, WINDOW_SIZE)
    assert np.allclose(w.mean(1), 0, atol=1e-9) and np.allclose(w.std(1), 1, atol=1e-6)

    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    base = Path(keep) if keep else Path(tmp_ctx.name)
    d = build_synthetic_tree(base / "raw")
    recs = scan_dataset(d["cwru"], "cwru", "bearing") + scan_dataset(d["mfpt"], "mfpt", "bearing") + \
        scan_dataset(d["pu"], "pu", "bearing")
    assert not any("_FE" in r.path for r in recs)
    by = {(r.dataset, r.file_id): r for r in recs}
    assert by[("cwru", "1730_B_14_DE12")].record_id == "1730_B_14" and by[("cwru", "1730_B_14_DE12")].group_id == "B_14"
    assert by[("cwru", "1750_Normal")].group_id == "1750_Normal"
    assert by[("pu", "N15_M07_F10_KA03_2")].group_id == "KA03"
    factory = find_factory_files(d["noise"], [])
    assert [Path(f).stem for f in factory] == ["factory1"], factory
    pool = find_noise_pool(d["noise"])
    assert {k: len(v) for k, v in pool.items()} == {"noisex92": 2, "noise15": 1, "nonspeech": 1}, pool
    out = base / "cwt_v2"
    snrs = [None, 0.0, -10.0]
    errs = run_pipeline(recs, str(out), snrs, snrs, pool, workers, 42, 0.15, 0.2, True, 3)
    assert not errs["train_val"] and not errs["test"], errs

    def read(store):
        with open(out / store / f"manifest_{store}.csv", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    tv, te = read("train_val"), read("test")
    folds = read_folds(out / "folds.csv")
    g_tr = {(r["dataset"], r["group_id"]) for r in tv if r["split"] == "train"}
    g_va = {(r["dataset"], r["group_id"]) for r in tv if r["split"] == "val"}
    g_te = {(r["dataset"], r["group_id"]) for r in te}
    assert g_tr and g_va and g_te and not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), "block leak"
    assert all(folds[g] == "test" for g in g_te) and all(r["split"] in ("train", "val") for r in tv)
    assert {r["noise"] for r in tv} == {"none", "white"} and {r["noise"].split("/")[0] for r in te} == {"none", "noisex92", "noise15", "nonspeech"}
    for r in (tv[0], te[-1]):
        with Image.open(out / ("train_val" if r in tv else "test") / r["path"]) as im:   # close the file (Windows locks open files)
            assert im.size == IMG_SIZE and im.mode == "RGB"
    # rerun: the frozen folds.csv must not change, finished tasks are skipped
    before = (out / "folds.csv").read_text(encoding="utf-8")
    run_pipeline(recs, str(out), snrs, snrs, pool, workers, 999, 0.15, 0.2, False, 3)
    assert (out / "folds.csv").read_text(encoding="utf-8") == before
    st = run_features(recs, str(out), pool, workers, 42)
    for store, rows_m in (("train_val", tv), ("test", te)):
        assert st[store]["errors"] == 0 and st[store]["noise_mismatch"] == 0, st
        with open(out / store / f"features_{store}.csv", newline="", encoding="utf-8") as f:
            fr_rows = list(csv.DictReader(f))
        assert len(fr_rows) == len(rows_m) and {r["path"] for r in fr_rows} == {r["path"] for r in rows_m}
    # impulses at BPFO (CWRU, 1730 rpm) -> bpfo_h1 must stand out over bpfi_h1 and bsf2_h1
    fr_ = 1730 / 60.0
    od = fault_orders("cwru")
    sig = _synthetic(12_000, 3.0, od["bpfo"] * fr_, np.random.default_rng(3))
    f = physics_features(sig, [10, 15], fr_, od)
    nm = {k: i for i, k in enumerate(PHYS_NAMES)}
    assert (f[:, nm["bpfo_h1"]] > f[:, nm["bpfi_h1"]] + 1).all() and (f[:, nm["bpfo_h1"]] > f[:, nm["bsf2_h1"]] + 1).all(), f
    f2 = physics_features(sig, [10, 15], fr_, od, "v2")
    n2 = {k: i for i, k in enumerate(PHYS_NAMES_V2)}
    assert f2.shape[1] == len(PHYS_NAMES_V2) and (f2[:, n2["bpfo_h1"]] > f2[:, n2["bpfi_h1"]] + 1).all(), f2
    st2 = run_features(recs, str(out), pool, workers, 42, "v2", str(Path(tmp_ctx.name) / "feat_v2"))
    assert all(v["errors"] == 0 and v["noise_mismatch"] == 0 for v in st2.values()), st2
    log.info("v2 features OK (%d columns): bpfo_h1 %.2f, bpfi_h1 %.2f, bpfo_sb+ %.2f", f2.shape[1],
             f2[0, n2["bpfo_h1"]], f2[0, n2["bpfi_h1"]], f2[0, n2["bpfo_sb_plus"]])
    log.info("physics features OK: BPFO=%.1f Hz -> bpfo_h1 %.2f, bpfi_h1 %.2f, bsf2_h1 %.2f", od["bpfo"] * fr_,
             f[0, nm["bpfo_h1"]], f[0, nm["bpfi_h1"]], f[0, nm["bsf2_h1"]])
    # v3: impulses at BPFO, 3 kHz resonance -> the mid band and sk band must see BPFO
    f3 = physics_features(sig, [10, 15], fr_, od, "v3")
    n3 = {k: i for i, k in enumerate(PHYS_NAMES_V3)}
    assert f3.shape == (2, 58) and np.isfinite(f3).all(), f3.shape
    for b in ("mid", "sk"):
        assert (f3[:, n3[f"{b}_bpfo_h1"]] > f3[:, n3[f"{b}_bpfi_h1"]] + 1).all(), (b, f3)
    fc = 2 ** f3[0, n3["sk_fc_log2"]]
    assert 1500 < fc < 5000, f"wrong sk band: {fc:.0f} Hz (synthetic resonance at 3000 Hz)"
    assert f3[0, n3["sk_value"]] > 1 and f3[0, n3["sk_bpfo_bpfi_ratio"]] > 1, f3
    xr, ts = order_resample(sig, fr_, 4)
    assert abs(xr.size * ts - sig.size) <= ts + 1 and abs(TARGET_FS / ts / fr_ * 4 - WINDOW_SIZE) < 2
    log.info("v3 features OK (%d columns): sk band %.0f Hz, SK %.1f, sk bpfo_h1 %.2f / bpfi_h1 %.2f", f3.shape[1], fc,
             f3[0, n3["sk_value"]], f3[0, n3["sk_bpfo_h1"]], f3[0, n3["sk_bpfi_h1"]])

    # v3: synthetic external dataset (made-up file names, not real HUST names) via JSON
    hroot = base / "raw" / "hust_fake"
    hroot.mkdir(parents=True, exist_ok=True)
    hrng = np.random.default_rng(5)
    for model, lab, f, b in [("6204", "N", None, 1), ("6204", "I", 140, 2), ("6205", "O", 90, 3), ("6205", "B", 110, 4),
                             ("6204", "IO", 140, 5)]:                       # IO = combined fault, must be dropped
        scipy.io.savemat(hroot / f"{model}_{lab}_b{b}.mat", {"data": _synthetic(51_200, 0.6, f, hrng), "rpm": 1500.0})
    ext_json = base / "external_fake.json"
    ext_json.write_text(json.dumps({"hust": {
        "file_regex": r"^(?P<model>\d{4})_(?P<label>[A-Z]+)_(?P<bearing>b\d+)$",
        "label_map": {"N": "normal", "I": "inner", "O": "outer", "B": "ball"},
        "geometry": {"6204": [8, 7.9, 33.5], "6205": [9, 7.9, 39.0]},
        "shaft_key": None, "signal_key": "data"}}), encoding="utf-8")
    old_env, old_cfg = os.environ.get("AIP_EXTERNAL_CONFIG"), json.loads(json.dumps(EXTERNAL_CONFIG["hust"]))
    os.environ["AIP_EXTERNAL_CONFIG"] = str(ext_json)
    try:
        _load_external_overrides()
        hrecs = scan_dataset(str(hroot), "hust", "bearing")
        assert sorted(r.group_id for r in hrecs) == ["6204_b1", "6204_b2", "6205_b3", "6205_b4"], hrecs
        assert abs(fault_orders("hust", "6205")["bpfo"] - 4.5 * (1 - 7.9 / 39.0)) < 1e-9
        assert abs(shaft_hz(hrecs[0]) - 25.0) < 1e-9
        check_external_shaft(hrecs)
        EXTERNAL_CONFIG["hust"]["shaft_hz"] = 51_200.0           # sampling rate read as shaft speed -> must stop
        try:
            check_external_shaft(hrecs)
            raise AssertionError("check_external_shaft must reject an implausible shaft frequency")
        except SystemExit:
            pass
        EXTERNAL_CONFIG["hust"]["shaft_hz"] = None
        # stage B: --split-mode cv --holdout-datasets hust --image-mode phys3 --order-revs 4
        recs3 = [r for r in recs if r.dataset in ("cwru", "pu")] + hrecs
        out3 = base / "cwt_v3"
        e3 = run_pipeline(recs3, str(out3), [None, 0.0], [None, 0.0], pool, workers, 42, 0.15, 0.2, True, 3,
                          split_mode="cv", holdout=["hust"], image_mode="phys3", order_revs=4)
        assert not e3["train_val"] and not e3["test"], e3
        f3d = read_folds(out3 / "folds.csv")
        assert all((v == "test") == (k[0] == "hust") for k, v in f3d.items()) and "val" not in f3d.values()
        calib = json.loads((out3 / "phys3_calib.json").read_text(encoding="utf-8"))
        assert calib["r"][1] > calib["r"][0] and calib["g"][1] > calib["g"][0], calib
        with open(out3 / "test" / "manifest_test.csv", newline="", encoding="utf-8") as f:
            te3 = list(csv.DictReader(f))
        assert te3 and {r["dataset"] for r in te3} == {"hust"}
        with Image.open(out3 / "test" / te3[0]["path"]) as im:
            assert im.size == IMG_SIZE and im.mode == "RGB"
            arr = np.asarray(im)
            assert arr[..., 0].std() > 1 and arr[..., 1].std() > 1     # R, G not saturated over the whole image
        st3 = run_features(recs3, str(out3), pool, workers, 42, "v3")
        assert all(v["errors"] == 0 and v["noise_mismatch"] == 0 for v in st3.values()), st3
        with open(out3 / "train_val" / "features_train_val.csv", newline="", encoding="utf-8") as f:
            hdr = next(csv.reader(f))
        assert len(hdr) == 59, len(hdr)
        log.info("stage B OK: cv + hust holdout (%d test images), phys3 R%s G%s, order tracking 4 revs, v3 features",
                 len(te3), [round(v, 2) for v in calib["r"]], [round(v, 2) for v in calib["g"]])
    finally:
        if old_env is None:
            os.environ.pop("AIP_EXTERNAL_CONFIG", None)
        else:
            os.environ["AIP_EXTERNAL_CONFIG"] = old_env
        EXTERNAL_CONFIG["hust"].update(old_cfg)
    log.info("SELFTEST PASS: train_val %d images (%d train blocks, %d val blocks), test %d images (%d blocks). Folder: %s",
             len(tv), len(g_tr), len(g_va), len(te), len(g_te), out if keep else "(temporary, deleted)")
    tmp_ctx.cleanup()


# CLI
def parse_snr(values: Sequence[str]) -> List[Optional[float]]:
    return [None if v.lower() == "clean" else float(v) for v in values]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default=RAW_ROOT)
    ap.add_argument("--noise-root", default=NOISE_ROOT)
    ap.add_argument("--cwru-dir"); ap.add_argument("--mfpt-dir"); ap.add_argument("--pu-dir")
    ap.add_argument("--ottawa-dir"); ap.add_argument("--hust-dir")
    ap.add_argument("--external-config", help="JSON that fills EXTERNAL_CONFIG for ottawa/hust (default "
                    "external_datasets.json next to the script)")
    ap.add_argument("--split-mode", choices=["v2", "cv"], default="v2",
                    help="v2 = fixed train/val/test | cv = every block in train_val (folds from make_cv_folds.py)")
    ap.add_argument("--holdout-datasets", nargs="*", default=[], choices=["cwru", "mfpt", "pu", "ottawa", "hust"],
                    help="(--split-mode cv) datasets kept apart as the cross-rig test set (environmental noise), e.g. hust")
    ap.add_argument("--image-mode", choices=["jet", "phys3"], default="jet",
                    help="jet = as in v2 | phys3 = R fixed-scale log energy, G TKEO, B min-max")
    ap.add_argument("--order-revs", type=int, default=0, help="> 0: order tracking, revolutions per window (e.g. 4)")
    ap.add_argument("--test-noise", choices=["pool", "factory"], default="pool",
                    help="pool = 130-file NOISEX-92/Noise15/Nonspeech pool (1/3 per set); factory = factory1/factory2 only")
    ap.add_argument("--factory-files", nargs="*", default=[],
                    help="factory noise file paths; empty = files named *factory* under --noise-root")
    ap.add_argument("--out-dir", default="cwt_v2")
    ap.add_argument("--train-snr", nargs="+", default=DEFAULT_SNR, help="WHITE noise SNR levels for the train_val store")
    ap.add_argument("--test-snr", nargs="+", default=DEFAULT_SNR, help="environmental noise SNR levels for the test store")
    ap.add_argument("--val-frac", type=float, default=0.15, help="fraction of BLOCKS to val in each (dataset, class)")
    ap.add_argument("--test-frac", type=float, default=0.20, help="fraction of BLOCKS to test in each (dataset, class)")
    ap.add_argument("--cwru-group", choices=["bearing", "record"], default="bearing")
    ap.add_argument("--pin-test", nargs="*", default=[], metavar="DS:GROUP", help="force blocks into test, e.g. cwru:B_14 pu:KA04")
    ap.add_argument("--pin-val", nargs="*", default=[], metavar="DS:GROUP")
    ap.add_argument("--resplit", action="store_true", help="discard the frozen folds.csv and split again (careful!)")
    ap.add_argument("--max-windows-per-file", type=int, default=0,
                    help="max windows per file (spread over time), 0 = all")
    ap.add_argument("--max-windows-datasets", nargs="+", default=["pu"], choices=["cwru", "mfpt", "pu"],
                    help="apply the window limit only to these datasets (default PU only: CWRU/MFPT have few records)")
    ap.add_argument("--datasets", nargs="+", default=["cwru", "mfpt", "pu"],
                    choices=["cwru", "mfpt", "pu", "ottawa", "hust"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-free-gb", type=float, default=35.0,
                    help="stop if the --out-dir drive has less than this many GB free (full v3 store ~25 GB); 0 = no check")
    ap.add_argument("--fs-override", nargs="*", default=[], metavar="FILE=FS")
    ap.add_argument("--features-only", action="store_true",
                    help="only compute physics features for the image store already in --out-dir, no images")
    ap.add_argument("--feature-set", choices=["v1", "v2", "v3"], default="v1",
                    help="v1 = 17 features (+-3%%) | v2 = 21 features: +-1.5%% races, +-4.5%% ball, adds BPFO+-fr, BSF, 2BSF+-FTF"
                         " | v3 = 58 features: 3 fixed envelope bands + spectral-kurtosis band, entropy, ratio")
    ap.add_argument("--features-out", default="",
                    help="write CSVs to <this folder>/<store name>/<store>/ instead of overwriting the CSVs in the store")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-keep", help="keep the selftest data in this folder (to try train.py)")
    return ap.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = parse_args(argv)
    for item in a.fs_override:
        name, fs = item.split("=")
        FS_OVERRIDE[name.strip().lower()] = int(float(fs))
    if a.external_config:
        os.environ["AIP_EXTERNAL_CONFIG"] = str(Path(a.external_config).resolve())
        log.info("external dataset config: %s", _load_external_overrides(os.environ["AIP_EXTERNAL_CONFIG"]))
    if a.selftest:
        selftest(min(a.workers, 4), a.selftest_keep)
        return
    raw_root = clean_path(a.raw_root)
    records: List[Record] = []
    for key, explicit in (("cwru", a.cwru_dir), ("mfpt", a.mfpt_dir), ("pu", a.pu_dir),
                          ("ottawa", a.ottawa_dir), ("hust", a.hust_dir)):
        if key in a.datasets:
            d = clean_path(explicit) or find_subdir(raw_root, DIR_PATTERNS[key])
            log.info("%s -> %s", key, d)
            records += scan_dataset(d, key, a.cwru_group)
    if not records:
        raise SystemExit(f"no records in {raw_root}")
    noise_root = clean_path(a.noise_root)
    if a.test_noise == "pool":
        test_noise = find_noise_pool(noise_root)
    else:
        test_noise = {"factory": find_factory_files(noise_root, a.factory_files)}
    if a.features_only:
        check_external_shaft(records)
        run_features(records, a.out_dir, test_noise, a.workers, a.seed, a.feature_set, a.features_out)
        return
    check_out_dir(a.out_dir, a.min_free_gb)
    run_pipeline(records, a.out_dir, parse_snr(a.train_snr), parse_snr(a.test_snr), test_noise, a.workers, a.seed,
                 a.val_frac, a.test_frac, a.resplit, a.max_windows_per_file, a.max_windows_datasets, a.pin_test, a.pin_val,
                 a.split_mode, a.holdout_datasets, a.image_mode, a.order_revs)


if __name__ == "__main__":
    # required with 'spawn' on Windows
    main(sys.argv[1:] or ["--selftest"])
