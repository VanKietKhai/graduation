# -*- coding: utf-8 -*-
"""Shared constants, labels and training hyperparameters.

Store layout written by prepare_data.py:
    <data_root>/folds.csv
    <data_root>/train_val/manifest_train_val.csv   (clean + white noise)
    <data_root>/test/manifest_test.csv             (clean + environmental noise, --phase test only)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

# Order is fixed by the trained checkpoints; do not change.
CLASSES: Tuple[str, ...] = ("normal", "outer", "inner", "ball")
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES: int = len(CLASSES)

FS_HZ: int = 12_000
WINDOW_SAMPLES: int = 2048
HOP_SAMPLES: int = 1024
IMG_SIZE: int = 224
# Image row 0 = 5400 Hz, row 223 = 50 Hz (log scale); columns span 0-170.7 ms.
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
# Jet colour of zero amplitude. SpecAugment fills masks with it ("no energy"); black never occurs in jet.
JET_ZERO_RGB: Tuple[float, float, float] = (0.0, 0.0, 0.5)

SNR_LEVELS: Tuple[str, ...] = ("clean", "snr_p10dB", "snr_p5dB", "snr_p0dB", "snr_m5dB", "snr_m10dB")
DATASETS: Tuple[str, ...] = ("cwru", "mfpt", "pu", "ottawa", "hust")
DEFAULT_DATASETS: Tuple[str, ...] = ("cwru", "mfpt", "pu")
IMAGE_MODES: Tuple[str, ...] = ("jet", "phys3")

SUPPORTED_BACKBONES: Tuple[str, ...] = ("resnet18", "efficientnet_b0", "convnext_tiny", "resnet50")
CBAM_MODES: Tuple[str, ...] = ("mid", "all", "none")
CBAM_REDUCTION: int = 16  # Woo et al., 2018
CBAM_SPATIAL_KERNEL: int = 7


@dataclass
class TrainConfig:
    """Training config. Defaults match the main Kaggle T4 x2 runs."""

    # paths
    data_root: str = "/kaggle/input/<dataset-name>/cwt_v2"
    extra_roots: List[str] = field(default_factory=list)  # extra stores (same folds.csv), override per dataset
    out_dir: str = "/kaggle/working/runs_v2"

    # model
    models: List[str] = field(default_factory=lambda: ["resnet18", "efficientnet_b0", "convnext_tiny"])
    cbam: str = "mid"
    input_mode: str = "cnn"       # cnn | hybrid | phys
    phys_dropout: float = 0.0     # hybrid: per-sample modality dropout of the physics branch
    fusion: str = "concat"        # concat | gate
    features_dir: str = ""        # holds <root name>/<store>/features_<store>.csv if not inside the root
    pretrained: bool = True

    # data
    datasets: List[str] = field(default_factory=lambda: list(DEFAULT_DATASETS))
    image_mode: str = "jet"       # read from prepare_info.json

    # bearing-grouped CV
    cv_folds: str = ""            # cv_folds.csv from make_cv_folds.py; empty = old train/val split
    fold: int = -1
    run_tag: str = ""

    # rig / bearing invariance experiments
    mixstyle: bool = False
    mixstyle_p: float = 0.5
    mixstyle_alpha: float = 0.1
    supcon_weight: float = 0.0
    supcon_temp: float = 0.1
    supcon_dim: int = 128
    train_snr: List[str] = field(default_factory=lambda: list(SNR_LEVELS))
    val_snr: List[str] = field(default_factory=lambda: list(SNR_LEVELS))
    val_max_images: int = 30_000  # fixed-seed subsample of val; 0 = all

    # class balance
    epoch_samples: int = 60_000
    balance: str = "dataset_class"  # class | dataset_class
    balance_power: float = 1.0      # 1 = fully balanced, <1 = partial
    focal_gamma: float = 2.0
    focal_alpha: bool = False       # the sampler already balances; alpha would compensate twice

    # SpecAugment (train only, no flips/rotations)
    specaug_p: float = 0.8
    freq_masks: int = 2
    freq_max_width: int = 20
    time_masks: int = 2
    time_max_width: int = 24        # ~18 ms, shorter than one shaft revolution (~34 ms)

    mixup_alpha: float = 0.0
    mixup_p: float = 0.5

    # optimisation
    epochs: int = 30
    patience: int = 6
    batch_size: int = 128           # total over 2 GPUs
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0

    # hardware / reproducibility
    num_workers: int = 4
    multi_gpu: bool = True
    amp: bool = True
    vote: int = 10                  # windows per diagnosis segment (~0.94 s)
    cudnn: bool = True
    seed: int = 42

    def validate(self) -> None:
        errors: List[str] = []
        bad = [m for m in self.models if m not in SUPPORTED_BACKBONES]
        if not self.models or bad:
            errors.append(f"invalid models {bad or '[]'}; choose from {SUPPORTED_BACKBONES}")
        if self.cbam not in CBAM_MODES:
            errors.append(f"cbam '{self.cbam}' not in {CBAM_MODES}")
        for name in ("train_snr", "val_snr"):
            bad = [s for s in getattr(self, name) if s not in SNR_LEVELS]
            if not getattr(self, name) or bad:
                errors.append(f"invalid {name} {bad or '[]'}; choose from {SNR_LEVELS}")
        bad = [d for d in self.datasets if d not in DATASETS]
        if not self.datasets or bad:
            errors.append(f"invalid datasets {bad}")
        if "cwru" not in self.datasets:
            errors.append("datasets must include 'cwru' (the only one with a ball class)")
        for name in ("epochs", "patience", "batch_size", "epoch_samples"):
            if getattr(self, name) < 1:
                errors.append(f"{name} must be >= 1")
        if not 0 < self.lr < 1:
            errors.append("lr must be in (0, 1)")
        if self.input_mode not in ("cnn", "hybrid", "phys"):
            errors.append("input_mode must be 'cnn', 'hybrid' or 'phys'")
        if not 0 < self.balance_power <= 1:
            errors.append("balance_power must be in (0, 1]")
        if not 0 <= self.phys_dropout < 1:
            errors.append("phys_dropout must be in [0, 1)")
        if self.fusion not in ("concat", "gate"):
            errors.append("fusion must be 'concat' or 'gate'")
        if self.balance not in ("class", "dataset_class"):
            errors.append("balance must be 'class' or 'dataset_class'")
        if not 0 <= self.specaug_p <= 1:
            errors.append("specaug_p must be in [0, 1]")
        if self.image_mode not in IMAGE_MODES:
            errors.append(f"image_mode must be one of {IMAGE_MODES}")
        if bool(self.cv_folds) != (self.fold >= 0):
            errors.append("--cv-folds and --fold go together")
        if self.supcon_weight < 0 or not 0 < self.supcon_temp <= 1:
            errors.append("need supcon_weight >= 0 and supcon_temp in (0, 1]")
        if self.supcon_weight > 0 and self.input_mode == "cnn":
            errors.append("SupCon uses the fused hybrid/phys vector; use --input-mode hybrid")
        if not 0 <= self.mixstyle_p <= 1 or self.mixstyle_alpha <= 0:
            errors.append("need mixstyle_p in [0, 1] and mixstyle_alpha > 0")
        if errors:
            raise ValueError("Invalid config:\n  " + "\n  ".join(errors))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(classes=CLASSES, cbam_reduction=CBAM_REDUCTION, cbam_spatial_kernel=CBAM_SPATIAL_KERNEL)
        return d
