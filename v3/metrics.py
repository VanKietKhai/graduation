# -*- coding: utf-8 -*-
"""Accuracy, per-class F1, macro-F1 and confusion matrices."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from config import CLASSES, NUM_CLASSES


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """cm[i, j] = number of samples with true class i predicted as j."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict:
    # Macro-F1 averages only over classes present in y_true (PU/MFPT have no ball),
    # but a wrong 'ball' prediction still counts as an FN of the true class.
    n = int(cm.sum())
    present = [c for c in range(NUM_CLASSES) if cm[c].sum() > 0]
    f1: Dict[str, float] = {}
    for c in present:
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c].sum() - cm[c, c]
        f1[CLASSES[c]] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    return {"n": n, "acc": float(np.trace(cm) / n) if n else float("nan"),
            "macro_f1": float(np.mean(list(f1.values()))) if f1 else float("nan"),
            "f1": f1, "cm": cm}


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    return metrics_from_cm(confusion_matrix(np.asarray(y_true), np.asarray(y_pred)))


def format_line(m: dict, name: str = "") -> str:
    f1 = "  ".join(f"{k} {v:.3f}" for k, v in m["f1"].items())
    return f"{name:<10} n={m['n']:>6}  acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f} | F1: {f1}"


def format_cm(cm: np.ndarray) -> str:
    """Confusion matrix as a text table with per-row recall."""
    w = max(7, len(str(int(cm.max()))) + 1)
    head = "true\\pred".ljust(10) + "".join(c.rjust(w) for c in CLASSES) + "   recall"
    lines = [head]
    for i, c in enumerate(CLASSES):
        tot = cm[i].sum()
        rec = f"{cm[i, i] / tot:.3f}" if tot else "  -  "
        lines.append(c.ljust(10) + "".join(str(int(v)).rjust(w) for v in cm[i]) + f"   {rec}")
    return "\n".join(lines)


def save_cm_csv(cm: np.ndarray, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *CLASSES])
        for name, row in zip(CLASSES, cm):
            w.writerow([name, *map(int, row)])


def save_cm_heatmap(cm: np.ndarray, path: Path, title: str) -> None:
    """Row-normalised (recall) heatmap with counts. Empty rows stay blank."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.full(cm.shape, np.nan), where=rows > 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), CLASSES)
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if rows[i, 0] > 0:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def metrics_row(m: dict, **extra) -> dict:
    """One CSV row: extra columns + n, acc, macro_f1, f1_<class> (blank if absent)."""
    row = {**extra, "n": m["n"], "acc": round(m["acc"], 5), "macro_f1": round(m["macro_f1"], 5)}
    row.update({f"f1_{c}": (round(m["f1"][c], 5) if c in m["f1"] else "") for c in CLASSES})
    return row


METRIC_FIELDS: List[str] = ["n", "acc", "macro_f1", *[f"f1_{c}" for c in CLASSES]]
