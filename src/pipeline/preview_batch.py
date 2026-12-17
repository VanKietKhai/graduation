"""preview_batch.py - nhin tan mat batch train da can bang (khong train gi ca).

In ra ty le lop va bo du lieu cua vai batch, roi luu:
  <out>/ty_le_batch.png      cot chong: moi lop gom bao nhieu cua so tu bo nao (cong don cac batch)
  <out>/anh_tang_cuong.png   luoi anh CWT 224x224 da tang cuong (nhieu trang + co gian), co ghi lop/bo/vong bi
  <out>/goc_va_tang_cuong.png  cung 1 cua so: anh sach vs 3 lan tang cuong khac nhau

Chay:  python preview_batch.py --store store_v41 --round 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cwt_core import CLASSES, MorletCWT, windows_to_images, zscore
from dataset import BalancedSampler, Store, TrainSet, pu_cap_mask, round_split

C_DS = {"cwru": "#4C72B0", "mfpt": "#DD8452", "pu": "#55A868", "ottawa": "#C44E52"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="store_v41")
    ap.add_argument("--round", type=int, default=1, help="vong 1-5")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-img", type=int, default=16)
    ap.add_argument("--out", default="preview_out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    st = Store(a.store)
    m = st.m
    sp = round_split(m, a.round - 1)
    tr = sp["train"][pu_cap_mask(m)[sp["train"]]]
    n = a.batches * a.batch_size
    smp = BalancedSampler(m, tr, n_samples=n, seed=a.seed)
    idx = np.fromiter(iter(smp), dtype=np.int64)

    print(f"Vong {a.round}: train sau got PU = {len(tr):,} cua so; rut {a.batches} batch x {a.batch_size}")
    print("\nTung batch (so cua so moi lop):")
    print("batch  " + "  ".join(f"{c:>6}" for c in CLASSES))
    for b in range(min(a.batches, 5)):
        lab = m["label"].values[idx[b * a.batch_size:(b + 1) * a.batch_size]]
        print(f"{b + 1:>5}  " + "  ".join(f"{int((lab == c).sum()):>6}" for c in CLASSES))
    d = m.iloc[idx].reset_index(drop=True)
    tab = pd.crosstab(d["label"], d["dataset"]).reindex(CLASSES).fillna(0).astype(int)
    print(f"\nCong {a.batches} batch ({n} cua so), lop x bo du lieu:")
    print(tab.assign(tong=tab.sum(axis=1), phan_tram=(tab.sum(axis=1) / n * 100).round(1)).to_string())
    print(f"\nSo vong bi khac nhau duoc rut: " + ", ".join(f"{c} {d.loc[d.label == c, 'group'].nunique()}" for c in CLASSES))

    # hinh 1: ty le
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bottom = np.zeros(len(CLASSES))
    for ds in [x for x in C_DS if x in tab.columns]:
        v = tab[ds].values / n * 100
        ax.bar(CLASSES, v, bottom=bottom, color=C_DS[ds], label=ds.upper())
        for i, (b0, vi) in enumerate(zip(bottom, v)):
            if vi >= 2.5:
                ax.text(i, b0 + vi / 2, f"{vi:.1f}", ha="center", va="center", color="white", fontsize=9)
        bottom += v
    for i, t in enumerate(bottom):
        ax.text(i, t + 0.6, f"{t:.1f}%", ha="center", fontsize=10, weight="bold")
    ax.axhline(15, ls="--", c="grey", lw=1); ax.text(3.45, 15.5, "mục tiêu ball 15%", fontsize=8, color="grey", ha="right")
    ax.set_ylabel("Tỉ lệ trong batch (%)"); ax.set_xlabel("Lớp")
    ax.set_title(f"Batch train đã cân bằng: vòng {a.round}, {a.batches} batch × {a.batch_size}", loc="left", weight="bold")
    ax.set_ylim(0, max(bottom) * 1.15); ax.legend(title="Bộ dữ liệu", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "ty_le_batch.png", dpi=170); plt.close(fig)

    # hinh 2: luoi anh tang cuong, lay deu cac lop
    ts = TrainSet(st, seed=a.seed)
    cwt = MorletCWT()
    per = max(1, a.n_img // len(CLASSES))
    pick = []
    for c in CLASSES:
        pick += [int(i) for i in idx[m["label"].values[idx] == c][:per]]
    X = np.stack([ts[i][0] for i in pick])
    imgs = windows_to_images(X, cwt, already_normalized=True).permute(0, 2, 3, 1).numpy()
    cols = per
    fig, axs = plt.subplots(len(CLASSES), cols, figsize=(2.6 * cols, 2.75 * len(CLASSES)))
    axs = np.atleast_2d(axs)
    for k, i in enumerate(pick):
        r_, c_ = divmod(k, cols)
        ax = axs[r_, c_]
        ax.imshow(imgs[k]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{m.label.values[i]} · {m.dataset.values[i].upper()}\n{m.group.values[i].split(':', 1)[1]}", fontsize=8)
    for ax in axs.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle("Ảnh CWT đã tăng cường (nhiễu trắng ngẫu nhiên 6 mức SNR + co giãn ±10%)", weight="bold")
    fig.tight_layout(); fig.savefig(out / "anh_tang_cuong.png", dpi=150); plt.close(fig)

    # hinh 3: cung 1 cua so ball, sach vs 3 lan tang cuong
    i0 = pick[-1]
    raw = zscore(np.asarray(st.w[i0], dtype=np.float64)).astype(np.float32)
    views = [raw]
    for e in (1, 2, 3):
        ts.set_epoch(e); views.append(ts[i0][0])
    im = windows_to_images(np.stack(views), cwt, already_normalized=True).permute(0, 2, 3, 1).numpy()
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), gridspec_kw={"height_ratios": [1, 2.2]})
    t = np.arange(raw.size) / 12000 * 1000
    for k in range(4):
        axs[0, k].plot(t, views[k], lw=0.5, c="#333"); axs[0, k].set_xlabel("Thời gian (ms)", fontsize=8)
        axs[0, k].set_ylabel("Biên độ (z-score)", fontsize=8); axs[0, k].tick_params(labelsize=7)
        axs[0, k].set_title("Gốc (sạch)" if k == 0 else f"Tăng cường lần {k} (epoch {k})", fontsize=9)
        axs[1, k].imshow(im[k]); axs[1, k].set_xticks([]); axs[1, k].set_yticks([])
    fig.suptitle(f"Cùng một cửa sổ: {m.label.values[i0]} · {m.dataset.values[i0].upper()} {m.group.values[i0].split(':', 1)[1]}", weight="bold")
    fig.tight_layout(); fig.savefig(out / "goc_va_tang_cuong.png", dpi=150); plt.close(fig)
    print(f"\nDa luu 3 hinh vao {out.resolve()}")


if __name__ == "__main__":
    main()
