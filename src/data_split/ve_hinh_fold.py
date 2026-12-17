"""Ve hinh kiem tra chia fold tu split_out/files_folds.csv + groups_folds.csv."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "split_out")
C = ["normal", "outer", "inner", "ball"]
COL = {"normal": "#55A868", "outer": "#4C72B0", "inner": "#DD8452", "ball": "#C44E52"}
f = pd.read_csv(out / "files_folds.csv"); g = pd.read_csv(out / "groups_folds.csv")
w = f.pivot_table(index="fold", columns="label", values="n_windows_12k", aggfunc="sum")[C]
n = pd.DataFrame({c: g[g[c] > 0].groupby("fold").size() for c in C}).fillna(0).astype(int)[C]
fig, ax = plt.subplots(1, 2, figsize=(13.33, 5.2))
x = range(5); lab = [f"F{i+1}" for i in x]
bot = 0
for c in C:
    ax[0].bar(lab, w[c], bottom=bot, color=COL[c], label=c); bot = bot + w[c]
for i, t in enumerate(bot):
    ax[0].text(i, t + 300, f"{int(t):,}\n(ball {int(w.iloc[i]['ball'])})", ha="center", va="bottom", fontsize=8.5)
ax[0].set_title("A. Số cửa sổ (ảnh CWT) mỗi lớp trong từng fold", loc="left", fontsize=11, weight="bold")
ax[0].set_xlabel("Fold"); ax[0].set_ylabel("Số cửa sổ 2048 mẫu (@12 kHz)")
ax[0].set_ylim(0, bot.max() * 1.18); ax[0].legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13))
wd = 0.2
for k, c in enumerate(C):
    xs = [i + (k - 1.5) * wd for i in x]
    ax[1].bar(xs, n[c], width=wd, color=COL[c], label=c)
    for xi, v in zip(xs, n[c]):
        ax[1].text(xi, v + 0.1, str(v), ha="center", fontsize=8)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(lab)
ax[1].set_title("B. Số nhóm vòng bi chứa từng lớp", loc="left", fontsize=11, weight="bold")
ax[1].set_xlabel("Fold"); ax[1].set_ylabel("Số nhóm vòng bi"); ax[1].legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13))
ax[1].set_ylim(0, n.values.max() + 1.5)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Chia 5 fold theo vòng bi: CWRU + MFPT + PU + Ottawa (HUST giữ riêng)", fontsize=13, weight="bold")
fig.tight_layout(); fig.savefig(out / "kiem_tra_fold.png", dpi=200); print(out / "kiem_tra_fold.png")
