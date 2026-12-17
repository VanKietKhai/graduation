"""check_zero_power.py - tim cua so tin hieu va doan nhieu "im lang" (cong suat = 0) trong kho du lieu.

  python check_zero_power.py --store ..\\pipeline\\store_v41
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    a = ap.parse_args()
    root = Path(a.store)
    info = json.loads((root / "store_info.json").read_text(encoding="utf-8"))
    m = pd.read_csv(root / "manifest.csv")
    w = np.memmap(root / "windows.f32", np.float32, "r", shape=(info["n_windows"], 2048))
    bad = []
    for s in range(0, len(w), 20000):
        sd = w[s:s + 20000].std(axis=1)
        bad += list(np.where(sd == 0)[0] + s)
    print(f"1. Cua so tin hieu co std = 0: {len(bad)} / {len(w)}")
    if bad:
        print(m.iloc[bad][["uid", "dataset", "label", "role", "fold"]].head(20).to_string())
    z = np.load(root / "noise_bank.npz", allow_pickle=False)
    data, offs, lens, names = z["data"], z["offsets"], z["lengths"], z["names"]
    print("2. Doan nhieu 2048 mau 'im lang' (std < 1e-4 x std ca file), theo tung file:")
    tot = 0
    for o, L, nm in zip(offs, lens, names):
        x = data[o:o + L].astype(np.float64)
        fs = x.std()
        c1, c2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]
        st = np.arange(0, L - 2048 + 1, 256)
        mu = (c1[st + 2048] - c1[st]) / 2048
        var = np.maximum((c2[st + 2048] - c2[st]) / 2048 - mu * mu, 0)
        frac = float(np.mean(np.sqrt(var) <= 1e-4 * fs)) if fs > 0 else 1.0
        if frac > 0:
            tot += 1
            print(f"   {nm}: {frac * 100:.1f}% doan im lang")
    print(f"   => {tot} / {len(names)} file co doan im lang")


if __name__ == "__main__":
    main()
