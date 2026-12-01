"""Read-only. Compare three shaft-speed sources for Ottawa using the v3 feature peak search.

A = speed stored in the file (current config), B = raw-spectrum peak in 28-30.5 Hz, C = nominal 1750 rpm.
A file's score = mean log(peak/background) at the fault frequencies of its own class (best band).
The better speed source puts the search window on the fault peak, so it scores higher.

    python check_shaft_source.py "C:\\Users\\Admin\\Downloads\\Ottawa" > shaft_source.txt
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")     # Windows redirects with cp1252 by default
from pathlib import Path
import numpy as np
from scipy.signal import hilbert, sosfiltfilt
import prepare_data as P

REL = {"outer": ["bpfo_h1", "bpfo_h2", "bpfo_h3"],
       "inner": ["bpfi_h1", "bpfi_h2", "bpfi_h3", "bpfi_sb_minus", "bpfi_sb_plus"],
       "ball": ["bsf2_h1", "bsf2_h2"]}
NAMES = [n for n, _, _ in P.PHYS_SPEC_V3]
N, FS = P.ENV_CONTEXT, P.TARGET_FS
freqs = np.fft.rfftfreq(N, 1.0 / FS)
df, hann = freqs[1] - freqs[0], np.hanning(N)
base_band, ent_band = (freqs >= 10) & (freqs <= 500), (freqs >= 5) & (freqs <= 1000)


def measured(x):
    f = np.fft.rfftfreq(x.size, 1.0 / FS)
    s = np.abs(np.fft.rfft(x - x.mean()))
    k = (f >= 28.0) & (f <= 30.5)
    i = int(np.argmax(s[k]))
    return float(f[k][i]), float(s[k][i] / np.median(s[(f >= 20) & (f <= 40)]))


def score(x, fr, orders, label):
    masks = []
    for _, fn, tol in P.PHYS_SPEC_V3:
        f0 = fn(orders, fr)
        half = max(f0 * tol, df)
        masks.append((freqs >= f0 - half) & (freqs <= f0 + half))
    idx = [NAMES.index(n) for n in REL[label]]
    best = -9.0
    for lo, hi in P.ENV_BANDS_V3.values():
        y = sosfiltfilt(P._band_filter(lo, hi), (x - x.mean()) / (x.std() + 1e-12))
        vals = []
        for s0 in np.linspace(0, x.size - N, 12).astype(int):
            v = P._env_peak_features(np.abs(hilbert(y[s0:s0 + N])), masks, base_band, hann, ent_band)
            vals.append(np.mean([v[i] for i in idx]))
        best = max(best, float(np.mean(vals)))
    return best


def main(root):
    recs = [r for r in P.scan_external(Path(root), "ottawa") if r.label in REL]
    rows = []
    print("file       class  file(A) meas(B) (xN)  score A  score B  score C  best")
    for r in sorted(recs, key=lambda r: r.file_id):
        x, _ = P.load_and_mix(r, "train_val", None, {}, 42)
        a = P.shaft_hz(r)
        b, snr = measured(x)
        orders = P.fault_orders(r.dataset, r.model)
        sc = [score(x, fr, orders, r.label) for fr in (a, b, 1750 / 60)]
        rows.append((r.label, sc))
        print(f"{r.file_id:<10} {r.label:<6} {a:6.2f} {b:6.2f} (x{snr:<4.0f}) {sc[0]:7.2f}  {sc[1]:7.2f}  {sc[2]:7.2f}   {'ABC'[int(np.argmax(sc))]}")
    print("\nSUMMARY (mean score; number of files each source wins)")
    for lab in [*REL, "all"]:
        m = np.array([sc for l, sc in rows if lab in (l, "all")])
        if m.size:
            w = np.bincount(m.argmax(1), minlength=3)
            print(f"{lab:<7} n={len(m):<3} A {m[:, 0].mean():.2f}  B {m[:, 1].mean():.2f}  C {m[:, 2].mean():.2f}   wins A/B/C: {w[0]}/{w[1]}/{w[2]}")


if __name__ == "__main__":
    main(sys.argv[1])
