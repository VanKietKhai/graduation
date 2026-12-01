"""Compare two image stores built from the same data and command, differing only in --image-mode.

If folds.csv, both manifests and prepare_info.json (except image_mode, time) match, the stores hold the same
windows and the same noisy signals, so the physics features (image independent) and cv_folds_v3.csv can be
reused. --copy-features copies the two features_*.csv files into the new store (never overwrites).

--ref-v2 (optional): compare pixels of N random CWRU/MFPT/PU images in the new store with the same paths in
the old jet stores (cwt_v2, cwt_v2_cm). Identical images mean J1 differs from A2 only by the added bearings.

    python -X utf8 compare_stores.py --old "...\\cwt_v3" --new "...\\cwt_v3_jet" --copy-features
    python -X utf8 compare_stores.py --old "...\\cwt_v3" --new "...\\cwt_v3_jet" --ref-v2 "...\\cwt_v2" "...\\cwt_v2_cm" --images 300
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

STORES = ("train_val", "test")
IGNORE_INFO = {"image_mode", "time"}


def rows(path: Path) -> set:
    with open(path, newline="", encoding="utf-8") as f:
        return {tuple(sorted(r.items())) for r in csv.DictReader(f)}


def compare_csv(name: str, a: Path, b: Path) -> bool:
    if not a.is_file() or not b.is_file():
        print(f"MISSING {name}: {a if not a.is_file() else b}")
        return False
    ra, rb = rows(a), rows(b)
    ok = ra == rb
    print(f"{'MATCH ' if ok else 'DIFFER'} {name}: {len(ra)} rows / {len(rb)} rows"
          + ("" if ok else f" | only in old store {len(ra - rb)}, only in new store {len(rb - ra)}"))
    if not ok:
        for r in list(ra ^ rb)[:3]:
            print("   vd:", dict(r))
    return ok


def compare_info(a: Path, b: Path) -> bool:
    ia = json.loads((a / "prepare_info.json").read_text(encoding="utf-8"))
    ib = json.loads((b / "prepare_info.json").read_text(encoding="utf-8"))
    diff = {k for k in set(ia) | set(ib) if k not in IGNORE_INFO and ia.get(k) != ib.get(k)}
    print(f"{'MATCH ' if not diff else 'DIFFER'} prepare_info.json (ignoring {sorted(IGNORE_INFO)})"
          + ("" if not diff else f": {sorted(diff)}"))
    print(f"      image_mode: old store {ia.get('image_mode')} -> new store {ib.get('image_mode')}")
    return not diff


def copy_features(old: Path, new: Path) -> None:
    for s in STORES:
        src, dst = old / s / f"features_{s}.csv", new / s / f"features_{s}.csv"
        if dst.exists():
            print(f"SKIP {dst} (exists, not overwriting)")
            continue
        shutil.copy2(src, dst)
        print(f"COPIED {src} -> {dst}")


def compare_images(new: Path, refs: list, n: int, seed: int) -> None:
    import numpy as np
    from PIL import Image
    with open(new / "train_val" / "manifest_train_val.csv", newline="", encoding="utf-8") as f:
        paths = [r["path"] for r in csv.DictReader(f) if r["dataset"] in ("cwru", "mfpt", "pu")]
    random.Random(seed).shuffle(paths)
    same = diff = missing = 0
    for p in paths[:n]:
        ref = next((r / "train_val" / p for r in refs if (r / "train_val" / p).is_file()), None)
        if ref is None:
            missing += 1                    # old test bearings (the v2 store keeps them in the test store), expected
            continue
        a = np.asarray(Image.open(new / "train_val" / p).convert("RGB"))
        b = np.asarray(Image.open(ref).convert("RGB"))
        same += a.shape == b.shape and np.array_equal(a, b)
        diff += not (a.shape == b.shape and np.array_equal(a, b))
    print(f"IMAGES vs old jet store ({n} random images): identical {same}, different {diff}, "
          f"not in old store {missing} (old test bearings, expected)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, help="store that already has features (e.g. cwt_v3, phys3)")
    ap.add_argument("--new", required=True, help="newly built store (e.g. cwt_v3_jet)")
    ap.add_argument("--copy-features", action="store_true", help="copy only if EVERYTHING matches")
    ap.add_argument("--ref-v2", nargs="*", default=[], help="(optional) old jet stores for pixel comparison")
    ap.add_argument("--images", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    old, new = Path(a.old), Path(a.new)
    ok = compare_csv("folds.csv", old / "folds.csv", new / "folds.csv")
    for s in STORES:
        ok &= compare_csv(f"manifest_{s}.csv", old / s / f"manifest_{s}.csv", new / s / f"manifest_{s}.csv")
    ok &= compare_info(old, new)
    if a.ref_v2:
        compare_images(new, [Path(r) for r in a.ref_v2], a.images, a.seed)
    if not ok:
        print("\nNo match -> features NOT copied. Run --features-only for the new store; if folds.csv differs,"
              " rebuild cv_folds_v3.csv too.")
        return 1
    print("\nSame windows and signals in both stores -> features and cv_folds_v3.csv can be reused.")
    if a.copy_features:
        copy_features(old, new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
