# -*- coding: utf-8 -*-
"""Print the folder structure of the external datasets (Ottawa, HUST) to help write external_datasets.json.

Read-only. Prints (and writes to a text file):
  1. Folder tree with file counts per extension and up to --max-files sample names.
  2. Extension statistics and total size.
  3. Contents of a few sample files per type: .mat variables (scipy, or h5py for v7.3), first lines and
     column count of .csv/.txt, sheets of .xlsx (needs openpyxl), entries of .zip.

    python inspect_external.py --dirs "D:\\data\\HUST" "D:\\data\\Ottawa" --out data_structure.txt
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

OUT = io.StringIO()


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def peek_mat(f: Path) -> None:
    try:
        from scipy.io import loadmat, whosmat
        for name, shape, cls in whosmat(str(f)):
            p(f"      var {name!r}: shape {shape}, type {cls}")
        d = loadmat(str(f), squeeze_me=True)
        for k, v in d.items():
            if k.startswith("__"):
                continue
            if hasattr(v, "dtype") and v.dtype.names:          # struct
                p(f"      struct {k!r}: fields {list(v.dtype.names)}")
            elif hasattr(v, "shape") and getattr(v, "size", 0) and v.size <= 5:
                p(f"      {k!r} = {v!r}")
        return
    except NotImplementedError:
        pass                                                   # MAT v7.3 -> HDF5
    except Exception as e:  # noqa: BLE001
        p(f"      (scipy cannot read it: {e})")
    try:
        import h5py
        with h5py.File(f, "r") as h:
            h.visititems(lambda n, o: p(f"      h5 {n}: {getattr(o, 'shape', '')} {getattr(o, 'dtype', '')}"))
    except Exception as e:  # noqa: BLE001
        p(f"      (h5py cannot read it: {e})")


def peek_csv(f: Path) -> None:
    try:
        with open(f, "r", encoding="utf-8", errors="replace", newline="") as fh:
            head = [next(fh, "") for _ in range(3)]
        for i, line in enumerate(head):
            p(f"      line {i + 1}: {line.rstrip()[:200]}")
        try:
            dialect = csv.Sniffer().sniff(head[0]) if head[0] else csv.excel
            p(f"      columns ~ {len(next(csv.reader([head[0]], dialect)))} (delimiter {dialect.delimiter!r})")
        except csv.Error:
            p(f"      columns ~ {len(head[0].split())} (whitespace)")
        size = f.stat().st_size
        avg = max(1, sum(len(x) for x in head) // max(1, len([x for x in head if x])))
        p(f"      estimated ~ {size // avg:,} lines")
    except Exception as e:  # noqa: BLE001
        p(f"      (cannot read: {e})")


def peek_xlsx(f: Path) -> None:
    try:
        import openpyxl
        wb = openpyxl.load_workbook(f, read_only=True)
        for ws in wb.worksheets[:3]:
            p(f"      sheet {ws.title!r}: {ws.max_row} rows x {ws.max_column} columns")
            for r in ws.iter_rows(max_row=3, values_only=True):
                p(f"        {list(r)[:10]}")
    except Exception as e:  # noqa: BLE001
        p(f"      (cannot read, needs openpyxl: {e})")


def peek_zip(f: Path) -> None:
    try:
        with zipfile.ZipFile(f) as z:
            names = z.namelist()
            p(f"      {len(names)} entries inside; extensions: {dict(Counter(Path(n).suffix.lower() for n in names).most_common(8))}")
            for n in names[:20]:
                p(f"        {n}")
    except Exception as e:  # noqa: BLE001
        p(f"      (cannot open zip: {e})")


PEEK = {".mat": peek_mat, ".csv": peek_csv, ".txt": peek_csv, ".xlsx": peek_xlsx, ".zip": peek_zip}


def inspect(root: Path, max_files: int, max_peek: int) -> None:
    p("=" * 100)
    p(f"FOLDER: {root}")
    if not root.is_dir():
        p("  !! does not exist or is not a folder")
        return
    ext_n, ext_size = Counter(), Counter()
    samples = defaultdict(list)
    p("\n--- Folder tree ---")
    for d, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        depth = len(Path(d).relative_to(root).parts)
        ind = "  " * depth
        c = Counter(Path(x).suffix.lower() or "(no ext)" for x in files)
        p(f"{ind}[{Path(d).name}]  {len(files)} file {dict(c) if c else ''}")
        for x in files[:max_files]:
            fp = Path(d) / x
            sz = fp.stat().st_size
            p(f"{ind}   {x}  ({human(sz)})")
        if len(files) > max_files:
            p(f"{ind}   ... and {len(files) - max_files} more files")
        for x in files:
            fp = Path(d) / x
            e = fp.suffix.lower()
            ext_n[e] += 1
            ext_size[e] += fp.stat().st_size
            if e in PEEK and len(samples[e]) < max_peek:
                samples[e].append(fp)
    p("\n--- By extension ---")
    for e, n in ext_n.most_common():
        p(f"  {e or '(no ext)':<12} {n:>7} files {human(ext_size[e]):>10}")
    p(f"  TOTAL {sum(ext_n.values())} files, {human(sum(ext_size.values()))}")
    p("\n--- Sample file contents ---")
    for e, fs in samples.items():
        for fp in fs:
            p(f"  {fp.relative_to(root)}  ({human(fp.stat().st_size)})")
            PEEK[e](fp)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="data folders (Ottawa, HUST, ...)")
    ap.add_argument("--out", default="data_layout.txt")
    ap.add_argument("--max-files", type=int, default=8, help="sample file names printed per folder")
    ap.add_argument("--max-peek", type=int, default=3, help="sample files inspected per extension")
    a = ap.parse_args(argv)
    for d in a.dirs:
        inspect(Path(d), a.max_files, a.max_peek)
    Path(a.out).write_text(OUT.getvalue(), encoding="utf-8")
    print(f"\nWrote {Path(a.out).resolve()}.")


if __name__ == "__main__":
    main(sys.argv[1:])
