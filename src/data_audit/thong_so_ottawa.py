"""thong_so_ottawa.py - CHI DOC: tim thong so vong bi (hinh hoc) cua bo Ottawa UORED-VAFCLS de tinh tan so loi (v7).

  python thong_so_ottawa.py
  python thong_so_ottawa.py --ottawa "D:\\duong\\dan\\khac"

Viec script lam (khong sua, khong ghi gi vao thu muc du lieu):
  1. Dem file theo duoi; liet ke moi file KHONG phai .mat (README, PDF, Word, Excel, txt...).
  2. Doc chu trong cac file do (txt/md/csv/json; docx/xlsx bang zipfile; pdf neu co pypdf hoac PyPDF2)
     va in cac dong co tu khoa vong bi (bearing, 6203, NSK, SKF, ball, pitch, BPFO, ...).
  3. Mo 2 file .mat: in ten bien, kich thuoc, thong ke tung cot (de biet cot nao la rung, cot nao la toc do),
     va moi bien dang chu (co the chua mo ta).
Ket qua in ra man hinh va ghi vao ottawa_thong_so.txt (thu muc hien tai). Gui file txt nay cho Claude.
Khong dung scikit-learn / pandas.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT = (r"C:\Users\Admin\Downloads\Ottawa\University of Ottawa Rolling-element Dataset – Vibration and "
           r"Acoustic Faults under Constant Load and Speed conditions (UORED-VAFCLS)")
KEYS = re.compile(r"bearing|vong bi|62\d\d|ER\s?\d+K|NSK|SKF|FAG|NTN|ball|roller|pitch|diameter|contact angle|"
                  r"BPF|BSF|FTF|cage|outer race|inner race|accelerometer|sampling|rpm|load", re.I)
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s); OUT.append(s)


def text_of(p: Path) -> str:
    suf = p.suffix.lower()
    try:
        if suf in (".txt", ".md", ".csv", ".json", ".m", ".py", ".rtf", ".html", ".htm", ".xml"):
            return p.read_text(encoding="utf-8", errors="ignore")
        if suf == ".docx":
            with zipfile.ZipFile(p) as z:
                return re.sub(r"<[^>]+>", " ", z.read("word/document.xml").decode("utf-8", "ignore"))
        if suf == ".xlsx":
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if n.startswith("xl/sharedStrings") or n.startswith("xl/worksheets/")]
                return " ".join(re.sub(r"<[^>]+>", " ", z.read(n).decode("utf-8", "ignore")) for n in names)
        if suf == ".pdf":
            for mod in ("pypdf", "PyPDF2"):
                try:
                    lib = __import__(mod)
                    r = lib.PdfReader(str(p))
                    return "\n".join((pg.extract_text() or "") for pg in r.pages)
                except ImportError:
                    continue
            return "[khong co pypdf/PyPDF2 de doc PDF: hay mo file nay bang tay va tim muc 'bearing']"
    except Exception as e:                                    # noqa: BLE001 - chi la script doc
        return f"[loi doc file: {e}]"
    return ""


def show_mat(p: Path) -> None:
    say(f"\n--- {p.name}")
    try:
        from scipy.io import loadmat
        d = {k: v for k, v in loadmat(str(p)).items() if not k.startswith("__")}
    except NotImplementedError:                               # .mat v7.3 (HDF5)
        import h5py
        with h5py.File(p, "r") as f:
            d = {k: np.array(f[k]) for k in f.keys()}
    for k, v in d.items():
        v = np.asarray(v)
        say(f"  bien '{k}': kich thuoc {v.shape}, kieu {v.dtype}")
        if v.dtype.kind in "US" or v.dtype == object:
            say(f"    noi dung: {str(v.ravel()[:5])[:400]}")
        elif v.ndim == 2 and min(v.shape) <= 10 and v.size > 100:
            a = v if v.shape[0] > v.shape[1] else v.T
            for c in range(a.shape[1]):
                col = a[:, c].astype(float)
                say(f"    cot {c}: TB {col.mean():.4g} | SD {col.std():.4g} | min {col.min():.4g} | max {col.max():.4g} | "
                    f"so gia tri khac nhau {len(np.unique(col[:20000]))}")
        elif v.size <= 20:
            say(f"    gia tri: {v.ravel().tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ottawa", default=DEFAULT)
    a = ap.parse_args()
    root = Path(a.ottawa)
    if not root.is_dir():
        sys.exit(f"khong thay thu muc {root}")
    files = [p for p in root.rglob("*") if p.is_file()]
    say(f"Thu muc: {root}\nTong {len(files)} file; theo duoi: {dict(Counter(p.suffix.lower() for p in files))}")
    docs = [p for p in files if p.suffix.lower() != ".mat"]
    say(f"\n=== {len(docs)} file khong phai .mat")
    for p in docs:
        say(f"  {p.relative_to(root)}  ({p.stat().st_size / 1024:.1f} KB)")
    say("\n=== Dong co tu khoa vong bi trong cac file tai lieu")
    for p in docs:
        t = text_of(p)
        if t.startswith("["):
            say(f"  {p.name}: {t}"); continue
        hits = [ln.strip() for ln in re.split(r"[\r\n]+", t) if KEYS.search(ln)]
        if hits:
            say(f"\n  >> {p.name} ({len(hits)} dong)")
            for ln in hits[:60]:
                say(f"     {ln[:300]}")
    mats = sorted(p for p in files if p.suffix.lower() == ".mat")
    say(f"\n=== {len(mats)} file .mat; mo thu 2 file dau (H_1_0 neu co)")
    pick = [p for p in mats if p.stem.startswith("H_1")][:1] + [p for p in mats if not p.stem.startswith("H_")][:1]
    for p in (pick or mats[:2]):
        show_mat(p)
    Path("ottawa_thong_so.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\nDa ghi ottawa_thong_so.txt - gui file nay cho Claude.")


if __name__ == "__main__":
    main()
