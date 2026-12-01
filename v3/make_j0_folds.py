# -*- coding: utf-8 -*-
"""Build cv_folds_v3_j0.csv: cv_folds_v3.csv with the 13 old test bearings set to fold -1.

Those bearings are in cv_folds_v3.csv but not in the 55-group stage-A cv_folds.csv. Fold -1 groups go into
neither train nor val (dataset.split_cv); train.py --phase crossreport --cross-excluded scores them.
All other folds stay as they are, so J0 compares directly with A2 and J1.

    python -X utf8 make_j0_folds.py --cv cv_folds_v3.csv --base cv_folds.csv --out cv_folds_v3_j0.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

DATASETS = ("cwru", "mfpt", "pu")
# old test bearings named in results/ket_qua_test_cuoi.md (MFPT there only lists 3 fault records + baseline_2)
EXPECTED_NAMED = {"cwru:1772_Normal", "cwru:B_21", "cwru:IR_28", "cwru:OR@6_14", "mfpt:baseline_2",
                  "pu:K002", "pu:KA15", "pu:KA30", "pu:KI04", "pu:KI17"}


def read(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make(cv: Path, base: Path, out: Path, expect: int) -> list:
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting (delete it by hand if you are sure)")
    rows, base_keys = read(cv), {(r["dataset"], r["group_id"]) for r in read(base)}
    keys = {(r["dataset"], r["group_id"]) for r in rows}
    gone = base_keys - keys
    if gone:
        raise SystemExit(f"{len(gone)} groups of {base} are missing from {cv}, e.g. {sorted(gone)[:3]} -> wrong pair of files")
    extra = [r for r in rows if r["dataset"] in DATASETS and (r["dataset"], r["group_id"]) not in base_keys]
    names = {f"{r['dataset']}:{r['group_id']}" for r in extra}
    if len(extra) != expect:
        raise SystemExit(f"Found {len(extra)} new groups, expected exactly {expect}: {sorted(names)}")
    miss = EXPECTED_NAMED - names
    if miss:
        raise SystemExit(f"Known old test bearings missing: {sorted(miss)} -> check {base}")
    for r in extra:
        r["fold"] = "-1"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kept = [r for r in rows if r["fold"] != "-1"]
    print(f"Wrote {out}: {len(rows)} groups, {len(extra)} at fold -1, {len(kept)} unchanged")
    for r in sorted(extra, key=lambda r: (r["dataset"], r["group_id"])):
        print(f"   fold -1: {r['dataset']}:{r['group_id']} ({r['label']})")
    return extra


def selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = ["dataset", "group_id", "label", "stratum", "fold"]
        base = [{"dataset": "cwru", "group_id": "IR_21", "label": "inner", "stratum": "x", "fold": "0"},
                {"dataset": "pu", "group_id": "KI07", "label": "inner", "stratum": "x", "fold": "3"}]
        new = [{"dataset": d, "group_id": g, "label": "x", "stratum": "x", "fold": "1"}
               for d, g in (k.split(":") for k in sorted(EXPECTED_NAMED))]
        new += [{"dataset": "mfpt", "group_id": f"Fault_{i}", "label": "x", "stratum": "x", "fold": "2"} for i in range(3)]
        ott = [{"dataset": "ottawa", "group_id": "6__outer", "label": "outer", "stratum": "x", "fold": "4"}]
        for name, rows in (("b.csv", base), ("v3.csv", base + new + ott)):
            with open(td / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=f)
                w.writeheader()
                w.writerows(rows)
        make(td / "v3.csv", td / "b.csv", td / "j0.csv", 13)
        got = {(r["dataset"], r["group_id"]): r["fold"] for r in read(td / "j0.csv")}
        assert got[("cwru", "IR_21")] == "0" and got[("pu", "KI07")] == "3" and got[("ottawa", "6__outer")] == "4"
        assert sum(v == "-1" for v in got.values()) == 13
        for bad in (lambda: make(td / "v3.csv", td / "b.csv", td / "j0.csv", 13),        # refuses to overwrite
                    lambda: make(td / "v3.csv", td / "b.csv", td / "j1.csv", 12)):       # wrong group count
            try:
                bad()
                raise AssertionError("should have stopped")
            except SystemExit:
                pass
    print("SELFTEST make_j0_folds PASS")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv", default="cv_folds_v3.csv")
    ap.add_argument("--base", default="cv_folds.csv", help="stage-A cv_folds.csv with 55 groups")
    ap.add_argument("--out", default="cv_folds_v3_j0.csv")
    ap.add_argument("--expect", type=int, default=13)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    make(Path(a.cv), Path(a.base), Path(a.out), a.expect)
    return 0


if __name__ == "__main__":
    sys.exit(main())
