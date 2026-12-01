# -*- coding: utf-8 -*-
"""Split the bearing groups of the train_val store into K folds (hand-written StratifiedGroupKFold).

Stratification is per group (one physical bearing, one label), not per image, so it is simply dealing the
groups of each stratum evenly over K folds; sklearn is not needed.

Stratum = (dataset, class, kind):
    PU:   'real' (run-to-failure damage: KA04/15/16/22/30, KI04/14/16/17/18/21) | 'art' (artificial) | 'healthy'
    CWRU: fault size (7/14/21/28 mils) from group_id (B_14, IR_28, OR@6_14); Normal = load level
    other: the class
Rare kinds (e.g. PU real) are dealt first so they spread evenly.

Input: <data_root>/folds.csv from prepare_data.py; groups with split == test are left out.
Output: cv_folds.csv (dataset, group_id, label, stratum, fold) for train.py --cv-folds <file> --fold k.
The file is frozen: every CV step uses the same one.

    python make_cv_folds.py --data-root C:\\...\\cwt_v2 --k 5 --seed 42 --out cv_folds.csv
    python make_cv_folds.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# Copy of prepare_data.PU_REAL_DAMAGE, so this script runs without pywt/matplotlib.
PU_REAL_DAMAGE = {"KA04", "KA15", "KA16", "KA22", "KA30", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}
FIELDS = ["dataset", "group_id", "label", "stratum", "fold"]


def kind_of(dataset: str, label: str, group_id: str) -> str:
    if label == "normal":
        return "healthy"
    if dataset == "pu":
        return "real" if group_id in PU_REAL_DAMAGE else "art"
    if dataset == "cwru":
        m = re.search(r"_(\d{1,2})$", group_id)          # B_14, IR_28, OR@6_14 (also record ids like 1730_B_14)
        return f"size{m.group(1)}" if m else "unknown"
    return label


def read_groups(folds_csv: Path) -> List[dict]:
    with open(folds_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] != "test"]
    if not rows:
        raise SystemExit(f"{folds_csv}: no groups outside test")
    for r in rows:
        r["kind"] = kind_of(r["dataset"], r["label"], r["group_id"])
        r["n_files"] = int(r.get("n_files") or 1)
    return rows


def deal(rows: List[dict], k: int, seed: int) -> Dict[Tuple[str, str], int]:
    """Assign a fold to each group.

    Within each (dataset, class), kinds go from rarest to most common; each group goes to the fold with the
    fewest groups of that (dataset, class), ties broken by fewest of the same kind, then fewest files, then seed.
    """
    rng = random.Random(seed)
    by_dl: Dict[Tuple[str, str], Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_dl[(r["dataset"], r["label"])][r["kind"]].append(r)
    files_per_fold = [0] * k
    out: Dict[Tuple[str, str], int] = {}
    for dl in sorted(by_dl):
        kinds = by_dl[dl]
        n_dl = [0] * k
        for kind in sorted(kinds, key=lambda kd: (len(kinds[kd]), kd)):
            grp = sorted(kinds[kind], key=lambda r: r["group_id"])
            rng.shuffle(grp)
            n_kind = [0] * k
            for r in grp:
                order = list(range(k))
                rng.shuffle(order)
                f = min(order, key=lambda j: (n_dl[j], n_kind[j], files_per_fold[j]))
                out[(r["dataset"], r["group_id"])] = f
                n_dl[f] += 1
                n_kind[f] += 1
                files_per_fold[f] += r["n_files"]
    return out


def link_bearings(rows: List[dict], assign: Dict[Tuple[str, str], int]) -> int:
    """Put '<bearing>__<class>' groups of one physical bearing (Ottawa H_1_0 and I_1_1) in the same fold.

    Otherwise one bearing could sit in both train and val. Returns the number of groups moved.
    """
    by_phys: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        if "__" in r["group_id"]:
            by_phys[(r["dataset"], r["group_id"].rsplit("__", 1)[0])].append(r)
    moved = 0
    for grp in by_phys.values():
        faults = sorted((r for r in grp if r["label"] != "normal"), key=lambda r: r["group_id"])
        if not faults:
            continue
        f = assign[(faults[0]["dataset"], faults[0]["group_id"])]
        for r in grp:
            key = (r["dataset"], r["group_id"])
            if assign[key] != f:
                assign[key] = f
                moved += 1
    return moved


def deal_with_base(rows: List[dict], k: int, seed: int, base_csv: Path) -> Tuple[Dict[Tuple[str, str], int], int]:
    """--base: keep the folds of groups already in the old cv_folds.csv and only deal the new ones.

    New CV results then compare pairwise with the old ones on the same bearings.
    """
    with open(base_csv, newline="", encoding="utf-8") as f:
        base = {(r["dataset"], r["group_id"]): int(r["fold"]) for r in csv.DictReader(f)}
    if not base:
        raise SystemExit(f"{base_csv}: empty")
    if sorted(set(base.values())) != list(range(k)):
        raise SystemExit(f"{base_csv} has folds {sorted(set(base.values()))}, not --k {k}")
    keys = {(r["dataset"], r["group_id"]) for r in rows}
    gone = sorted(set(base) - keys)
    if gone:
        raise SystemExit(f"{len(gone)} groups of {base_csv} are NOT in the new store's folds.csv, e.g. {gone[:5]} -> "
                         "the new store lacks old bearings, cannot keep their folds")
    new_rows = [r for r in rows if (r["dataset"], r["group_id"]) not in base]
    assign = dict(base)
    if new_rows:
        assign.update(deal(new_rows, k, seed))
    return assign, len(new_rows)


def summarize(rows: List[dict], assign: Dict[Tuple[str, str], int], k: int) -> Tuple[str, List[str]]:
    warn: List[str] = []
    strata = Counter((r["dataset"], r["label"], r["kind"]) for r in rows)
    lines = [f"{'set':<7}{'class':<8}{'kind':<9}{'grps':>5}  " + " ".join(f"f{j}" for j in range(k))]
    for s in sorted(strata):
        c = Counter(assign[(r["dataset"], r["group_id"])] for r in rows if (r["dataset"], r["label"], r["kind"]) == s)
        lines.append(f"{s[0]:<7}{s[1]:<8}{s[2]:<9}{strata[s]:>5}  " + " ".join(f"{c.get(j, 0):>2}" for j in range(k)))
        if strata[s] < k and s[0] != "cwru":      # expected for CWRU: one bearing per fault size
            warn.append(f"stratum {s} has only {strata[s]} groups < {k} folds: {k - strata[s]} folds have none of it in val")
    dl = Counter((r["dataset"], r["label"]) for r in rows)
    for (d, lab), n in sorted(dl.items()):
        if n == 1:
            warn.append(f"({d}, {lab}) has only 1 group: its fold will have NO ({d}, {lab}) in train")
    files = Counter()
    for r in rows:
        files[assign[(r["dataset"], r["group_id"])]] += r["n_files"]
    lines.append("files per fold: " + " ".join(f"f{j}={files[j]}" for j in range(k)))
    for j in range(k):
        real = sorted(r["group_id"] for r in rows if r["kind"] == "real" and assign[(r["dataset"], r["group_id"])] == j)
        lines.append(f"  fold {j}: PU real damage in val = {real}")
    return "\n".join(lines), warn


def write(path: Path, rows: List[dict], assign: Dict[Tuple[str, str], int]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["label"], r["group_id"])):
            w.writerow({"dataset": r["dataset"], "group_id": r["group_id"], "label": r["label"],
                        "stratum": f"{r['dataset']}/{r['label']}/{r['kind']}",
                        "fold": assign[(r["dataset"], r["group_id"])]})


def read_cv_folds(path: str) -> Dict[str, int]:
    """{'<dataset>:<group_id>': fold}."""
    with open(path, newline="", encoding="utf-8") as f:
        return {f"{r['dataset']}:{r['group_id']}": int(r["fold"]) for r in csv.DictReader(f)}


def selftest() -> None:
    import tempfile
    rows = []
    for g in ["K001", "K002", "K003", "K004", "K005", "K006"]:
        rows.append(dict(dataset="pu", label="normal", group_id=g, split="train", n_files=80))
    for g in ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09", "KA04", "KA16", "KA22", "KA15", "KA30"]:
        rows.append(dict(dataset="pu", label="outer", group_id=g, split="test" if g in ("KA15", "KA30") else "train",
                         n_files=80))
    for g in ["KI01", "KI03", "KI05", "KI07", "KI08", "KI04", "KI14", "KI16", "KI18", "KI21", "KI17"]:
        rows.append(dict(dataset="pu", label="inner", group_id=g, split="test" if g == "KI17" else "val", n_files=80))
    for g in ["B_7", "B_14", "B_21", "IR_7", "IR_14", "IR_21", "IR_28", "OR@6_7", "OR@6_14", "OR@6_21", "OR@3_7"]:
        lab = {"B": "ball", "IR": "inner", "OR@6": "outer", "OR@3": "outer"}[g.rsplit("_", 1)[0]]
        rows.append(dict(dataset="cwru", label=lab, group_id=g, split="train", n_files=4))
    rows.append(dict(dataset="cwru", label="normal", group_id="1730_Normal", split="train", n_files=1))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "folds.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "label", "group_id", "split", "n_files", "record_ids"])
            w.writeheader()
            for r in rows:
                w.writerow({**r, "record_ids": r["group_id"]})
        g = read_groups(p)
        assert len(g) == len(rows) - 3 and not any(r["group_id"] in ("KA15", "KA30", "KI17") for r in g)
        a = deal(g, 5, 42)
        assert a == deal(g, 5, 42), "not reproducible"
        assert set(a.values()) == set(range(5))
        real = Counter(a[("pu", r["group_id"])] for r in g if r["kind"] == "real")
        assert max(real.values()) - min(real.get(j, 0) for j in range(5)) <= 1, real   # 8 real groups -> 1-2 per fold
        for dl in {(r["dataset"], r["label"]) for r in g}:
            c = Counter(a[(r["dataset"], r["group_id"])] for r in g if (r["dataset"], r["label"]) == dl)
            assert max(c.values()) - min(c.get(j, 0) for j in range(5)) <= 1, (dl, c)
        assert kind_of("cwru", "outer", "OR@6_14") == "size14" and kind_of("cwru", "inner", "1730_IR_28") == "size28"
        out = Path(td) / "cv.csv"
        write(out, g, a)
        m = read_cv_folds(str(out))
        assert len(m) == len(g) and m["pu:KA22"] == a[("pu", "KA22")]
        txt, warn = summarize(g, a, 5)
        assert any("(cwru, normal)" in w for w in warn) and not any("size" in w for w in warn), warn
        print(txt)
        base_csv = Path(td) / "cv_base.csv"
        write(base_csv, g, a)
        new = [dict(dataset="ottawa", label=lab, group_id=f"{i}__{lab}", n_files=2, kind=lab)
               for lab, ids in (("inner", range(1, 6)), ("ball", range(11, 16))) for i in ids]
        new += [dict(dataset="ottawa", label="normal", group_id=f"{i}__normal", n_files=1, kind="normal")
                for i in list(range(1, 6)) + list(range(11, 16))]
        new += [dict(dataset="ottawa", label="normal", group_id=str(i), n_files=1, kind="normal") for i in range(16, 21)]
        a2, n_new = deal_with_base(g + new, 5, 42, base_csv)
        link_bearings(g + new, a2)
        assert n_new == len(new) and all(a2[key] == f for key, f in a.items()), "an old group changed fold"
        for i in list(range(1, 6)) + list(range(11, 16)):
            assert len({a2[("ottawa", r["group_id"])] for r in new if r["group_id"].split("__")[0] == str(i)}) == 1
        for lab in ("inner", "ball"):
            assert sorted(a2[("ottawa", r["group_id"])] for r in new if r["label"] == lab) == [0, 1, 2, 3, 4]
        try:
            deal_with_base(g[1:] + new, 5, 42, base_csv)
            raise AssertionError("missing old groups must stop")
        except SystemExit:
            pass
    print("SELFTEST PASS (make_cv_folds)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="image store folder containing folds.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="cv_folds.csv")
    ap.add_argument("--force", action="store_true", help="overwrite an existing cv_folds.csv (old CV results lose comparability)")
    ap.add_argument("--base", help="OLD cv_folds.csv: keep folds of existing groups, deal only new groups")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest or not a.data_root:
        selftest()
        return
    out = Path(a.out)
    if out.is_file() and not a.force:
        raise SystemExit(f"{out} already exists (frozen). Use --force to really re-split.")
    rows = read_groups(Path(a.data_root) / "folds.csv")
    if a.base:
        if Path(a.base).resolve() == out.resolve():
            raise SystemExit("--base and --out must be different files (never overwrite the old cv_folds.csv)")
        assign, n_new = deal_with_base(rows, a.k, a.seed, Path(a.base))
        print(f"--base {a.base}: kept folds of {len(rows) - n_new} old groups, dealt {n_new} new groups")
        frozen = {key: assign[key] for key in assign if "__" not in key[1]}
    else:
        assign, frozen = deal(rows, a.k, a.seed), {}
    moved = link_bearings(rows, assign)
    assert all(assign[key] == f for key, f in frozen.items()), "link_bearings must not move old groups"
    if moved:
        print(f"Moved {moved} healthy groups into the fold of their bearing's fault group (Ottawa)")
    write(out, rows, assign)
    txt, warn = summarize(rows, assign, a.k)
    print(txt)
    for w in warn:
        print("WARNING:", w)
    print(f"Wrote {out}: {len(rows)} groups, {a.k} folds")


if __name__ == "__main__":
    main(sys.argv[1:])
