# -*- coding: utf-8 -*-
"""Copy rig web exports (web_giam_sat.py) into the data folder layout that score_rig.py / adapt_rig.py read.

Each export folder <label>_<bearing>_{cat10s|toanbo}_<time>_<rpm>rpm/ holds piezo.wav, mic.wav and
thong_tin.json. score_rig.py needs instead:
    <data>/<label>_b<id>_lap<n>_<rpm>rpm_piezo.wav + .json (fs, rpm, label)   main session
    <data>/nhieu/...                                                           noise session
    <data>/kiem_tra/kt<k>_....wav + .json                                      check files (check_recordings.py)
The export does not know the mount number (lap) or the session, so they come from a small CSV map:

    python import_rig_exports.py --src D:\\xuat_gian --dst C:\\AIP491\\du_lieu_608
        -> first run: writes D:\\xuat_gian\\lap_map.csv (one row per export). Fill in "lap" (1 or 2),
           "session" (empty = main, nhieu, kiem_tra) and for kiem_tra the "name" (e.g. kt3_b01_gain11).
           "include" = 0 leaves a row out (e.g. a trial run). Then run again:
    python import_rig_exports.py --src D:\\xuat_gian --dst C:\\AIP491\\du_lieu_608          (dry run: prints the plan)
    python import_rig_exports.py --src D:\\xuat_gian --dst C:\\AIP491\\du_lieu_608 --apply  (copies)

Rules: the WAV bytes are copied unchanged (sha256 kept in the JSON); nothing is ever overwritten; label
'thu' (trial) or an empty label is refused for main/noise; the label in the CSV may only fill a missing
JSON label, not change one. Protocol warnings (rpm band, drift > 1%, lost packets, loose-wire samples) are
printed and written to import_log.csv, never used to drop files: re-recording is a decision for the log
(so_ghi.csv), made for a written technical reason. The anh_cwt/ images are not copied (other CWT).

    python import_rig_exports.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import rig_io

MAP_NAME = "lap_map.csv"
MAP_COLS = ("folder", "nhan", "ma_vong_bi", "rpm_trung_vi", "bat_dau", "thoi_luong_s", "lap", "session", "name",
            "gain", "include", "ghi_chu")
SESSIONS = {"": "", "chinh": "", "main": "", "nhieu": "nhieu", "noise": "nhieu", "kiem_tra": "kiem_tra",
            "check": "kiem_tra"}
SPEEDS = (1730, 1797)            # score_rig.RPM_LEVELS (kept here so this script needs no torch)
KT_RE = re.compile(r"^(kt1|kt2|kt3|kt4|kt5|kt6|kt7a|kt7b)_[A-Za-z0-9_-]*$", re.I)
LOG_NAME = "import_log.csv"


def rpm_tag(rpm: float) -> int:
    """Nearest protocol speed if within 1% (names like ..._1797rpm_...), else the rounded value."""
    near = min(SPEEDS, key=lambda s: abs(s - rpm))
    return near if abs(near - rpm) <= rig_io.RPM_DRIFT_MAX * near else int(round(rpm))


def read_map(path: Path) -> Dict[str, dict]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    except (csv.Error, IndexError):
        dialect = csv.excel
    out = {}
    for r in csv.DictReader(io.StringIO(text), dialect=dialect):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        if r.get("folder"):
            out[r["folder"]] = r
    return out


def write_template(path: Path, exports: List[Path], root: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=MAP_COLS)
        w.writeheader()
        for e in exports:
            _, meta = rig_io.read_export(e)
            w.writerow({"folder": e.relative_to(root).as_posix(), "nhan": meta.get("nhan", ""),
                        "ma_vong_bi": meta.get("ma_vong_bi", ""), "rpm_trung_vi": meta.get("rpm_trung_vi", ""),
                        "bat_dau": meta.get("bat_dau", ""), "thoi_luong_s": meta.get("thoi_luong_s", ""),
                        "lap": "", "session": "", "name": "", "gain": "", "include": "1", "ghi_chu": ""})


def plan_one(exp: Path, row: dict, dst: Path) -> Tuple[Optional[dict], List[str], List[str]]:
    """(copy plan or None, errors, warnings) for one export folder."""
    errs, warns = [], []
    wav, meta = rig_io.read_export(exp)
    m = rig_io.normalize_meta(meta)
    session = SESSIONS.get(row.get("session", "").lower())
    if session is None:
        return None, [f"session '{row['session']}' must be empty, nhieu or kiem_tra"], warns
    label, bearing = m["label"], m["bearing"]
    csv_label = row.get("nhan", "").lower()
    if csv_label and csv_label != (m["label_raw"] or ""):
        if label is not None:
            errs.append(f"label in the CSV ({csv_label}) differs from thong_tin.json ({label}); the CSV may only "
                        "fill a missing label")
        elif csv_label in rig_io.LABELS:
            label = csv_label
            warns.append(f"label '{csv_label}' taken from the CSV (thong_tin.json had '{m['label_raw']}')")
    csv_b = rig_io.bearing_id(row.get("ma_vong_bi", ""))
    if csv_b and csv_b != bearing:
        if bearing is not None:
            errs.append(f"bearing in the CSV ({csv_b}) differs from thong_tin.json ({bearing})")
        else:
            bearing = csv_b
            warns.append(f"bearing {csv_b} taken from the CSV")
    if m["fs"] is None:
        errs.append("thong_tin.json has no fs_piezo_Hz")
    if session == "kiem_tra":
        name = row.get("name", "")
        if not KT_RE.match(name):
            errs.append(f"kiem_tra needs a name starting with kt1..kt7b_ (got '{name}')")
        stems = {"piezo": name}
    else:
        if label is None:
            errs.append(f"label '{m['label_raw'] or '-'}' is not normal/outer/inner/ball (trial runs: include = 0)")
        if bearing is None:
            errs.append(f"bearing '{meta.get('ma_vong_bi', '')}' is not b<id>")
        if m["rpm"] is None or m["rpm"] <= 0:
            errs.append("thong_tin.json has no rpm_trung_vi > 0")
        lap = row.get("lap", "")
        if not lap.isdigit() or int(lap) < 1:
            errs.append(f"lap must be 1, 2, ... (got '{lap}')")
        if errs:
            return None, errs, warns
        base = f"{label}_{bearing}_lap{int(lap)}_{rpm_tag(m['rpm'])}rpm"
        stems = {"piezo": f"{base}_piezo", "mic": f"{base}_mic"}
    if errs:
        return None, errs, warns
    warns += [rig_io_text(k, kw) for k, kw in rig_io.rig_checks({**m, "label": label})]
    fs_hdr, x, _ = rig_io.read_wav(wav)
    dr = rig_io.dropout_stats(x, fs_hdr)
    if dr and dr["n_bad"]:
        warns.append(f"{dr['frac']:.2%} bad piezo samples (0 V / rail / broken, longest {dr['longest_ms']:g} ms): "
                     "loose wire?")
    if abs(fs_hdr - (m["fs"] or 0)) > 1:
        warns.append(f"WAV header fs {fs_hdr} differs from thong_tin.json {m['fs']:g}")
    out_dir = dst / session if session else dst
    common = {"rpm": m["rpm"], "label": label, "rpm_min": m["rpm_min"], "rpm_max": m["rpm_max"],
              "source": "web_giam_sat", "export_folder": exp.name, "bat_dau": meta.get("bat_dau"),
              "thoi_luong_s": meta.get("thoi_luong_s"), "goi_mat": meta.get("goi_mat"), "bearing": bearing}
    if row.get("gain"):
        common["gain"] = float(row["gain"].replace(",", "."))
    if row.get("ghi_chu"):
        common["ghi_chu"] = row["ghi_chu"]
    files = []
    for ch, stem in stems.items():
        srcf = exp / (rig_io.EXPORT_PIEZO if ch == "piezo" else rig_io.EXPORT_MIC)
        if not srcf.is_file():
            if ch == "piezo":
                errs.append("piezo.wav missing")
            continue
        fs = m["fs"] if ch == "piezo" else float(meta.get("fs_mic_Hz") or rig_io.FS_MIC_NOMINAL)
        js = {"fs": fs, **common, "channel": ch, "sha256_source": rig_io.sha256_file(srcf)}
        if session == "kiem_tra" and (m["rpm"] or 0) <= 0:
            js.pop("rpm")
        files.append({"src": srcf, "wav": out_dir / f"{stem}.wav", "json": out_dir / f"{stem}.json", "meta": js})
    return {"export": exp, "files": files, "session": session or "main"}, errs, warns


def rig_io_text(key: str, kw: dict) -> str:
    from texts import t
    return t(key, "en", **kw)


def run(src: Path, dst: Path, map_path: Path, apply: bool, out=print) -> dict:
    exports = rig_io.find_exports(src)
    if not exports:
        raise SystemExit(f"No export folder (piezo.wav + thong_tin.json) under {src}")
    if not map_path.is_file():
        write_template(map_path, exports, src)
        out(f"Wrote {map_path} with {len(exports)} rows. Fill in lap / session (and name for kiem_tra), "
            "set include = 0 for trial runs, then run again.")
        return {"template": str(map_path), "n": len(exports)}
    rows = read_map(map_path)
    plans, problems, all_warns, skipped = [], [], [], []
    for e in exports:
        key = e.relative_to(src).as_posix()
        row = rows.get(key)
        if row is None:
            problems.append((key, ["not in the CSV map: add a row (or delete the map to rebuild it)"]))
            continue
        if row.get("include", "1") in ("0", "no", "khong"):
            skipped.append(key)
            continue
        p, errs, warns = plan_one(e, row, dst)
        if errs:
            problems.append((key, errs))
        if warns:
            all_warns.append((key, warns))
        if p and not errs:
            plans.append(p)
    targets = {}
    for p in plans:
        for f in p["files"]:
            k = str(f["wav"]).lower()
            if k in targets:
                problems.append((p["export"].name, [f"{f['wav'].name} is also the target of {targets[k]}"]))
            targets[k] = p["export"].name
            for q in (f["wav"], f["json"]):
                if q.exists():
                    problems.append((p["export"].name, [f"{q} exists: never overwritten (move it away first)"]))
    for p in plans:
        out(f"[{p['session']}] {p['export'].name}")
        for f in p["files"]:
            out(f"    -> {f['wav'].relative_to(dst)}  (+ .json)")
    for k, ws in all_warns:
        for w in ws:
            out(f"WARNING {k}: {w}")
    for k in skipped:
        out(f"skipped (include = 0): {k}")
    for k, es in problems:
        for x in es:
            out(f"ERROR {k}: {x}")
    res = {"n_plan": len(plans), "n_errors": sum(len(e) for _, e in problems), "skipped": skipped,
           "warnings": all_warns, "errors": problems, "applied": False}
    if problems:
        out("Nothing copied: fix the errors above first.")
        return res
    if not apply:
        out(f"Dry run: {len(plans)} recordings would be copied. Add --apply to copy.")
        return res
    log_rows = []
    for p in plans:
        for f in p["files"]:
            f["wav"].parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f["src"], f["wav"])
            if rig_io.sha256_file(f["wav"]) != f["meta"]["sha256_source"]:
                raise SystemExit(f"Copy of {f['src']} is not byte-identical: stop")
            f["json"].write_text(json.dumps(f["meta"], ensure_ascii=False, indent=2), encoding="utf-8")
            ws = dict(all_warns).get(p["export"].relative_to(src).as_posix(), [])
            log_rows.append({"file": f["wav"].relative_to(dst).as_posix(), "export_folder": p["export"].name,
                             "sha256": f["meta"]["sha256_source"], "warnings": " | ".join(ws)})
    log = dst / LOG_NAME
    new = not log.is_file()
    with open(log, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=("file", "export_folder", "sha256", "warnings"))
        if new:
            w.writeheader()
        w.writerows(log_rows)
    out(f"Copied {len(plans)} recordings into {dst}; log appended to {log.name}. Next: check so_ghi.csv, "
        "then score_rig.py.")
    res["applied"] = True
    return res


# ---------------------------------------------------------------- selftest
def _fake_export(root: Path, name: str, meta: dict, seconds: float = 2.0, gap: bool = False) -> Path:
    from scipy.io import wavfile
    d = root / name
    d.mkdir(parents=True)
    n = int(seconds * 20000)
    raw = np.clip(np.round(1861 + 40 * np.sin(np.arange(n) / 7)), 0, 4095).astype(np.int64)
    if gap:
        raw[1000:1500] = 0
    wavfile.write(str(d / "piezo.wav"), 20000, ((raw - 2048) * 16).astype(np.int16))
    wavfile.write(str(d / "mic.wav"), 16000, np.zeros(int(seconds * 16000), np.int16))
    (d / "anh_cwt").mkdir()
    base = {"loai": "toan bo luot chay", "bat_dau": "2026-12-01 09:00:00", "thoi_luong_s": seconds,
            "fs_piezo_Hz": 20000, "fs_mic_Hz": 16000, "rpm_min": 1790, "rpm_max": 1800,
            "goi_mat": {"1": 0, "2": 0, "3": 0}}
    (d / "thong_tin.json").write_text(json.dumps({**base, **meta}), encoding="utf-8")
    return d


def _selftest() -> None:
    tmp = Path(tempfile.mkdtemp())
    src, dst = tmp / "xuat", tmp / "du_lieu"
    _fake_export(src, "outer_b03_toanbo_20261201_090000_1797rpm", {"nhan": "outer", "ma_vong_bi": "b03",
                                                                     "rpm_trung_vi": 1796})
    _fake_export(src, "normal_b1_toanbo_20261201_091000_1731rpm", {"nhan": "normal", "ma_vong_bi": "b1",
                                                                     "rpm_trung_vi": 1731}, gap=True)
    _fake_export(src, "thu_toanbo_20261201_092000_360rpm", {"nhan": "thu", "ma_vong_bi": "", "rpm_trung_vi": 360,
                                                             "rpm_min": 340, "rpm_max": 380})
    _fake_export(src, "inner_b05_toanbo_20261201_093000_1797rpm", {"nhan": "", "ma_vong_bi": "b05",
                                                                     "rpm_trung_vi": 1797,
                                                                     "goi_mat": {"1": 2, "2": 0, "3": 0}})
    _fake_export(src, "normal_b01_cat10s_20261201_094000_0rpm", {"nhan": "normal", "ma_vong_bi": "b01",
                                                                   "rpm_trung_vi": 0})
    mp = src / MAP_NAME
    log: List[str] = []
    r = run(src, dst, mp, apply=False, out=log.append)
    assert r["n"] == 5 and mp.is_file() and not dst.exists()
    rows = read_map(mp)
    assert set(rows) == {p.name for p in src.iterdir() if p.is_dir()}
    # user fills the map (Excel style ';')
    fill = {"outer_b03": ("1", "", ""), "normal_b1_": ("2", "", ""), "thu_": ("", "", ""),
            "inner_b05": ("1", "nhieu", ""), "normal_b01_cat": ("", "kiem_tra", "kt3_b01_gain11")}
    lines = [";".join(MAP_COLS)]
    for k, row in rows.items():
        lap, ses, name = next(v for p, v in fill.items() if k.startswith(p))
        row.update(lap=lap, session=ses, name=name, include="0" if k.startswith("thu_") else "1")
        if k.startswith("inner"):
            row["nhan"] = "inner"           # fills the empty JSON label
        lines.append(";".join(row.get(c, "") for c in MAP_COLS))
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    log.clear()
    r = run(src, dst, mp, apply=False, out=log.append)
    assert r["n_errors"] == 0 and r["n_plan"] == 4 and not dst.exists(), "\n".join(log)
    wtxt = "\n".join(w for _, ws in r["warnings"] for w in ws)
    assert "bad piezo samples" in wtxt and "piezo 2" in wtxt and "taken from the CSV" in wtxt, wtxt
    r = run(src, dst, mp, apply=True, out=log.append)
    assert r["applied"]
    want = {"outer_b03_lap1_1797rpm_piezo.wav", "outer_b03_lap1_1797rpm_mic.wav", "normal_b01_lap2_1730rpm_piezo.wav",
            "normal_b01_lap2_1730rpm_mic.wav", "nhieu/inner_b05_lap1_1797rpm_piezo.wav",
            "nhieu/inner_b05_lap1_1797rpm_mic.wav", "kiem_tra/kt3_b01_gain11.wav"}
    got = {p.relative_to(dst).as_posix() for p in dst.rglob("*.wav")}
    assert got == want, got
    js = rig_io.read_json(dst / "outer_b03_lap1_1797rpm_piezo.json")
    assert js["fs"] == 20000 and js["rpm"] == 1796 and js["label"] == "outer"
    assert rig_io.read_json(dst / "outer_b03_lap1_1797rpm_mic.json")["fs"] == 16000
    assert "rpm" not in rig_io.read_json(dst / "kiem_tra/kt3_b01_gain11.json")
    assert rig_io.sha256_file(dst / "outer_b03_lap1_1797rpm_piezo.wav") == js["sha256_source"]
    # names and JSONs are what score_rig.collect expects
    for w in dst.glob("*_piezo.wav"):
        info = rig_io.parse_name(w.stem)
        meta = rig_io.read_json(rig_io.find_json(w))
        assert info and meta["label"] == info["label"] and abs(info["rpm_tag"] - meta["rpm"]) <= 0.01 * meta["rpm"]
    try:
        import score_rig as sr          # needs torch
    except ImportError:
        print("  (score_rig not importable here: collect() not tested)")
    else:
        recs, errs, _ = sr.collect(dst, {})
        nz, errs2, _ = sr.collect(dst / sr.NOISE_DIR, {}, allow_dup=True)
        assert not errs and not errs2 and len(recs) == 2 and len(nz) == 1, (errs, errs2)
    # second apply: refuses to overwrite, copies nothing
    r = run(src, dst, mp, apply=True, out=log.append)
    assert not r["applied"] and any("never overwritten" in x for _, es in r["errors"] for x in es)
    # the CSV cannot relabel a labelled export
    rows = read_map(mp)
    k = next(k for k in rows if k.startswith("outer"))
    rows[k]["nhan"] = "inner"
    with open(mp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MAP_COLS)
        w.writeheader()
        w.writerows(rows.values())
    r = run(src, tmp / "other", mp, apply=False, out=log.append)
    assert any("may only fill" in x for _, es in r["errors"] for x in es)
    shutil.rmtree(tmp)
    print("import_rig_exports selftest PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="folder with the rig web exports")
    ap.add_argument("--dst", help="data folder for score_rig.py (e.g. C:\\AIP491\\du_lieu_608)")
    ap.add_argument("--map", help=f"CSV map (default <src>/{MAP_NAME})")
    ap.add_argument("--apply", action="store_true", help="copy (default: dry run)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if not a.src or not a.dst:
        ap.error("--src and --dst are required")
    src, dst = Path(a.src), Path(a.dst)
    res = run(src, dst, Path(a.map) if a.map else src / MAP_NAME, a.apply)
    sys.exit(1 if res.get("n_errors") else 0)


if __name__ == "__main__":
    main()
