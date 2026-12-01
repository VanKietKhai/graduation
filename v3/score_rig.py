# -*- coding: utf-8 -*-
"""Offline zero-shot scoring of J2 on the 608 rig, following the locked scoring protocol.

Each recording goes through the demo_core functions, nothing is re-implemented:
    source_from_rig -> make_inputs -> predict (15 J2 models) -> segment_chunks -> envelope_evidence + fuse.

Scoring unit: 10-window segment (~0.94 s). Three results per segment:
    1. J2 alone: argmax of the mean softmax over 3 backbones x 5 folds.
    2. Envelope alone: the fault with the highest envelope score >= 6 dB on harmonics that do not overlap
       shaft harmonics ('detected' of envelope_evidence); normal if none.
    3. Combined: fuse() as in the demo. 'uncertain' counts as wrong in macro-F1 and is reported separately.
Secondary: the whole-file verdict as the demo shows it, and macro-F1 per backbone.

--data folder (names fixed by the recording guide):
    <label>_b<id>_lap<n>_<rpm>rpm_piezo.wav + JSON with fs, rpm, label   -> main recordings
    nhieu/              -> noise session, scored and reported separately
    kiem_tra/, loai/    -> not scored; loai/ holds recordings replaced for a logged technical fault
    so_ghi.csv          -> optional rpm log (see rig_io)
    mic-channel files are not scored (the models use the piezo only).

    python score_rig.py --models <models_j2> --rig rig_608.json --data <recordings> --out <results>
    python score_rig.py --selftest

Writes rig_608_results.md/.json, rig_608_segments.csv (per segment: probabilities, envelope, 3 results),
rig_608_segments_noise.csv and cache/ (model outputs per file, to resume). Refuses to run if
rig_608_results.json already exists in --out: zero-shot is scored once.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import demo_core as core
import prepare_data as pd_
import rig_io
from config import CLASSES
from metrics import metrics_from_cm

PROTOCOL_LOCK_DATE: Optional[str] = "2026-11-26"   # None = dry run
RPM_LEVELS = (1730, 1797)              # the two protocol speeds (rig documentation: 1730-1797 rpm)
OUT_NAME = "rig_608_results"
SEG_CSV = "rig_608_segments.csv"
VERSION = "score_rig_v1"
METHODS = ("j2", "envelope", "combined")
METHOD_NAMES = {"j2": "J2 alone", "envelope": "Envelope alone", "combined": "Combined (as in the demo)"}
UNC = core.UNCERTAIN
COLS = (*CLASSES, UNC)
NOISE_DIR, CHECK_DIR, EXCLUDED_DIR = "nhieu", "kiem_tra", "loai"
SKIP_DIRS = (CHECK_DIR, EXCLUDED_DIR)


def speed_level(rpm: float) -> int:
    return min(RPM_LEVELS, key=lambda r: abs(r - rpm))


def collect(folder: Path, rpm_log: Dict[str, dict], allow_dup: bool = False
            ) -> Tuple[List[dict], List[str], List[str]]:
    """(recordings, errors that must be fixed before scoring, notes/warnings)."""
    recs, errs, notes = [], [], []
    for w in sorted(folder.glob("*.wav")):
        info = rig_io.parse_name(w.stem)
        if info is None:
            errs.append(f"{w.name}: name does not match <label>_b<id>_lap<n>_<rpm>rpm_<channel>.wav")
            continue
        if info["channel"] != "piezo":
            notes.append(f"{w.name}: {info['channel']} channel is not scored (the models use the piezo only)")
            continue
        jp = rig_io.find_json(w)
        if jp is None:
            errs.append(f"{w.name}: no matching JSON")
            continue
        try:
            meta = rig_io.read_json(jp)
        except (ValueError, UnicodeDecodeError) as e:
            errs.append(f"{jp.name}: cannot read JSON ({e})")
            continue
        miss = [k for k in ("fs", "rpm", "label") if meta.get(k) in (None, "")]
        if miss:
            errs.append(f"{jp.name}: missing {', '.join(miss)}")
            continue
        if meta["label"] != info["label"]:
            errs.append(f"{w.name}: label in the name ({info['label']}) differs from the JSON ({meta['label']})")
            continue
        rpm = float(meta["rpm"])
        r = {**info, "wav": w, "json": jp, "meta": meta, "rpm": rpm, "fs": float(meta["fs"]),
             "speed": speed_level(rpm), "sha_wav": rig_io.sha256_file(w), "sha_json": rig_io.sha256_file(jp),
             "warnings": []}
        if abs(info["rpm_tag"] - rpm) > rig_io.RPM_DRIFT_MAX * rpm:
            r["warnings"].append(f"rpm in the name ({info['rpm_tag']}) differs from the JSON ({rpm:g}) by more than 1%")
        drifts = []
        if meta.get("rpm_min") not in (None, "") and meta.get("rpm_max") not in (None, ""):
            drifts.append(("JSON rpm_min/rpm_max",
                           rig_io.rpm_drift([float(meta["rpm_min"]), float(meta["rpm_max"])])))
        lg = rpm_log.get(w.stem.lower())
        if lg and len(lg["rpm_readings"]) >= 2:
            drifts.append(("rpm log", rig_io.rpm_drift(lg["rpm_readings"])))
            m = float(np.mean(lg["rpm_readings"]))
            if abs(m - rpm) > rig_io.RPM_DRIFT_MAX * m:
                r["warnings"].append(f"JSON rpm ({rpm:g}) differs from the rpm log mean ({m:.1f}) by more than 1%")
            r["log_note"] = lg["note"]
        for src, d in drifts:
            if d is not None and d > rig_io.RPM_DRIFT_MAX:
                r["warnings"].append(f"VALIDITY RULE BROKEN: rpm drift {100 * d:.2f}% from {src} "
                                     "(> 1%, should have been recorded again)")
        recs.append(r)
    if not allow_dup:
        for k, n in Counter((r["bearing"], r["rep"], r["speed"]) for r in recs).items():
            if n > 1:
                errs.append(f"{n} files for bearing {k[0]}, mount {k[1]}, speed ~{k[2]} rpm: "
                            f"move the replaced one to {EXCLUDED_DIR}/")
    labels = defaultdict(set)
    for r in recs:
        labels[r["bearing"]].add(r["label"])
    errs += [f"bearing {b} has several labels: {sorted(v)}" for b, v in labels.items() if len(v) > 1]
    return recs, errs, notes


def completeness(recs: Sequence[dict]) -> List[str]:
    """Protocol: 2 mounts x 2 speeds per bearing; 2 bearings per class (1 allowed if only 6 bearings)."""
    out = []
    by_b = defaultdict(set)
    for r in recs:
        by_b[r["bearing"]].add((r["rep"], r["speed"]))
    for b, have in sorted(by_b.items()):
        miss = [f"lap{l}/{s}" for l in (1, 2) for s in RPM_LEVELS if (l, s) not in have]
        if miss:
            out.append(f"bearing {b} is missing {', '.join(miss)}")
    per_class = Counter(lbl for _, lbl in {(r["bearing"], r["label"]) for r in recs})
    out += [f"class {c} has no bearing" for c in CLASSES if per_class[c] == 0]
    return out


def _db(v: float) -> Optional[float]:
    return round(float(v), 3) if np.isfinite(v) else None


def score_recording(bank: core.ModelBank, rec: dict, geo: str, cache_dir: Path, run_key: str,
                    log=print) -> dict:
    src = core.source_from_rig(str(rec["wav"]), {**rec["meta"], "label": rec["label"]}, geo, name=rec["wav"].stem)
    x = src.x12k
    key = hashlib.sha256(json.dumps({"v": VERSION, "wav": rec["sha_wav"], "fs": rec["fs"], "rpm": rec["rpm"],
                                     "orders": src.orders, "runs": run_key}, sort_keys=True).encode()).hexdigest()
    cp = cache_dir / f"{rec['wav'].stem}.npz"
    per_win, idx = None, None
    if cp.is_file():
        z = np.load(cp, allow_pickle=False)
        if str(z["key"]) == key:
            per_win, idx = {bb: z[bb] for bb in core.BACKBONES}, z["idx"]
            log("    using cache")
    if per_win is None:
        imgs, feats, _, idx = core.make_inputs(x, src)

        def prog(frac, msg):
            log(f"    {frac:5.0%} {msg}", end="\r")

        per_win = core.predict(bank, imgs, feats, progress=prog)
        log("")
        del imgs, feats
        gc.collect()
        np.savez(cp, key=key, idx=idx, **per_win)
    chunks = core.segment_chunks(len(idx))
    per_seg = {bb: np.stack([p[c].mean(0) for c in chunks]) for bb, p in per_win.items()}
    comb = np.mean(np.stack([per_seg[bb] for bb in core.BACKBONES]), 0)
    rows = []
    for s, c in enumerate(chunks):
        a, b = int(idx[c[0]]) * pd_.HOP_SIZE, int(idx[c[-1]]) * pd_.HOP_SIZE + pd_.WINDOW_SIZE
        ev = core.envelope_evidence(x[a:b], src.shaft_hz, src.orders)
        p = comb[s]
        j2, conf = CLASSES[int(p.argmax())], float(p.max())
        fused, reason = core.fuse(j2, conf, ev)
        row = {"file": rec["wav"].name, "bearing": rec["bearing"], "rep": rec["rep"], "speed": rec["speed"],
               "rpm": rec["rpm"], "label": rec["label"], "segment": s, "first_window": int(idx[c[0]]),
               "n_windows": len(c), "t_start_s": round(a / pd_.TARGET_FS, 4), "t_end_s": round(b / pd_.TARGET_FS, 4)}
        row.update({f"p_{k}": round(float(v), 6) for k, v in zip(CLASSES, p)})
        for bb in core.BACKBONES:
            row.update({f"p_{bb}_{k}": round(float(v), 6) for k, v in zip(CLASSES, per_seg[bb][s])})
        row.update({f"db_{k}": _db(ev["scores_db"][k]) for k in ("outer", "inner", "ball")})
        row.update({"j2": j2, "confidence": round(conf, 6),
                    "envelope": ev["detected"][0] if ev["detected"] else "normal",
                    "combined": fused, "reason": str(reason)})
        rows.append(row)
    fp = comb.mean(0)  # same as diagnose(): file_probs["combined"]
    f_pred, f_conf = CLASSES[int(fp.argmax())], float(fp.max())
    ev_f = core.envelope_evidence(x[: int(idx[-1]) * pd_.HOP_SIZE + pd_.WINDOW_SIZE], src.shaft_hz, src.orders)
    f_final, f_reason = core.fuse(f_pred, f_conf, ev_f)
    return {"rows": rows, "n_windows": int(len(idx)), "shaft_hz": src.shaft_hz,
            "warnings": [str(w) for w in src.warnings],
            "file_level": {"model_pred": f_pred, "confidence": round(f_conf, 4), "verdict": f_final,
                           "reason": str(f_reason), "envelope_db": {k: _db(v) for k, v in ev_f["scores_db"].items()},
                           "masked_harmonics": ev_f["masked"]}}


def cm45(y_true: Sequence[str], y_pred: Sequence[str]) -> np.ndarray:
    cm = np.zeros((len(CLASSES), len(COLS)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[CLASSES.index(t), COLS.index(p)] += 1
    return cm


def metrics45(cm: np.ndarray) -> dict:
    """metrics_from_cm plus an 'uncertain' column, counted as an FN of the true class and an FP of nothing."""
    n = int(cm.sum())
    present = [c for c in range(len(CLASSES)) if cm[c].sum() > 0]
    f1, rec = {}, {}
    for c in present:
        tp = cm[c, c]
        fp, fn = cm[:, c].sum() - tp, cm[c].sum() - tp
        f1[CLASSES[c]] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        rec[CLASSES[c]] = float(tp / cm[c].sum())
    decided = metrics_from_cm(cm[:, : len(CLASSES)])
    return {"n": n, "acc": float(np.trace(cm[:, : len(CLASSES)]) / n) if n else float("nan"),
            "macro_f1": float(np.mean(list(f1.values()))) if f1 else float("nan"), "f1": f1, "recall": rec,
            "uncertain_rate": float(cm[:, -1].sum() / n) if n else float("nan"),
            "macro_f1_decided": decided["macro_f1"] if cm[:, -1].sum() else None,
            "cm": cm.tolist()}


def summarize(rows: Sequence[dict]) -> dict:
    y = [r["label"] for r in rows]
    out = {m: metrics45(cm45(y, [r[m] for r in rows])) for m in METHODS}
    out["per_backbone"] = {}
    for bb in core.BACKBONES:
        pred = [CLASSES[int(np.argmax([r[f"p_{bb}_{k}"] for k in CLASSES]))] for r in rows]
        out["per_backbone"][bb] = metrics45(cm45(y, pred))
    return out


def group_table(rows: Sequence[dict], keys: Tuple[str, ...]) -> List[dict]:
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in sorted(g.items()):
        d = dict(zip(keys, k))
        d.update(label=rs[0]["label"], n_segments=len(rs))
        for m in METHODS:
            d[f"correct_{m}"] = round(float(np.mean([r[m] == r["label"] for r in rs])), 4)
        d["uncertain"] = round(float(np.mean([r["combined"] == UNC for r in rs])), 4)
        d["j2_most_common"] = Counter(r["j2"] for r in rs).most_common(1)[0][0]
        d["envelope_most_common"] = Counter(r["envelope"] for r in rs).most_common(1)[0][0]
        out.append(d)
    return out


def _t(header: Sequence[str], rows: Sequence[Sequence]) -> List[str]:
    f = lambda v: (f"{v:.3f}" if np.isfinite(v) else "") if isinstance(v, float) else ("" if v is None else str(v))
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(f(v) for v in r) + " |" for r in rows] + [""]


def _summary_lines(s: dict) -> List[str]:
    L = _t(["result", "macro-F1", "acc", *[f"recall {c}" for c in CLASSES], "uncertain",
            "macro-F1 on decided segments"],
           [[METHOD_NAMES[m], s[m]["macro_f1"], s[m]["acc"], *[s[m]["recall"].get(c) for c in CLASSES],
             s[m]["uncertain_rate"] if m == "combined" else None,
             s[m]["macro_f1_decided"] if m == "combined" else None] for m in METHODS])
    for m in METHODS:
        cm = np.asarray(s[m]["cm"])
        cols = COLS if m == "combined" else CLASSES
        L += [f"Confusion matrix, {METHOD_NAMES[m]} (rows = true label):", ""]
        L += _t(["true \\ pred", *cols], [[c, *map(int, cm[i, : len(cols)])] for i, c in enumerate(CLASSES)])
    return L


def _group_lines(tab: Sequence[dict], keys: Sequence[str], head: Sequence[str]) -> List[str]:
    return _t([*head, "label", "segments", "J2 correct", "envelope correct", "combined correct", "uncertain",
               "J2 most common", "envelope most common"],
              [[*(d[k] for k in keys), d["label"], d["n_segments"], d["correct_j2"], d["correct_envelope"],
                d["correct_combined"], d["uncertain"], d["j2_most_common"], d["envelope_most_common"]] for d in tab])


def _recording_lines(files: Sequence[dict]) -> List[str]:
    return _t(["file", "bearing", "mount", "speed", "rpm", "segments", "J2 correct", "envelope correct",
               "combined correct", "whole file (demo)", "reason (whole file)"],
              [[f["file"], f["bearing"], f["rep"], f["speed"], f"{f['rpm']:g}", f["n_segments"], f["correct_j2"],
                f["correct_envelope"], f["correct_combined"], f["whole_file"]["verdict"], f["whole_file"]["reason"]]
               for f in files])


def report_md(res: dict) -> str:
    g = res["geometry"]
    L = ["# 608 rig results, zero-shot", "",
         ("**DRY RUN: the scoring protocol has no lock date.** Do not use these numbers as official results." if not
          res["protocol_lock_date"] else f"Scoring protocol locked on {res['protocol_lock_date']}; scored once, "
                                         "nothing changed after seeing results."),
         "",
         f"Models: 15 J2 runs (3 backbones x 5 folds), mean softmax over {core.VOTE}-window segments. "
         f"608 geometry: {g['n_balls']} balls, d = {g['ball_d_mm']} mm, D = {g['pitch_d_mm']} mm ({g.get('source', '')}). "
         f"Run at {res['time']}.", "",
         "Each class has only a few bearings, so one wrong bearing moves that class's recall a lot. This is an "
         "illustration on one real device, not to be pooled with CV, HUST or the noise session.", ""]
    c = res["main"]
    L += [f"## Main result ({c['n_files']} recordings, {c['n_segments']} segments)", ""] + _summary_lines(c["metrics"])
    L += ["## Per bearing", ""] + _group_lines(c["per_bearing"], ["bearing"], ["bearing"])
    L += ["## Per bearing and mount", ""] + _group_lines(c["per_bearing_mount"], ["bearing", "rep"], ["bearing", "mount"])
    L += ["## Per recording", "", "\"Whole file (demo)\" is the verdict the demo shows for the whole file (mean over "
          "segments, envelope of the whole file). For reference only; it is not the scoring unit.", ""]
    L += _recording_lines(c["files"])
    L += ["## Appendix: per backbone (J2 alone)", ""]
    L += _t(["backbone", "macro-F1", "acc", *[f"recall {k}" for k in CLASSES]],
            [[core.BACKBONE_NAMES[bb], v["macro_f1"], v["acc"], *[v["recall"].get(k) for k in CLASSES]]
             for bb, v in c["metrics"]["per_backbone"].items()])
    n = res.get("noise")
    if n:
        L += [f"## Noise session, scored separately ({n['n_files']} recordings, {n['n_segments']} segments)", "",
              "Not pooled with the main result.", ""] + _summary_lines(n["metrics"]) + _recording_lines(n["files"])
    L += ["## Validity checks", ""]
    warn = res["warnings"]
    L += [f"- {w}" for w in warn] if warn else ["- No warnings."]
    if res["excluded"]:
        L += ["", f"Not scored (in {EXCLUDED_DIR}/): {', '.join(res['excluded'])}."]
    L += ["", f"Per-segment file: {res['segments_csv']['file']} (sha256 {res['segments_csv']['sha256']})."]
    return "\n".join(L) + "\n"


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _write_csv(rows: Sequence[dict], path: Path) -> str:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rig_io.sha256_file(path)


def score_set(bank, recs, geo, cache_dir, run_key, log) -> Tuple[List[dict], List[dict], List[str]]:
    rows, files, warns = [], [], []
    t0 = time.time()
    for i, r in enumerate(recs, 1):
        log(f"[{i}/{len(recs)}] {r['wav'].name}")
        s = score_recording(bank, r, geo, cache_dir, run_key, log)
        rows += s["rows"]
        f = {"file": r["wav"].name, "bearing": r["bearing"], "rep": r["rep"], "speed": r["speed"], "rpm": r["rpm"],
             "fs": r["fs"], "label": r["label"], "n_windows": s["n_windows"], "n_segments": len(s["rows"]),
             "sha256_wav": r["sha_wav"], "sha256_json": r["sha_json"], "whole_file": s["file_level"],
             "warnings": r["warnings"] + s["warnings"]}
        for m in METHODS:
            f[f"correct_{m}"] = round(float(np.mean([x[m] == x["label"] for x in s["rows"]])), 4)
        files.append(f)
        warns += [f"{r['wav'].name}: {w}" for w in f["warnings"]]
        log(f"    {len(s['rows'])} segments, {time.time() - t0:.0f} s since start")
    return rows, files, warns


def run(models: str, rig: str, data: str, out: str, device: str = "cpu", log=print) -> dict:
    out_d, data_d = Path(out), Path(data)
    if (out_d / f"{OUT_NAME}.json").exists():
        raise SystemExit(f"{out_d / (OUT_NAME + '.json')} already exists: zero-shot is scored only once. If it must be "
                         "rerun for a technical fault (not because of the result), use a new --out and log the reason.")
    n, d, D = core.load_rig_geometry(rig)  # geometry lock before anything else
    geo_raw = rig_io.read_json(Path(rig))
    log_path = data_d / rig_io.LOG_FILE
    rpm_log = rig_io.read_recording_log(log_path) if log_path.is_file() else {}
    recs, errs, notes = collect(data_d, rpm_log)
    nz_recs = []
    if (data_d / NOISE_DIR).is_dir():
        nz_recs, e2, n2 = collect(data_d / NOISE_DIR, rpm_log, allow_dup=True)
        errs += [f"{NOISE_DIR}/{e}" for e in e2]
        notes += [f"{NOISE_DIR}/{x}" for x in n2]
    if not recs and not errs:
        errs.append(f"No piezo recordings in {data_d}")
    if errs:
        raise SystemExit("Fix these errors and run again (nothing was scored):\n- " + "\n- ".join(errs))
    excluded = sorted(p.name for p in (data_d / EXCLUDED_DIR).glob("*.wav")) if (data_d / EXCLUDED_DIR).is_dir() else []
    bank = core.load_bank(models, device=device)
    run_key = "|".join(sorted(r.run_name for r in bank.runs))
    cache = out_d / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    log(f"15 J2 models on {device}; {len(recs)} main recordings, {len(nz_recs)} noise recordings")
    rows, files, warns = score_set(bank, recs, rig, cache, run_key, log)
    res = {"version": VERSION, "time": dt.datetime.now().isoformat(timespec="seconds"),
           "protocol_lock_date": PROTOCOL_LOCK_DATE, "setting": "608 rig, zero-shot", "device": device,
           "geometry": {"n_balls": n, "ball_d_mm": d, "pitch_d_mm": D, "source": geo_raw.get("source"),
                        "sha256": rig_io.sha256_file(Path(rig)), "orders": core.orders_from_geometry(n, d, D)},
           "constants": {"VOTE": core.VOTE, "CONF_THR": core.CONF_THR, "ENV_BAND_HZ": core.ENV_BAND_HZ,
                         "ENV_HARMONICS": core.ENV_HARMONICS, "ENV_TOL": core.ENV_TOL,
                         "ENV_BG_HALF_HZ": core.ENV_BG_HALF_HZ, "ENV_BG_PERCENTILE": core.ENV_BG_PERCENTILE,
                         "ENV_DETECT_DB": core.ENV_DETECT_DB, "RPM_LEVELS": RPM_LEVELS,
                         "RPM_DRIFT_MAX": rig_io.RPM_DRIFT_MAX},
           "models": [{"backbone": r.backbone, "fold": r.fold, "run": r.run_name,
                       "sha256": rig_io.sha256_file(Path(r.path))} for r in bank.runs],
           "main": {"n_files": len(files), "n_segments": len(rows), "metrics": summarize(rows),
                    "per_bearing": group_table(rows, ("bearing",)),
                    "per_bearing_mount": group_table(rows, ("bearing", "rep")), "files": files},
           "warnings": completeness(recs) + warns + notes, "excluded": excluded}
    out_d.mkdir(parents=True, exist_ok=True)
    res["segments_csv"] = {"file": SEG_CSV, "sha256": _write_csv(rows, out_d / SEG_CSV)}
    if nz_recs:
        nrows, nfiles, nwarns = score_set(bank, nz_recs, rig, cache, run_key, log)
        name = SEG_CSV.replace(".csv", "_noise.csv")
        res["noise"] = {"n_files": len(nfiles), "n_segments": len(nrows), "metrics": summarize(nrows), "files": nfiles,
                        "segments_csv": {"file": name, "sha256": _write_csv(nrows, out_d / name)}}
        res["warnings"] += [f"{NOISE_DIR}/{w}" for w in nwarns]
    (out_d / f"{OUT_NAME}.md").write_text(report_md(res), encoding="utf-8")
    (out_d / f"{OUT_NAME}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_jsonable),
                                            encoding="utf-8")
    return res


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Offline zero-shot scoring of J2 on the 608 rig.")
    ap.add_argument("--models", help="folder with the 15 J2 runs (best.pt files)")
    ap.add_argument("--rig", help="verified rig_608.json")
    ap.add_argument("--data", help="test recordings folder (WAV + JSON)")
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not all((a.models, a.rig, a.data, a.out)):
        ap.error("need --models, --rig, --data, --out (or --selftest)")
    try:
        res = run(a.models, a.rig, a.data, a.out, pick_device(a.device))
    except core.DemoError as e:
        raise SystemExit(f"Stopped: {e}")
    c = res["main"]["metrics"]
    print("\n" + "  ".join(f"{METHOD_NAMES[m]}: macro-F1 {c[m]['macro_f1']:.3f}" for m in METHODS)
          + f"  | uncertain {c['combined']['uncertain_rate']:.1%}")
    print(f"Wrote {Path(a.out) / (OUT_NAME + '.md')}, .json and {SEG_CSV}")


def _fake_runs(root: Path) -> None:
    from model import BearingFaultModel
    torch.manual_seed(0)
    for bb in core.BACKBONES:
        for k in range(core.N_FOLDS):
            m = BearingFaultModel(bb, "none", False, input_mode="hybrid", n_phys=core.N_PHYS_V3)
            dd = root / f"{bb}_cbam-none_hybrid_J2f3_cv{k}_x"
            dd.mkdir(parents=True)
            torch.save({"model": m.state_dict(), "backbone": bb, "cbam": "none", "input_mode": "hybrid",
                        "fusion": "concat",
                        "phys_norm": {"mean": torch.zeros(core.N_PHYS_V3), "std": torch.ones(core.N_PHYS_V3)},
                        "config": {"run_tag": "J2f3", "cv_folds": "/k/cv_folds_v3_j0.csv", "fold": k, "image_mode": "jet"},
                        "train_val_groups": ["cwru:B_14"], "cv_map": {"cwru:B_14": 2}}, dd / "best.pt")


def _fault_signal(kind: str, rpm: float, dur: float, fs: int, orders: Dict[str, float], rng) -> np.ndarray:
    """Noise plus a train of 3 kHz ringing impacts at the fault frequency (synthetic, not the real rig)."""
    t = np.arange(int(dur * fs)) / fs
    x = rng.standard_normal(t.size) * 0.3 + 0.2 * np.sin(2 * np.pi * rpm / 60 * t)
    if kind != "normal":
        f_fault = {"outer": orders["bpfo"], "inner": orders["bpfi"], "ball": orders["bsf2"]}[kind] * rpm / 60
        k = np.arange(int(0.004 * fs))
        ring = np.exp(-k / (0.0008 * fs)) * np.sin(2 * np.pi * 3000 * k / fs)
        for t0 in np.arange(0.01, dur - 0.01, 1 / f_fault):
            i = int(t0 * fs)
            x[i:i + k.size] += 2.0 * ring[: x.size - i]
    return x


def _selftest() -> None:
    import shutil
    import tempfile
    from scipy.io import wavfile
    tmp = Path(tempfile.mkdtemp(prefix="score_rig_selftest_"))
    rng = np.random.default_rng(3)
    _fake_runs(tmp / "runs")
    geo = tmp / "rig_608.json"
    geo.write_text(json.dumps({"n_balls": 7, "ball_d_mm": 3.969, "pitch_d_mm": 15.0, "verified": True,
                               "source": "SELFTEST, not a real measurement"}), encoding="utf-8")
    orders = core.orders_from_geometry(7, 3.969, 15.0)
    data = tmp / "data"
    for sub in (NOISE_DIR, EXCLUDED_DIR, CHECK_DIR):
        (data / sub).mkdir(parents=True)
    fs = 20_000

    def save(folder: Path, name: str, kind: str, rpm: float, meta_extra=None, dur: float = 3.0) -> None:
        x = _fault_signal(kind, rpm, dur, fs, orders, rng)
        wavfile.write(str(folder / f"{name}.wav"), fs, (x / np.abs(x).max() * 12000).astype(np.int16))
        meta = {"fs": fs, "rpm": rpm, "label": kind, "gain": 5, **(meta_extra or {})}
        (folder / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")

    plan = [("normal", "b01"), ("outer", "b03"), ("inner", "b05"), ("ball", "b07")]
    for kind, b in plan:
        save(data, f"{kind}_{b}_lap1_1797rpm_piezo", kind, 1797.0)
    save(data, "outer_b03_lap1_1730rpm_mic", "outer", 1730.0)                     # mic channel: skipped
    save(data / EXCLUDED_DIR, "inner_b05_lap1_1797rpm_piezo", "inner", 1797.0)    # replaced: listed only
    save(data / NOISE_DIR, "outer_b03_lap1_1797rpm_piezo", "outer", 1797.0)
    save(data / CHECK_DIR, "kt1_motor_off", "normal", 1797.0)
    (data / rig_io.LOG_FILE).write_text("file;rpm_0;rpm_30;rpm_60;rpm_90;ghi_chu\n"
                                        "ball_b07_lap1_1797rpm_piezo.wav;1790,5;1797;1810;1830;drift\n",
                                        encoding="utf-8-sig")

    # bad inputs are rejected before scoring
    bad = tmp / "bad"
    bad.mkdir()
    save(bad, "outer_b03_lap1_1797rpm_piezo", "inner", 1797.0)                     # label differs from JSON
    save(bad, "outer_b04_lap1_1797rpm_piezo", "outer", 1797.0)
    save(bad, "outer_b04_lap1_1800rpm_piezo", "outer", 1800.0)                     # same bearing/mount/speed
    (bad / "xyz.wav").write_bytes((data / "normal_b01_lap1_1797rpm_piezo.wav").read_bytes())
    _, errs, _ = collect(bad, {})
    assert any("differs from the JSON" in e for e in errs) and any("2 files for bearing b04" in e for e in errs) \
        and any("xyz.wav" in e for e in errs), errs

    # without 'uncertain' the metrics equal metrics.metrics_from_cm
    yt = ["normal", "outer", "outer", "inner", "ball", "ball"]
    yp = ["normal", "outer", "inner", "inner", "ball", "outer"]
    m45 = metrics45(cm45(yt, yp))
    from metrics import compute_metrics
    ref = compute_metrics([CLASSES.index(v) for v in yt], [CLASSES.index(v) for v in yp])
    assert abs(m45["macro_f1"] - ref["macro_f1"]) < 1e-12 and abs(m45["acc"] - ref["acc"]) < 1e-12
    m_unc = metrics45(cm45(["outer", "outer"], ["outer", UNC]))
    assert m_unc["recall"]["outer"] == 0.5 and m_unc["uncertain_rate"] == 0.5 and m_unc["macro_f1_decided"] == 1.0

    # full run: geometry lock first, then scoring
    try:
        run(str(tmp / "runs"), str(tmp / "missing.json"), str(data), str(tmp / "out0"), log=lambda *a, **k: None)
        raise AssertionError("ran without rig_608.json")
    except core.DemoError:
        pass
    res = run(str(tmp / "runs"), str(geo), str(data), str(tmp / "out"), log=lambda *a, **k: None)
    c = res["main"]
    assert c["n_files"] == 4 and res["noise"]["n_files"] == 1, (c["n_files"], res["noise"]["n_files"])
    assert res["excluded"] == ["inner_b05_lap1_1797rpm_piezo.wav"]
    assert any("VALIDITY RULE BROKEN" in w and "ball_b07" in w for w in res["warnings"]), res["warnings"]
    assert any("mic" in w for w in res["warnings"]) and any("missing lap1/1730" in w for w in res["warnings"])
    with open(tmp / "out" / SEG_CSV, encoding="utf-8") as f:
        seg = list(csv.DictReader(f))
    assert len(seg) == c["n_segments"] and all(r["file"] in {f["file"] for f in c["files"]} for r in seg)
    assert rig_io.sha256_file(tmp / "out" / SEG_CSV) == res["segments_csv"]["sha256"]
    # envelope on ~0.94 s segments finds the synthetic fault at the 608 frequencies
    for kind, _ in plan:
        acc = np.mean([r["envelope"] == kind for r in seg if r["label"] == kind])
        assert acc >= 0.99, (kind, acc, [r["envelope"] for r in seg if r["label"] == kind])
    assert c["metrics"]["envelope"]["macro_f1"] > 0.99
    # metrics recomputed from the CSV match the JSON
    y = [r["label"] for r in seg]
    for m in METHODS:
        assert abs(metrics45(cm45(y, [r[m] for r in seg]))["macro_f1"] - c["metrics"][m]["macro_f1"]) < 1e-12
    # whole-file verdict == demo diagnose() on the same file
    bank = core.load_bank(str(tmp / "runs"))
    for f in c["files"]:
        rec = next(r for r in collect(data, {})[0] if r["wav"].name == f["file"])
        src = core.source_from_rig(str(rec["wav"]), rec["meta"], str(geo), name=rec["wav"].stem)
        dg = core.diagnose(bank, src)
        assert dg.final == f["whole_file"]["verdict"] and abs(dg.final_conf - f["whole_file"]["confidence"]) < 1e-4, \
            (f["file"], dg.final, f["whole_file"])
        assert len(dg.combined_seg) == f["n_segments"]
    # segment probability = mean of the 3 backbones
    r0 = seg[0]
    pc = [float(r0[f"p_{k}"]) for k in CLASSES]
    pb = np.mean([[float(r0[f"p_{bb}_{k}"]) for k in CLASSES] for bb in core.BACKBONES], 0)
    assert np.abs(np.array(pc) - pb).max() < 2e-6 and abs(sum(pc) - 1) < 1e-4
    # no second run into the same --out; a copied cache gives identical results
    try:
        run(str(tmp / "runs"), str(geo), str(data), str(tmp / "out"), log=lambda *a, **k: None)
        raise AssertionError("scored twice into the same --out")
    except SystemExit as e:
        assert "scored only once" in str(e)
    shutil.copytree(tmp / "out" / "cache", tmp / "out2" / "cache")
    logs = []
    res2 = run(str(tmp / "runs"), str(geo), str(data), str(tmp / "out2"), log=lambda *a, **k: logs.append(a))
    assert any("using cache" in str(x) for x in logs)
    assert res2["segments_csv"]["sha256"] == res["segments_csv"]["sha256"]
    report_md(res)
    print("SELFTEST PASS:", tmp)


if __name__ == "__main__":
    main(sys.argv[1:])
