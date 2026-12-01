# -*- coding: utf-8 -*-
"""Check the 608 measurement chain before recording test data.

Hardware only: fs, saturation, ADC levels in use, 1x shaft peak vs the encoder, rpm drift, noise floor,
tap resonance band, charger noise. It does not load models, read rig_608.json or look at fault
frequencies, so nobody tunes the hardware on diagnosis results (kt4/kt5 use bearings b03/b05 from the test set).

Each WAV needs a JSON with the same stem ("fs"; motor-on files also "rpm"). File name prefixes:
    kt1_   motor off, circuit on, max gain (30 s)          -> electrical noise floor
    kt2_   b01 ~1797 rpm, min gain (60 s)                  -> amplitude, ADC levels
    kt3_   b01 ~1797 rpm, max gain (60 s)                  -> signal vs kt1 floor
    kt4_   b03 ~1797 rpm, max gain (60 s)                  -> saturation
    kt5_   b05 ~1797 rpm, same gain as kt4 (60 s)          -> saturation
    kt6_   motor off, light taps on the housing every ~2 s (30 s) -> resonance band
    kt7a_  b01 ~1797 rpm, laptop charging; kt7b_ unplugged (30 s) -> charger noise

    python check_recordings.py --dir <folder>
    python check_recordings.py --fs-file <5-minute file>.wav --stopwatch-s 300.4
    python check_recordings.py --selftest

Writes check_report.md and check_report.json into the folder (or --out).

Loose wire: a piezo sample below 0.05 V or not a multiple of 16 (rig encoding (raw - 2048) * 16) is
flagged, same rule as the rig web (web_giam_sat.py); reported only, never removed.

Thresholds from the documentation/plan: fs within 0.5%, rpm drift <= 1%, saturation when > 0.1% of
samples hit the extremes (same as the demo). Script-chosen hints (not device specs): peak >= 6 dB over
the P90 background, signal/floor < 6 dB, fewer than 64 ADC levels, charger raising 1000-5400 Hz by > 3 dB.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt, welch

import rig_io

ROLES = ("kt1", "kt2", "kt3", "kt4", "kt5", "kt6", "kt7a", "kt7b")
ROLE_TEXT = {"kt1": "motor off, max gain", "kt2": "b01, min gain", "kt3": "b01, max gain",
             "kt4": "b03, max gain", "kt5": "b05, same gain as kt4", "kt6": "housing taps, motor off",
             "kt7a": "b01, charger in", "kt7b": "b01, charger out"}
MOTOR_ON = ("kt2", "kt3", "kt4", "kt5", "kt7a", "kt7b")

BAND = (1000.0, 5400.0)         # demo envelope band (ENV_BAND_HZ)
TAP_BANDS = ((20.0, 1000.0), (1000.0, 5400.0), (5400.0, 6000.0), (6000.0, None))
FS_TOL = 0.005
SAT_FRAC = 0.001
PEAK_DB = 6.0
SNR_MIN_DB = 6.0
MIN_LEVELS = 64
CHARGER_DB = 3.0
SHAFT_SEARCH = 0.05             # search m*fr within +-5% of the encoder value
TRACK_WIN_S, TRACK_HOP_S = 10.0, 5.0


def adc_levels(raw: np.ndarray) -> dict:
    """ADC levels actually used.

    Does not assume how the rig software maps 12-bit ADC values to 16-bit WAV: the step is the gcd of
    the gaps between observed values (e.g. 16 for a 4-bit left shift).
    """
    if raw.dtype.kind == "f":
        return {"dtype": str(raw.dtype), "countable": False}
    v = raw.astype(np.int64)
    u = np.unique(v)
    step = int(np.gcd.reduce(np.diff(u))) if u.size > 1 else 1
    lo, hi = np.percentile(v, [0.05, 99.95])
    n999 = int((hi - lo) // step) + 1
    return {"dtype": str(raw.dtype), "countable": True, "n_values": int(u.size), "min": int(u[0]), "max": int(u[-1]),
            "step": step, "levels_full": int((u[-1] - u[0]) // step + 1), "levels_99_9": n999,
            "bits_99_9": round(math.log2(max(n999, 1)), 2), "mean": round(float(v.mean()), 2),
            "std_levels": round(float(v.std() / step), 2)}


def saturation(x: np.ndarray) -> float:
    """Same formula as the saturation warning in demo_core.source_from_rig."""
    return float(np.mean((x <= x.min()) | (x >= x.max()))) if x.size else 0.0


def psd(x: np.ndarray, fs: float):
    f, p = welch(x - x.mean(), fs=fs, nperseg=min(x.size, int(round(fs))))  # ~1 Hz bins
    return f, p


def band_rms(f: np.ndarray, p: np.ndarray, lo: float, hi: Optional[float]) -> float:
    m = (f >= lo) & (f < (hi if hi is not None else np.inf))
    return float(np.sqrt(p[m].sum() * (f[1] - f[0]))) if m.any() else 0.0


def lines(f: np.ndarray, p: np.ndarray, top: int = 8, min_db: float = 10.0) -> List[dict]:
    """Spectral lines at least min_db above a 51-bin running median, strongest first."""
    rel = 10 * np.log10((p + 1e-30) / (median_filter(p, size=51, mode="nearest") + 1e-30))
    idx, _ = find_peaks(rel, height=min_db, distance=5)
    idx = idx[f[idx] >= 5][np.argsort(-rel[idx[f[idx] >= 5]])][:top]
    return [{"Hz": round(float(f[i]), 1), "dB_above_floor": round(float(rel[i]), 1)} for i in idx]


def _amp_spec(x: np.ndarray, fs: float):
    x = x - x.mean()
    return np.fft.rfftfreq(x.size, 1 / fs), np.abs(np.fft.rfft(x * np.hanning(x.size)))


def peak_near(f: np.ndarray, s: np.ndarray, f0: float, rel: float = SHAFT_SEARCH) -> Optional[dict]:
    """Largest peak within +-rel of f0 (parabolic interpolation on log amplitude), in dB over the P90 of
    [0.7 f0, 1.3 f0] outside the search window."""
    pk = (f >= f0 * (1 - rel)) & (f <= f0 * (1 + rel))
    bg = (f >= 0.7 * f0) & (f <= 1.3 * f0) & ~pk
    if pk.sum() < 3 or bg.sum() < 5:
        return None
    ii = np.flatnonzero(pk)
    i = int(ii[np.argmax(s[ii])])
    fi = float(f[i])
    if 0 < i < s.size - 1:
        a, b, c = np.log(s[i - 1:i + 2] + 1e-30)
        den = a - 2 * b + c
        if den < 0:
            fi += 0.5 * (a - c) / den * (f[1] - f[0])
    return {"Hz": fi, "dB": float(20 * np.log10(s[i] / (np.percentile(s[bg], 90) + 1e-30) + 1e-30))}


def shaft_check(x: np.ndarray, fs: float, rpm: float) -> dict:
    """m x fr peaks (m = 1..3) in the raw and envelope spectra vs encoder rpm/60.

    ratio = f_peak / (m * fr_encoder). Off by more than 0.5% means fs or rpm is wrong
    (a wrong fs shifts every frequency by the same factor).
    """
    fr = rpm / 60.0
    hi = min(BAND[1], 0.45 * fs)
    env = np.abs(hilbert(sosfiltfilt(butter(4, [BAND[0], hi], btype="bandpass", fs=fs, output="sos"), x - x.mean())))
    out = {"fr_encoder_Hz": round(fr, 4), "peaks": []}
    for name, sig in (("raw", x), ("envelope", env)):
        f, s = _amp_spec(sig, fs)
        for m in (1, 2, 3):
            p = peak_near(f, s, m * fr)
            if p:
                out["peaks"].append({"spectrum": name, "order": m, "Hz": round(p["Hz"], 3), "dB": round(p["dB"], 1),
                                     "ratio": round(p["Hz"] / (m * fr), 5), "clear": p["dB"] >= PEAK_DB})
    good = [d for d in out["peaks"] if d["clear"]]
    if good:
        r = float(np.median([d["ratio"] for d in good]))
        out.update(ratio=round(r, 5), off_pct=round(100 * (r - 1), 3), fs_if_rpm_right=None,
                   warning=abs(r - 1) > FS_TOL)
        best = max(good, key=lambda d: d["dB"])
        out["best_peak"] = {"spectrum": best["spectrum"], "order": best["order"]}
    else:
        out.update(ratio=None, warning=None)
    return out


def track_drift(x: np.ndarray, fs: float, rpm: float, spectrum: str, order: int) -> dict:
    """Track the order x fr peak over 10 s windows (5 s hop) to estimate rpm drift from the signal itself."""
    fr = rpm / 60.0
    sig = x - x.mean()
    if spectrum == "envelope":
        hi = min(BAND[1], 0.45 * fs)
        sig = np.abs(hilbert(sosfiltfilt(butter(4, [BAND[0], hi], btype="bandpass", fs=fs, output="sos"), sig)))
    n, h = int(TRACK_WIN_S * fs), int(TRACK_HOP_S * fs)
    fr_t = []
    for a in range(0, max(0, sig.size - n) + 1, h):
        f, s = _amp_spec(sig[a:a + n], fs)
        p = peak_near(f, s, order * fr)
        if p and p["dB"] >= PEAK_DB:
            fr_t.append(p["Hz"] / order)
    if len(fr_t) < 3:
        return {"n_clear_windows": len(fr_t), "drift_pct": None, "warning": None}
    d = (max(fr_t) - min(fr_t)) / float(np.median(fr_t))
    return {"n_clear_windows": len(fr_t), "rpm_min": round(60 * min(fr_t), 1), "rpm_max": round(60 * max(fr_t), 1),
            "drift_pct": round(100 * d, 2), "warning": d > rig_io.RPM_DRIFT_MAX}


def analyze_file(wav: Path) -> dict:
    fs_hdr, raw, n_ch = rig_io.read_wav(wav)
    jp = rig_io.find_json(wav)
    meta = rig_io.read_json(jp) if jp else {}
    notes = []
    if not jp:
        notes.append("no JSON: using the WAV header fs")
    fs = float(meta["fs"]) if meta.get("fs") not in (None, "") else float(fs_hdr)
    if jp and meta.get("fs") in (None, ""):
        notes.append("JSON has no 'fs': using the WAV header fs")
    if abs(fs - fs_hdr) > 1:
        notes.append(f"fs in the WAV header ({fs_hdr}) differs from the JSON ({fs:g}); the demo uses the JSON value")
    if n_ch > 1:
        notes.append(f"{n_ch}-channel WAV: only the first channel is checked (the demo also uses it)")
    x = raw.astype(np.float64)
    f, p = psd(x, fs)
    r = {"file": wav.name, "json": jp.name if jp else None, "fs_header": fs_hdr, "fs_used": fs, "n_channels": n_ch,
         "n_samples": int(x.size), "duration_s": round(x.size / fs, 3), "gain": meta.get("gain"),
         "rpm_json": meta.get("rpm"), "adc": adc_levels(raw), "saturation_frac": round(saturation(x), 6),
         "rms_total": round(float(x.std()), 3), "rms_1000_5400": round(band_rms(f, p, *BAND), 3),
         "lines": lines(f, p), "notes": notes}
    r["saturated"] = r["saturation_frac"] > SAT_FRAC
    r["dropout"] = rig_io.dropout_stats(raw, fs)     # None unless the WAV uses the rig (raw - 2048) * 16 encoding
    for k in ("rpm_min", "rpm_max"):
        if meta.get(k) not in (None, ""):
            r[f"{k}_json"] = float(meta[k])
    if "rpm_min_json" in r and "rpm_max_json" in r:
        d = rig_io.rpm_drift([r["rpm_min_json"], r["rpm_max_json"]])
        r["drift_json_pct"] = round(100 * d, 2) if d is not None else None
    return r


def role_of(name: str) -> Optional[str]:
    low = name.lower()
    for k in sorted(ROLES, key=len, reverse=True):
        if low.startswith(k + "_") or low.startswith(k + "."):
            return k
    return None


def check_dir(folder: Path) -> dict:
    wavs = sorted(p for p in folder.glob("*.wav"))
    files, flags, unknown = {}, [], []
    for w in wavs:
        k = role_of(w.name)
        if k is None:
            unknown.append(w.name)
            continue
        if k in files:
            raise SystemExit(f"Two files with role {k}: {files[k]['file']} and {w.name}. Keep one file per role.")
        files[k] = analyze_file(w)
        files[k]["role"] = ROLE_TEXT[k]
    missing = [k for k in ROLES if k not in files]

    def flag(item: str, text: str) -> None:
        flags.append({"item": item, "text": text})

    for k, r in files.items():
        if r["saturated"]:
            flag(k, f"Possible ADC saturation: {r['saturation_frac']:.2%} of samples at the extremes "
                    "(limit 0.1%), lower the MCP6002 gain.")
        dr = r.get("dropout")
        if dr and (dr["n_low"] or dr["n_broken"]):
            flag(k, f"{dr['n_low']} samples near 0 V and {dr['n_broken']} broken values ({dr['frac']:.3%} bad, longest "
                    f"{dr['longest_ms']:g} ms): loose wire on the breadboard (or saturation at the low rail). "
                    "Fix the wiring and record again; the scoring keeps these samples (locked protocol).")
        for n in r["notes"]:
            flag(k, n)
        if k in MOTOR_ON:
            if r["rpm_json"] in (None, ""):
                flag(k, "JSON has no 'rpm': cannot compare the shaft peak with the encoder.")
                continue
            w = folder / r["file"]
            _, raw, _ = rig_io.read_wav(w)
            x = raw.astype(np.float64)
            sc = shaft_check(x, r["fs_used"], float(r["rpm_json"]))
            if sc.get("ratio") is not None:
                sc["fs_if_rpm_right"] = round(r["fs_used"] / sc["ratio"], 1)
                tr = track_drift(x, r["fs_used"], float(r["rpm_json"]), **{"spectrum": sc["best_peak"]["spectrum"],
                                                                          "order": sc["best_peak"]["order"]})
            else:
                tr = {"n_clear_windows": 0, "drift_pct": None, "warning": None}
            r["shaft"], r["drift"] = sc, tr
            if sc["warning"] is None:
                flag(k, "No clear 1-3 x shaft peak (raw or envelope): this file cannot check fs/rpm.")
            elif sc["warning"]:
                flag(k, f"Shaft peak is off by {sc['off_pct']:+.2f}% from the encoder rpm (limit 0.5%): fs or rpm is "
                        f"wrong. If rpm is right, the real fs is about {sc['fs_if_rpm_right']:g} Hz.")
            if tr.get("warning"):
                flag(k, f"rpm drift {tr['drift_pct']:.2f}% within the file (from the signal; rule: > 1% means "
                        "record again).")
            if r.get("drift_json_pct") is not None and r["drift_json_pct"] > 100 * rig_io.RPM_DRIFT_MAX:
                flag(k, f"rpm drift {r['drift_json_pct']:.2f}% from rpm_min/rpm_max in the JSON.")

    comp = {}
    if "kt1" in files and "kt3" in files:
        a, b = files["kt3"]["rms_1000_5400"], files["kt1"]["rms_1000_5400"]
        snr = 20 * math.log10((a + 1e-12) / (b + 1e-12))
        comp["signal_over_floor_dB"] = round(snr, 1)
        if files["kt1"]["gain"] is not None and files["kt3"]["gain"] is not None \
                and files["kt1"]["gain"] != files["kt3"]["gain"]:
            flag("kt1/kt3", "kt1 and kt3 have different gains: the signal/floor comparison is invalid, record kt1 "
                            "again at max gain.")
        if snr < SNR_MIN_DB:
            flag("kt1/kt3", f"b01 is only {snr:.1f} dB above the electrical floor in 1000-5400 Hz (hint >= "
                            f"{SNR_MIN_DB:g} dB): vibration is close to circuit noise.")
    if "kt2" in files and "kt3" in files:
        comp["rms_kt3_over_kt2"] = round(files["kt3"]["rms_total"] / (files["kt2"]["rms_total"] + 1e-12), 2)
        if comp["rms_kt3_over_kt2"] < 1.5:
            flag("kt2/kt3", f"RMS at max gain is only {comp['rms_kt3_over_kt2']}x the min gain "
                            "(documentation: gain 1-11x): check the MCP6002 potentiometer.")
    for k in ("kt2", "kt3", "kt4", "kt5"):
        a = files.get(k, {}).get("adc", {})
        if a.get("countable") and a["levels_99_9"] < MIN_LEVELS:
            flag(k, f"99.9% of samples use only {a['levels_99_9']} ADC levels (~{a['bits_99_9']} bits, hint >= "
                    f"{MIN_LEVELS}): signal too small for the ADC.")
    if "kt4" in files and "kt5" in files and files["kt4"]["gain"] != files["kt5"]["gain"]:
        flag("kt4/kt5", "kt4 and kt5 have different gains in the JSON: both must use the same gain.")
    if "kt6" in files:
        r6 = files["kt6"]
        _, raw, _ = rig_io.read_wav(folder / r6["file"])
        f, p = psd(raw.astype(np.float64), r6["fs_used"])
        if "kt1" in files and files["kt1"]["fs_used"] == r6["fs_used"]:
            _, raw1, _ = rig_io.read_wav(folder / files["kt1"]["file"])
            f1, p1 = psd(raw1.astype(np.float64), files["kt1"]["fs_used"])
            if f1.size == f.size:
                p = np.clip(p - p1, 0, None)
                r6["kt1_floor_removed"] = True
        tot = band_rms(f, p, 20.0, None) ** 2 + 1e-30
        fr = {f"{lo:g}-{hi:g}" if hi else f">{lo:g}": round(band_rms(f, p, lo, hi) ** 2 / tot, 3) for lo, hi in TAP_BANDS}
        m = f >= 500
        r6["tap"] = {"energy_share": fr, "peak_Hz": round(float(f[m][np.argmax(p[m])]), 0) if m.any() else None,
                     "nyquist_Hz": r6["fs_used"] / 2}
        if fr[">6000"] > 0.5:
            flag("kt6", f"{fr['>6000']:.0%} of the tap energy is above 6 kHz: the CWT image (up to 5.4 kHz after "
                        "resampling to 12 kHz) barely sees impacts. Decide before scoring (rig documentation).")
    if "kt7a" in files and "kt7b" in files:
        a, b = files["kt7a"]["rms_1000_5400"], files["kt7b"]["rms_1000_5400"]
        d = 20 * math.log10((a + 1e-12) / (b + 1e-12))
        new = [l for l in files["kt7a"]["lines"]
               if not any(abs(l["Hz"] - m["Hz"]) <= 2 for m in files["kt7b"]["lines"])]
        comp["charger_rise_dB"], comp["lines_only_when_charging"] = round(d, 1), new
        if d > CHARGER_DB:
            flag("kt7", f"The charger raises 1000-5400 Hz by {d:.1f} dB: record test data unplugged.")
    return {"folder": str(folder), "files": files, "missing": missing, "unknown_role": unknown, "comparisons": comp,
            "warnings": flags}


def fs_check(wav: Path, stopwatch_s: float) -> dict:
    """Real fs = number of samples / stopwatch time."""
    fs_hdr, raw, _ = rig_io.read_wav(wav)
    jp = rig_io.find_json(wav)
    meta = rig_io.read_json(jp) if jp else {}
    n = raw.size
    t_file = n / fs_hdr
    fs_true = n / stopwatch_s
    r = {"file": wav.name, "fs_header": fs_hdr, "n_samples": n, "file_duration_s": round(t_file, 3),
         "stopwatch_s": stopwatch_s, "diff_s": round(t_file - stopwatch_s, 3), "fs_real_Hz": round(fs_true, 1),
         "fs_json": meta.get("fs"), "warnings": []}
    if abs(t_file - stopwatch_s) > FS_TOL * stopwatch_s:
        r["warnings"].append(f"Duration differs from the stopwatch by {t_file - stopwatch_s:+.2f} s (limit "
                             f"{FS_TOL * stopwatch_s:.1f} s): the header fs is wrong or the software drops samples.")
    if meta.get("fs") not in (None, "") and abs(float(meta["fs"]) - fs_true) > FS_TOL * fs_true:
        r["warnings"].append(f"fs in the JSON ({float(meta['fs']):g}) is more than 0.5% off the real fs "
                             f"({fs_true:.1f}): fix the rig software so the JSON stores the real fs.")
    if meta.get("rpm") not in (None, ""):
        sc = shaft_check(raw.astype(np.float64), fs_true, float(meta["rpm"]))
        r["shaft_at_real_fs"] = {k: sc.get(k) for k in ("ratio", "off_pct")}
    return r


def _fmt(v) -> str:
    return "" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def report_md(res: dict) -> str:
    L = ["# 608 measurement chain check", "",
         "Check files are only for tuning the hardware, never scored. This script runs no model and looks at no "
         "fault frequency.", ""]
    if res["warnings"]:
        L += ["## Warnings", ""] + [f"- **{c['item']}**: {c['text']}" for c in res["warnings"]] + [""]
    else:
        L += ["## Warnings", "", "No warnings.", ""]
    if res["missing"]:
        L += [f"Missing files: {', '.join(res['missing'])}.", ""]
    if res["unknown_role"]:
        L += [f"Skipped (name does not start with kt1_..kt7b_): {', '.join(res['unknown_role'])}.", ""]
    L += ["## Files", "",
          "| role | file | fs used | duration (s) | gain | ADC levels (99.9%) | bits | saturation | RMS 1000-5400 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in ROLES:
        r = res["files"].get(k)
        if not r:
            continue
        a = r["adc"]
        L.append(f"| {k} ({r['role']}) | {r['file']} | {r['fs_used']:g} | {r['duration_s']} | {_fmt(r['gain'])} | "
                 f"{a.get('levels_99_9', '')} | {a.get('bits_99_9', '')} | {r['saturation_frac']:.3%} | "
                 f"{r['rms_1000_5400']} |")
    L += ["", "## Shaft frequency vs encoder", "",
          "| role | rpm JSON | peak/encoder ratio | off by | fs if rpm right | rpm drift (signal) |", "|---|---|---|---|---|---|"]
    for k in MOTOR_ON:
        r = res["files"].get(k)
        if not r or "shaft" not in r:
            continue
        sc, tr = r["shaft"], r["drift"]
        off = "" if sc.get("off_pct") is None else f"{sc['off_pct']:+.2f}%"
        drift = "" if tr.get("drift_pct") is None else f"{tr['drift_pct']}%"
        L.append(f"| {k} | {_fmt(r['rpm_json'])} | {_fmt(sc.get('ratio'))} | {off} | "
                 f"{_fmt(sc.get('fs_if_rpm_right'))} | {drift} |")
    c = res["comparisons"]
    L += ["", "## Comparisons", ""]
    if "signal_over_floor_dB" in c:
        L.append(f"- b01 (kt3) over the electrical floor (kt1) in 1000-5400 Hz: {c['signal_over_floor_dB']} dB.")
    if "rms_kt3_over_kt2" in c:
        L.append(f"- RMS max gain / min gain (kt3/kt2): {c['rms_kt3_over_kt2']}x.")
    if "charger_rise_dB" in c:
        new = ", ".join(f"{v['Hz']:g} Hz" for v in c["lines_only_when_charging"]) or "none"
        L.append(f"- Charger: 1000-5400 Hz changes by {c['charger_rise_dB']:+} dB; lines only when charging: {new}.")
    if "kt6" in res["files"] and "tap" in res["files"]["kt6"]:
        g = res["files"]["kt6"]["tap"]
        parts = ", ".join(f"{k} Hz: {v:.0%}" for k, v in g["energy_share"].items())
        L.append(f"- Housing taps (kt6{', kt1 floor removed' if res['files']['kt6'].get('kt1_floor_removed') else ''}): "
                 f"{parts}; peak {g['peak_Hz']:g} Hz.")
    if "kt1" in res["files"]:
        vs = ", ".join(f"{v['Hz']:g} Hz (+{v['dB_above_floor']} dB)" for v in res["files"]["kt1"]["lines"]) or "none"
        L.append(f"- Electrical lines with the motor off (kt1): {vs}.")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Check the 608 measurement chain (no model).")
    ap.add_argument("--dir", help="check folder (kt1_..kt7b_ + JSON)")
    ap.add_argument("--out", help="report folder (default: --dir)")
    ap.add_argument("--fs-file", help="5-minute WAV for measuring the real fs")
    ap.add_argument("--stopwatch-s", type=float, help="stopwatch seconds for --fs-file")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if a.fs_file:
        if not a.stopwatch_s:
            raise SystemExit("--fs-file needs --stopwatch-s <seconds>")
        r = fs_check(Path(a.fs_file), a.stopwatch_s)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    if not a.dir:
        ap.error("need --dir, --fs-file or --selftest")
    folder = Path(a.dir)
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    res = check_dir(folder)
    out = Path(a.out) if a.out else folder
    out.mkdir(parents=True, exist_ok=True)
    (out / "check_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float),
                                           encoding="utf-8")
    md = report_md(res)
    (out / "check_report.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {out / 'check_report.md'} and .json")


def _selftest() -> None:
    """Synthetic recordings with known problems that must be caught."""
    import tempfile
    from scipy.io import wavfile
    tmp = Path(tempfile.mkdtemp(prefix="check_selftest_"))
    rng = np.random.default_rng(0)
    fs_hdr = 20_000

    def adc(v: np.ndarray) -> np.ndarray:
        # 12-bit ADC centred at 2048, shifted left 4 bits into 16-bit WAV (the real mapping is unknown)
        q = np.clip(np.round(2048 + v), 0, 4095).astype(np.int64)
        return ((q - 2048) * 16).astype(np.int16)

    def rig(dur: float, rpm: float, gain: float, fs_true: float = fs_hdr, drift: float = 0.0,
            hum: float = 2.0, extra_hz: Optional[float] = None, taps: bool = False, motor: bool = True) -> np.ndarray:
        t = np.arange(int(dur * fs_true)) / fs_true
        fr = rpm / 60 * (1 + drift * t / dur)
        ph = 2 * np.pi * np.cumsum(fr) / fs_true
        v = rng.standard_normal(t.size) * 1.5 + hum * np.sin(2 * np.pi * 50 * t)
        if motor:
            v += gain * (3 * np.sin(ph) + 1.5 * np.sin(2 * ph) + 2 * rng.standard_normal(t.size))
        if extra_hz:
            v += 60 * np.sin(2 * np.pi * extra_hz * t)
        if taps:
            for t0 in np.arange(0.5, dur, 2.0):
                i = int(t0 * fs_true)
                k = np.arange(min(400, t.size - i))
                v[i:i + k.size] += 1500 * np.exp(-k / 60) * np.sin(2 * np.pi * 7500 * k / fs_true)
        return adc(v)

    d = tmp / "check"
    d.mkdir()

    def save(name: str, x: np.ndarray, meta: dict) -> None:
        wavfile.write(str(d / f"{name}.wav"), fs_hdr, x)
        (d / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")

    save("kt1_motor_off", rig(30, 0, 0, motor=False), {"fs": fs_hdr, "gain": 11})
    x2 = rig(60, 1797, 1.0)
    x2[30_000:30_040] = (0 - 2048) * 16                                                               # 2 ms at 0 V
    save("kt2_b01_gain1", x2, {"fs": fs_hdr, "rpm": 1797, "gain": 1})
    save("kt3_b01_gain11", rig(60, 1797, 11.0, drift=0.03), {"fs": fs_hdr, "rpm": 1797, "gain": 11})   # 3% drift
    save("kt4_b03", rig(60, 1797 * 1.02, 300.0), {"fs": fs_hdr, "rpm": 1797, "gain": 11})            # saturated, rpm 2% off
    save("kt5_b05", rig(60, 1797, 11.0), {"fs": fs_hdr, "rpm": 1797, "gain": 11})
    save("kt6_tap", rig(30, 0, 0, motor=False, taps=True), {"fs": fs_hdr, "gain": 11})
    save("kt7a_charging", rig(30, 1797, 11.0, hum=40.0, extra_hz=3300), {"fs": fs_hdr, "rpm": 1797, "gain": 11})
    save("kt7b_unplugged", rig(30, 1797, 11.0), {"fs": fs_hdr, "rpm": 1797, "gain": 11})
    save("other_note", rig(5, 1797, 1.0), {"fs": fs_hdr})
    res = check_dir(d)
    by = {}
    for c in res["warnings"]:
        by.setdefault(c["item"], []).append(c["text"])
    assert not res["missing"] and res["unknown_role"] == ["other_note.wav"], res["missing"]
    assert any("saturation" in t for t in by.get("kt4", [])), by
    assert any("off by" in t for t in by.get("kt4", [])), by
    assert any("drift" in t for t in by.get("kt3", [])), by
    assert not any("off by" in t or "drift" in t or "saturation" in t or "loose" in t for t in by.get("kt5", [])), by
    assert any("loose wire" in t for t in by.get("kt2", [])) and res["files"]["kt2"]["dropout"]["n_low"] == 40, by
    assert abs(res["files"]["kt5"]["shaft"]["ratio"] - 1) < 0.001, res["files"]["kt5"]["shaft"]
    assert res["files"]["kt2"]["adc"]["step"] == 16 and res["files"]["kt2"]["adc"]["levels_99_9"] < MIN_LEVELS
    assert any("ADC levels" in t for t in by.get("kt2", [])), by
    assert any("6 kHz" in t for t in by.get("kt6", [])), by
    assert any("charger" in t.lower() for t in by.get("kt7", [])), by
    assert any(abs(v["Hz"] - 3300) <= 2 for v in res["comparisons"]["lines_only_when_charging"]), res["comparisons"]
    assert any(abs(v["Hz"] - 50) <= 2 for v in res["files"]["kt1"]["lines"]), res["files"]["kt1"]["lines"]
    report_md(res)
    json.dumps(res, ensure_ascii=False, default=float)

    # header says 20 000 Hz but the ADC runs at 19 800 Hz
    x = rig(300, 1797, 11.0, fs_true=19_800)
    wavfile.write(str(tmp / "fs_5min.wav"), fs_hdr, x)
    (tmp / "fs_5min.json").write_text(json.dumps({"fs": fs_hdr, "rpm": 1797}), encoding="utf-8")
    r = fs_check(tmp / "fs_5min.wav", 300.0)
    assert abs(r["fs_real_Hz"] - 19_800) < 1 and len(r["warnings"]) == 2, r
    assert abs(r["shaft_at_real_fs"]["ratio"] - 1) < 0.001, r
    r_ok = fs_check(tmp / "fs_5min.wav", 297.3)
    assert not any("Duration" in t for t in r_ok["warnings"]), r_ok
    print("SELFTEST PASS:", tmp)


if __name__ == "__main__":
    main(sys.argv[1:])
