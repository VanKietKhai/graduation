# -*- coding: utf-8 -*-
"""File helpers for the 608 rig, shared by check_recordings.py and score_rig.py (no torch needed).

Conventions come from the rig documentation and the recording guide:
    - WAV name: <label>_b<id>_lap<n>_<rpm>rpm_<channel>.wav, e.g. outer_b03_lap2_1800rpm_piezo.wav
    - Matching JSON with "fs", "rpm", "label"; same stem, or the stem without _piezo / _mic.
    - Optional log so_ghi.csv, one row per recording: file, rpm_0, rpm_30, rpm_60, rpm_90, ghi_chu.
      Excel in Vietnamese locale saves ';' separators and decimal commas; both are accepted.
    - A recording whose rpm drifts more than 1% must be redone.

Exports of the rig team's web_giam_sat.py (one folder per recording: piezo.wav, mic.wav, thong_tin.json)
are read by read_export(); normalize_meta() maps their JSON keys (fs_piezo_Hz, rpm_trung_vi, nhan,
ma_vong_bi) to the keys above. Only piezo.wav goes to the models: the folder's own CWT images (anh_cwt/)
use a different CWT and are never read here.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

LABELS = ("normal", "outer", "inner", "ball")
FILE_RE = re.compile(r"^(?P<label>normal|outer|inner|ball)_b(?P<bearing>\d+)_lap(?P<rep>\d+)_(?P<rpm>\d+)rpm_"
                     r"(?P<channel>piezo|mic)$", re.IGNORECASE)
RPM_DRIFT_MAX = 0.01
RPM_BAND = (1730.0, 1797.0)  # protocol speeds; a reading outside the band +-1% is flagged, not rejected
EXPORT_JSON, EXPORT_PIEZO, EXPORT_MIC = "thong_tin.json", "piezo.wav", "mic.wav"
FS_PIEZO_NOMINAL, FS_MIC_NOMINAL = 20000, 16000
# Piezo samples are sent as (raw12 - 2048) * 16 (firmware giam_sat_vong_bi, rig README). A sample is "bad"
# below 0.05 V, above 3.05 V or not a multiple of 16: same rule as bad_mask() in web_giam_sat.py.
ADC_SHIFT, ADC_MID, ADC_MAX, VREF = 16, 2048, 4095, 3.3
DROP_LO_V, DROP_HI_V = 0.05, 3.05
RPM_COLS = ("rpm_0", "rpm_30", "rpm_60", "rpm_90")
LOG_FILE = "so_ghi.csv"      # name and columns fixed by the recording guide
LOG_NOTE_COL = "ghi_chu"


def parse_name(stem: str) -> Optional[dict]:
    """'outer_b3_lap2_1800rpm_piezo' -> {label, bearing: 'b03', rep: 2, rpm_tag: 1800, channel}; None if no match."""
    m = FILE_RE.match(stem)
    if not m:
        return None
    return {"label": m["label"].lower(), "bearing": f"b{int(m['bearing']):02d}", "rep": int(m["rep"]),
            "rpm_tag": int(m["rpm"]), "channel": m["channel"].lower()}


def find_json(wav: Path) -> Optional[Path]:
    for c in (wav.with_suffix(".json"), wav.with_name(re.sub(r"_(piezo|mic)$", "", wav.stem, flags=re.I) + ".json")):
        if c.is_file():
            return c
    return None


def read_json(path: Path) -> dict:
    # utf-8-sig also reads files Notepad saved as "UTF-8 with BOM"
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_wav(path: Path) -> Tuple[int, np.ndarray, int]:
    """(header fs, first channel in the file's own dtype, number of channels)."""
    fs, x = wavfile.read(str(path))
    n_ch = 1 if x.ndim == 1 else x.shape[1]
    return int(fs), (x if x.ndim == 1 else x[:, 0]), n_ch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _num(s: str) -> Optional[float]:
    s = (s or "").strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def read_recording_log(path: Path) -> Dict[str, dict]:
    """lower-case stem -> {rpm_readings: [...], note}. Stops if there is no 'file' column."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    except (csv.Error, IndexError):
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if rows and "file" not in {(k or "").strip().lower() for k in rows[0]}:
        raise ValueError(f"{Path(path).name}: no 'file' column")
    out = {}
    for r in rows:
        r = {(k or "").strip().lower(): (v or "") for k, v in r.items()}
        name = Path(r["file"].strip()).stem.lower()
        if not name:
            continue
        vals = [_num(r.get(c, "")) for c in RPM_COLS]
        out[name] = {"rpm_readings": [v for v in vals if v is not None], "note": r.get(LOG_NOTE_COL, "").strip()}
    return out


def rpm_drift(readings: List[float]) -> Optional[float]:
    """(max - min) / mean; needs at least 2 readings."""
    v = [float(r) for r in readings if r is not None]
    if len(v) < 2 or np.mean(v) <= 0:
        return None
    return float((max(v) - min(v)) / np.mean(v))


def bearing_id(s) -> Optional[str]:
    """'b1', 'B01', '1', ' b03 ' -> 'b01'/'b03'; anything else -> None."""
    m = re.fullmatch(r"\s*[bB]?0*(\d{1,3})\s*", str(s or ""))
    return f"b{int(m[1]):02d}" if m and int(m[1]) > 0 else None


def normalize_meta(meta: dict) -> dict:
    """JSON of a rig recording -> {fs, rpm, label, bearing, rpm_min, rpm_max, lost_packets, source}.

    Accepts the v3 keys (fs, rpm, label) and the web_giam_sat.py keys (fs_piezo_Hz, rpm_trung_vi, nhan,
    ma_vong_bi, rpm_min, rpm_max, goi_mat). v3 keys win when both are present. Missing values are None.
    label is None unless it is one of LABELS (the rig web also offers 'thu' = trial and an empty label).
    """
    def num(*keys):
        for k in keys:
            v = meta.get(k)
            if v not in (None, ""):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None

    raw_label = str(meta.get("label", meta.get("nhan", "")) or "").strip().lower()
    lost = meta.get("goi_mat")
    return {"fs": num("fs", "fs_piezo_Hz"), "rpm": num("rpm", "rpm_trung_vi"),
            "label": raw_label if raw_label in LABELS else None, "label_raw": raw_label,
            "bearing": bearing_id(meta.get("bearing", meta.get("ma_vong_bi", ""))),
            "rpm_min": num("rpm_min"), "rpm_max": num("rpm_max"),
            "lost_packets": {str(k): int(v) for k, v in lost.items()} if isinstance(lost, dict) else None,
            "source": "web_giam_sat" if "fs_piezo_Hz" in meta or "nhan" in meta else "v3"}


def read_export(folder: Path) -> Tuple[Path, dict]:
    """(piezo.wav path, raw JSON) of one web_giam_sat.py export folder; ValueError if a file is missing."""
    folder = Path(folder)
    wav, js = folder / EXPORT_PIEZO, folder / EXPORT_JSON
    missing = [p.name for p in (wav, js) if not p.is_file()]
    if missing:
        raise ValueError(f"{folder}: missing {', '.join(missing)}")
    return wav, read_json(js)


def find_exports(root: Path) -> List[Path]:
    """Export folders (containing thong_tin.json and piezo.wav) at root itself or one/two levels below."""
    root = Path(root)
    out = [p.parent for pat in (EXPORT_JSON, f"*/{EXPORT_JSON}", f"*/*/{EXPORT_JSON}") for p in root.glob(pat)
           if (p.parent / EXPORT_PIEZO).is_file()]
    return sorted(set(out))


def rig_checks(m: dict) -> List[Tuple[str, dict]]:
    """Protocol warnings for a normalized meta: (message key, args). They warn; they never block scoring."""
    out = []
    lo, hi = RPM_BAND[0] * (1 - RPM_DRIFT_MAX), RPM_BAND[1] * (1 + RPM_DRIFT_MAX)
    if m.get("rpm") is not None and not lo <= m["rpm"] <= hi:
        out.append(("warn.rig_rpm_band", {"rpm": m["rpm"], "lo": RPM_BAND[0], "hi": RPM_BAND[1]}))
    if m.get("rpm_min") and m.get("rpm_max"):
        d = rpm_drift([m["rpm_min"], m["rpm_max"]])
        if d is not None and d > RPM_DRIFT_MAX:
            out.append(("warn.rig_rpm_drift", {"d": d, "lo": m["rpm_min"], "hi": m["rpm_max"]}))
    lost = m.get("lost_packets") or {}
    if sum(lost.values()):
        # web_giam_sat.py counts lost packets since it connected, not per recording
        out.append(("warn.rig_lost", {"p": lost.get("1", 0), "m": lost.get("2", 0), "r": lost.get("3", 0)}))
    if m.get("source") == "web_giam_sat" and m.get("label") is None:
        out.append(("warn.rig_no_label", {"raw": m.get("label_raw") or "-"}))
    return out


def is_shifted_adc(x: np.ndarray) -> bool:
    """True if int samples look like (raw12 - 2048) * 16: every sample a multiple of 16 except rare glitches."""
    if x.dtype.kind not in "iu" or x.size == 0:
        return False
    return float(np.mean(x.astype(np.int64) % ADC_SHIFT == 0)) > 0.99


def to_volt(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float64) / ADC_SHIFT + ADC_MID) * VREF / ADC_MAX


def dropout_stats(x: np.ndarray, fs: float) -> Optional[dict]:
    """Bad samples of a piezo recording in the rig encoding (loose wire -> 0 V, rail, broken packet).

    None when the WAV is not in that encoding (the rule then means nothing). Warning only: the locked
    scoring protocol (2026-11-26) does not drop windows, so the result is reported, not used.
    """
    if not is_shifted_adc(x):
        return None
    v = to_volt(x)
    bad = (v < DROP_LO_V) | (v > DROP_HI_V) | (x.astype(np.int64) % ADC_SHIFT != 0)
    n = int(bad.sum())
    longest = 0
    if n:
        e = np.flatnonzero(np.diff(np.concatenate(([0], bad.view(np.int8), [0]))))
        longest = int((e[1::2] - e[::2]).max())
    return {"n_bad": n, "frac": n / x.size, "longest_ms": round(1000 * longest / fs, 1),
            "n_low": int((v < DROP_LO_V).sum()), "n_high": int((v > DROP_HI_V).sum()),
            "n_broken": int((x.astype(np.int64) % ADC_SHIFT != 0).sum())}
