# -*- coding: utf-8 -*-
"""One command to check the demo laptop before the defense. Runs no diagnosis; prints OK / WARN / FAIL.

    python demo_check.py
    python demo_check.py --data C:\\AIP491\\du_lieu_608 --zero-shot C:\\AIP491\\zero_shot_01

Paths come from demo_config.json (saved by the web demo sidebar), else the web demo defaults.
FAIL = the demo cannot run that part. WARN = optional part missing (rig data, adapted model, ESP32).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data"
HUST_BACKUP = ("N402", "O704", "I700", "B604")     # backup set locked 2026-11-27 (seed 42, clean, 6 segments)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="rig data folder for score_rig.py (optional)")
    ap.add_argument("--zero-shot", help="score_rig.py --out folder (optional)")
    a = ap.parse_args(argv)
    res = {"FAIL": 0, "WARN": 0}

    def item(level: str, text: str, fix: str = "") -> None:
        print(f"[{level:4}] {text}" + (f"\n       -> {fix}" if fix and level != "OK" else ""))
        if level in res:
            res[level] += 1

    # 1. packages
    for mod, need in (("torch", True), ("streamlit", True), ("plotly", True), ("scipy", True), ("pywt", True),
                      ("serial", False)):
        try:
            m = __import__(mod)
            item("OK", f"{mod} {getattr(m, '__version__', '')}")
        except ImportError:
            pkg = {"pywt": "PyWavelets", "serial": "pyserial"}.get(mod, mod)
            item("FAIL" if need else "WARN", f"{mod} missing" + ("" if need else " (needed only for the Live page)"),
                 f"pip install {pkg}")
    try:
        import torch
    except ImportError:
        print("NOT READY")
        return 1
    if torch.cuda.is_available():
        item("OK", f"GPU {torch.cuda.get_device_name(0)}")
    else:
        item("WARN", "no CUDA GPU: diagnosis is several times slower", "install the CUDA build of torch (pytorch.org)")

    import demo_core as core
    import rig_io
    from demo_core import pd_

    cfg = {"models": str(HERE / "models_j2"), "hust": "", "noise": pd_.NOISE_ROOT,
           "rig_geometry": str(HERE / "rig_608.json"), "official": str(HERE / "official_results.json"),
           "adapted": str(HERE / "adapted_model.pt"), "rig_exports": ""}
    cf = HERE / "demo_config.json"
    if cf.is_file():
        cfg.update({k: v for k, v in json.loads(cf.read_text(encoding="utf-8")).items() if v})
        item("OK", f"paths from {cf.name}")
    else:
        item("WARN", "no demo_config.json: using defaults", "open the web demo, fill 'Paths' in the sidebar, Save")

    # 2. models
    bank = None
    try:
        bank = core.load_bank(cfg["models"])
        item("OK", f"models: {len(bank.runs)} J2 runs in {cfg['models']}")
    except core.DemoError as e:
        item("FAIL", f"models: {e}", "the 15 J2 run folders (each with best.pt), DEMO_GUIDE section 2")

    # 3. files the web reads
    try:
        n, d, D = core.load_rig_geometry(cfg["rig_geometry"])
        item("OK", f"rig_608.json verified: {n} balls, d {d}, D {D}")
    except core.DemoError as e:
        item("FAIL", f"rig_608.json: {e}", "copy rig_608.json from the old v3 folder")
    p = Path(cfg["official"])
    item("OK" if p.is_file() else "FAIL", f"official results {p.name}", "copy official_results.json from the old v3 folder")

    # 4. noise pool + HUST backup set
    pool = pd_.find_noise_pool(cfg["noise"]) if Path(cfg["noise"]).is_dir() else {}
    nn = sum(len(v) for v in pool.values())
    item("OK" if nn == 130 else "FAIL", f"noise pool: {nn} files (expected 130)",
         "point 'Noise' at the Noises-master folder used for the test store")
    recs = []
    if cfg.get("hust") and Path(cfg["hust"]).is_dir():
        try:
            recs = core.scan_catalog({"hust": cfg["hust"]})
        except SystemExit as e:
            item("FAIL", f"HUST scan: {e}")
    ids = {r.file_id for r in recs}
    miss = [f for f in HUST_BACKUP if not any(i.startswith(f) for i in ids)]
    item("OK" if len(recs) == 57 and not miss else "FAIL",
         f"HUST: {len(recs)} files (expected 57); backup set {' '.join(HUST_BACKUP)}"
         + (f" missing {' '.join(miss)}" if miss else " present"),
         "set 'HUST' in the sidebar to the folder with the .mat files (Mendeley cbv7jyx4p9 v3)")

    # 5. rig data (optional until recorded)
    if a.data:
        dd = Path(a.data)
        if not dd.is_dir():
            item("FAIL", f"rig data folder {dd} not found")
        else:
            import score_rig as sr
            rlog = rig_io.read_recording_log(dd / rig_io.LOG_FILE) if (dd / rig_io.LOG_FILE).is_file() else {}
            recs_r, errs, _ = sr.collect(dd, rlog)
            miss_r = sr.completeness(recs_r)
            labels = sorted({r["label"] for r in recs_r})
            item("OK" if not errs else "FAIL", f"rig data: {len(recs_r)} piezo files, classes {labels}, "
                 f"{len({r['bearing'] for r in recs_r})} bearings" + (f"; {len(errs)} errors: {errs[0]}" if errs else ""),
                 "fix names/JSON (import_rig_exports.py), see RIG_WEB_GUIDE_vi.md")
            for m in miss_r[:4]:
                item("WARN", m, "record the missing mount/speed (protocol: 2 mounts x 2 speeds)")
            item("OK" if rlog else "WARN", f"{rig_io.LOG_FILE}: {len(rlog)} rows", "fill rpm at 0/30/60/90 s")
    else:
        item("WARN", "rig data not checked (no --data): the rig part of the demo falls back to HUST",
             "after recording: python demo_check.py --data <folder>")
    if a.zero_shot:
        z = Path(a.zero_shot)
        ok = (z / "rig_608_results.json").is_file() and (z / "rig_608_segments.csv").is_file()
        item("OK" if ok else "FAIL", f"zero-shot result in {z}", "run score_rig.py once with --out <new folder>")
    p = Path(cfg["adapted"])
    item("OK" if p.is_file() else "WARN", f"adapted model {p.name}" + ("" if p.is_file() else " not present (optional)"),
         "only after score_rig + adapt_rig, and only if adapt_rig marked a level helpful")

    # 6. ESP32 / disk
    try:
        import rig_live
        ports = rig_live.list_ports()
        item("OK" if ports else "WARN", f"COM ports: {', '.join(d for d, _ in ports) or 'none'}",
             "plug in the ESP32 (driver CH340) for the Live page; the simulator works without it")
    except Exception as e:     # pragma: no cover
        item("WARN", f"COM port scan failed: {e}")
    free = shutil.disk_usage(HERE).free / 2**30
    item("OK" if free > 10 else "WARN", f"free disk {free:.0f} GB", "free space for caches (adapt_rig ~5-7 GB)")

    print("READY" if not res["FAIL"] else "NOT READY", f"({res['FAIL']} FAIL, {res['WARN']} WARN)")
    return 1 if res["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
