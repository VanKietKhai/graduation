"""Export real laptop runs as static data for the Vercel page (web_vercel/public/data).

    python export_web_results.py                         # uses web_export_plan.json
    python export_web_results.py --plan web_export_plan.json --out web_vercel/public/data

Same models, locks and file picking as web_demo.py. Files, seeds and SNR are fixed in the plan before
running, and every result is exported, wrong or uncertain ones included. Only short downsampled signals,
a reduced envelope spectrum and 3 CWT images leave the laptop; no models, no raw data.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import torch
from PIL import Image

import demo_core as core
import demo_view as view
from demo_core import CLASSES, pd_

HERE = Path(__file__).resolve().parent
KIND = {"unseen": {"en": "Unseen bearing", "vi": "Vòng bi lạ"}, "oof": {"en": "OOF", "vi": "OOF"}}


def load_cfg(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"{path} not found. Open web_demo.py, fill in Paths and press 'Save paths' first.")
    return json.loads(path.read_text(encoding="utf-8"))


def pick(plan_item: dict, unseen, oof):
    kinds = plan_item.get("kind", ["unseen"])
    pool = (unseen if "unseen" in kinds else []) + (oof if "oof" in kinds else [])
    ds = plan_item.get("datasets") or sorted({r.dataset for r in pool})
    cl = plan_item.get("classes") or list(CLASSES)
    pool = [r for r in pool if r.dataset in ds and r.label in cl]
    if plan_item.get("files"):
        want = set(plan_item["files"])
        return [r for r in pool if r.file_id in want], ds, cl
    return core.pick_random(pool, int(plan_item.get("seed", 42))), ds, cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "demo_config.json"))
    ap.add_argument("--plan", default=str(HERE / "web_export_plan.json"))
    ap.add_argument("--out", default=str(HERE / "web_vercel" / "public" / "data"))
    ap.add_argument("--sample", action="store_true", help="mark the export as SAMPLE DATA (UI testing only)")
    a = ap.parse_args()
    cfg = load_cfg(Path(a.config))
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "files").mkdir(parents=True)

    bank = core.load_bank(cfg["models"], device="cuda" if torch.cuda.is_available() else "cpu")
    dirs = {k: cfg[k] for k in ("hust", "ottawa", "cwru", "mfpt", "pu") if cfg.get(k)}
    recs = core.scan_catalog(dirs)
    unseen, oof, locked = core.split_catalog(recs, bank)
    pool = pd_.find_noise_pool(cfg.get("noise")) if cfg.get("noise") and Path(cfg["noise"]).is_dir() else {}
    print(f"{len(bank.runs)} runs, {len(unseen)} unseen files, {len(oof)} OOF files, {len(locked)} locked")

    runs = []
    for item in plan["runs"]:
        picks, ds, cl = pick(item, unseen, oof)
        snr = item.get("snr")
        if snr is not None and not pool:
            raise SystemExit(f"{item['name']}: SNR {snr} needs a noise folder")
        entry = {"name": item["name"], "description": item.get("description", ""),
                 "kind": [KIND[k] for k in item.get("kind", ["unseen"])],
                 "seed": item.get("seed"), "datasets": ds, "classes": cl, "snr_db": snr,
                 "max_segments": item.get("max_seg", 6), "files": [], "totals": {}}
        for r in picks:
            src = core.source_from_record(r, bank)
            print(f"  [{item['name']}] {r.file_id} ...", flush=True)
            res = core.diagnose(bank, src, snr, pool, item.get("max_seg", 6))
            stem = f"{item['name']}__{r.file_id}".replace("@", "_")
            d = view.web_payload(res)
            d["cwt_images"] = []
            for i, im in enumerate(view.scalogram_images(res)):
                name = f"{stem}_cwt{i}.png"
                Image.fromarray(im).save(out / "files" / name)
                d["cwt_images"].append(f"files/{name}")
            (out / "files" / f"{stem}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            entry["files"].append({"id": stem, "file": r.file_id, "dataset": r.dataset, "true_label": r.label,
                                   "verdict": res.final, "match": d["match"], "verdict_kind": d["verdict_kind"],
                                   "confidence": round(res.final_conf, 4),
                                   "mode": KIND["oof" if src.fold is not None else "unseen"], "oof_fold": src.fold})
            entry["totals"][d["match"]] = entry["totals"].get(d["match"], 0) + 1
        runs.append(entry)

    shutil.copy(cfg.get("official", str(HERE / "official_results.json")), out / "official_results.json")
    index = {"run_date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "sample": bool(a.sample),
             "n_runs": len(bank.runs), "noise_seed": core.SEED, "conf_threshold": core.CONF_THR,
             "envelope_threshold_db": core.ENV_DETECT_DB, "runs": runs}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Done: {out} ({sum(len(r['files']) for r in runs)} files)")


if __name__ == "__main__":
    main()
