"""conftest.py - dua src/pipeline va src/model vao sys.path cho pytest; dang ky nhan `cham` (bo kiem tra dai)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "pipeline"
MODEL = ROOT / "src" / "model"
for p in (MODEL, PIPELINE):              # model truoc: file cua model luon duoc uu tien (giong engine.add_pipeline_path)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("AIP491_PIPELINE", str(PIPELINE))


def pytest_configure(config):
    config.addinivalue_line("markers", "cham: bo kiem tra dai (selftest day du, 15-50 phut tren CPU)")
