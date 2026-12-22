"""test_selftests.py - goi 3 bo selftest san co (khong sua chung). Danh dau `cham`: bo qua bang  pytest -m "not cham".

  pytest tests -m cham        # ~1 phut (pipeline) + 30-50 phut (model) + ~15 phut (demo, can moi truong aip491_demo)
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from conftest import PIPELINE, ROOT


def _chay(script, cwd, cho):
    env = dict(os.environ, AIP491_PIPELINE=str(PIPELINE), PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, str(script)], cwd=str(cwd), env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    duoi = "\n".join((p.stdout + p.stderr).splitlines()[-30:])
    assert p.returncode == 0 and cho in p.stdout, duoi


@pytest.mark.cham
def test_selftest_pipeline():
    _chay(PIPELINE / "selftest.py", PIPELINE, "SELFTEST PASS")


@pytest.mark.cham
def test_selftest_model():
    pytest.importorskip("torchvision")
    _chay(ROOT / "src" / "model" / "selftest_model.py", ROOT / "src" / "model", "SELFTEST MODEL PASS")


@pytest.mark.cham
def test_selftest_demo():
    pytest.importorskip("gradio")
    _chay(ROOT / "src" / "demo" / "selftest_demo.py", ROOT / "src" / "demo", "SELFTEST DEMO PASS")
