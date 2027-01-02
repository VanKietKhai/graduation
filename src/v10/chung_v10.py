"""Duong dan, hang so va ten lan chay dung chung cho v10 (CNN ResNet18 chu dao, P3 xac minh).

v10 chi IMPORT code v8 (model/, pipeline/), khong sua file nao cua v8. Ket qua v10 nam rieng trong ket_qua_v10/.
Tim code v8: AIP491_MODEL -> ../model -> ../code ; AIP491_PIPELINE -> ../pipeline1 -> ../pipeline.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _tim(bien: str, ung_vien: list, can: tuple) -> Path:
    ds = [os.environ[bien]] if os.environ.get(bien) else ung_vien
    for c in ds:
        if all((Path(c) / f).is_file() for f in can):
            return Path(c).resolve()
    raise SystemExit(f"khong thay {can} trong {[str(c) for c in ds]}; dat bien moi truong {bien}")


MODEL = _tim("AIP491_MODEL", [HERE.parent / "model", HERE.parent / "code"], ("engine.py", "models.py", "p3_dac_trung.py"))
PIPE = _tim("AIP491_PIPELINE", [HERE.parent / "pipeline1", HERE.parent / "pipeline"], ("dataset.py", "cwt_core.py", "noise.py"))
os.environ["AIP491_PIPELINE"] = str(PIPE)
for _p in (str(PIPE), str(MODEL), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import khoa_hust_v10                                        # noqa: E402,F401  (cai khoa truoc khi import bat cu gi khac)
import engine                                               # noqa: E402

MO_HINH = ("resnet18", "efficientnet_b0", "convnext_tiny")
SEED = 2026                                                 # nhu v8
SNRS = ("clean", 10, 5, 0, -5, -10)
VAL_SNRS = (10, 0, -10)                                     # chon epoch, nhu v8
REC = 22                                                    # cua so / ban ghi
OUT = HERE / "ket_qua_v10"
SHA_P3 = ("7d13736cab7c13bce3e33b440739b739b89bdc408251396cb85d1fb923ff4a9c",      # p3_r0..r4.npz (demo_manifest.json)
          "59f0ae218b425811af15927b6c91c16e53c64a96047ca09bbe43c057eead620a",
          "d464a1169f62e7e6561a9a7450ab5a0c6b3f4947d67afd667412cb2ecc4f86c3",
          "31c7600014ddea83a27d1ade246614d8f79cf4bd491e46d03fc76b1051ea24cd",
          "e1e58d62af498c8c930e52b2aeece5a48f22d881749a356376f86429c2d2af2f")
