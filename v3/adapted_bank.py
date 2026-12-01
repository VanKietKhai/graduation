# -*- coding: utf-8 -*-
"""Optional demo mode: J2 adapted to the 608 rig (extension; the official rig result stays zero-shot).

adapt_rig.py saves adapted_model.pt only when a level was "helpful" in both splits. The saved model is the
split-A version, adapted on bearings b01 b03 b05 b07, so it may only diagnose rig files from the other bearings
(b02 b04 b06 b08). Locks, all raising DemoError:
    - the 15 base runs must be byte-identical to the ones adapt_rig.py used (sha256);
    - only rig recordings (dataset rig608), named <label>_b<id>_..., from a bearing not used to adapt.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

import demo_core as core
import rig_io
from texts import DemoError

ADAPT_VERSION = "adapt_rig_v1"
METHODS = ("M1_1file", "M1", "M2")


@dataclass
class AdaptedBank(core.ModelBank):
    adapted: dict = field(default_factory=dict)   # method, adapt_bearings, score_bearings, delta, sha256


def load_adapted(bank: core.ModelBank, path: str) -> AdaptedBank:
    """Copy of `bank` with the saved BN stats, physics normalisation and head applied. `bank` is not changed."""
    p = Path(path)
    if not p.is_file():
        raise DemoError("err.adapted_missing", name=p.name)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck.get("version") != ADAPT_VERSION or ck.get("method") not in METHODS or ck.get("helpful") is not True:
        raise DemoError("err.adapted_bad", name=p.name)
    by_key = {(r["backbone"], int(r["fold"])): r for r in ck["runs"]}
    models, norms = {}, {}
    for bb, ms in bank.models.items():
        models[bb], norms[bb] = [], []
        for k, m in enumerate(ms):
            info = next(r for r in bank.runs if r.backbone == bb and r.fold == k)
            saved = by_key.get((bb, k))
            if saved is None or saved["sha256"] != rig_io.sha256_file(Path(info.path)):
                raise DemoError("err.adapted_base", run=info.run_name)
            m2 = copy.deepcopy(m)
            if saved["bn"]:
                mods = dict(m2.net.named_modules())
                for name, (mu, var) in saved["bn"].items():
                    bn = mods[name]
                    if not isinstance(bn, nn.modules.batchnorm._BatchNorm):
                        raise DemoError("err.adapted_bad", name=p.name)
                    bn.running_mean.copy_(mu.to(bn.running_mean.device))
                    bn.running_var.copy_(var.to(bn.running_var.device))
            if saved["head"]:
                m2.head[1].load_state_dict(saved["head"])
            models[bb].append(m2.eval())
            nm = saved["phys_norm"] or bank.norms[bb][k]
            norms[bb].append({"mean": nm["mean"].float(), "std": nm["std"].float()})
    meta = {k: ck[k] for k in ("method", "method_name", "split", "adapt_bearings", "score_bearings", "calib_file",
                               "delta_macro_f1", "results_sha256", "time")}
    meta["sha256"] = rig_io.sha256_file(p)
    return AdaptedBank(models, norms, bank.runs, bank.trained_groups, bank.device, bank.cv_map, adapted=meta)


def check_source(abank: AdaptedBank, src: core.Source, bearing: str | None = None) -> None:
    """The adapted model only diagnoses rig files from bearings it did not adapt on.

    The bearing comes from the file name, or from `bearing` (ma_vong_bi of a rig web export) when given.
    """
    if src.dataset != "rig608":
        raise DemoError("err.adapted_rig_only")
    if bearing is None:
        info = rig_io.parse_name(src.name)
        if info is None:
            raise DemoError("err.adapted_name", name=src.name)
        bearing = info["bearing"]
    if bearing not in abank.adapted["score_bearings"]:
        raise DemoError("err.adapted_seen", bearing=bearing, ok=" ".join(abank.adapted["score_bearings"]))
