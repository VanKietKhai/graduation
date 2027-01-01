"""Ba CNN lon hon de so voi he cuoi: resnet50, efficientnet_b3, convnext_small.

build_model(...) giong models.build_model. Nam o file rieng vi SHA cua models.py da khoa trong quy_tac_sdust.json.
CBAM o cung vi tri nhu ban nho cung ho: sau 2 tang sau nhat.
"""
from __future__ import annotations

import functools

import torch.nn as nn
import torchvision.models as tvm

import models as M

THEM = {"efficientnet_b3": "EfficientNet_B3_Weights", "convnext_small": "ConvNeXt_Small_Weights"}
BACKBONES = M.BACKBONES + tuple(THEM)


def build_model(backbone: str = "resnet18", cbam: bool = True, pretrained: bool = True, dropout: float = 0.2,
                hybrid: bool = False, fault: bool = False):
    if backbone not in THEM:
        return M.build_model(backbone, cbam, pretrained, dropout, hybrid=hybrid, fault=fault)
    if fault and not hybrid:
        raise ValueError("fault=True (v7) chi dung voi hybrid=True")
    Net = functools.partial(M.HybridNet, fault=fault) if hybrid else M.BearingNet
    m = getattr(tvm, backbone)(weights=getattr(tvm, THEM[backbone]).IMAGENET1K_V1 if pretrained else None)
    f = list(m.features)
    if backbone == "efficientnet_b3":
        c7, c8 = M._out_ch(f[7]), M._out_ch(f[8])
        return Net(nn.Sequential(*f[:8], M._maybe(cbam, c7), f[8], M._maybe(cbam, c8)), nn.Identity(), c8, dropout, backbone)
    c5, c7 = M._out_ch(f[5]), M._out_ch(f[7])
    return Net(nn.Sequential(*f[:6], M._maybe(cbam, c5), f[6], f[7], M._maybe(cbam, c7)), m.classifier[0], c7, dropout, backbone)
