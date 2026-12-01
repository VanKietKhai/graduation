# -*- coding: utf-8 -*-
"""ImageNet backbone + optional physics branch (hybrid) + 4-class head.

Optional pieces kept for the ablations: residual CBAM on mid stages, MixStyle on early stages,
gated fusion and a SupCon projection head. The final J2 models use cbam=none, concat fusion.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from config import CBAM_REDUCTION, CBAM_SPATIAL_KERNEL, IMG_SIZE, NUM_CLASSES, SUPPORTED_BACKBONES


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = CBAM_REDUCTION):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel: int = CBAM_SPATIAL_KERNEL):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel, self.spatial = ChannelAttention(channels), SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class ResidualCBAM(nn.Module):
    """CBAM(x) + x, so the attention mask cannot wipe out pretrained features early in fine-tuning."""

    def __init__(self, channels: int):
        super().__init__()
        self.cbam = CBAM(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cbam(x) + x


# Stride 8 and 16 stages. At stride 32 one cell already covers ~24 ms, too coarse to separate impacts.
MID_STAGES: Dict[str, List[str]] = {
    "resnet18": ["layer2", "layer3"],
    "resnet50": ["layer2", "layer3"],
    "efficientnet_b0": ["features.3", "features.5"],
    "convnext_tiny": ["features.3", "features.5"],
}

ALL_STAGES: Dict[str, List[str]] = {
    "resnet18": ["layer1", "layer2", "layer3", "layer4"],
    "resnet50": ["layer1", "layer2", "layer3", "layer4"],
    "efficientnet_b0": [f"features.{i}" for i in range(1, 8)],
    "convnext_tiny": ["features.1", "features.3", "features.5", "features.7"],
}

MIXSTYLE_STAGES: Dict[str, List[str]] = {
    "resnet18": ["layer1", "layer2"],
    "resnet50": ["layer1", "layer2"],
    "efficientnet_b0": ["features.2", "features.3"],
    "convnext_tiny": ["features.1", "features.3"],
}


def mixstyle(x: torch.Tensor, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> torch.Tensor:
    """MixStyle (Zhou et al., 2021): mix per-channel mean/std between samples of the batch."""
    if x.size(0) < 2 or torch.rand(1).item() > p:
        return x
    dt = x.dtype
    xf = x.float()
    mu = xf.mean(dim=(2, 3), keepdim=True).detach()
    sig = (xf.var(dim=(2, 3), keepdim=True) + eps).sqrt().detach()
    lam = torch.distributions.Beta(alpha, alpha).sample((x.size(0), 1, 1, 1)).to(x.device)
    perm = torch.randperm(x.size(0), device=x.device)
    mu_m, sig_m = lam * mu + (1 - lam) * mu[perm], lam * sig + (1 - lam) * sig[perm]
    return ((xf - mu) / sig * sig_m + mu_m).to(dt)


class GatedFusion(nn.Module):
    """h = g * [z; p] with g = sigmoid(W [z; p]), one gate per dimension and per sample."""

    def __init__(self, dz: int, dp: int, num_classes: int, p_drop: float = 0.2):
        super().__init__()
        self.dz = dz
        self.gate = nn.Sequential(nn.Linear(dz + dp, dz + dp), nn.Sigmoid())
        nn.init.zeros_(self.gate[0].weight)
        nn.init.constant_(self.gate[0].bias, 2.0)  # g ~ 0.88 at start, i.e. close to concat
        self.out = nn.Sequential(nn.Dropout(p_drop), nn.Linear(dz + dp, num_classes))
        self.last_gate: Optional[torch.Tensor] = None

    def fuse(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, p], dim=1)
        g = self.gate(h)
        self.last_gate = torch.stack([g[:, :self.dz].mean(1), g[:, self.dz:].mean(1)], 1).detach()
        return g * h

    def forward(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.out(self.fuse(z, p))


class PhysMLP(nn.Module):
    """Physics features (already z-scored) -> 64-d vector."""

    def __init__(self, n_in: int, hidden: int = 64, p_drop: float = 0.2):
        super().__init__()
        self.out_dim = hidden
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(p_drop), nn.Linear(hidden, hidden), nn.ReLU(inplace=True))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)


class BearingFaultModel(nn.Module):
    """input_mode: 'cnn' (image only), 'hybrid' (image + physics, late fusion) or 'phys' (physics only).

    Always outputs 4 logits: normal, outer, inner, ball.
    """

    def __init__(self, backbone: str, cbam: str = "mid", pretrained: bool = True, num_classes: int = NUM_CLASSES,
                 input_mode: str = "cnn", n_phys: int = 0, fusion: str = "concat", mixstyle: bool = False,
                 mixstyle_p: float = 0.5, mixstyle_alpha: float = 0.1, supcon_dim: int = 0):
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'; choose from {SUPPORTED_BACKBONES}")
        if input_mode not in ("cnn", "hybrid", "phys"):
            raise ValueError(f"Invalid input_mode '{input_mode}'")
        if input_mode != "cnn" and n_phys < 1:
            raise ValueError("input_mode hybrid/phys needs n_phys >= 1")
        if fusion not in ("concat", "gate"):
            raise ValueError(f"Invalid fusion '{fusion}'")
        self.backbone_name, self.cbam_mode, self.input_mode, self.fusion = backbone, cbam, input_mode, fusion
        if supcon_dim and input_mode == "cnn":
            raise ValueError("SupCon needs input_mode hybrid/phys")
        self.use_mixstyle, self.ms_p, self.ms_alpha = mixstyle and input_mode != "phys", mixstyle_p, mixstyle_alpha
        self.phys = PhysMLP(n_phys) if input_mode != "cnn" else None
        self.proj: Optional[nn.Module] = None
        if input_mode == "phys":
            self.net, self.head = None, nn.Linear(self.phys.out_dim, num_classes)
            self.embed_dim = self.phys.out_dim
            if supcon_dim:
                self.proj = self._proj_head(self.embed_dim, supcon_dim)
            return
        weights = models.get_model_weights(backbone).DEFAULT if pretrained else None
        net = models.get_model(backbone, weights=weights)
        if backbone.startswith("resnet"):
            feat_dim = net.fc.in_features
            net.fc = nn.Linear(feat_dim, num_classes) if input_mode == "cnn" else nn.Identity()
        else:  # efficientnet: [Dropout, Linear]; convnext: [LayerNorm2d, Flatten, Linear]
            feat_dim = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(feat_dim, num_classes) if input_mode == "cnn" else nn.Identity()
        if input_mode != "hybrid":
            self.head = None
        elif fusion == "gate":
            self.head = GatedFusion(feat_dim, self.phys.out_dim, num_classes)
        else:
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat_dim + self.phys.out_dim, num_classes))
        if cbam in ("mid", "all"):
            stages = (MID_STAGES if cbam == "mid" else ALL_STAGES)[backbone]
            for name, ch in zip(stages, self._stage_channels(net, stages)):
                parent, _, attr = name.rpartition(".")
                holder = net.get_submodule(parent) if parent else net
                setattr(holder, attr, nn.Sequential(net.get_submodule(name), ResidualCBAM(ch)))
        self.net = net
        self.embed_dim = feat_dim + (self.phys.out_dim if input_mode == "hybrid" else 0)
        if supcon_dim:
            self.proj = self._proj_head(self.embed_dim, supcon_dim)
        if self.use_mixstyle:
            # forward hook, so state_dict keys stay the same
            for name in MIXSTYLE_STAGES[backbone]:
                net.get_submodule(name).register_forward_hook(self._mixstyle_hook)

    def _mixstyle_hook(self, module: nn.Module, inp, out: torch.Tensor) -> torch.Tensor:
        return mixstyle(out, self.ms_p, self.ms_alpha) if module.training else out

    @staticmethod
    def _proj_head(d_in: int, d_out: int) -> nn.Module:
        return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(inplace=True), nn.Linear(256, d_out))

    @staticmethod
    def _stage_channels(net: nn.Module, stages: List[str]) -> List[int]:
        """Output channels of each stage, measured with a dummy forward pass."""
        found: Dict[str, int] = {}
        hooks = [net.get_submodule(s).register_forward_hook(lambda m, i, o, s=s: found.__setitem__(s, o.shape[1]))
                 for s in stages]
        was_training = net.training
        net.eval()
        with torch.no_grad():
            net(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
        net.train(was_training)
        for h in hooks:
            h.remove()
        return [found[s] for s in stages]

    def embed(self, x: torch.Tensor, phys: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Fused vector h before the classifier (gated if fusion='gate')."""
        if self.input_mode == "cnn":
            raise ValueError("embed() only supports hybrid/phys")
        if phys is None:
            raise ValueError(f"input_mode '{self.input_mode}' needs the physics feature tensor")
        p = self.phys(phys.float())
        if self.input_mode == "phys":
            return p
        z = self.net(x)
        if self.fusion == "gate":
            return self.head.fuse(z, p.to(z.dtype))
        return torch.cat([z, p.to(z.dtype)], dim=1)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "phys":
            return self.head(h)
        return self.head.out(h) if self.fusion == "gate" else self.head(h)

    def forward(self, x: torch.Tensor, phys: Optional[torch.Tensor] = None):
        """Logits, or (logits, L2-normalised z) when training with a SupCon head."""
        if self.input_mode == "cnn":
            return self.net(x)
        h = self.embed(x, phys)
        logits = self.classify(h)
        if self.proj is not None and self.training:
            return logits, F.normalize(self.proj(h.float()), dim=1)
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_cbam(self) -> int:
        return sum(isinstance(m, ResidualCBAM) for m in self.modules())
