# -*- coding: utf-8 -*-
"""Focal loss and a bearing-aware SupCon loss."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """FL = -alpha_t * (1 - p_t)^gamma * log(p_t) (Lin et al., 2017). gamma=0 gives cross-entropy.

    Computed in float32 even under AMP.
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits.float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - logp.exp()).clamp_min(0.0) ** self.gamma) * logp
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def alpha_from_counts(counts: Sequence[int]) -> torch.Tensor:
    """alpha_c = N / (K * n_c) for present classes, 0 for absent ones."""
    present = [n for n in counts if n > 0]
    total, k = sum(present), len(present)
    return torch.tensor([total / (k * n) if n > 0 else 0.0 for n in counts], dtype=torch.float)


def build_loss(gamma: float, use_alpha: bool, train_counts: Sequence[int]) -> nn.Module:
    return FocalLoss(gamma, alpha_from_counts(train_counts) if use_alpha else None)


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020), bearing-aware variant.

    Positives are same-class samples from a *different* bearing. Same-bearing same-class pairs are
    dropped from both numerator and denominator, otherwise the model just learns to recognise bearings.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.t = temperature

    def forward(self, z: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        z = z.float()
        n = z.size(0)
        sim = z @ z.t() / self.t
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        same_c = labels.view(-1, 1) == labels.view(1, -1)
        same_g = groups.view(-1, 1) == groups.view(1, -1)
        pos = same_c & ~same_g
        denom_mask = ~eye & ~(same_c & same_g)
        sim = sim - sim.masked_fill(~denom_mask, float("-inf")).amax(1, keepdim=True).detach()
        log_den = torch.logsumexp(sim.masked_fill(~denom_mask, float("-inf")), dim=1, keepdim=True)
        log_prob = sim - log_den
        n_pos = pos.sum(1)
        ok = n_pos > 0
        if not ok.any():
            return z.sum() * 0.0
        loss = -(log_prob * pos).sum(1)[ok] / n_pos[ok]
        return loss.mean()
