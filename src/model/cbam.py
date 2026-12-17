"""cbam.py - khoi CBAM (Woo et al., ECCV 2018): chu y theo kenh roi chu y theo khong gian.

GatedCBAM: y = x + gamma * (CBAM(x) - x), gamma hoc duoc, khoi tao 0.
  -> Luc bat dau mo hinh giong het ban pretrained (CBAM khong lam hong trong so ImageNet);
     mang tu hoc "mo cong" neu CBAM co ich. Gia tri gamma sau train duoc ghi lai de bao cao.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Kenh nao quan trong: avg-pool va max-pool theo khong gian -> MLP dung chung -> sigmoid."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.mlp(x.mean(dim=(2, 3), keepdim=True)) + self.mlp(x.amax(dim=(2, 3), keepdim=True))
        return torch.sigmoid(a)


class SpatialAttention(nn.Module):
    """Vung nao tren ban do dac trung quan trong: mean va max theo kenh -> conv 7x7 -> sigmoid."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


class GatedCBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.cbam = CBAM(channels, reduction, kernel_size)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * (self.cbam(x) - x)
