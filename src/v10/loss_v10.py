"""Buoc 1b: Logit-Adjusted Cross-Entropy (Menon va cs., ICLR 2021).

  loss = CE(logit_c + tau_train * log(pi_c)),  pi_c = ty le lop mo hinh that su nhin thay (dem tu sampler).
Lop hiem (ball) bi tru diem luc train nen mang phai day logit that cua no len cao hon. Luc suy luan dung logit tho,
KHONG cong lai va KHONG ap them tau = 0,5 cua demo v8 (se bu hai lan).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class LossBuLop(nn.Module):
    def __init__(self, pi, tau: float, label_smoothing: float = 0.1):
        super().__init__()
        pi = np.asarray(pi, float)
        if pi.shape != (4,) or (pi <= 0).any() or abs(pi.sum() - 1) > 1e-6:
            raise ValueError(f"ty le lop khong hop le: {pi}")
        self.register_buffer("bu", torch.tensor(float(tau) * np.log(pi), dtype=torch.float32))
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logit, y):
        return self.ce(logit.float() + self.bu, y)
