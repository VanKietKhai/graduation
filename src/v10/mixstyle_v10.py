"""Buoc 3: MixStyle (Zhou va cs., ICLR 2021) sau Layer 1 va Layer 2 cua ResNet18.

Tron trung binh / do lech chuan theo kenh giua hai mau KHAC bo du lieu. Gan bang forward hook nen khong them tham so,
khong doi ten khoa trong state_dict (best.pt nap thang vao mo hinh v8 / demo). Chi chay khi model.training.
"""
from __future__ import annotations

import torch

LAYER1, LAYER2 = 4, 5                                       # chi so trong BearingNet.features cua ResNet18


class MixStyle:
    def __init__(self, p: float = 0.5, alpha: float = 0.1, seed: int = 0):
        self.p, self.mien, self.so_lan = float(p), None, 0
        self.beta = float(alpha)
        self.gen = torch.Generator().manual_seed(int(seed))

    def _lam(self, n):
        import numpy as np
        s = int(torch.randint(0, 2 ** 31 - 1, (), generator=self.gen))
        return torch.tensor(np.random.default_rng(s).beta(self.beta, self.beta, n), dtype=torch.float32)

    def ban_cap(self) -> torch.Tensor:
        """Moi mau chon 1 mau khac bo; khong co thi chon chinh no (khong tron)."""
        d = torch.as_tensor(self.mien).cpu()
        w = (d[:, None] != d[None, :]).float()
        le = w.sum(1) == 0
        w[le] = torch.eye(len(d))[le]
        return torch.multinomial(w, 1, generator=self.gen)[:, 0]

    def hook(self, lop, vao, x):
        if not lop.training:
            return None                                     # val / dev / suy luan: giu nguyen dau ra
        if self.mien is None or len(self.mien) != len(x):
            raise ValueError("MixStyle: chua dat ma bo du lieu cho lo nay")
        if float(torch.rand((), generator=self.gen)) >= self.p:
            return None
        self.so_lan += 1
        with torch.autocast(x.device.type, enabled=False):
            f = x.float()
            mu = f.mean((2, 3), keepdim=True).detach()
            sd = (f.var((2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt().detach()
            lam = self._lam(len(x)).to(f.device).view(-1, 1, 1, 1)
            j = self.ban_cap().to(f.device)
            out = (f - mu) / sd * (lam * sd + (1 - lam) * sd[j]) + lam * mu + (1 - lam) * mu[j]
        return out.to(x.dtype)


def gan(model, p: float, alpha: float, seed: int) -> MixStyle:
    if model.backbone_name != "resnet18":
        raise SystemExit("MixStyle v10 chi cai cho ResNet18 (Layer 1, Layer 2)")
    ms = MixStyle(p, alpha, seed)
    for k in (LAYER1, LAYER2):
        model.features[k].register_forward_hook(ms.hook)
    return ms
