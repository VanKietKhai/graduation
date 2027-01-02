"""Buoc 2: anh dau vao cua CNN.

  jet   : anh v8 (CWT Morlet 50-5400 Hz, bang mau jet) - mac dinh, trung tung bit voi v8.
  3kenh : R = CWT Morlet goc 50-5400 Hz (do xam, truc Hz nhu v8)
          G = pho bao theo thoi gian: loc thong cao 1500 Hz -> Hilbert -> duong bao -> STFT cua duong bao, 10-500 Hz
              (BPFO / BPFI / 2xBSF va hai bac dau cua 6203-6208 o 900-1800 v/ph nam trong dai nay)
          B = CWT Morlet phong to dai cao 1500-5400 Hz (kenh_b='cao') hoac |bien thien theo thoi gian| cua no (kenh_b='delta')
Moi kenh: log(1+|.|) -> cat p1-p99 tren tung anh -> [0,1] -> 224x224; hang 0 = tan so cao nhat. Tat ca tinh tu cua so 1D
da tron nhieu va z-score, cung mot ham cho train / val / dev.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import chung_v10                                            # noqa: F401
from cwt_core import FS, IMG, Q_HI, Q_LO, WIN, MorletCWT, cwt_scales, windows_to_images

KIEU, KENH_B = ("jet", "3kenh"), ("cao", "delta")
F_CAO = 1500.0
BAO_LO, BAO_HI, BAO_WIN, BAO_HOP, BAO_NFFT = 10.0, 500.0, 1024, 32, 8192


def _chuan(a: torch.Tensor) -> torch.Tensor:
    """a [B,S,T] >= 0 -> [B,IMG,IMG] trong [0,1], cung cach cat p1-p99 voi cwt_core.coef_to_image."""
    a = torch.log1p(a).float()
    p = a.reshape(len(a), -1)
    k = lambda q: max(1, int(round(q * p.shape[1])))
    lo, hi = (p.kthvalue(k(q), 1).values[:, None, None] for q in (Q_LO, Q_HI))
    v = ((a - lo) / (hi - lo + 1e-12)).clamp(0, 1)
    return F.interpolate(v[:, None], size=(IMG, IMG), mode="bilinear", align_corners=False, antialias=True)[:, 0].clamp(0, 1)


class TaoAnh:
    """tao(x) : cua so z-score [B,2048] -> anh [B,3,224,224]."""

    def __init__(self, kieu: str = "jet", device="cpu", kenh_b: str = "cao"):
        if kieu not in KIEU or kenh_b not in KENH_B:
            raise ValueError(f"{kieu} / {kenh_b}")
        self.kieu, self.kenh_b, self.cwt = kieu, kenh_b, MorletCWT(device=device)
        if kieu == "3kenh":
            f = np.geomspace(5400.0, F_CAO, 128)
            he = cwt_scales()[0] * 5400.0                        # scale * tan so = hang so cua wavelet
            self.cwt_cao = MorletCWT(scales=he / f, device=device)
            t = np.fft.fftfreq(WIN, 1 / FS)
            doc = 1 / (1 + np.exp(-np.clip((t - F_CAO) / 50.0, -60, 60)))      # suon mem ~+-200 Hz; tan so am = 0
            self.mat_na = torch.tensor(2 * doc * (t > 0), dtype=torch.float32, device=device)
            self.hann = torch.hann_window(BAO_WIN, periodic=False, device=device)
            fb = np.fft.rfftfreq(BAO_NFFT, 1 / FS)
            self.hang = torch.tensor(np.where((fb >= BAO_LO) & (fb <= BAO_HI))[0][::-1].copy(), device=device)

    def duong_bao(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.fft.ifft(torch.fft.fft(x.float()) * self.mat_na)
        return z.abs()

    def pho_bao(self, x: torch.Tensor) -> torch.Tensor:
        """[B, so o tan so 500 -> 10 Hz, so khung]."""
        e = self.duong_bao(x)
        e = e - e.mean(1, keepdim=True)
        k = e.unfold(1, BAO_WIN, BAO_HOP)                                       # [B, khung, 1024], khong dem them bien
        k = (k - k.mean(-1, keepdim=True)) * self.hann
        return torch.fft.rfft(k, n=BAO_NFFT).abs()[..., self.hang].transpose(1, 2)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.kieu == "jet":
            return windows_to_images(x, self.cwt, already_normalized=True)
        with torch.autocast(x.device.type, enabled=False):
            b = self.cwt_cao(x).abs()
            if self.kenh_b == "delta":
                b = torch.log1p(b)
                b = F.pad((b[..., 1:] - b[..., :-1]).abs(), (1, 0))
            return torch.stack([_chuan(self.cwt(x).abs()), _chuan(self.pho_bao(x)), _chuan(b)], 1)
