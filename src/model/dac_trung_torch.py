"""dac_trung_torch.py - 53 dac trung vat ly tinh bang torch (chay tren GPU) cho mo hinh hybrid v4.2.

Giong het baseline_dac_trung.features() (numpy) nhung BO 3 dac trung bien do tuyet doi (log RMS, log dinh, log std):
  5  hinh dang : crest (dinh/RMS), kurtosis (Fisher, lech), skew, RMS/|x|tb, dinh/|x|tb
  16 pho      : ty le nang luong 16 dai log 50-5400 Hz (cua so Hann)
  32 pho bao  : ty le nang luong pho bao Hilbert trong 32 dai BAC (order) log 0.5-12 x tan so truc (can rpm)
Dau vao: x [B, 2048] (cua so DA dua vao CWT: co gian, nhieu, z-score), rpm [B] (vong/phut; da nhan he so co gian khi train).
Moi dac trung khong phu thuoc bien do (z-score khong lam thay doi), nen ket qua tren cua so z-score = tren cua so tho.
Tinh o float32, ngoai autocast (FFT o float16 khong on dinh).

v7 (FaultOrderFeatures, 14 dac trung "tan so loi"; PhysFeaturesV7 = 53 + 14 = 67):
  1. kurtogram rut gon: 7 dai 1 octave co dinh, can duoi geomspace(500, 2900, 7) Hz (dai cuoi 2900-5800 Hz), loc bang mat
     na FFT -> duong bao Hilbert |tin hieu giai tich|; chon dai co kurtosis duong bao (E|e|^4 / (E|e|^2)^2 - 2) lon nhat.
  2. pho bao cua dai do (tru trung binh, cua so Hann, zero-pad 8192), truc tan so doi sang BAC (chia tan so truc).
  3. tai moi tan so muc tieu t (bac): dinh = max pho trong |bac - t| <= max(3% t, 1 o pho); nen = trung vi trong
     |bac - t| <= max(20% t, 5 o pho); ty so = dinh / nen.
  14 cot: log ty so tai 1,2,3 x BPFO | 1,2,3 x BPFI | 1,2 x (2 BSF) | 1 x FTF (9) ; log trung binh ty so tai BPFI -1 va +1
  bac truc (dai bien, 1) ; log(tong BPFO / tong BPFI), log(tong BSF / tong BPFO) (2) ; chi so dai duoc chon, kurtosis dai (2).
  Dau vao rpm cua mo hinh v7 la [B,5] = (rpm hieu dung, BPFO, BPFI, BSF, FTF) (engine.rpm_table(fault=True)).
  Dong khong hop le (rpm <= 0 hoac thieu hinh hoc) -> 14 cot = 0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FS = 12000
N_FEAT = 53
SPEC_EDGES = np.geomspace(50, 5400, 17)
ORDER_EDGES = np.geomspace(0.5, 12, 33)


class PhysFeatures(nn.Module):
    """x [B, n] + rpm [B] -> [B, 53]. Khong co tham so hoc; chi co bo dem (cua so Hann, mat na dai pho)."""

    def __init__(self, n: int = 2048, fs: int = FS):
        super().__init__()
        self.n, self.fs = n, fs
        f = np.fft.rfftfreq(n, 1 / fs)
        band = np.stack([(f >= a) & (f < b) for a, b in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])], 1).astype(np.float32)
        h = np.zeros(n, dtype=np.float32)            # bo loc Hilbert giong scipy.signal.hilbert
        h[0] = 1
        if n % 2 == 0:
            h[n // 2] = 1; h[1:n // 2] = 2
        else:
            h[1:(n + 1) // 2] = 2
        self.register_buffer("win", torch.tensor(np.hanning(n), dtype=torch.float32), persistent=False)
        self.register_buffer("freq", torch.tensor(f, dtype=torch.float32), persistent=False)
        self.register_buffer("band", torch.tensor(band), persistent=False)
        self.register_buffer("hilb", torch.tensor(h), persistent=False)
        self.register_buffer("oedges", torch.tensor(ORDER_EDGES, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor, rpm: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            x = x - x.mean(1, keepdim=True)
            m2 = (x ** 2).mean(1)
            rms = m2.sqrt() + 1e-12
            pk = x.abs().amax(1) + 1e-12
            mabs = x.abs().mean(1) + 1e-12
            m2c = m2.clamp_min(1e-24)
            kurt = (x ** 4).mean(1) / m2c ** 2 - 3.0
            skew = (x ** 3).mean(1) / m2c ** 1.5
            shape = torch.stack([pk / rms, kurt, skew, rms / mabs, pk / mabs], 1)

            P = torch.fft.rfft(x * self.win, dim=1).abs() ** 2
            sp = P @ self.band
            sp = sp / (sp.sum(1, keepdim=True) + 1e-20)

            env = torch.fft.ifft(torch.fft.fft(x, dim=1) * self.hilb, dim=1).abs()
            env = env - env.mean(1, keepdim=True)
            E = torch.fft.rfft(env * self.win, dim=1).abs() ** 2                       # [B, F]
            rpm = rpm.float().to(x.device)
            ok = torch.isfinite(rpm) & (rpm > 0)
            shaft = torch.where(ok, rpm / 60.0, torch.ones_like(rpm))
            order = self.freq[None, :] / shaft[:, None]                                  # [B, F]
            k = torch.bucketize(order, self.oedges, right=True) - 1                     # dai [a, b): a <= order < b
            valid = (k >= 0) & (k < len(ORDER_EDGES) - 1)
            es = torch.zeros(x.shape[0], len(ORDER_EDGES) - 1, device=x.device)
            es.scatter_add_(1, k.clamp(0, len(ORDER_EDGES) - 2), E * valid)
            es = es / (es.sum(1, keepdim=True) + 1e-20)
            es = es * ok[:, None]
            out = torch.cat([shape, sp, es], 1)
            return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


N_FAULT = 14
N_FEAT_V7 = N_FEAT + N_FAULT
FO_LO = np.geomspace(500, 2900, 7)
FO_NFFT = 8192
FO_PEAK, FO_BG, FO_PEAK_BINS, FO_BG_BINS = 0.03, 0.20, 1.0, 5.0
FO_EPS = 1e-12


def _fo_targets(o):
    """o: (bpfo, bpfi, bsf, ftf) -> 9 muc tieu chinh + 2 dai bien (bpfi -1, bpfi +1). Chap nhan numpy hoac torch."""
    bo, bi, bs, ft = o
    return [bo, 2 * bo, 3 * bo, bi, 2 * bi, 3 * bi, 2 * bs, 4 * bs, ft, bi - 1, bi + 1]


class FaultOrderFeatures(nn.Module):
    """x [B, n] + rpm [B] + orders [B,4] -> [B, 14]. Khong co tham so hoc."""

    def __init__(self, n: int = 2048, fs: int = FS):
        super().__init__()
        self.n, self.fs = n, fs
        f = np.fft.fftfreq(n, 1 / fs)
        mask = np.stack([np.where((f >= lo) & (f < 2 * lo), 2.0, 0.0) for lo in FO_LO]).astype(np.float32)
        self.register_buffer("mask", torch.tensor(mask), persistent=False)                  # [7, n] (chi tan duong)
        self.register_buffer("win", torch.tensor(np.hanning(n), dtype=torch.float32), persistent=False)
        self.register_buffer("ofreq", torch.tensor(np.fft.rfftfreq(FO_NFFT, 1 / fs), dtype=torch.float32), persistent=False)
        self.df = fs / FO_NFFT

    def forward(self, x: torch.Tensor, rpm: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            x = x - x.mean(1, keepdim=True)
            B = x.shape[0]
            A = torch.fft.ifft(torch.fft.fft(x, dim=1)[:, None, :] * self.mask[None], dim=2)   # [B,7,n]
            e = A.abs()
            e2 = (e ** 2).mean(2).clamp_min(1e-24)
            kur = (e ** 4).mean(2) / e2 ** 2 - 2.0                                          # [B,7]
            kb = kur.argmax(1)
            kbest = kur.gather(1, kb[:, None])[:, 0]
            env = e[torch.arange(B, device=x.device), kb]
            env = env - env.mean(1, keepdim=True)
            E = torch.fft.rfft(env * self.win, n=FO_NFFT, dim=1).abs()                        # [B,F]
            rpm = rpm.float().to(x.device)
            orders = orders.float().to(x.device)
            ok = torch.isfinite(rpm) & (rpm > 0) & torch.isfinite(orders).all(1)
            shaft = torch.where(ok, rpm / 60.0, torch.ones_like(rpm))
            o = torch.where(ok[:, None], orders, torch.full_like(orders, 3.0))
            order = self.ofreq[None, :] / shaft[:, None]                                       # [B,F]
            bin_o = self.df / shaft                                                            # 1 o pho, don vi bac
            ratios = []
            for t in _fo_targets([o[:, 0], o[:, 1], o[:, 2], o[:, 3]]):
                dist = (order - t[:, None]).abs()
                pk = dist <= torch.maximum(FO_PEAK * t, FO_PEAK_BINS * bin_o)[:, None]
                bg = dist <= torch.maximum(FO_BG * t, FO_BG_BINS * bin_o)[:, None]
                peak = torch.where(pk, E, torch.full_like(E, -float("inf"))).amax(1)
                base = torch.nanmedian(torch.where(bg, E, torch.full_like(E, float("nan"))), dim=1).values
                ratios.append((peak + FO_EPS) / (base + FO_EPS))
            r = torch.stack(ratios, 1)                                                          # [B,11]
            lr = torch.log(r[:, :9])
            side = torch.log(0.5 * (r[:, 9] + r[:, 10]))
            dom1 = torch.log(r[:, 0:3].sum(1) / r[:, 3:6].sum(1))
            dom2 = torch.log(r[:, 6:8].sum(1) / r[:, 0:3].sum(1))
            out = torch.cat([lr, side[:, None], dom1[:, None], dom2[:, None], kb.float()[:, None], kbest[:, None]], 1)
            out = out * ok[:, None]
            return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class PhysFeaturesV7(nn.Module):
    """v7: [53 dac trung v4.2 | 14 dac trung tan so loi]. rpm phai la [B,5] = (rpm, BPFO, BPFI, BSF, FTF)."""

    def __init__(self, n: int = 2048, fs: int = FS):
        super().__init__()
        self.base = PhysFeatures(n, fs)
        self.fault = FaultOrderFeatures(n, fs)

    def forward(self, x: torch.Tensor, rpm: torch.Tensor) -> torch.Tensor:
        if rpm.dim() != 2 or rpm.shape[1] != 5:
            raise ValueError("mo hinh v7 can rpm [B,5] = (rpm, BPFO, BPFI, BSF, FTF): dung engine.rpm_table(store, fault=True)")
        return torch.cat([self.base(x, rpm[:, 0]), self.fault(x, rpm[:, 0], rpm[:, 1:5])], 1)


def fault_numpy_reference(w: np.ndarray, rpm: np.ndarray, orders: np.ndarray, fs: int = FS) -> np.ndarray:
    """Ban numpy viet doc lap (vong lap tung cua so) cua FaultOrderFeatures, de selftest doi chieu."""
    n = w.shape[1]
    f = np.fft.fftfreq(n, 1 / fs)
    ofreq = np.fft.rfftfreq(FO_NFFT, 1 / fs)
    df = fs / FO_NFFT
    out = np.zeros((len(w), N_FAULT))
    for i in range(len(w)):
        x = w[i].astype(np.float64) - w[i].mean()
        if not (np.isfinite(rpm[i]) and rpm[i] > 0 and np.isfinite(orders[i]).all()):
            continue
        X = np.fft.fft(x)
        kur, envs = [], []
        for lo in FO_LO:
            e = np.abs(np.fft.ifft(X * np.where((f >= lo) & (f < 2 * lo), 2.0, 0.0)))
            kur.append(np.mean(e ** 4) / max(np.mean(e ** 2), 1e-24) ** 2 - 2.0); envs.append(e)
        kb = int(np.argmax(kur))
        env = envs[kb] - envs[kb].mean()
        E = np.abs(np.fft.rfft(env * np.hanning(n), n=FO_NFFT))
        shaft = rpm[i] / 60.0
        order = ofreq / shaft
        r = []
        for t in _fo_targets(list(orders[i])):
            dist = np.abs(order - t)
            peak = E[dist <= max(FO_PEAK * t, FO_PEAK_BINS * df / shaft)].max()
            v = np.sort(E[dist <= max(FO_BG * t, FO_BG_BINS * df / shaft)])
            base = v[(len(v) - 1) // 2]                     # trung vi duoi, giong torch.nanmedian
            r.append((peak + FO_EPS) / (base + FO_EPS))
        r = np.array(r)
        out[i] = np.r_[np.log(r[:9]), np.log(0.5 * (r[9] + r[10])), np.log(r[0:3].sum() / r[3:6].sum()),
                       np.log(r[6:8].sum() / r[0:3].sum()), kb, kur[kb]]
    return out


def numpy_reference(w: np.ndarray, rpm: np.ndarray) -> np.ndarray:
    """53 cot tuong ung cua baseline_dac_trung.features (de selftest doi chieu)."""
    from baseline_dac_trung import ABS_COLS, features
    F = features(w, rpm)
    return F[:, np.setdiff1d(np.arange(F.shape[1]), ABS_COLS)]
