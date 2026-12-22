"""cwt_core.py - chuoi tien xu ly DUNG CHUNG cho moi tap (train, val, test, HUST), ke hoach v4.1.

Thu tu (muc 4.1 v4.1):
  resample 12 kHz -> cua so 2048/1024 -> tron nhieu THEO TUNG CUA SO dung SNR -> z-score tung cua so
  -> CWT Morlet 128 scale log 50-5400 Hz -> log(1+|W|) -> cat p1-p99 TREN TUNG ANH -> [0,1] -> jet -> 224x224

Mot ham CWT duy nhat: MorletCWT (PyTorch, chay CPU hoac GPU). No tai tao dung thuat toan cua pywt.cwt
(wavelet 'morl', tich phan wavelet precision=12 nhu mac dinh cua pywt.cwt, -sqrt(scale) * diff(conv)), nen anh train (tinh on-the-fly)
va anh val/test/HUST giong nhau. selftest.py so sanh voi pywt.cwt.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

FS = 12_000
WIN = 2048
HOP = 1024
F_MIN, F_MAX, N_SCALES = 50.0, 5400.0, 128
WAVELET = "morl"
IMG = 224
Q_LO, Q_HI = 0.01, 0.99          # phan vi cat tren tung anh
SNR_LEVELS = ("clean", 10, 5, 0, -5, -10)
CLASSES = ("normal", "outer", "inner", "ball")


# ---------------------------------------------------------------- 1D (numpy)
def resample_to(x: np.ndarray, fs_in: float, fs_out: float = FS) -> np.ndarray:
    """Resample polyphase (co san bo loc chong aliasing). Dung cho ca dua ve 12 kHz lan time-stretch."""
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, dtype=np.float64)
    r = Fraction(fs_out / fs_in).limit_denominator(10_000)
    if float(fs_in).is_integer() and float(fs_out).is_integer():
        r = Fraction(int(fs_out), int(fs_in))
    return resample_poly(np.asarray(x, dtype=np.float64), r.numerator, r.denominator)


def frame(x: np.ndarray, win: int = WIN, hop: int = HOP) -> np.ndarray:
    """Cat cua so [n, win]; bo phan du cuoi ban ghi."""
    n = 0 if x.size < win else 1 + (x.size - win) // hop
    if n == 0:
        return np.empty((0, win), dtype=np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def mix_snr(w: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Tron nhieu vao MOT cua so dung SNR (tinh cong suat tren chinh cua so do, sau khi bo DC).
    SNR = 10 log10(Ps / Pn')  =>  k = sqrt(Ps / (Pn * 10^(SNR/10)))."""
    s = np.asarray(w, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if n.size != s.size:
        raise ValueError(f"doan nhieu dai {n.size}, cua so dai {s.size}")
    s0, n0 = s - s.mean(), n - n.mean()
    ps, pn = np.mean(s0 ** 2), np.mean(n0 ** 2)
    if ps <= 0 or pn <= 0:
        raise ValueError(f"cong suat bang 0: tin hieu {ps:.3g}, nhieu {pn:.3g}")
    return s + np.sqrt(ps / (pn * 10.0 ** (snr_db / 10.0))) * n0


def zscore(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    return (w - w.mean()) / (w.std() + 1e-8)


def time_stretch(x: np.ndarray, s: float, rpm: float | None = None):
    """Co gian toc do he so s (s > 1: tan so tang). Lam bang resample (doi ca toc do lan tan so); KHONG phai
    phase vocoder. Tra ve (x_moi, rpm_moi = rpm * s).
    Voi s > 1: loc thong thap Butterworth bac 8 (2 chieu) tai 0.95 * 6000 / s Hz TRUOC khi resample, vi bo loc
    san co cua resample_poly co dai chuyen tiep rong, de lot thanh phan vuot Nyquist 6 kHz (selftest do duoc)."""
    x = np.asarray(x, dtype=np.float64)
    if s > 1:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(8, 0.95 * (FS / 2) / s, btype="low", fs=FS, output="sos")
        x = sosfiltfilt(sos, x)
    y = resample_to(x, FS * s, FS)              # phat lai o FS mot tin hieu 'ghi' o FS*s -> tan so x s
    return y, (None if rpm is None else rpm * s)


def cwt_frequencies() -> np.ndarray:
    return np.geomspace(F_MAX, F_MIN, N_SCALES)   # hang 0 = tan so cao nhat (tren cung anh)


def cwt_scales(wavelet: str = WAVELET) -> np.ndarray:
    """Thang do cho 128 tan so 50-5400 Hz. wavelet khac 'morl' (ablation) -> thang do theo tan so trung tam cua wavelet do,
    nen moi bieu dien co CUNG truc tan so."""
    import pywt
    return pywt.frequency2scale(wavelet, cwt_frequencies() / FS)


# ---------------------------------------------------------------- CWT dung chung (torch)
CWT_PRECISION = 12   # CO DINH trong pipeline, khong phu thuoc phien ban pywt (pywt cu dung 10, pywt >= 1.5 dung 12)


def _morl_int_psi(precision: int = CWT_PRECISION):
    """Tich phan cua wavelet 'morl' (pywt.integrate_wavelet)."""
    import pywt
    int_psi, x = pywt.integrate_wavelet(WAVELET, precision=precision)
    return np.asarray(int_psi, dtype=np.float64), np.asarray(x, dtype=np.float64)


class MorletCWT:
    """CWT 'morl' theo lo, bang FFT. Ket qua trung voi pywt.cwt(..., 'morl') (sai so ~1e-5 o float32).

    Cach dung:  cwt = MorletCWT(device="cuda");  coef = cwt(x)   # x: tensor [B, 2048] -> [B, 128, 2048]
    """

    def __init__(self, n: int = WIN, scales: np.ndarray | None = None, device="cpu", dtype=None,
                 precision: int = CWT_PRECISION):
        import torch
        self.torch = torch
        self.n = n
        self.dtype = dtype or torch.float32
        scales = cwt_scales() if scales is None else np.asarray(scales, dtype=np.float64)
        int_psi, x = _morl_int_psi(precision)
        step = x[1] - x[0]
        kernels, offs = [], []
        for sc in scales:
            j = (np.arange(sc * (x[-1] - x[0]) + 1) / (sc * step)).astype(int)
            j = j[j < int_psi.size]
            h = int_psi[j][::-1]                         # nhu pywt
            L = h.size
            d = (n + L - 2 - n) / 2.0                    # do dai sau diff = n + L - 2; cat floor(d) dau, ceil(d) cuoi
            kernels.append(h)
            offs.append(int(np.floor(d)))
        lmax = max(k.size for k in kernels)
        nfft = 1
        while nfft < n + lmax - 1:
            nfft *= 2
        self.nfft = nfft
        H = np.zeros((len(scales), nfft), dtype=np.float64)
        for i, h in enumerate(kernels):
            H[i, :h.size] = h
        Hf = np.fft.rfft(H, axis=-1) * (-np.sqrt(scales))[:, None]   # gop he so -sqrt(scale) vao bo loc
        cdt = torch.complex64 if self.dtype == torch.float32 else torch.complex128
        self.Hf = torch.as_tensor(Hf, dtype=cdt, device=device)
        idx = np.asarray(offs)[:, None] + np.arange(n)[None, :]
        self.idx = torch.as_tensor(idx, dtype=torch.long, device=device)

    def to(self, device):
        self.Hf, self.idx = self.Hf.to(device), self.idx.to(device)
        return self

    def __call__(self, x):
        torch = self.torch
        x = torch.as_tensor(x, dtype=self.dtype, device=self.Hf.device)
        if x.dim() == 1:
            x = x[None]
        X = torch.fft.rfft(x, n=self.nfft, dim=-1)                    # [B, F]
        full = torch.fft.irfft(X[:, None, :] * self.Hf[None], n=self.nfft, dim=-1)   # [B, S, nfft]
        dfull = full[..., 1:] - full[..., :-1]                         # diff nhu pywt
        idx = self.idx[None].expand(x.shape[0], -1, -1)
        return torch.gather(dfull, -1, idx)                            # [B, S, n]


# ---------------------------------------------------------------- anh (torch)
_JET = None


def _jet_lut(device):
    global _JET
    if _JET is None or _JET.device != device:
        import matplotlib
        import torch
        lut = matplotlib.colormaps["jet"](np.linspace(0, 1, 256))[:, :3]
        _JET = torch.as_tensor(lut, dtype=torch.float32, device=device)
    return _JET


def coef_to_image(coef, size: int = IMG):
    """|W| -> log(1+|W|) -> cat p1-p99 tren tung anh -> [0,1] -> jet -> resize. Tra ve float [B,3,size,size] trong [0,1]."""
    import torch
    import torch.nn.functional as F
    a = torch.log1p(coef.abs()).float()
    B = a.shape[0]
    flat = a.reshape(B, -1)
    k_lo = max(1, int(round(Q_LO * flat.shape[1])))
    k_hi = max(1, int(round(Q_HI * flat.shape[1])))
    lo = flat.kthvalue(k_lo, dim=1).values[:, None, None]
    hi = flat.kthvalue(k_hi, dim=1).values[:, None, None]
    v = ((a - lo) / (hi - lo + 1e-12)).clamp_(0, 1)
    lut = _jet_lut(a.device)
    rgb = lut[(v * 255).round().long()]                    # [B, S, n, 3]
    rgb = rgb.permute(0, 3, 1, 2).contiguous()             # [B, 3, S, n]
    return F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False, antialias=True).clamp_(0, 1)


def windows_to_images(w, cwt: MorletCWT, already_normalized: bool = False):
    """Lo cua so 1D (da tron nhieu neu can) -> anh [B,3,224,224]. Buoc z-score lam o day neu chua lam.
    cwt: MorletCWT (mac dinh) hoac bat ky bien doi nao tu make_tf (ablation bieu dien)."""
    import torch
    x = torch.as_tensor(np.asarray(w) if not isinstance(w, torch.Tensor) else w, dtype=cwt.dtype, device=_tf_device(cwt))
    if not already_normalized:
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, unbiased=False, keepdim=True) + 1e-8)
    if getattr(cwt, "raw", False):                 # CNN 1D (ablation T4): khong tao anh, tra cua so [B,1,2048]
        return x[:, None, :]
    return coef_to_image(cwt(x))


# ---------------------------------------------------------------- ablation bieu dien (sau HUST, chi bao cao)
# Ke hoach 22/12/2026: chi thay buoc "cua so -> he so thoi gian-tan so"; log1p, cat p1-p99, jet, 224x224 giu nguyen
# (coef_to_image). Mac dinh 'morl' = MorletCWT o tren, KHONG doi mot byte nao.
TF_NAMES = ("morl", "mexh", "cmor", "stft", "raw")      # raw = cua so 1D cho CNN 1D (khong tao anh)
CMOR = "cmor1.5-1.0"                     # Morlet phuc: bang thong 1.5, tan so trung tam 1.0
STFT_NFFT, STFT_HOP = 256, 16            # cua so Hann 256 mau (~21 ms), buoc 16 mau


def _tf_device(tf):
    dev = getattr(tf, "device", None)
    return dev if dev is not None else tf.Hf.device


class WaveletCWT(MorletCWT):
    """CWT theo lo cho wavelet bat ky cua pywt ('mexh', 'cmor1.5-1.0', ...), cung thuat toan voi MorletCWT/pywt.cwt
    (tich phan wavelet, -sqrt(scale) * diff(conv)), cung 128 tan so 50-5400 Hz.
    Wavelet phuc: pywt lien hop int_psi; o day chay 2 bo loc thuc (phan thuc, phan ao) roi tra ve |W| (do lon),
    vi coef_to_image chi dung |W|. Bo nho dinh bang MorletCWT (2 luot tuan tu)."""

    def __init__(self, wavelet: str, n: int = WIN, device="cpu", dtype=None, precision: int = CWT_PRECISION):
        import pywt
        import torch
        self.torch = torch
        self.wavelet = wavelet
        self.n = n
        self.dtype = dtype or torch.float32
        scales = cwt_scales(wavelet)
        int_psi, x = pywt.integrate_wavelet(wavelet, precision=precision)
        int_psi = np.asarray(int_psi)
        x = np.asarray(x, dtype=np.float64)
        self.complex = bool(pywt.ContinuousWavelet(wavelet).complex_cwt)
        if self.complex:
            int_psi = np.conj(int_psi)
        step = x[1] - x[0]
        kernels, offs = [], []
        for sc in scales:
            j = (np.arange(sc * (x[-1] - x[0]) + 1) / (sc * step)).astype(int)
            j = j[j < int_psi.size]
            h = int_psi[j][::-1]
            kernels.append(h)
            offs.append(int(np.floor((n + h.size - 2 - n) / 2.0)))
        lmax = max(k.size for k in kernels)
        nfft = 1
        while nfft < n + lmax - 1:
            nfft *= 2
        self.nfft = nfft
        cdt = torch.complex64 if self.dtype == torch.float32 else torch.complex128
        parts = (np.real, np.imag) if self.complex else (np.real,)
        self.Hfs = []
        for part in parts:
            H = np.zeros((len(scales), nfft), dtype=np.float64)
            for i, h in enumerate(kernels):
                H[i, :h.size] = part(h)
            Hf = np.fft.rfft(H, axis=-1) * (-np.sqrt(scales))[:, None]
            self.Hfs.append(torch.as_tensor(Hf, dtype=cdt, device=device))
        self.Hf = self.Hfs[0]
        idx = np.asarray(offs)[:, None] + np.arange(n)[None, :]
        self.idx = torch.as_tensor(idx, dtype=torch.long, device=device)

    def to(self, device):
        self.Hfs = [h.to(device) for h in self.Hfs]
        self.Hf, self.idx = self.Hfs[0], self.idx.to(device)
        return self

    def __call__(self, x):
        torch = self.torch
        x = torch.as_tensor(x, dtype=self.dtype, device=self.Hf.device)
        if x.dim() == 1:
            x = x[None]
        X = torch.fft.rfft(x, n=self.nfft, dim=-1)
        idx = self.idx[None].expand(x.shape[0], -1, -1)
        outs = []
        for Hf in self.Hfs:
            full = torch.fft.irfft(X[:, None, :] * Hf[None], n=self.nfft, dim=-1)
            outs.append(torch.gather(full[..., 1:] - full[..., :-1], -1, idx))
            del full
        if not self.complex:
            return outs[0]
        return torch.sqrt(outs[0] ** 2 + outs[1] ** 2)        # |W| cua wavelet phuc  [B, S, n]


class STFTTF:
    """STFT: cua so Hann STFT_NFFT mau, buoc STFT_HOP, |X| tai cac bin 50-5400 Hz (truc tan TUYEN TINH),
    hang 0 = tan so cao nhat (giong CWT). x [B, 2048] -> [B, so bin, so khung]; coef_to_image resize ve 224x224."""

    def __init__(self, n: int = WIN, device="cpu", dtype=None, nfft: int = STFT_NFFT, hop: int = STFT_HOP):
        import torch
        self.torch = torch
        self.n, self.nfft, self.hop = n, nfft, hop
        self.dtype = dtype or torch.float32
        f = np.fft.rfftfreq(nfft, 1.0 / FS)
        keep = np.where((f >= F_MIN) & (f <= F_MAX))[0]
        self.freqs = f[keep][::-1].copy()
        self.rows = torch.as_tensor(keep[::-1].copy(), dtype=torch.long, device=device)
        self.window = torch.hann_window(nfft, periodic=True, dtype=self.dtype, device=device)
        self.device = self.window.device

    def to(self, device):
        self.rows, self.window = self.rows.to(device), self.window.to(device)
        self.device = self.window.device
        return self

    def __call__(self, x):
        torch = self.torch
        x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        if x.dim() == 1:
            x = x[None]
        Z = torch.stft(x, self.nfft, hop_length=self.hop, window=self.window, center=True, pad_mode="reflect",
                       return_complex=True)                                   # [B, nfft/2+1, khung]
        return Z.abs().index_select(1, self.rows)


class RawTF:
    """CNN 1D (ablation T4): khong bien doi thoi gian-tan so; windows_to_images tra cua so z-score [B, 1, 2048]."""
    raw = True

    def __init__(self, device="cpu", dtype=None):
        import torch
        self.dtype = dtype or torch.float32
        self.device = torch.device(device)

    def to(self, device):
        import torch
        self.device = torch.device(device)
        return self

    def __call__(self, x):
        return x


def make_tf(name: str = WAVELET, device="cpu", dtype=None):
    """Bien doi cua so -> he so thoi gian-tan so theo ten ('morl' mac dinh = MorletCWT y nguyen)."""
    if name == "morl":
        return MorletCWT(device=device, dtype=dtype)
    if name == "mexh":
        return WaveletCWT("mexh", device=device, dtype=dtype)
    if name == "cmor":
        return WaveletCWT(CMOR, device=device, dtype=dtype)
    if name == "stft":
        return STFTTF(device=device, dtype=dtype)
    if name == "raw":
        return RawTF(device=device, dtype=dtype)
    raise ValueError(f"bieu dien khong ho tro: {name} (chon {TF_NAMES})")
