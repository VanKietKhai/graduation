"""Buoc 1c: doi pho ngau nhien tren tin hieu 1D, TRUOC khi tron nhieu, z-score va CWT; truc Hz giu nguyen.

Moi lan rut, voi xac suat p chon 1 trong 2 kieu, bien do |G| deu trong [db_min, db_max] dB, dau ngau nhien:
  nghieng : do loi tuyen tinh theo log tan so, tong chenh 50 -> 6000 Hz dung bang G (mo phong cam bien / than may khac nhau).
  dai     : nang hoac ha mot dai (hinh chuong, tam 300-5000 Hz, rong 0,5-1,5 octave) dung G dB (mo phong cong huong khac nhau).
Chi dung luc train. Khac lan thu 24/12/2026 (9 moc doc lap, moi moc +-6 hoac +-12 dB; khong dat) o cho duong cong tron, chi 1 thanh phan.
"""
from __future__ import annotations

import numpy as np

import chung_v10                                            # noqa: F401
from cwt_core import FS, WIN, time_stretch, zscore
from dataset import STRETCH_STEP, TrainSet

F0, F1, DEM = 50.0, 6000.0, 512


def duong_cong(f: np.ndarray, rng: np.random.Generator, db_min: float, db_max: float) -> tuple[np.ndarray, str]:
    """(do loi dB tai cac tan so f, ten kieu)."""
    g = float(rng.uniform(db_min, db_max)) * (1 if rng.random() < 0.5 else -1)
    lf = np.log2(np.clip(f, F0, F1))
    if rng.random() < 0.5:
        return g * ((lf - np.log2(F0)) / np.log2(F1 / F0) - 0.5), "nghieng"
    tam, rong = rng.uniform(np.log2(300.0), np.log2(5000.0)), rng.uniform(0.5, 1.5)
    return g * np.exp(-4 * np.log(2) * ((lf - tam) / rong) ** 2), "dai"


def doi_pho(x: np.ndarray, g_db_fn) -> np.ndarray:
    """Nhan bien do pho voi 10^(g/20), pha khong doi. g_db_fn(f) -> dB."""
    y = np.pad(np.asarray(x, np.float64), DEM, mode="reflect")
    f = np.fft.rfftfreq(y.size, 1.0 / FS)
    return np.fft.irfft(np.fft.rfft(y) * 10.0 ** (g_db_fn(f) / 20.0), y.size)[DEM:-DEM]


class TrainSetV10(TrainSet):
    """TrainSet v8 + doi pho. eq_p = 0 thi trung tung bit voi TrainSet v8 (selftest kiem)."""

    def __init__(self, store, seed: int, pool, p_env: float = 0.5, eq_p: float = 0.0, eq_db=(6.0, 12.0)):
        super().__init__(store, seed=seed, return_scale=True, recipe="v8", pool=pool, p_env=p_env)
        if not 0 <= eq_p <= 1 or not 0 <= eq_db[0] <= eq_db[1] <= 24:
            raise ValueError("eq_p / eq_db khong hop le")
        self.eq_p, self.eq_db = float(eq_p), (float(eq_db[0]), float(eq_db[1]))

    def __getitem__(self, key):
        import noise
        i, ep, k = (int(v) for v in key)
        rng = np.random.default_rng([self.seed, ep, k, 8])              # cung chuoi so ngau nhien voi v8
        x, used = np.asarray(self.s.w[i], dtype=np.float64), 1.0
        if self.stretch > 0 and rng.random() < self.p_stretch:
            sc = round(float(rng.uniform(1 - self.stretch, 1 + self.stretch)) / STRETCH_STEP) * STRETCH_STEP
            y, _ = time_stretch(self._segment(i, int(np.ceil(WIN * sc)) + 64), sc)
            if y.size >= WIN:
                off = int(rng.integers(0, y.size - WIN + 1))
                x, used = y[off:off + WIN], sc
        snr = self.snr[int(rng.integers(len(self.snr)))]
        r2 = np.random.default_rng([self.seed, ep, k, 108])             # chuoi rieng: bat/tat doi pho khong lam lech cac buoc khac
        if self.eq_p and r2.random() < self.eq_p:
            x = doi_pho(x, lambda f: duong_cong(f, r2, *self.eq_db)[0])
        x = noise.add_noise_v8(x, snr, rng, self.pool, self.p_env)
        return zscore(x).astype(np.float32), int(self.labels[i]), i, np.float32(used)
