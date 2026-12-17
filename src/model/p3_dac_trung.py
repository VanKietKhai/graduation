"""p3_dac_trung.py - P3 (nhanh BO SUNG cho CWT-CNN, ke hoach pilot P3 2026-12-14): dac trung pho bao chuan hoa theo BAC loi.

Moi cua so 2048 mau (12 kHz, da tron nhieu dung nhu luc cham):
  1. bo DC; loc thong dai bang mat na FFT (dem 0 len 8192) o 8 dai: dai rong 500-5800 Hz + 7 dai 1 octave
     (bien duoi geomspace(500, 2900, 7), bien tren = 2 x bien duoi);
  2. tin hieu giai tich (Hilbert) -> bao binh phuong, bo DC -> pho cong suat bao (dem 0 len 8192, giu 0-1000 Hz);
  3. kurtosis cua tung dai; kurtosis, he so dinh (crest) va log10 RMS cua ca cua so.
Moi BAN GHI (22 cua so lien tiep ~1,96 s, giong chi_so_ban_ghi.py): trung binh pho bao 22 cua so; chon dai B* = dai octave
co kurtosis TB lon nhat; tu pho dai rong va pho dai B* tinh 26 dac trung/pho (tan so muc tieu = bac x f_quay):
  - dinh BPFO, BPFI, 2xBSF hai bac 1..4 (12): 10 log10(dinh trong +-max(2 %, 2,93 Hz) / trung vi nen trong +-20 %);
  - dai ben BPFI +- f_quay, 2BSF +- FTF (4); f_quay bac 1..3 va FTF (4);
  - diem luoc (TB bac 1..3) cua BPFO / BPFI / 2BSF (3) va hieu troi: BPFO-BPFI, 2BSF-BPFO, 2BSF-BPFI (3).
Cong 5 dai luong: chi so B*, log kurtosis B*, log kurtosis ca cua so, crest, log10 RMS -> 57 dac trung / ban ghi.
Khong dung nhan; chi can rpm + hinh hoc vong bi (thong so may). Chi numpy + torch (khong sklearn).
"""
from __future__ import annotations

import numpy as np
import torch

FS = 12_000
WIN = 2048
NFFT = 8192
FMAX = 1000.0                                    # giu pho bao den 1000 Hz (4 x BPFI x 30 Hz ~ 650 Hz, +20 % nen)
LO = np.geomspace(500.0, 2900.0, 7)
BANDS = [(500.0, 5800.0)] + [(float(l), float(2 * l)) for l in LO]       # 0 = dai rong, 1..7 = octave
HALF_MIN = FS / WIN / 2                          # nua do phan giai that cua cua so (2,93 Hz)
PEAK_REL, BG_REL = 0.02, 0.20
RULE_DB = 3.0                                    # luat vat ly (chi bao cao): luoc lon nhat < 3 dB -> normal
REC = 22

_F = np.fft.rfftfreq(NFFT, 1.0 / FS)
KEEP = int(np.searchsorted(_F, FMAX, side="right"))
FREQ = _F[:KEEP]


def _names() -> list[str]:
    per = [f"{o}_h{h}" for o in ("bpfo", "bpfi", "2bsf") for h in range(1, 5)]
    per += ["bpfi_m_fr", "bpfi_p_fr", "2bsf_m_ftf", "2bsf_p_ftf", "fr_h1", "fr_h2", "fr_h3", "ftf_h1",
            "luoc_bpfo", "luoc_bpfi", "luoc_2bsf", "troi_o_i", "troi_b_o", "troi_b_i"]
    return [f"rong_{n}" for n in per] + [f"bsao_{n}" for n in per] + ["b_sao", "logkurt_bsao", "logkurt_cuaso", "crest", "log_rms"]


FEATURE_NAMES = _names()
N_FEAT = len(FEATURE_NAMES)                      # 57


def _masks() -> torch.Tensor:
    f = np.fft.fftfreq(NFFT, 1.0 / FS)
    m = np.zeros((len(BANDS), NFFT), np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        m[b, (f >= lo) & (f < hi)] = 2.0           # chi giu tan so duong (x2) -> tin hieu giai tich
    return torch.from_numpy(m)


_MASK = None


def window_stats(x: np.ndarray) -> tuple[np.ndarray, ...]:
    """x [B,2048] -> (pho bao [B,8,KEEP], kurtosis dai octave [B,7], kurtosis ca cua so [B], crest [B], log10 RMS [B])."""
    global _MASK
    if _MASK is None:
        _MASK = _masks()
    t = torch.as_tensor(np.asarray(x, np.float64), dtype=torch.float64)
    t = t - t.mean(1, keepdim=True)
    rms = t.pow(2).mean(1).sqrt().clamp_min(1e-12)
    crest = t.abs().amax(1) / rms
    kfull = t.pow(4).mean(1) / rms.pow(4)
    X = torch.fft.fft(t.float(), n=NFFT)                              # [B,NFFT] complex64
    z = torch.fft.ifft(X[:, None, :] * _MASK[None], dim=-1)[..., :WIN]  # [B,8,2048] tin hieu giai tich cua tung dai
    re = z.real
    kb = re.pow(4).mean(-1) / re.pow(2).mean(-1).pow(2).clamp_min(1e-30)
    env = z.real.pow(2) + z.imag.pow(2)
    env = env - env.mean(-1, keepdim=True)
    S = torch.fft.rfft(env, n=NFFT, dim=-1)[..., :KEEP]
    S = (S.real.pow(2) + S.imag.pow(2)).double()
    return (S.numpy(), kb[:, 1:].double().numpy(), kfull.numpy(), crest.numpy(), np.log10(rms.numpy()))


def _peak_db(S: np.ndarray, ft: np.ndarray) -> np.ndarray:
    """S [R,KEEP], ft [R] (Hz) -> 10 log10(dinh / trung vi nen) [R]."""
    d = np.abs(FREQ[None, :] - ft[:, None])
    half = np.maximum(PEAK_REL * ft, HALF_MIN)[:, None]
    pk_m = d <= half
    bg_m = (d <= np.maximum(BG_REL * ft[:, None], 3 * half)) & ~pk_m
    pk = np.where(pk_m, S, -np.inf).max(1)
    bg = np.nanmedian(np.where(bg_m, S, np.nan), axis=1)
    tiny = 1e-30 + 1e-12 * S.mean(1)
    return 10 * np.log10((pk + tiny) / (bg + tiny))


def _spectrum_feats(S: np.ndarray, fr: np.ndarray, o: np.ndarray) -> np.ndarray:
    """26 dac trung tu 1 pho bao/ban ghi. o [R,4] = BPFO, BPFI, BSF, FTF (bac)."""
    bpfo, bpfi, bsf2, ftf = o[:, 0] * fr, o[:, 1] * fr, 2 * o[:, 2] * fr, o[:, 3] * fr
    cols = []
    for base in (bpfo, bpfi, bsf2):
        cols += [_peak_db(S, h * base) for h in range(1, 5)]
    cols += [_peak_db(S, bpfi - fr), _peak_db(S, bpfi + fr), _peak_db(S, bsf2 - ftf), _peak_db(S, bsf2 + ftf)]
    cols += [_peak_db(S, h * fr) for h in range(1, 4)] + [_peak_db(S, ftf)]
    A = np.stack(cols, 1)
    lo, li, lb = A[:, 0:3].mean(1), A[:, 4:7].mean(1), A[:, 8:11].mean(1)
    return np.concatenate([A, np.stack([lo, li, lb, lo - li, lb - lo, lb - li], 1)], 1)


def record_features(S: np.ndarray, kb: np.ndarray, kfull: np.ndarray, crest: np.ndarray, logrms: np.ndarray,
                    fr: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Dau vao da TB theo ban ghi: S [R,8,KEEP], kb [R,7], kfull/crest/logrms [R]; fr [R] Hz; orders [R,4] -> [R,57]."""
    if np.isnan(orders).any():
        raise SystemExit("co ban ghi chua co hinh hoc vong bi (hinh_hoc_vong_bi.py) -> khong tinh duoc tan so loi")
    R = len(fr)
    bs = kb.argmax(1)
    Sb = S[np.arange(R), 1 + bs]
    F = np.concatenate([_spectrum_feats(S[:, 0], fr, orders), _spectrum_feats(Sb, fr, orders),
                        np.stack([bs.astype(float), np.log(kb[np.arange(R), bs]), np.log(kfull), crest, logrms], 1)], 1)
    assert F.shape[1] == N_FEAT
    return F


def features_for_records(get_windows, fr: np.ndarray, orders: np.ndarray, batch_rec: int = 16) -> np.ndarray:
    """get_windows(i) -> [22,2048] cua so (da tron nhieu) cua ban ghi i. Tra [R,57]."""
    R = len(fr)
    out = np.zeros((R, N_FEAT))
    for s in range(0, R, batch_rec):
        ids = range(s, min(R, s + batch_rec))
        X = np.concatenate([get_windows(i) for i in ids], 0)
        n = len(ids)
        Sw, kb, kf, cr, lr = window_stats(X)
        m = lambda a: a.reshape(n, REC, *a.shape[1:]).mean(1)
        out[s:s + n] = record_features(m(Sw), m(kb), m(kf), m(cr), m(lr), fr[s:s + n], orders[s:s + n])
    return out


def rule_predict(F: np.ndarray) -> np.ndarray:
    """Luat vat ly KHONG hoc (chi bao cao): diem luoc tren pho dai B*; max < RULE_DB -> normal, nguoc lai lop co luoc lon nhat."""
    i = FEATURE_NAMES.index("bsao_luoc_bpfo")
    c = F[:, i:i + 3]                                       # bpfo (outer), bpfi (inner), 2bsf (ball)
    return np.where(c.max(1) < RULE_DB, 0, 1 + c.argmax(1))
