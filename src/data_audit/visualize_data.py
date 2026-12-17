"""
visualize_data.py - Vẽ hình trực quan cho cả 5 bộ dữ liệu AIP491 (CWRU, MFPT, PU, Ottawa, HUST).

CHỈ ĐỌC dữ liệu gốc. Dùng chung luật đọc file / gán nhãn với audit_data.py (đặt 2 file cùng thư mục).

Chạy trên Windows (đường dẫn mặc định giống audit_data.py):
    python visualize_data.py
Tùy chọn:
    --audit-csv audit_out/audit_files.csv   dùng kết quả kiểm kê để vẽ hình tổng quan (nên chạy audit_data.py trước)
    --out viz_out                           thư mục ghi hình
    --seed 0                                đổi file mẫu được chọn ngẫu nhiên cho mỗi (bộ x lớp)
    --lang both                             vi | en | both (mặc định: cả 2)
    --n-mau 3                               số ảnh mẫu cho mỗi slide (bộ x lớp)
    --skip pu                               bỏ qua bộ nào đó

Hình xuất ra: MỖI HÌNH MỘT FILE PNG (150 dpi), trục nào cũng ghi tên và đơn vị.
Mặc định vẽ 2 bản: viz_out/vi/ (tiếng Việt) và viz_out/en/ (tiếng Anh). Chỉ 1 bản: --lang vi hoặc --lang en.
    01_tong_quan/ (en: 01_overview/)            4 hình tổng quan từ audit_files.csv
    02_dang_song/ (en: 02_waveform/)            <bộ>_<lớp>.png: 1 cửa sổ 2048 mẫu (12 kHz, đã chuẩn hóa)
    03_pho_bao/   (en: 03_envelope_spectrum/)   <bộ>_<lớp>.png: phổ bao 0-400 Hz + vạch BPFO / BPFI / BSF
    04_cwt/                                     <bộ>_<lớp>.png: ảnh CWT (Morlet, 128 scale log 50-5400 Hz, jet, 224x224)
    05_chuan_hoa/ (en: 05_normalisation/)       biên độ trước/sau chuẩn hóa
    06_anh_mau_slide/ (en: 06_sample_slides/)   <bộ>_<lớp>.png: KHỔ SLIDE 16:9, --n-mau ảnh (mặc định 3) dạng sóng + CWT
    anh_cwt_goc_raw_cwt/<bộ>/<lớp>/             ảnh CWT 224x224 gốc, đúng file mô hình nhận vào (không có chữ)
    mau_da_chon.csv                             file nào đã được chọn làm mẫu

Cần: numpy, scipy, pandas, matplotlib, PyWavelets (pip install PyWavelets), Pillow.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)  # boxplot(vert=...) trên bản mới
import matplotlib.pyplot as plt
import pywt
from PIL import Image
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_data as ad   # noqa: E402  (luật đọc file, nhãn, đường dẫn mặc định)

# ----------------------------------------------------------------------------------------------
# Thông số pipeline (cố định theo đề)
FS = ad.TARGET_FS               # 12 kHz
WIN = ad.WINDOW                 # 2048
F_MIN, F_MAX, N_SCALES = 50.0, 5400.0, 128
WAVELET = "morl"
IMG = (224, 224)
ENV_BAND = (500.0, 5000.0)      # dải lọc trước khi lấy bao (chỉ để vẽ phổ bao)
ENV_SECONDS = 2.0               # đoạn dài 2 s cho phổ bao (độ phân giải 0,5 Hz)
ENV_FMAX = 400.0

DS_ORDER = ["cwru", "mfpt", "pu", "ottawa", "hust"]
DS_NAME = {"cwru": "CWRU", "mfpt": "MFPT", "pu": "PU", "ottawa": "Ottawa", "hust": "HUST (test)"}
CLASSES = list(ad.CLASSES)      # normal, outer, inner, ball

# Hình học vòng bi (số bi n, đường kính bi d mm, đường kính vòng chia D mm), góc tiếp xúc 0
GEOMETRY = {
    "cwru": (9, 7.94, 39.04),       # SKF 6205-2RS JEM (CWRU Bearing Data Center)
    "mfpt": (8, 5.97, 31.62),       # NICE: d = 0.235 in, D = 1.245 in (MFPT)
    "pu": (8, 6.75, 28.55),         # 6203 (Lessmeier et al. 2016)
    "ottawa": (8, 6.77, 28.5),      # Sehri et al. 2023, Table 2 (external_datasets.json v3)
}
HUST_GEOMETRY = {"4": (8, 7.6, 33.5), "5": (9, 7.8, 38.5), "6": (9, 9.0, 46.0),
                 "7": (9, 11.0, 53.5), "8": (9, 12.0, 60.0)}   # D = (ID+OD)/2 là ƯỚC TÍNH (ghi rõ trong báo cáo)

# Màu (bảng màu đã kiểm tra mù màu)
C_DS = {"cwru": "#257de0", "mfpt": "#f47230", "pu": "#00b894", "ottawa": "#f2a600", "hust": "#6a4ce2"}
C_FAULT = {"BPFO": "#f47230", "BPFI": "#00b894", "BSF": "#6a4ce2"}
CLASS_FAULT = {"outer": "BPFO", "inner": "BPFI", "ball": "BSF"}
TXT, SUB, GRID = "#191919", "#666666", "#eeeeee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.titlesize": 9.5, "axes.titlecolor": TXT})


# ----------------------------------------------------------------------------------------------
# Xử lý tín hiệu (giống pipeline)
def resample_12k(x: np.ndarray, fs_in: float) -> np.ndarray:
    if abs(fs_in - FS) < 1e-6:
        return x
    r = Fraction(int(FS), int(fs_in)) if float(fs_in).is_integer() else Fraction(FS / fs_in).limit_denominator(10_000)
    return resample_poly(x, r.numerator, r.denominator)


def zscore(w: np.ndarray) -> np.ndarray:
    return (w - w.mean()) / (w.std() + 1e-8)


def cwt_frequencies() -> np.ndarray:
    return np.geomspace(F_MAX, F_MIN, N_SCALES)          # hàng 0 = tần số cao nhất


def cwt_image(w: np.ndarray) -> np.ndarray:
    scales = pywt.frequency2scale(WAVELET, cwt_frequencies() / FS)
    coef, _ = pywt.cwt(w, scales, WAVELET, sampling_period=1.0 / FS, method="fft")
    s = np.abs(coef)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    rgb = (matplotlib.colormaps["jet"](s)[..., :3] * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(rgb).resize(IMG, Image.BILINEAR))


def envelope_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sos = butter(4, ENV_BAND, btype="bandpass", fs=FS, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(env.size))) / env.size
    f = np.fft.rfftfreq(env.size, 1.0 / FS)
    keep = f <= ENV_FMAX
    return f[keep], spec[keep]


def fault_freqs(ds: str, rpm: float | None, bearing_id: str | None) -> dict:
    if rpm is None or not np.isfinite(rpm) or rpm <= 0:
        return {}
    if ds == "hust":
        model = str(bearing_id or "")[3:4]          # '6205_B5' -> '5'
        geo = HUST_GEOMETRY.get(model)
    else:
        geo = GEOMETRY.get(ds)
    if geo is None:
        return {}
    n, d, D = geo
    fr = rpm / 60.0
    return {"fr": fr, "BPFO": n / 2 * fr * (1 - d / D), "BPFI": n / 2 * fr * (1 + d / D),
            "BSF": D / (2 * d) * fr * (1 - (d / D) ** 2)}


# ----------------------------------------------------------------------------------------------
# Chọn mẫu
def pick_samples(roots: dict, seed: int) -> dict:
    """Mỗi (bộ, lớp): chọn ngẫu nhiên (có seed) 1 file hợp lệ, đọc, đưa về 12 kHz."""
    rng = np.random.default_rng(seed)
    out = {}
    for ds, root in roots.items():
        exts, info_fn, load_fn = ad.DATASETS[ds]
        files = sorted(q for q in Path(root).rglob("*") if q.is_file() and q.suffix.lower() in exts)
        by_class: dict[str, list] = {c: [] for c in CLASSES}
        for p in files:
            r = info_fn(p)
            if not r["drop_reason"] and r["label"] in by_class:
                by_class[r["label"]].append((p, r))
        for c, cand in by_class.items():
            order = rng.permutation(len(cand)) if cand else []
            for k in order:                        # thử file khác nếu file đầu đọc lỗi
                p, r = cand[k]
                try:
                    x, fs, _ = load_fn(p, r)
                except Exception as e:
                    print(f"   bỏ qua {p.name}: {e}")
                    continue
                x12 = resample_12k(np.asarray(x, dtype=np.float64), fs)
                if x12.size < WIN:
                    continue
                out[(ds, c)] = {"file": p.name, "bearing_id": r.get("bearing_id"), "rpm": r.get("rpm"),
                                "fs_goc": fs, "raw": np.asarray(x, dtype=np.float64), "x12": x12}
                break
        print(f"[{ds.upper()}] đã chọn mẫu cho: {[c for c in CLASSES if (ds, c) in out]}", flush=True)
    return out


def pick_gallery(roots: dict, n: int, seed: int) -> dict:
    """Mỗi (bộ, lớp): chọn n file, ưu tiên VÒNG BI KHÁC NHAU (để thấy độ đa dạng); thiếu vòng bi thì lấy thêm
    bản ghi khác của cùng vòng bi (tải/tốc độ khác). Mỗi file 1 cửa sổ giữa."""
    rng = np.random.default_rng(seed + 1)
    out = {}
    for ds, root in roots.items():
        exts, info_fn, load_fn = ad.DATASETS[ds]
        files = sorted(q for q in Path(root).rglob("*") if q.is_file() and q.suffix.lower() in exts)
        groups: dict[tuple, list] = {}
        for p in files:
            r = info_fn(p)
            if not r["drop_reason"] and r["label"] in CLASSES:
                groups.setdefault((r["label"], str(r.get("bearing_id"))), []).append((p, r))
        for c in CLASSES:
            bearings = sorted(b for (cc, b) in groups if cc == c)
            # lượt 1: mỗi vòng bi 1 file; lượt 2 (nếu lớp có ít vòng bi hơn n): thêm file khác (tải/tốc độ khác)
            first = [groups[(c, bearings[bi])][int(rng.integers(len(groups[(c, bearings[bi])])))]
                     for bi in (rng.permutation(len(bearings)) if bearings else [])]
            rest = [pr for b in bearings for pr in groups[(c, b)] if all(pr[0] != f[0] for f in first)]
            chosen = []
            for p, r in first + [rest[k] for k in (rng.permutation(len(rest)) if rest else [])]:
                try:
                    x, fs, _ = load_fn(p, r)
                except Exception as e:
                    print(f"   bỏ qua {p.name}: {e}")
                    continue
                x12 = resample_12k(np.asarray(x, dtype=np.float64), fs)
                if x12.size >= WIN:
                    chosen.append({"file": p.name, "bearing_id": r.get("bearing_id"), "rpm": r.get("rpm"),
                                   "w": zscore(middle_window(x12))})
                if len(chosen) == n:
                    break
            if chosen:
                out[(ds, c)] = chosen
        print(f"[{ds.upper()}] ảnh mẫu: " + ", ".join(f"{c} {len(out.get((ds, c), []))}" for c in CLASSES), flush=True)
    return out


def middle_window(x12: np.ndarray) -> np.ndarray:
    s = max(0, x12.size // 2 - WIN // 2)
    return x12[s:s + WIN]


# ----------------------------------------------------------------------------------------------
# Hình: MỖI HÌNH MỘT FILE PNG, trục nào cũng có tên và đơn vị. Có 2 ngôn ngữ: vi và en.
DPI = 150
LANG = "vi"
SLIDE = (13.33, 7.5)            # khổ slide 16:9 (inch)


def tr(vi: str, en: str) -> str:
    return vi if LANG == "vi" else en


def new_fig(w: float = 7.5, h: float = 4.2):
    fig, ax = plt.subplots(figsize=(w, h), dpi=DPI)
    fig.patch.set_facecolor("white")
    return fig, ax


def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def titles(ax, main: str, sub: str = ""):
    ax.set_title(main, loc="left", fontsize=12, fontweight="bold", color=TXT,
                 pad=(10 + 12 * (sub.count("\n") + 1)) if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=SUB, va="bottom")


def save(fig, path: Path, tight: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def sample_label(ds: str, c: str, s: dict) -> str:
    rpm = f", {s['rpm']:.0f} rpm" if s.get("rpm") else ""
    return f"{DS_NAME[ds]} · {tr('lớp', 'class')} {c} · {tr('file', 'file')} {s['file']}{rpm}"


def fig_waveform(S, out: Path) -> int:
    t = np.arange(WIN) / FS * 1000
    for (ds, c), s in S.items():
        fig, ax = new_fig()
        w = zscore(middle_window(s["x12"]))
        ax.plot(t, w, color=C_DS[ds], lw=0.7)
        ff = fault_freqs(ds, s["rpm"], s["bearing_id"])
        if ff:
            for k in np.arange(0, t[-1], 1000 / ff["fr"]):
                ax.axvline(k, color="#999999", lw=0.7, ls=":")
        ax.set_xlim(0, t[-1]); ax.set_ylim(-8, 8); style(ax)
        ax.set_xlabel(tr("Thời gian (ms) — 2048 mẫu ở 12 kHz = 170,7 ms", "Time (ms) — 2048 samples at 12 kHz = 170.7 ms"))
        ax.set_ylabel(tr("Biên độ đã chuẩn hóa z-score (không thứ nguyên)", "Z-score normalised amplitude (dimensionless)"))
        titles(ax, tr(f"Dạng sóng — {DS_NAME[ds]}, {c}", f"Waveform — {DS_NAME[ds]}, {c}"),
               sample_label(ds, c, s) + (tr(" · vạch chấm = mỗi vòng quay trục", " · dotted lines = one shaft revolution")
                                         if ff else ""))
        save(fig, out / tr("02_dang_song", "02_waveform") / f"{ds}_{c}.png")
    return len(S)


def fig_envelope(S, out: Path) -> int:
    for (ds, c), s in S.items():
        fig, ax = new_fig()
        x = s["x12"]
        n = int(min(x.size, ENV_SECONDS * FS)); s0 = (x.size - n) // 2
        f, p = envelope_spectrum(x[s0:s0 + n])
        p = p / (p.max() + 1e-12)
        ax.plot(f, p, color=C_DS[ds], lw=0.8)
        ff = fault_freqs(ds, s["rpm"], s["bearing_id"])
        for lvl, name in enumerate(("BSF", "BPFO", "BPFI")):
            if name in ff and ff[name] <= ENV_FMAX:
                strong = CLASS_FAULT.get(c) == name
                ax.axvline(ff[name], color=C_FAULT[name], lw=1.8 if strong else 0.9, ls="--", alpha=1 if strong else 0.55)
                ax.text(ff[name], 1.0 + 0.08 * lvl, f"{name} {ff[name]:.1f} Hz", color=TXT if strong else SUB,
                        fontsize=8, ha="center", va="bottom", fontweight="bold" if strong else "normal")
        ax.set_xlim(0, ENV_FMAX); ax.set_ylim(0, 1.28); style(ax)
        ax.set_xlabel(tr("Tần số (Hz)", "Frequency (Hz)"))
        ax.set_ylabel(tr("Biên độ phổ bao (chuẩn hóa theo đỉnh cao nhất = 1)", "Envelope spectrum amplitude (peak = 1)"))
        note = (tr("vạch đứt = tần số lỗi lý thuyết, vạch đậm = lỗi đúng với lớp",
                   "dashed = theoretical fault frequency, bold = fault of this class") if ff else
                tr("không có tốc độ/hình học nên không vẽ vạch lỗi", "no speed/geometry, fault lines not drawn"))
        titles(ax, tr(f"Phổ bao — {DS_NAME[ds]}, {c}", f"Envelope spectrum — {DS_NAME[ds]}, {c}"),
               sample_label(ds, c, s) + " · " + note)
        save(fig, out / tr("03_pho_bao", "03_envelope_spectrum") / f"{ds}_{c}.png")
    return len(S)


def _cwt_axes(ax, fontsize=None):
    fr = cwt_frequencies()
    yt = [0, 56, 112, 168, 223]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{fr[int(round(k * (N_SCALES - 1) / 223))]:.0f}" for k in yt], fontsize=fontsize)
    ax.set_xticks([0, 56, 112, 168, 223])
    ax.set_xticklabels(tr("0|42,7|85,3|128|170,7", "0|42.7|85.3|128|170.7").split("|"), fontsize=fontsize)


def _colorbar(fig, ax, **kw):
    sm = plt.cm.ScalarMappable(cmap="jet", norm=matplotlib.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, **kw)
    cb.set_label(tr("Độ lớn |CWT| (chuẩn hóa 0–1 trong ảnh)", "|CWT| magnitude (normalised 0–1 per image)"))
    return cb


def fig_cwt(S, out: Path) -> int:
    for (ds, c), s in S.items():
        fig, ax = new_fig(6.2, 5.2)
        ax.imshow(cwt_image(zscore(middle_window(s["x12"]))), aspect="auto")
        _cwt_axes(ax)
        ax.set_xlabel(tr("Thời gian (ms)", "Time (ms)"))
        ax.set_ylabel(tr("Tần số (Hz, thang log 50–5400)", "Frequency (Hz, log scale 50–5400)"))
        _colorbar(fig, ax, fraction=0.046, pad=0.03)
        titles(ax, tr(f"Ảnh CWT — {DS_NAME[ds]}, {c}", f"CWT image — {DS_NAME[ds]}, {c}"),
               sample_label(ds, c, s) + "\n" + tr("Morlet, 128 scale, jet, 224×224 pixel", "Morlet, 128 scales, jet, 224×224 px"))
        save(fig, out / "04_cwt" / f"{ds}_{c}.png")
    return len(S)


def fig_normalize(S, rows, out: Path) -> int:
    d = out / tr("05_chuan_hoa", "05_normalisation")
    fig, ax = new_fig(8, 4.6)
    for ds in rows:
        raw = [S[(ds, c)]["raw"] for c in CLASSES if (ds, c) in S]
        if not raw:
            continue
        r = np.concatenate([v[:200_000] for v in raw])
        a = np.abs(r - r.mean()); a = a[a > 0]
        ax.hist(np.log10(a), bins=120, histtype="step", lw=1.4, color=C_DS[ds], density=True,
                label=f"{DS_NAME[ds]} (RMS {np.sqrt(np.mean((r - r.mean()) ** 2)):.3g})")
    style(ax); ax.legend(frameon=False, fontsize=8.5)
    ax.set_xlabel(tr("log10 |biên độ gốc| (đơn vị gốc của từng bộ: g, m/s², mV...)",
                     "log10 |raw amplitude| (each dataset's own unit: g, m/s², mV...)"))
    ax.set_ylabel(tr("Mật độ xác suất", "Probability density"))
    titles(ax, tr("Biên độ gốc TRƯỚC chuẩn hóa", "Raw amplitude BEFORE normalisation"),
           tr("Các bộ lệch nhau nhiều bậc độ lớn vì khác cảm biến và đơn vị đo",
              "Datasets differ by orders of magnitude (different sensors and units)"))
    save(fig, d / tr("a_truoc_chuan_hoa.png", "a_before_normalisation.png"))

    fig, ax = new_fig(8, 4.6)
    for ds in rows:
        z = [zscore(middle_window(S[(ds, c)]["x12"])) for c in CLASSES if (ds, c) in S]
        if z:
            ax.hist(np.concatenate(z), bins=120, range=(-6, 6), histtype="step", lw=1.4, color=C_DS[ds],
                    density=True, label=DS_NAME[ds])
    style(ax); ax.legend(frameon=False, fontsize=8.5)
    ax.set_xlabel(tr("Biên độ sau z-score từng cửa sổ (không thứ nguyên)", "Amplitude after per-window z-score (dimensionless)"))
    ax.set_ylabel(tr("Mật độ xác suất", "Probability density"))
    titles(ax, tr("Biên độ SAU chuẩn hóa từng cửa sổ", "Amplitude AFTER per-window normalisation"),
           tr("Mọi bộ về cùng thang đo: trung bình 0, độ lệch chuẩn 1", "All datasets on one scale: mean 0, std 1"))
    save(fig, d / tr("b_sau_chuan_hoa.png", "b_after_normalisation.png"))
    return 2


def save_raw_cwt(G: dict, out: Path) -> int:
    """Ảnh CWT 224x224 gốc (không trục, đúng file mô hình nhận vào): không phụ thuộc ngôn ngữ, lưu 1 lần."""
    k = 0
    for (ds, c), items in G.items():
        d = out / "anh_cwt_goc_raw_cwt" / ds / c
        d.mkdir(parents=True, exist_ok=True)
        for smp in items:
            safe = "".join(ch if ch.isalnum() or ch in "._-@" else "_" for ch in f"{smp['bearing_id']}__{Path(smp['file']).stem}")
            Image.fromarray(cwt_image(smp["w"])).save(d / f"{safe}.png")
            k += 1
    return k


def fig_gallery(G: dict, n: int, out: Path) -> int:
    """Mỗi (bộ, lớp) 1 hình khổ slide 16:9: n cột (ưu tiên vòng bi khác nhau), trên dạng sóng, dưới ảnh CWT."""
    t = np.arange(WIN) / FS * 1000
    count = 0
    for ds in DS_ORDER:
        for c in CLASSES:
            if (ds, c) not in G:
                continue
            items = G[(ds, c)]
            fig = plt.figure(figsize=SLIDE, dpi=DPI)
            fig.patch.set_facecolor("white")
            gs = fig.add_gridspec(2, n + 1, height_ratios=[1, 2.7], width_ratios=[1] * n + [0.05],
                                  hspace=0.42, wspace=0.28, left=0.06, right=0.95, top=0.80, bottom=0.08)
            fig.text(0.02, 0.955, tr(f"Ảnh mẫu — {DS_NAME[ds]}, lớp {c.upper()}", f"Sample images — {DS_NAME[ds]}, class {c.upper()}"),
                     fontsize=20, fontweight="bold", color=TXT, va="top")
            fig.text(0.02, 0.895, tr("Trên: dạng sóng 1 cửa sổ 2048 mẫu (12 kHz, đã chuẩn hóa z-score). "
                                     "Dưới: ảnh CWT tương ứng, đúng đầu vào mô hình (Morlet, 128 scale log 50–5400 Hz, jet, 224×224).",
                                     "Top: one 2048-sample window (12 kHz, z-score normalised). "
                                     "Bottom: its CWT image, exactly the model input (Morlet, 128 log scales 50–5400 Hz, jet, 224×224)."),
                     fontsize=11, color=SUB, va="top")
            for j in range(n):
                axw = fig.add_subplot(gs[0, j]); axc = fig.add_subplot(gs[1, j])
                if j >= len(items):
                    axw.axis("off"); axc.axis("off")
                    axc.text(0.5, 0.5, tr(f"lớp này chỉ có\n{len(items)} bản ghi", f"this class has only\n{len(items)} record(s)"),
                             ha="center", va="center", color=SUB, fontsize=11, transform=axc.transAxes)
                    continue
                smp = items[j]
                rpm = f" · {smp['rpm']:.0f} rpm" if smp.get("rpm") else ""
                axw.plot(t, smp["w"], color=C_DS[ds], lw=0.5)
                axw.set_xlim(0, t[-1]); axw.set_ylim(-8, 8); style(axw)
                axw.set_title(f"{tr('Vòng bi', 'Bearing')} {smp['bearing_id']}\n{smp['file']}{rpm}", fontsize=10,
                              color=TXT, loc="left")
                axw.set_xticks([0, 85, 170]); axw.tick_params(labelsize=8)
                axw.set_xlabel(tr("Thời gian (ms)", "Time (ms)"), fontsize=9)
                axw.set_ylabel(tr("Biên độ (z-score)", "Amplitude (z-score)"), fontsize=9)
                axc.imshow(cwt_image(smp["w"]), aspect="auto")
                _cwt_axes(axc, fontsize=8)
                axc.set_xlabel(tr("Thời gian (ms)", "Time (ms)"), fontsize=9)
                axc.set_ylabel(tr("Tần số (Hz, thang log)", "Frequency (Hz, log scale)"), fontsize=9)
                count += 1
            _colorbar(fig, None, cax=fig.add_subplot(gs[1, n]))
            save(fig, out / tr("06_anh_mau_slide", "06_sample_slides") / f"{ds}_{c}.png", tight=False)
    return count


def _box(ax, data, rows):
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55)
    for patch, ds in zip(bp["boxes"], rows):
        patch.set_facecolor(C_DS[ds]); patch.set_alpha(0.55)
    ax.invert_yaxis(); ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def fig_overview(csv: Path, out: Path) -> int:
    df = pd.read_csv(csv)
    k = df[df["kept"]].copy()
    rows = [d for d in DS_ORDER if d in set(k.dataset)]
    o = out / tr("01_tong_quan", "01_overview")
    sep = tr(".", ",")                     # dấu phân cách hàng nghìn

    fig, ax = new_fig(8.5, 4.8); wbar = 0.16
    for i, ds in enumerate(rows):
        v = [k[(k.dataset == ds) & (k.label == c)].bearing_id.nunique() for c in CLASSES]
        xs = np.arange(4) + (i - (len(rows) - 1) / 2) * wbar
        ax.bar(xs, v, width=wbar - 0.02, color=C_DS[ds], label=DS_NAME[ds])
        for x_, y_ in zip(xs, v):
            ax.text(x_, y_ + 0.3, str(y_), ha="center", fontsize=7.5, color=TXT)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES)
    ax.set_xlabel(tr("Lớp lỗi", "Fault class")); ax.set_ylabel(tr("Số vòng bi (vật lý)", "Number of physical bearings"))
    ax.legend(frameon=False, ncol=5, fontsize=8.5, loc="upper right"); style(ax)
    titles(ax, tr("Số vòng bi theo lớp và bộ dữ liệu", "Bearings per class and dataset"),
           tr("Vòng bi là đơn vị chia fold, nên đây là số đo độ đa dạng thật",
              "The bearing is the unit of the CV split, so this is the real diversity"))
    save(fig, o / tr("a_so_vong_bi.png", "a_bearings_per_class.png"))

    fig, ax = new_fig(8.5, 4.8)
    for j, c in enumerate(CLASSES):
        left = 0
        for ds in rows:
            v = int(k[(k.dataset == ds) & (k.label == c)].n_windows_12k.sum())
            if v:
                ax.barh(j, v, left=left, color=C_DS[ds], height=0.6, edgecolor="white", lw=1.2, label=DS_NAME[ds])
            left += v
        ax.text(left + 600, j, f"{left:,}".replace(",", sep), va="center", fontsize=9, color=TXT)
    h, l = ax.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    names = [DS_NAME[d] for d in rows if DS_NAME[d] in seen]
    ax.legend([seen[nm] for nm in names], names, frameon=False, fontsize=8.5, loc="lower right")
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES); ax.invert_yaxis()
    ax.set_xlabel(tr("Số cửa sổ 2048 mẫu (trượt 1024) ở 12 kHz", "Number of 2048-sample windows (hop 1024) at 12 kHz"))
    ax.set_ylabel(tr("Lớp lỗi", "Fault class")); style(ax)
    titles(ax, tr("Số cửa sổ (ảnh CWT) theo lớp", "Windows (CWT images) per class"),
           tr("Chồng màu theo bộ dữ liệu, gồm cả HUST", "Stacked by dataset, HUST included"))
    save(fig, o / tr("b_so_cua_so.png", "b_windows_per_class.png"))

    fig, ax = new_fig(8.5, 4.8)
    _box(ax, [k[k.dataset == ds].duration_s.values for ds in rows], rows)
    ax.set_yticks(range(1, len(rows) + 1))
    ax.set_yticklabels([f"{DS_NAME[d]} ({tr('Fs gốc', 'orig. Fs')} "
                        + ", ".join(f"{f / 1000:g}k" for f in sorted(k[k.dataset == d].fs.unique())) + ")" for d in rows])
    ax.set_xlabel(tr("Thời lượng mỗi file (giây, thang log)", "Duration per file (s, log scale)"))
    ax.set_ylabel(tr("Bộ dữ liệu", "Dataset")); style(ax)
    titles(ax, tr("Thời lượng bản ghi và tần số lấy mẫu gốc", "Record duration and original sampling rate"),
           tr("Mọi bộ sẽ được resample về 12 kHz", "All datasets are resampled to 12 kHz"))
    save(fig, o / tr("c_thoi_luong_va_fs.png", "c_duration_and_fs.png"))

    fig, ax = new_fig(8.5, 4.8)
    _box(ax, [k[k.dataset == ds].rms.values for ds in rows], rows)
    ax.set_yticks(range(1, len(rows) + 1)); ax.set_yticklabels([DS_NAME[d] for d in rows])
    ax.set_xlabel(tr("RMS tín hiệu gốc mỗi file (đơn vị gốc của từng bộ, thang log)",
                     "Raw signal RMS per file (each dataset's own unit, log scale)"))
    ax.set_ylabel(tr("Bộ dữ liệu", "Dataset")); style(ax)
    titles(ax, tr("Độ lớn tín hiệu gốc giữa các bộ", "Raw signal level across datasets"),
           tr("Lệch nhau hơn 100 lần → bắt buộc chuẩn hóa từng cửa sổ",
              "Over 100× apart → per-window normalisation is required"))
    save(fig, o / tr("d_rms_tin_hieu_goc.png", "d_raw_rms.png"))
    return 4


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    global LANG
    ap = argparse.ArgumentParser(description="Vẽ trực quan 5 bộ dữ liệu AIP491 (chỉ đọc).")
    for ds in ad.DATASETS:
        ap.add_argument(f"--{ds}", default=ad.DEFAULT_PATHS[ds], help=f"thư mục {ds.upper()}")
    ap.add_argument("--audit-csv", default="audit_out/audit_files.csv", help="kết quả audit_data.py (cho hình tổng quan)")
    ap.add_argument("--out", default="viz_out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-mau", type=int, default=3, help="số ảnh mẫu (vòng bi khác nhau) cho mỗi bộ x lớp")
    ap.add_argument("--lang", choices=["vi", "en", "both"], default="both", help="ngôn ngữ chữ trên hình")
    ap.add_argument("--skip", nargs="*", default=[], choices=list(ad.DATASETS))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    langs = ["vi", "en"] if a.lang == "both" else [a.lang]

    roots = {}
    for ds in DS_ORDER:
        if ds in a.skip:
            continue
        root = Path(str(getattr(a, ds)).strip().strip('"').strip("'").rstrip("\\/"))
        if root.is_dir():
            roots[ds] = root
        else:
            print(f"[{ds.upper()}] không tìm thấy thư mục {root} -> bỏ qua")
    S = pick_samples(roots, a.seed)                      # đọc dữ liệu 1 lần, vẽ cho mọi ngôn ngữ
    G = pick_gallery(roots, a.n_mau, a.seed) if a.n_mau > 0 else {}
    csv = Path(a.audit_csv)
    if not csv.is_file():
        print(f"Không thấy {csv}: bỏ qua hình tổng quan (chạy audit_data.py trước hoặc dùng --audit-csv).")
    if not S:
        print("Không đọc được mẫu nào."); return 1
    rows = [d for d in DS_ORDER if any((d, c) in S for c in CLASSES)]

    for LANG in langs:
        o = out / LANG
        print(f"--- {LANG} -> {o}")
        if csv.is_file():
            print(f"   {fig_overview(csv, o)} hình tổng quan")
        print(f"   {fig_waveform(S, o)} hình dạng sóng")
        print(f"   {fig_envelope(S, o)} hình phổ bao")
        print(f"   {fig_cwt(S, o)} hình CWT")
        print(f"   {fig_normalize(S, rows, o)} hình chuẩn hóa")
        if G:
            print(f"   {fig_gallery(G, a.n_mau, o)} ảnh mẫu trong {sum(1 for _ in G)} slide (mỗi bộ x lớp 1 slide)")
    if G:
        print(f"Đã lưu {save_raw_cwt(G, out)} ảnh CWT 224x224 gốc -> anh_cwt_goc_raw_cwt/")
    pd.DataFrame([{"dataset": ds, "label": c, "file": s["file"], "bearing_id": s["bearing_id"], "rpm": s["rpm"],
                   "fs_goc": s["fs_goc"]} for (ds, c), s in S.items()]).to_csv(out / "mau_da_chon.csv", index=False,
                                                                                 encoding="utf-8-sig")
    print(f"Xong. Hình nằm trong: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
