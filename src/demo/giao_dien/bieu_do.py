"""bieu_do.py - bieu do Plotly cua giao dien (dang song 1D, anh CWT, Grad-CAM, pho bao).

Nen trong suot + mau trung tinh nen doc duoc o ca che do toi va sang. Truc tan so CWT la thang log 50-5400 Hz
(hang 0 = 5400 Hz o tren cung, dung nhu anh CNN thay).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

import suy_luan as SL

CHU = "#8DA1B0"           # chu / truc, doc duoc tren nen toi lan sang
LUOI = "rgba(141,161,176,0.16)"
VET = "#4FB8C9"           # vet tin hieu (mau nhan)
VET_PHU = "rgba(141,161,176,0.55)"
MAU_LOP = ("#3DBA87", "#EE8748", "#AE8AF0", "#E2BF48")     # binh thuong, vong ngoai, vong trong, bi
FONT = "IBM Plex Sans, Segoe UI, Helvetica Neue, Arial, sans-serif"


def _nen(fig: go.Figure, cao: int, tieu_de: str | None = None) -> go.Figure:
    fig.update_layout(
        height=cao, margin=dict(l=56, r=16, t=36 if tieu_de else 12, b=44),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=CHU), hovermode="x unified",
        hoverlabel=dict(font=dict(family=FONT, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        title=dict(text=tieu_de, x=0, xanchor="left", font=dict(size=13, color=CHU)) if tieu_de else None,
        transition=dict(duration=350, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor=LUOI, zeroline=False, linecolor=LUOI, ticks="outside", tickcolor=LUOI)
    fig.update_yaxes(gridcolor=LUOI, zeroline=False, linecolor=LUOI, ticks="outside", tickcolor=LUOI)
    return fig


def trong(chu: str = "Chưa có dữ liệu", cao: int = 260) -> go.Figure:
    fig = _nen(go.Figure(), cao)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=chu, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
                       font=dict(size=13, color=CHU))
    return fig


def lien_mach(w: np.ndarray) -> np.ndarray:
    """[22,2048] cua so chong 50 % -> tin hieu lien tuc (2048 + 21*1024 mau)."""
    w = np.asarray(w, np.float64)
    return np.r_[w[0], *[w[k, SL.HOP:] for k in range(1, len(w))]]


def dang_song(tho: np.ndarray, nhieu: np.ndarray | None, chon: int) -> go.Figure:
    """Tin hieu goc (va sau tron nhieu) cua ca ban ghi ~1,96 s; to sang cua so dang xem."""
    x0 = lien_mach(tho)
    t = np.arange(x0.size) / SL.FS
    fig = go.Figure()
    if nhieu is not None:
        fig.add_trace(go.Scattergl(x=t, y=lien_mach(nhieu), name="Sau khi trộn nhiễu", mode="lines",
                                   line=dict(color=VET_PHU, width=0.8), hovertemplate="%{y:.3f}"))
    fig.add_trace(go.Scattergl(x=t, y=x0, name="Tín hiệu gốc", mode="lines", line=dict(color=VET, width=0.9),
                               hovertemplate="%{y:.3f}"))
    a = chon * SL.HOP / SL.FS
    fig.add_vrect(x0=a, x1=a + SL.WIN / SL.FS, fillcolor=VET, opacity=0.10, line_width=0,
                  annotation_text=f"cửa sổ {chon + 1}", annotation_position="top left",
                  annotation_font=dict(size=11, color=CHU))
    _nen(fig, 260)
    fig.update_xaxes(title_text="Thời gian (s)", range=[0, t[-1]])
    fig.update_yaxes(title_text="Biên độ (đơn vị gốc của tệp)")
    return fig


def _truc_cwt(fig: go.Figure, n: int = 224) -> None:
    fmin, fmax = 50.0, 5400.0
    moc = [5000, 2000, 1000, 500, 200, 100, 50]
    hang = [(np.log(fmax) - np.log(f)) / (np.log(fmax) - np.log(fmin)) * (n - 1) for f in moc]
    ms = SL.WIN / SL.FS * 1000
    cot_ms = [0, 40, 80, 120, 160]
    fig.update_yaxes(tickvals=hang, ticktext=[f"{f / 1000:g}k" if f >= 1000 else str(f) for f in moc],
                     title_text="Tần số (Hz, thang log)", showgrid=False)
    fig.update_xaxes(tickvals=[m / ms * (n - 1) for m in cot_ms], ticktext=[str(m) for m in cot_ms],
                     title_text="Thời gian trong cửa sổ (ms)", showgrid=False)


def anh_cwt(img: np.ndarray) -> go.Figure:
    """Anh CWT RGB uint8 [224,224,3] (dung anh CNN thay) voi truc tan so / thoi gian."""
    fig = go.Figure(go.Image(z=img, hovertemplate="hàng %{y}, cột %{x}<extra></extra>"))
    _nen(fig, 330)
    fig.update_layout(hovermode="closest", margin=dict(l=64, r=12, t=12, b=48))
    _truc_cwt(fig)
    return fig


def _xam_tu_jet(img: np.ndarray) -> np.ndarray:
    """Dao bang mau jet cua cwt_core -> cuong do [0,1] (tim mau gan nhat trong 256 mau)."""
    import torch
    from cwt_core import _jet_lut
    lut = _jet_lut(torch.device("cpu")).cpu().numpy().astype(np.float32)                    # [256,3] trong [0,1]
    px = img.reshape(-1, 3).astype(np.float32) / 255.0
    d = (px ** 2).sum(1, keepdims=True) - 2 * px @ lut.T + (lut ** 2).sum(1)[None]
    return (d.argmin(1) / 255.0).reshape(img.shape[:2]).astype(np.float32)


def chong_grad_cam(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Anh CWT (doi ve thang xam, lam toi) + ban do nhiet Grad-CAM (bang mau inferno, alpha theo cuong do)."""
    from matplotlib import colormaps
    xam = _xam_tu_jet(img)[..., None] * 0.55 + 0.08
    nhiet = colormaps["inferno"](cam)[..., :3]
    a = (np.clip(cam, 0, 1) ** 1.3 * 0.85)[..., None]
    out = xam * (1 - a) + nhiet * a
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def anh_grad_cam(img: np.ndarray, cam: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Image(z=chong_grad_cam(img, cam),
                             hovertemplate="hàng %{y}, cột %{x}<extra></extra>"))
    _nen(fig, 330)
    fig.update_layout(hovermode="closest", margin=dict(l=64, r=12, t=12, b=48))
    _truc_cwt(fig)
    return fig


def pho_bao(kq: dict) -> go.Figure:
    f, S, dai, vach = SL.pho_bao(kq["cua_so"], kq["rpm"], kq["orders"])
    y = S / (S.max() + 1e-30)
    fmax = float(min(f[-1], 650))
    fig = go.Figure(go.Scatter(x=f, y=y, mode="lines", name="Phổ bao", line=dict(color=VET, width=1.2),
                               fill="tozeroy", fillcolor="rgba(79,184,201,0.10)",
                               hovertemplate="%{x:.1f} Hz: %{y:.2f}<extra></extra>"))
    mau = {"BPFO": MAU_LOP[1], "BPFI": MAU_LOP[2], "2×BSF": MAU_LOP[3], "Tần": CHU}
    for ten, hz in vach.items():
        c = next(v for k, v in mau.items() if ten.startswith(k))
        hai = (1,) if ten.startswith("Tần") else (1, 2, 3)
        for h in hai:
            if h * hz < fmax:
                fig.add_vline(x=h * hz, line=dict(color=c, width=1.4 if h == 1 else 0.9, dash="solid" if h == 1 else "dot"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"{ten} {hz:.1f} Hz",
                                 line=dict(color=c, width=2)))
    _nen(fig, 300, f"Lọc dải {dai[0]:.0f}–{dai[1]:.0f} Hz (độ nhọn lớn nhất)")
    fig.update_xaxes(title_text="Tần số bao (Hz)", range=[0, fmax])
    fig.update_yaxes(title_text="Biên độ (chuẩn hoá)", range=[0, 1.05])
    fig.update_layout(hovermode="closest", legend=dict(y=-0.32, yanchor="top", x=0, xanchor="left"),
                      margin=dict(b=86))
    return fig
