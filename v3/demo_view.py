"""Plots and exports shared by web_demo.py (Streamlit) and export_web_results.py (Vercel data).

Only reads the output of demo_core.diagnose(); nothing here changes a verdict.
"""
from __future__ import annotations

import io
from typing import List

import numpy as np

import demo_core as core
from demo_core import BACKBONE_NAMES, CLASSES, UNCERTAIN, pd_
from texts import LANGS, class_name, t

# Same palette in Streamlit, the PNG export and the Vercel page
CLASS_COLORS = {"normal": "#22c55e", "outer": "#3b82f6", "inner": "#f59e0b", "ball": "#a855f7"}
VERDICT_COLORS = {"normal": "#22c55e", "fault": "#f97316", "uncertain": "#eab308"}
BG, CARD, GRID, INK, MUTED = "#0b1220", "#111a2e", "#22304d", "#e5e7eb", "#94a3b8"

NO_EVIDENCE = ("reason.no_evidence", "reason.normal_no_evidence")


def verdict_kind(final: str) -> str:
    return "uncertain" if final == UNCERTAIN else ("normal" if final == "normal" else "fault")


def verdict_text(final: str, lang: str = "en") -> str:
    return class_name(final, lang)


def reason_for_display(res: core.Result, lang: str = "en") -> str:
    """Reason line under the verdict. Hidden when the envelope gives no evidence (details stay in the
    envelope tab and in the JSON)."""
    return "" if res.final_reason.key in NO_EVIDENCE else res.final_reason.text(lang)


def match_state(res: core.Result) -> str:
    """correct | wrong | uncertain | unlabelled."""
    if res.final == UNCERTAIN:
        return "uncertain"
    if not res.source.label:
        return "unlabelled"
    return "correct" if res.final == res.source.label else "wrong"


def _layout(fig, title: str = "", h: int = 300):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=48, r=16, t=78 if title else 40, b=40),
                      title=dict(text=title, y=0.97, yanchor="top", font=dict(size=13, color=MUTED)), font=dict(color=INK, size=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
                      transition=dict(duration=400, easing="cubic-in-out"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def gauge(conf: float, final: str):
    import plotly.graph_objects as go
    col = VERDICT_COLORS[verdict_kind(final)]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=conf * 100, number=dict(suffix="%", font=dict(size=30, color=INK)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED, tickfont=dict(size=10)), bar=dict(color=col, thickness=0.3),
                   bgcolor="rgba(255,255,255,0.04)", borderwidth=0,
                   steps=[dict(range=[0, core.CONF_THR * 100], color="rgba(234,179,8,0.12)")],
                   threshold=dict(line=dict(color=MUTED, width=2), thickness=0.8, value=core.CONF_THR * 100))))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=200, margin=dict(l=34, r=34, t=16, b=0))
    return fig


def fig_signal(res: core.Result, lang: str = "en", seconds: float = 1.0):
    import plotly.graph_objects as go
    n = min(res.signal.size, int(seconds * pd_.TARGET_FS))
    tt = np.arange(n) / pd_.TARGET_FS
    fig = go.Figure(go.Scattergl(x=tt, y=res.signal[:n], mode="lines", line=dict(width=1, color="#60a5fa")))
    lbl = t("view.clean", lang) if res.snr is None else t("view.snr_noise", lang, snr=res.snr, noise=res.noise)
    _layout(fig, t("view.signal_title", lang, label=lbl, sec=n / pd_.TARGET_FS), 260)
    fig.update_xaxes(title=t("view.time_s", lang))
    return fig


def fig_probs(res: core.Result, lang: str = "en"):
    import plotly.graph_objects as go
    names = [b for b in res.file_probs if b != "combined"] + ["combined"]
    xs = [BACKBONE_NAMES.get(n, t("view.all_models", lang)) for n in names]
    fig = go.Figure([go.Bar(name=c, x=xs, y=[float(res.file_probs[n][j]) for n in names], marker_color=CLASS_COLORS[c],
                            hovertemplate="%{x}<br>" + c + ": %{y:.2f}<extra></extra>") for j, c in enumerate(CLASSES)])
    fig.add_hline(y=core.CONF_THR, line_dash="dot", line_color=MUTED, annotation_text=t("view.threshold", lang),
                  annotation_font_color=MUTED)
    _layout(fig, t("view.probs_title", lang), 300)
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(range=[0, 1])
    return fig


def fig_segments(res: core.Result, lang: str = "en"):
    import plotly.graph_objects as go
    seg = res.combined_seg
    xs = [f"{(i + 1) * 0.94:.1f}s" for i in range(len(seg))]
    seg_word = t("view.segment", lang)
    fig = go.Figure([go.Bar(name=c, x=xs, y=seg[:, j], marker_color=CLASS_COLORS[c],
                            hovertemplate=seg_word + " %{x}<br>" + c + ": %{y:.2f}<extra></extra>")
                     for j, c in enumerate(CLASSES)])
    _layout(fig, t("view.segments_title", lang, vote=core.VOTE), 280)
    fig.update_layout(barmode="stack", bargap=0.15)
    fig.update_yaxes(range=[0, 1])
    return fig


def envelope_points(res: core.Result, max_points: int = 900):
    ev = res.envelope
    fmax = min(4.2 * max(ev["freqs_hz"][k] for k in ("outer", "inner", "ball")), 1500.0)
    f, s = ev["spec_f"], ev["spec"]
    m = f <= fmax
    f, db = f[m], 20 * np.log10(s[m] + 1e-20)
    if f.size > max_points:
        # keep the max of each bin so fault peaks survive the downsampling
        edges = np.linspace(0, f.size, max_points + 1).astype(int)
        keep = [a + int(np.argmax(db[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a]
        f, db = f[keep], db[keep]
    return f, db


def fig_envelope(res: core.Result, lang: str = "en"):
    import plotly.graph_objects as go
    ev = res.envelope
    f, db = envelope_points(res)
    fig = go.Figure(go.Scatter(x=f, y=db, mode="lines", line=dict(width=1, color="#cbd5e1"),
                               name=t("view.envelope", lang), hovertemplate="%{x:.1f} Hz<br>%{y:.1f} dB<extra></extra>"))
    masked = ev.get("masked", {})
    for fault in ("outer", "inner", "ball"):
        for k in range(1, core.ENV_HARMONICS + 1):
            dash = "dot" if k in masked.get(fault, []) else "dash"
            fig.add_vline(x=k * ev["freqs_hz"][fault], line_dash=dash, line_width=1, line_color=CLASS_COLORS[fault],
                          opacity=0.45 if dash == "dot" else 0.9)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=fault,
                                 line=dict(color=CLASS_COLORS[fault], dash="dash")))
    _layout(fig, t("view.envelope_title", lang, lo=core.ENV_BAND_HZ[0], hi=core.ENV_BAND_HZ[1],
                   fr=ev["freqs_hz"]["fr"]), 320)
    fig.update_xaxes(title="Hz")
    fig.update_yaxes(title="dB")
    return fig


def envelope_rows(res: core.Result, lang: str = "en") -> List[dict]:
    ev, rows = res.envelope, []
    cols = [t(f"view.env_col{i}", lang) for i in range(5)]
    for k in ("outer", "inner", "ball"):
        s = ev["scores_db"][k]
        rows.append({cols[0]: k, cols[1]: round(ev["freqs_hz"][k], 1),
                     cols[2]: t("view.shaft_overlap", lang) if k in ev.get("ambiguous", []) else
                     ("-" if not np.isfinite(s) else round(s, 1)),
                     cols[3]: ", ".join(map(str, ev.get("masked", {}).get(k, []))) or "-",
                     cols[4]: t("view.yes", lang) if k in ev["detected"] else t("view.no", lang)})
    return rows


def scalogram_images(res: core.Result) -> List[np.ndarray]:
    return [np.asarray(pd_.scalogram_to_image(s)) for s in res.scalograms]


def result_png(res: core.Result, lang: str = "en") -> bytes:
    """Six-panel summary figure (matplotlib) for download."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8})
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1])
    k = verdict_kind(res.final)
    why = reason_for_display(res, lang)
    fig.suptitle(t("view.png_title", lang, name=res.source.name, label=res.source.label or "-",
                   verdict=verdict_text(res.final, lang), conf=res.final_conf) + (f" · {why}" if why else ""),
                 fontsize=9, color=VERDICT_COLORS[k] if k != "normal" else "#15803d")
    ax = fig.add_subplot(gs[0, :2])
    n = min(res.signal.size, pd_.TARGET_FS)
    ax.plot(np.arange(n) / pd_.TARGET_FS, res.signal[:n], lw=0.4, color="#334155")
    ax.set_title(t("view.png_signal", lang))
    imgs = scalogram_images(res)
    ax = fig.add_subplot(gs[0, 2])
    if imgs:
        ax.imshow(imgs[0], aspect="auto")
    ax.set_axis_off()
    ax.set_title(t("view.png_cwt", lang))
    ax = fig.add_subplot(gs[1, :2])
    names = [b for b in res.file_probs if b != "combined"] + ["combined"]
    w = 0.8 / len(CLASSES)
    for j, c in enumerate(CLASSES):
        ax.bar(np.arange(len(names)) + (j - 1.5) * w, [res.file_probs[nm][j] for nm in names], w, label=c,
               color=CLASS_COLORS[c])
    ax.set_xticks(range(len(names)), [BACKBONE_NAMES.get(nm, t("view.combined", lang)) for nm in names])
    ax.set_ylim(0, 1)
    ax.axhline(core.CONF_THR, ls=":", color="grey")
    ax.legend(ncol=4, fontsize=7)
    ax.set_title(t("view.png_probs", lang))
    ax = fig.add_subplot(gs[1, 2])
    seg, bottom = res.combined_seg, np.zeros(len(res.combined_seg))
    for j, c in enumerate(CLASSES):
        ax.bar(np.arange(1, len(seg) + 1), seg[:, j], bottom=bottom, color=CLASS_COLORS[c])
        bottom += seg[:, j]
    ax.set_title(t("view.png_segments", lang))
    ax = fig.add_subplot(gs[2, :])
    f, db = envelope_points(res)
    ax.plot(f, db, lw=0.5, color="#334155")
    for fault in ("outer", "inner", "ball"):
        for kk in range(1, core.ENV_HARMONICS + 1):
            ax.axvline(kk * res.envelope["freqs_hz"][fault], color=CLASS_COLORS[fault], lw=0.8,
                       ls=":" if kk in res.envelope.get("masked", {}).get(fault, []) else "--")
    ax.set_title(t("view.png_envelope", lang))
    ax.set_xlabel("Hz")
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130)
    plt.close(fig)
    return b.getvalue()


def audio_bytes(x: np.ndarray, fs: int = pd_.TARGET_FS) -> bytes:
    from scipy.io import wavfile
    y = x / (np.abs(x).max() + 1e-12) * 0.9
    b = io.BytesIO()
    wavfile.write(b, fs, (y * 32767).astype(np.int16))
    return b.getvalue()


def web_payload(res: core.Result, signal_seconds: float = 0.25, signal_points: int = 1500) -> dict:
    """Compact JSON for the Vercel page (no full raw signal). Text fields carry both languages."""
    d = res.to_json()
    n = min(res.signal.size, int(signal_seconds * pd_.TARGET_FS))
    step = max(1, n // signal_points)
    f, db = envelope_points(res, 700)
    d.update({
        "mode": {lg: core.mode_text(res.source).text(lg) for lg in LANGS},
        "reason": {lg: res.final_reason.text(lg) for lg in LANGS},
        "reason_shown": {lg: reason_for_display(res, lg) for lg in LANGS},
        "warnings": [{lg: w.text(lg) for lg in LANGS} for w in res.source.warnings],
        "match": match_state(res),
        "verdict_kind": verdict_kind(res.final),
        "signal": {"fs": pd_.TARGET_FS / step, "y": [round(float(v), 4) for v in res.signal[:n:step]]},
        "envelope": {"f": [round(float(v), 2) for v in f], "db": [round(float(v), 2) for v in db],
                     "masked": res.envelope.get("masked", {}), "ambiguous": res.envelope.get("ambiguous", []),
                     "detected": res.envelope["detected"]},
        "segment_probs": [[round(float(v), 4) for v in p] for p in res.combined_seg],
        "combined_probs": [round(float(v), 4) for v in res.file_probs["combined"]],
    })
    return d
