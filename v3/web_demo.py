"""Bearing fault diagnosis demo (Streamlit, runs locally at http://localhost:8501).

    streamlit run web_demo.py          (needs: pip install streamlit plotly)
    python demo_core.py --selftest

All diagnosis logic and safety locks live in demo_core.py; plots in demo_view.py. The UI switches
between English and Vietnamese; strings are in texts.py.
"""
from __future__ import annotations

import html
import io
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch

import adapted_bank as ab
import demo_core as core
import demo_view as view
import rig_io
import rig_live
from demo_core import CLASSES, DemoError, pd_
from scipy.io import wavfile
from texts import LANG_NAMES, Msg, class_name, t

HERE = Path(__file__).resolve().parent
CFG_FILE = HERE / "demo_config.json"
RAW = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data"
DEFAULTS = {
    "models": str(HERE / "models_j2"),
    "cwru": RAW + r"\Source_CWRU",
    "mfpt": RAW + r"\raw_mfpt",
    "pu": RAW + r"\raw_pu",
    "hust": "",
    "ottawa": "",
    "noise": pd_.NOISE_ROOT,
    "rig_geometry": str(HERE / "rig_608.json"),
    "official": str(HERE / "official_results.json"),
    "adapted": str(HERE / "adapted_model.pt"),
    "rig_exports": "",
}
SNR_STEPS = [None, 10.0, 5.0, 0.0, -5.0, -10.0]
KIND_UNSEEN, KIND_OOF = "unseen", "oof"
PIPE = ["ui.pipe_signal", "ui.pipe_cwt", "ui.pipe_model", "ui.pipe_envelope", "ui.pipe_verdict"]

st.set_page_config(page_title="AIP491 bearing diagnosis", page_icon="⚙️", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
:root{--bg:#0b1220;--card:#111a2e;--card2:#0f1729;--line:#1f2a44;--ink:#e5e7eb;--muted:#94a3b8;--accent:#3b82f6;
--good:#22c55e;--fault:#f97316;--unsure:#eab308;}
html, body, [class*="css"]{font-family:Inter,"Segoe UI",system-ui,-apple-system,sans-serif;}
.block-container{padding-top:1.6rem;max-width:1280px;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1526 0%,#0a1020 100%);border-right:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:.6rem;margin-bottom:.6rem}
.brand .logo{width:38px;height:38px;border-radius:10px;background:linear-gradient(135deg,#3b82f6,#06b6d4);
 display:grid;place-items:center;font-weight:800;color:white;box-shadow:0 0 18px rgba(59,130,246,.45)}
.brand .t1{font-weight:700;font-size:1.02rem;color:var(--ink);line-height:1.1}
.brand .t2{font-size:.75rem;color:var(--muted)}
.status{display:flex;align-items:center;gap:.5rem;font-size:.85rem;color:var(--ink);margin:.4rem 0 .8rem}
.dot{width:10px;height:10px;border-radius:50%;background:var(--good);box-shadow:0 0 0 0 rgba(34,197,94,.7);
 animation:pulse 2s infinite}
.dot.off{background:#ef4444;animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,197,94,.6)}70%{box-shadow:0 0 0 9px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
.hero{display:flex;justify-content:space-between;align-items:center;gap:1rem;padding:1rem 1.2rem;border-radius:14px;
 background:radial-gradient(1200px 120px at 0% 0%,rgba(59,130,246,.18),transparent),var(--card);border:1px solid var(--line);
 animation:fadeUp .5s ease both}
.hero h1{font-size:1.45rem;margin:0;color:var(--ink);font-weight:700}
.hero p{margin:.2rem 0 0;color:var(--muted);font-size:.88rem}
.chips{display:flex;gap:.45rem;flex-wrap:wrap}
.chip{padding:.28rem .7rem;border-radius:999px;border:1px solid var(--line);background:var(--card2);font-size:.78rem;color:var(--ink);white-space:nowrap}
.chip b{color:#93c5fd}
.stepper{display:grid;grid-template-columns:repeat(4,1fr);gap:.6rem;margin:1rem 0 .4rem}
.step{padding:.6rem .8rem;border-radius:12px;border:1px solid var(--line);background:var(--card2);color:var(--muted);
 font-size:.86rem;display:flex;align-items:center;gap:.55rem;transition:all .35s ease}
.step .n{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:.78rem;
 border:1px solid var(--line);background:#0b1220}
.step.done{color:var(--ink)} .step.done .n{background:rgba(34,197,94,.18);border-color:var(--good);color:var(--good)}
.step.active{color:var(--ink);border-color:var(--accent);box-shadow:0 0 0 1px var(--accent),0 0 22px rgba(59,130,246,.25)}
.step.active .n{background:var(--accent);border-color:var(--accent);color:white}
.sec{font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:.2rem 0 .3rem;font-weight:600}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px!important;border-color:var(--line)!important;
 background:var(--card);animation:fadeUp .45s ease both}
.pipe{display:flex;align-items:center;gap:.35rem;flex-wrap:wrap;margin:.5rem 0}
.pipe .p{padding:.38rem .75rem;border-radius:10px;border:1px solid var(--line);font-size:.8rem;color:var(--muted);background:var(--card2);transition:all .3s}
.pipe .p.done{color:var(--ink);border-color:rgba(34,197,94,.6);background:rgba(34,197,94,.10)}
.pipe .p.active{color:white;border-color:var(--accent);background:rgba(59,130,246,.22);animation:glow 1.1s ease-in-out infinite alternate}
.pipe .arr{color:#475569;font-size:.8rem}
@keyframes glow{from{box-shadow:0 0 0 rgba(59,130,246,0)}to{box-shadow:0 0 16px rgba(59,130,246,.55)}}
.verdict{position:relative;overflow:hidden;border-radius:16px;padding:1.1rem 1.3rem;border:1px solid var(--vc);
 background:linear-gradient(135deg,color-mix(in srgb,var(--vc) 18%,transparent),transparent 60%),var(--card);
 animation:fadeUp .55s cubic-bezier(.2,.8,.2,1) both}
.verdict .lab{font-size:.75rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.verdict .big{font-size:1.7rem;font-weight:800;color:var(--vc);margin:.1rem 0 .35rem}
.verdict .why{color:var(--ink);font-size:.92rem}
.verdict .meta{color:var(--muted);font-size:.82rem;margin-top:.45rem}
.badge{display:inline-block;padding:.15rem .55rem;border-radius:999px;font-size:.75rem;font-weight:600;margin-left:.35rem}
.b-correct{background:rgba(34,197,94,.15);color:#4ade80}.b-wrong{background:rgba(239,68,68,.15);color:#f87171}
.b-uncertain{background:rgba(234,179,8,.15);color:#facc15}.b-unlabelled{background:rgba(148,163,184,.15);color:#cbd5e1}
.mode{display:inline-block;margin-top:.5rem;padding:.25rem .6rem;border-radius:8px;font-size:.78rem;
 background:rgba(59,130,246,.12);color:#93c5fd;border:1px solid rgba(59,130,246,.35)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.7rem;margin:.6rem 0 1rem}
.kpi{padding:.9rem 1rem;border-radius:14px;border:1px solid var(--line);background:var(--card);animation:fadeUp .5s ease both}
.kpi .v{font-size:1.55rem;font-weight:800;color:var(--ink)} .kpi .k{font-size:.8rem;color:var(--muted)}
.kpi .s{font-size:.75rem;color:#64748b;margin-top:.2rem}
.kpi:nth-child(2){animation-delay:.06s}.kpi:nth-child(3){animation-delay:.12s}.kpi:nth-child(4){animation-delay:.18s}
.tbl{width:100%;border-collapse:collapse;font-size:.86rem;margin-top:.4rem}
.tbl th,.tbl td{padding:.45rem .6rem;border-bottom:1px solid var(--line);text-align:left}
.tbl th{color:var(--muted);font-weight:600}
.lock{padding:1.2rem 1.3rem;border-radius:14px;border:1px dashed #475569;background:var(--card);color:var(--ink)}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#2563eb,#0891b2);border:0;font-weight:700;
 padding:.6rem 1.4rem;border-radius:10px;box-shadow:0 6px 20px rgba(37,99,235,.35);transition:transform .15s}
.stButton>button[kind="primary"]:hover{transform:translateY(-1px)}
</style>
"""
STILL = "<style>*,*::before,*::after{animation:none!important;transition:none!important}</style>"


def lang() -> str:
    return st.session_state.get("lang", "vi")


def tr(key: str, /, **kw) -> str:
    return t(key, lang(), **kw)


def loc(v):
    """Pick the current language from a {"en": .., "vi": ..} value; other values pass through."""
    return v.get(lang(), v.get("en")) if isinstance(v, dict) and "en" in v else v


def err_text(e: Exception) -> str:
    return e.text(lang()) if isinstance(e, DemoError) else str(e)


def h(s) -> str:
    return html.escape(str(s))


def html_table(rows: list) -> str:
    # plain HTML: st.dataframe needs pyarrow, which breaks with numpy < 2
    if not rows:
        return ""
    head = "".join(f"<th>{h(k)}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{h(v)}</td>" for v in r.values()) + "</tr>" for r in rows)
    return f"<table class='tbl'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def stepper(stage: int):
    names = [tr("ui.step_source"), tr("ui.step_config"), tr("ui.step_run"), tr("ui.step_result")]
    cells = "".join(
        f"<div class='step {'done' if i < stage else 'active' if i == stage else ''}'><span class='n'>"
        f"{'✓' if i < stage else i}</span>{n}</div>" for i, n in enumerate(names, 1))
    st.markdown(f"<div class='stepper'>{cells}</div>", unsafe_allow_html=True)


def pipe_html(done: int, active: int | None) -> str:
    parts = []
    for i, key in enumerate(PIPE):
        cls = "done" if i < done else ("active" if i == active else "")
        parts.append(f"<span class='p {cls}'>{'✓ ' if i < done else ''}{tr(key)}</span>")
    return "<div class='pipe'>" + "<span class='arr'>→</span>".join(parts) + "</div>"


def load_cfg() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, v)
    return cfg


def sidebar(cfg: dict) -> tuple[str, dict]:
    sb = st.sidebar
    sb.radio("Language", list(LANG_NAMES)[::-1], format_func=LANG_NAMES.get, key="lang", horizontal=True,
             label_visibility="collapsed")
    sb.markdown(f"<div class='brand'><div class='logo'>⚙</div><div><div class='t1'>{tr('ui.brand')}</div>"
                f"<div class='t2'>{tr('ui.brand_sub')}</div></div></div>", unsafe_allow_html=True)
    page = sb.radio("Page", ["file", "live", "official"], format_func=lambda p: tr(f"ui.page_{p}"),
                    label_visibility="collapsed")
    ok = Path(cfg["models"]).is_dir()
    sb.markdown(f"<div class='status'><span class='dot {'' if ok else 'off'}'></span>"
                f"{tr('ui.models_ready') if ok else tr('ui.models_missing')}</div>", unsafe_allow_html=True)
    still = sb.toggle(tr("ui.still"), value=False, help=tr("ui.still_help"))
    if still:
        st.markdown(STILL, unsafe_allow_html=True)
    with sb.expander(tr("ui.paths"), expanded=not ok):
        new = {k: st.text_input(tr(f"ui.path_{k}"), cfg[k], key=f"cfg_{k}")
               for k in ("models", "hust", "ottawa", "cwru", "mfpt", "pu", "noise", "rig_geometry", "official",
                         "adapted", "rig_exports")}
        if st.button(tr("ui.save_paths")):
            CFG_FILE.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
            st.cache_resource.clear()
            st.session_state.pop("results", None)
            st.success(tr("ui.saved"))
    sb.caption(tr("ui.fixed_note"))
    return page, new


@st.cache_resource(show_spinner=False)
def get_bank(root: str, device: str):
    return core.load_bank(root, device=device)


@st.cache_resource(show_spinner=False)
def get_adapted(root: str, path: str, device: str):
    return ab.load_adapted(get_bank(root, device), path)


@st.cache_resource(show_spinner=False)
def get_catalog(dirs_json: str):
    return core.scan_catalog(json.loads(dirs_json))


@st.cache_resource(show_spinner=False)
def get_noise_pool(root: str):
    return pd_.find_noise_pool(root) if root and Path(root).is_dir() else {}


def run_many(bank, sources, snr, pool, max_seg):
    """Diagnose one file at a time; the pipeline strip follows the real progress callback."""
    out = []
    box = st.empty()
    for i, src in enumerate(sources, 1):
        state = {"done": 0, "active": 0}

        def draw(note=""):
            box.markdown(f"<div class='sec'>{tr('ui.file_n', i=i, n=len(sources))}: {h(src.name)} {h(note)}</div>"
                         + pipe_html(state["done"], state["active"]), unsafe_allow_html=True)

        def prog(p, text):
            stage = 2 if p < 1 else 3
            state.update(done=stage, active=stage)
            draw(f"· {text}")

        draw()
        try:
            res = core.diagnose(bank, src, snr, pool, max_seg, progress=prog)
            x_clean = core.signal_12k(src, None, {})[0] if snr is not None else None
        except DemoError as e:
            st.error(f"{src.name}: {err_text(e)}")
            continue
        state.update(done=5, active=None)
        draw(f"· {tr('ui.done')}")
        out.append((res, x_clean))
    box.empty()
    return out


def snr_label(snr) -> str:
    return tr("ui.clean") if snr is None else f"SNR {snr:g} dB"


def verdict_card(res: core.Result):
    kind = view.verdict_kind(res.final)
    col = view.VERDICT_COLORS[kind]
    m = view.match_state(res)
    truth = class_name(res.source.label, lang()) if res.source.label else tr("ui.none")
    why = view.reason_for_display(res, lang())
    st.markdown(
        f"<div class='verdict' style='--vc:{col}'><div class='lab'>{tr('ui.verdict')}</div>"
        f"<div class='big'>{h(view.verdict_text(res.final, lang())).upper()}</div>"
        + (f"<div class='why'>{h(why)}</div>" if why else "") +
        f"<div class='meta'>{tr('ui.true_label')}: <b>{h(truth)}</b><span class='badge b-{m}'>{tr('ui.badge_' + m)}</span> · "
        f"{tr('ui.windows_segments', w=res.n_windows, s=len(res.combined_seg))} · {snr_label(res.snr)}</div>"
        f"<div class='mode'>{h(core.mode_text(res.source).text(lang()))}</div></div>", unsafe_allow_html=True)


def show_result(res: core.Result, x_clean, key: str):
    lg = lang()
    c1, c2 = st.columns([3, 1.1])
    with c1:
        verdict_card(res)
    with c2:
        st.plotly_chart(view.gauge(res.final_conf, res.final), width="stretch", key=f"g{key}",
                        config={"displayModeBar": False})
        st.caption(tr("ui.gauge_note"))
    for w in res.source.warnings:
        st.info(w.text(lg))
    t1, t2, t3, t4, t5 = st.tabs([tr("ui.tab_signal"), tr("ui.tab_cwt"), tr("ui.tab_model"), tr("ui.tab_time"),
                                  tr("ui.tab_envelope")])
    with t1:
        st.plotly_chart(view.fig_signal(res, lg), width="stretch", key=f"s{key}")
        if x_clean is not None and res.snr is not None:
            a, b = st.columns(2)
            a.caption(tr("ui.before_noise"))
            a.audio(view.audio_bytes(x_clean[: res.signal.size]), format="audio/wav")
            b.caption(tr("ui.after_noise"))
            b.audio(view.audio_bytes(res.signal), format="audio/wav")
        else:
            st.audio(view.audio_bytes(res.signal), format="audio/wav")
    with t2:
        imgs = view.scalogram_images(res)
        cols = st.columns(max(1, len(imgs)))
        for i, (c, im) in enumerate(zip(cols, imgs)):
            c.image(im, caption=tr("ui.cwt_caption", i=i + 1), width="stretch")
        st.caption(tr("ui.cwt_note"))
    with t3:
        st.plotly_chart(view.fig_probs(res, lg), width="stretch", key=f"p{key}")
        st.caption(tr("ui.model_note"))
    with t4:
        st.plotly_chart(view.fig_segments(res, lg), width="stretch", key=f"t{key}")
    with t5:
        st.plotly_chart(view.fig_envelope(res, lg), width="stretch", key=f"e{key}")
        st.markdown(html_table(view.envelope_rows(res, lg)), unsafe_allow_html=True)
        st.caption(tr("ui.envelope_note"))
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("⬇ result.json", json.dumps(res.to_json(lg), ensure_ascii=False, indent=2),
                       file_name=f"result_{res.source.name}.json", mime="application/json", key=f"dj{key}")
    d2.download_button("⬇ result.png", view.result_png(res, lg), file_name=f"result_{res.source.name}.png",
                       mime="image/png", key=f"dp{key}")


def summary(results):
    if len(results) < 2:
        return
    groups = {}
    for res, _ in results:
        mode = "OOF" if res.source.fold is not None else tr("ui.unseen_short")
        g = groups.setdefault(mode, {"correct": 0, "uncertain": 0, "wrong": 0, "unlabelled": 0})
        g[view.match_state(res)] += 1
    cells = ""
    for mode, g in groups.items():
        n = sum(g.values())
        cells += (f"<div class='kpi'><div class='k'>{mode} · {tr('ui.n_files', n=n)}</div>"
                  f"<div class='v'>{tr('ui.n_correct', k=g['correct'], n=n)}</div>"
                  f"<div class='s'>{tr('ui.n_uncertain_wrong', u=g['uncertain'], w=g['wrong'])}</div></div>")
    st.markdown(f"<div class='sec'>{tr('ui.run_summary')}</div><div class='kpis'>{cells}</div>", unsafe_allow_html=True)
    if len(groups) > 1:
        st.caption(tr("ui.no_pooling"))


def rig_warnings(src: core.Source, meta: dict, wav: bytes) -> None:
    """Protocol and loose-wire warnings for a rig recording (shown, never used to drop data)."""
    m = rig_io.normalize_meta(meta)
    src.warnings += [Msg(k, **kw) for k, kw in rig_io.rig_checks(m)]
    fs, x = wavfile.read(io.BytesIO(wav))
    dr = rig_io.dropout_stats(x if x.ndim == 1 else x[:, 0], fs)
    if dr and dr["n_bad"]:
        src.warnings.append(Msg("warn.rig_dropout", frac=dr["frac"], ms=dr["longest_ms"]))


def rig_source(wav: bytes, meta: dict, geometry: str, name: str) -> tuple[core.Source, dict]:
    """v3 JSON or rig web thong_tin.json -> Source through the unchanged demo_core.source_from_rig."""
    m = rig_io.normalize_meta(meta)
    src = core.source_from_rig(io.BytesIO(wav), {"fs": m["fs"], "rpm": m["rpm"], "label": m["label"]}, geometry,
                               name)
    rig_warnings(src, meta, wav)
    return src, m


def meta_caption(m: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:g}"
    return tr("ui.rig_meta", fs=f(m["fs"]), rpm=f(m["rpm"]), lo=f(m["rpm_min"]), hi=f(m["rpm_max"]),
              label=m["label"] or m["label_raw"] or "-", bearing=m["bearing"] or "-")


def page_file(cfg: dict):
    try:
        with st.spinner(tr("ui.loading_models")):
            bank = get_bank(cfg["models"], "cuda" if torch.cuda.is_available() else "cpu")
        bank_err = None
    except DemoError as e:
        bank, bank_err = None, err_text(e)
    chips = ("<div class='chips'>"
             + (f"<span class='chip'><b>{len(bank.runs)}</b> {tr('ui.j2_models')}</span>"
                f"<span class='chip'>OOF: <b>{tr('ui.on') if bank.cv_map else tr('ui.off')}</b></span>"
                f"<span class='chip'><b>{bank.device.upper()}</b></span>" if bank else
                f"<span class='chip'>{tr('ui.no_models')}</span>") + "</div>")
    st.markdown(f"<div class='hero'><div><h1>{tr('ui.file_title')}</h1><p>{tr('ui.file_sub')}</p></div>{chips}</div>",
                unsafe_allow_html=True)
    if bank is None:
        st.error(f"{tr('ui.load_failed')}\n\n{bank_err}")
        return
    results = st.session_state.get("results")
    stepper(4 if results else 2)
    pool = get_noise_pool(cfg["noise"])

    tab_ds, tab_rig = st.tabs([tr("ui.tab_dataset"), tr("ui.tab_rig")])
    with tab_ds:
        dirs = {k: cfg[k] for k in ("hust", "ottawa", "cwru", "mfpt", "pu") if cfg.get(k)}
        try:
            with st.spinner(tr("ui.scanning")):
                recs = get_catalog(json.dumps(dirs, sort_keys=True))
        except (SystemExit, Exception) as e:  # scan_dataset exits on a bad config
            st.error(f"{tr('ui.scan_error')}: {e}")
            recs = []
        unseen, oof, locked = core.split_catalog(recs, bank)
        left, right = st.columns(2, gap="medium")
        with left.container(border=True):
            st.markdown(f"<div class='sec'>① {tr('ui.step_source')}</div>", unsafe_allow_html=True)
            st.caption(tr("ui.catalog_counts", u=len(unseen), o=len(oof), l=len(locked)))
            kinds = st.multiselect(tr("ui.bearing_kind"), [KIND_UNSEEN, KIND_OOF], [KIND_UNSEEN],
                                   format_func=lambda k: tr(f"ui.kind_{k}"), help=tr("ui.help_kind"))
            ok = (unseen if KIND_UNSEEN in kinds else []) + (oof if KIND_OOF in kinds else [])
            dsets = sorted({r.dataset for r in ok})
            a, b = st.columns(2)
            ds = a.multiselect(tr("ui.datasets"), dsets, dsets, help=tr("ui.help_filter"))
            cl = b.multiselect(tr("ui.classes"), CLASSES, CLASSES, help=tr("ui.help_filter"))
            pool_recs = [r for r in ok if r.dataset in ds and r.label in cl]
            mode = st.radio(tr("ui.pick_mode"), ["random", "manual"], format_func=lambda m: tr(f"ui.pick_{m}"),
                            horizontal=True, help=tr("ui.help_mode"))
            tag = lambda r: "OOF" if r in oof else tr("ui.unseen_tag")
            if mode == "random":
                seed = st.number_input(tr("ui.pick_seed"), 0, 10_000, 42, help=tr("ui.help_seed"))
                picks = core.pick_random(pool_recs, int(seed))
                st.markdown(" ".join(f"<span class='chip'>{tag(r)} · {h(r.label)} · "
                                     f"{h(r.file_id)}</span>" for r in picks) or tr("ui.no_files"),
                            unsafe_allow_html=True)
            else:
                opts = {f"{tag(r)} · {r.dataset} · {r.label} · {r.file_id}": r for r in sorted(
                    pool_recs, key=lambda r: (r.dataset, r.label, r.file_id))}
                key = st.selectbox(tr("ui.file"), list(opts)) if opts else None
                picks = [opts[key]] if key else []
        with right.container(border=True):
            st.markdown(f"<div class='sec'>② {tr('ui.step_config')}</div>", unsafe_allow_html=True)
            snr = st.select_slider(tr("ui.add_noise"), SNR_STEPS, value=None, format_func=snr_label,
                                   help=tr("ui.help_snr"))
            if snr is not None and not pool:
                st.error(tr("ui.no_noise_dir"))
            max_seg = st.slider(tr("ui.max_segments"), 0, 60, 6, help=tr("ui.help_seg"))
            st.caption(tr("ui.seconds_per_file", s=max_seg * 0.94) if max_seg else tr("ui.whole_file"))
            st.caption(tr("ui.fixed_params"))
        st.markdown(f"<div class='sec'>③ {tr('ui.step_run')}</div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 4])
        go_btn = c1.button(tr("ui.run"), type="primary", disabled=not picks, width="stretch")
        if results and c2.button(tr("ui.clear")):
            st.session_state.pop("results", None)
            st.rerun()
        if go_btn:
            srcs = []
            for r in picks:
                try:
                    srcs.append(core.source_from_record(r, bank))
                except DemoError as e:
                    st.error(err_text(e))
            st.session_state.pop("adapted_info", None)
            st.session_state["results"] = run_many(bank, srcs, snr, pool, max_seg)
            st.rerun()
        if locked:
            with st.expander(tr("ui.locked_files", n=len(locked))):
                st.markdown(", ".join(f"`{g}`" for g in sorted({core.group_key(r) for r in locked})))

    with tab_rig:
        try:
            n, d, D = core.load_rig_geometry(cfg["rig_geometry"])
            st.caption(tr("ui.rig_geometry", n=n, d=d, D=D))
        except DemoError as e:
            st.markdown(f"<div class='lock'>🔒 <b>{tr('ui.rig_locked')}</b><br>{h(err_text(e))}</div>",
                        unsafe_allow_html=True)
        else:
            how = st.radio(tr("ui.rig_input"), ["folder", "upload"], horizontal=True,
                           format_func=lambda k: tr(f"ui.rig_in_{k}"))
            wav = meta = name = None
            if how == "upload":
                wav_f = st.file_uploader(tr("ui.rig_wav"), type=["wav"])
                meta_f = st.file_uploader(tr("ui.rig_json"), type=["json"])
                if wav_f and meta_f:
                    try:
                        wav, meta = wav_f.getvalue(), json.loads(meta_f.getvalue().decode("utf-8-sig"))
                    except ValueError as e:
                        st.error(str(e))
                        wav = meta = None
                    name = Path(wav_f.name).stem
                    if meta is not None and name.lower() == "piezo":       # rig web export: name it after its JSON
                        name = f"{meta.get('nhan') or 'x'}_{meta.get('ma_vong_bi') or 'x'}_" \
                               f"{str(meta.get('bat_dau', '')).replace(' ', '_').replace(':', '')}"
            else:
                root = st.text_input(tr("ui.rig_folder"), cfg.get("rig_exports", ""), help=tr("ui.rig_folder_help"))
                exps = rig_io.find_exports(Path(root)) if root and Path(root).is_dir() else []
                if root:
                    st.caption(tr("ui.rig_found", n=len(exps)) if exps else tr("ui.rig_none_found"))
                if exps:
                    pick = st.selectbox(tr("ui.rig_pick"), exps, format_func=lambda p: p.name)
                    try:
                        wav_p, meta = rig_io.read_export(pick)
                        wav, name = wav_p.read_bytes(), pick.name
                    except (ValueError, OSError) as e:
                        st.error(str(e))
            if meta is not None:
                st.caption(meta_caption(rig_io.normalize_meta(meta)))
            use_ad = st.toggle(tr("ui.adapted_toggle"), value=False, help=tr("ui.adapted_help"))
            if wav and meta is not None and st.button(tr("ui.rig_run"), type="primary"):
                try:
                    src, m = rig_source(wav, meta, cfg["rig_geometry"], name)
                    run_bank = bank
                    st.session_state.pop("adapted_info", None)
                    if use_ad:
                        run_bank = get_adapted(cfg["models"], cfg["adapted"], bank.device)
                        ab.check_source(run_bank, src, m["bearing"] if m["source"] == "web_giam_sat" else None)
                        st.session_state["adapted_info"] = run_bank.adapted
                    st.session_state["results"] = run_many(run_bank, [src], snr, pool, max_seg)
                    st.rerun()
                except (DemoError, ValueError) as e:
                    st.error(err_text(e))

    results = st.session_state.get("results")
    if results:
        st.markdown(f"<div class='sec'>④ {tr('ui.step_result')}</div>", unsafe_allow_html=True)
        ad = st.session_state.get("adapted_info")
        if ad:
            st.warning(tr("ui.adapted_banner", method=ad["method_name"], seen=" ".join(ad["adapt_bearings"]),
                          a=ad["delta_macro_f1"]["A"], b=ad["delta_macro_f1"]["B"]))
        summary(results)
        for i, (res, x_clean) in enumerate(results):
            title = (f"{res.source.name} · {res.source.dataset} · {tr('ui.label')} {res.source.label or '-'} → "
                     f"{view.verdict_text(res.final, lang())}")
            with st.expander(title, expanded=(i == 0)):
                show_result(res, x_clean, f"{i}")


def rpm_state(rpm: float) -> str:
    lo, hi = rig_io.RPM_BAND[0] * (1 - rig_io.RPM_DRIFT_MAX), rig_io.RPM_BAND[1] * (1 + rig_io.RPM_DRIFT_MAX)
    return "stopped" if rpm <= 0 else "low" if rpm < lo else "high" if rpm > hi else "in_band"


@st.fragment(run_every=1.0)
def live_panel():
    """Redrawn every second without rerunning the page: status, rpm, waveforms."""
    import plotly.graph_objects as go
    rig = rig_live.active()
    if rig is None:
        return
    if rig.error:
        st.error(tr("ui.live_error", e=rig.error))
    rx = rig.rx
    rpm, stt = rx.rpm_now(), rx.status()
    state = rpm_state(rpm)
    col = {"in_band": view.VERDICT_COLORS["normal"], "stopped": view.MUTED}.get(state, view.VERDICT_COLORS["fault"])
    p, l = stt["packets"], stt["lost"]
    st.markdown(
        f"<div class='kpis'><div class='kpi'><div class='k'>{tr('ui.live_rpm')}</div>"
        f"<div class='v' style='color:{col}'>{rpm:,} rpm</div><div class='s'>{tr('ui.live_' + state)} · "
        f"{rig_io.RPM_BAND[0]:g}-{rig_io.RPM_BAND[1]:g} ±1%</div></div>"
        f"<div class='kpi'><div class='k'>{tr('ui.live_need', s=min(stt['spin_s'], rig_live.CLIP_S))}</div>"
        f"<div class='v'>{stt['piezo_s']:.0f} s</div><div class='s'>"
        f"{tr('ui.live_packets', p=p[1], m=p[2], r=p[3], lp=l[1], lm=l[2], lr=l[3], pct=stt['lost_frac'])}</div></div></div>",
        unsafe_allow_html=True)
    v, mic = rx.view(0.25)
    c1, c2 = st.columns([1.6, 1])
    with c1:
        fig = go.Figure(go.Scatter(x=np.arange(v.size) / rx.fs_piezo * 1000, y=v, mode="lines",
                                   line=dict(width=1, color="#ef4444")))
        view._layout(fig, tr("ui.live_wave"), 240)
        fig.update_yaxes(range=[0, rig_io.VREF])
        fig.update_layout(transition=dict(duration=0))
        st.plotly_chart(fig, width="stretch", key="live_wave", config={"displayModeBar": False})
        fig = go.Figure(go.Scatter(x=np.arange(mic.size) / rx.fs_mic * 1000, y=mic, mode="lines",
                                   line=dict(width=1, color="#3b82f6")))
        view._layout(fig, tr("ui.live_mic"), 200)
        fig.update_layout(transition=dict(duration=0))
        st.plotly_chart(fig, width="stretch", key="live_mic", config={"displayModeBar": False})
    with c2:
        ts, rs = rx.rpm_series(60.0)
        fig = go.Figure(go.Scatter(x=ts, y=rs, mode="lines", line=dict(width=2, color="#22d3ee")))
        lo, hi = rig_io.RPM_BAND
        fig.add_hrect(y0=lo * (1 - rig_io.RPM_DRIFT_MAX), y1=hi * (1 + rig_io.RPM_DRIFT_MAX),
                      fillcolor="rgba(34,197,94,.12)", line_width=0)
        view._layout(fig, tr("ui.live_rpm_plot"), 456)
        fig.update_layout(transition=dict(duration=0))
        fig.update_xaxes(range=[-60, 0])
        st.plotly_chart(fig, width="stretch", key="live_rpm", config={"displayModeBar": False})


def page_live(cfg: dict):
    rig = rig_live.active()
    chip = (tr("ui.live_sim_on", fault=rig.ser.fault) if rig and rig.sim else
            tr("ui.live_on", port=rig.port) if rig else tr("ui.live_off"))
    st.markdown(f"<div class='hero'><div><h1>{tr('ui.live_title')}</h1><p>{tr('ui.live_sub')}</p></div>"
                f"<div class='chips'><span class='chip'>{'🟢' if rig else '⚪'} {h(chip)}</span></div></div>",
                unsafe_allow_html=True)
    try:
        core.load_rig_geometry(cfg["rig_geometry"])
    except DemoError as e:
        st.markdown(f"<div class='lock' style='margin-top:1rem'>🔒 <b>{tr('ui.rig_locked')}</b><br>{h(err_text(e))}"
                    f"</div>", unsafe_allow_html=True)
        return
    with st.container(border=True):
        a, b, c = st.columns([1.2, 1.6, 1])
        ports = rig_live.list_ports()
        opts = ["sim"] + [d for d, _ in ports]
        desc = dict(ports)
        src = a.selectbox(tr("ui.live_source"), opts, disabled=rig is not None,
                          format_func=lambda d: tr("ui.live_sim") if d == "sim" else f"{d} · {desc.get(d, '')}")
        fault = b.selectbox(tr("ui.live_sim_fault"), list(rig_live.SIM_ORDERS), index=1,
                            format_func=lambda k: class_name(k, lang()), disabled=src != "sim" or rig is not None)
        if rig is None:
            if c.button(tr("ui.live_connect"), type="primary", width="stretch"):
                try:
                    rig_live.open_rig(None if src == "sim" else src, sim_fault=fault)
                except Exception as e:         # port busy, pyserial missing
                    st.error(f"{e}\n\n{tr('ui.live_close_other')}")
                else:
                    st.rerun()
            if not ports:
                try:
                    import serial  # noqa: F401
                    st.caption(tr("ui.live_no_ports"))
                except ImportError:
                    st.caption(tr("ui.live_no_pyserial"))
            st.caption(tr("ui.live_close_other"))
        elif c.button(tr("ui.live_disconnect"), width="stretch"):
            rig_live.close_rig()
            st.session_state.pop("live_results", None)
            st.rerun()
    if rig is None:
        return
    live_panel()

    try:
        with st.spinner(tr("ui.loading_models")):
            bank = get_bank(cfg["models"], "cuda" if torch.cuda.is_available() else "cpu")
    except DemoError as e:
        st.error(f"{tr('ui.load_failed')}\n\n{err_text(e)}")
        return
    with st.container(border=True):
        a, b, c = st.columns([1.3, 1, 1])
        label = a.selectbox(tr("ui.live_label"), [None] + list(CLASSES),
                            format_func=lambda k: tr("ui.none") if k is None else class_name(k, lang()))
        fs = b.number_input(tr("ui.live_fs"), 19000.0, 21000.0, float(rig_live.FS_PIEZO), step=0.1,
                            help=tr("ui.live_fs_help"))
        go_btn = c.button(tr("ui.live_diag"), type="primary", width="stretch")
        st.caption(tr("ui.live_note"))
        if go_btn:
            clip = rig.rx.clip(rig_live.CLIP_S)
            if clip is None:
                st.warning(tr("ui.live_need", s=rig.rx.status()["spin_s"]))
            else:
                meta = rig_live.clip_meta(clip, label)
                meta["fs"] = fs
                wav = rig_live.wav_bytes(clip["x"], clip["fs"])
                name = f"live_{time.strftime('%Y%m%d_%H%M%S')}_{meta['rpm']:.0f}rpm"
                try:
                    src, _ = rig_source(wav, meta, cfg["rig_geometry"], name)
                    st.session_state["live_results"] = run_many(bank, [src], None, {}, 0)
                    st.session_state["live_clip"] = (name, wav, meta)
                except DemoError as e:
                    st.error(err_text(e))
    clip = st.session_state.get("live_clip")
    for i, (res, x_clean) in enumerate(st.session_state.get("live_results") or []):
        st.markdown(f"<div class='sec'>{h(tr('ui.live_clip', name=clip[0], rpm=clip[2]['rpm']))}</div>",
                    unsafe_allow_html=True)
        show_result(res, x_clean, f"live{i}")
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button(f"⬇ {clip[0]}_piezo.wav", clip[1], file_name=f"{clip[0]}_piezo.wav", mime="audio/wav")
        d2.download_button(f"⬇ {clip[0]}_piezo.json", json.dumps(clip[2], indent=2), file_name=f"{clip[0]}_piezo.json",
                           mime="application/json")


def page_official(cfg: dict):
    import plotly.graph_objects as go
    p = Path(cfg["official"])
    st.markdown(f"<div class='hero'><div><h1>{tr('ui.official_title')}</h1><p>{tr('ui.official_sub')}</p></div>"
                f"<div class='chips'><span class='chip'>{tr('ui.chip_main_models')}</span><span class='chip'>"
                f"{tr('ui.chip_hust_once')}</span></div></div>", unsafe_allow_html=True)
    if not p.is_file():
        st.error(tr("ui.not_found", path=p))
        return
    k = json.loads(p.read_text(encoding="utf-8"))
    rows = k["main_table"]
    kp = [("ui.kpi_cv", "cv_oof_55_bearings", "ui.kpi_cv_sub"),
          ("ui.kpi_hust_f1", "hust_vote10_macro_f1", "ui.kpi_hust_sub"),
          ("ui.kpi_hust_acc", "hust_acc", "ui.kpi_hust_sub")]
    cells = "".join(f"<div class='kpi'><div class='k'>{tr(tk)}</div><div class='v'>{min(r[key] for r in rows):.3f}–"
                    f"{max(r[key] for r in rows):.3f}</div><div class='s'>{tr('ui.range_of_3', s=tr(sk))}</div></div>"
                    for tk, key, sk in kp)
    st.markdown(f"<div class='kpis'>{cells}</div>", unsafe_allow_html=True)
    st.caption(loc(k.get("recipe", "")) + " " + tr("ui.chance", v=k["chance_level"]))
    c1, c2 = st.columns([1.4, 1])
    with c1.container(border=True):
        metrics = [("CV OOF", "cv_oof_55_bearings"), ("HUST F1", "hust_vote10_macro_f1"), ("HUST acc", "hust_acc")]
        fig = go.Figure([go.Bar(name=r["model"], x=[m for m, _ in metrics], y=[r[c] for _, c in metrics],
                                text=[f"{r[c]:.3f}" for _, c in metrics], textposition="outside")
                         for r in rows])
        fig.add_hline(y=k["chance_level"], line_dash="dot", line_color=view.MUTED, annotation_text=tr("ui.chance_line"),
                      annotation_position="bottom left")
        view._layout(fig, tr("ui.fig_backbones"), 360)
        fig.update_layout(barmode="group", colorway=["#3b82f6", "#22d3ee", "#a78bfa"])
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, width="stretch")
    with c2.container(border=True):
        r = k["hust_recall_effnet"]
        fig = go.Figure(go.Bar(x=list(r), y=list(r.values()), marker_color=[view.CLASS_COLORS[c] for c in r],
                               text=[f"{v:.2f}" for v in r.values()], textposition="outside"))
        view._layout(fig, tr("ui.fig_recall"), 360)
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns([1.4, 1])
    with c3.container(border=True):
        cv = k["cv_per_fold_vote10"]
        fig = go.Figure(go.Heatmap(z=list(cv.values()), x=[f"fold {i}" for i in range(5)], y=list(cv),
                                   colorscale=[[0, "#1e293b"], [1, "#2563eb"]], zmin=0.5, zmax=1,
                                   textfont=dict(color="#f8fafc"), text=[[f"{v:.3f}" for v in vs] for vs in cv.values()],
                                   texttemplate="%{text}", showscale=False))
        view._layout(fig, tr("ui.fig_folds"), 260)
        st.plotly_chart(fig, width="stretch")
    with c4.container(border=True):
        o = k.get("ottawa_helps_transfer")
        if o:
            fig = go.Figure(go.Bar(x=[tr("ui.j0_bar"), tr("ui.j2_bar")], y=[o["J0_hust"], o["J2_hust"]],
                                   marker_color=["#475569", "#3b82f6"], text=[o["J0_hust"], o["J2_hust"]],
                                   textposition="outside"))
            view._layout(fig, tr("ui.fig_ottawa"), 260)
            fig.update_yaxes(range=[0, 0.7])
            st.plotly_chart(fig, width="stretch")
    with st.container(border=True):
        st.markdown(f"<div class='sec'>{tr('ui.limitations')}</div>", unsafe_allow_html=True)
        for g in loc(k.get("limitations", [])):
            st.markdown(f"- {g}")


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    page, cfg = sidebar(load_cfg())
    {"file": page_file, "live": page_live, "official": page_official}[page](cfg)


main()
