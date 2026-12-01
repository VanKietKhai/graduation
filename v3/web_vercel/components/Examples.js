"use client";
// Precomputed examples: one tab per run (seed/SNR fixed in advance), one card per file, click for details.
import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { CLASSES, CLASS_COLORS, EnvelopeChart, GroupedBars, Legend, Ring, SignalLine, StackedBars } from "./Charts";
import { T, className, pick, useLang } from "./i18n";

const VCOL = { normal: "#22c55e", fault: "#f97316", uncertain: "#eab308" };

function Summary({ run }) {
  const lang = useLang(), t = T[lang];
  const s = run.totals || {}, n = run.files.length;
  return (
    <div className="kpis" style={{ marginTop: 6 }}>
      <div className="kpi"><div className="k">{run.kind.map((x) => pick(x, lang)).join(", ")} · {n} file</div>
        <div className="v">{t.nCorrect(s.correct || 0, n)}</div>
        <div className="s">{t.nOther(s.uncertain || 0, s.wrong || 0)}</div></div>
      <div className="kpi"><div className="k">{t.fixedCfg}</div>
        <div className="v" style={{ fontSize: 20 }}>{run.seed != null ? `seed ${run.seed}` : t.fixedList}</div>
        <div className="s">{run.snr_db == null ? t.clean : `SNR ${run.snr_db} dB`} · {t.maxSeg(run.max_segments)} · {run.datasets.join(", ")}</div></div>
    </div>
  );
}

function Detail({ d }) {
  const lang = useLang(), t = T[lang];
  const [tab, setTab] = useState("model");
  const col = VCOL[d.verdict_kind];
  const names = Object.keys(d.per_backbone);
  const why = pick(d.reason_shown, lang);
  return (
    <motion.div className="card" style={{ marginTop: 14 }} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 8 }} transition={{ duration: 0.4 }}>
      <div className="dgrid">
        <div className="verdict" style={{ "--vc": col }}>
          <div className="lab">{t.verdict} · {d.file}</div>
          <div className="big">{className(d.verdict, lang).toUpperCase()}</div>
          {why && <div>{why}</div>}
          <div className="note">{t.trueLabel}: <b style={{ color: "#e6ebf3" }}>{d.true_label ? className(d.true_label, lang) : t.none}</b>{" "}
            <span className={`pill p-${d.match}`}>{t.match[d.match]}</span> · {t.winSeg(d.n_windows, d.n_segments)} ·{" "}
            {d.snr_db == null ? t.clean : `SNR ${d.snr_db} dB (${d.noise})`}</div>
          <div style={{ marginTop: 8 }}><span className="mode">{pick(d.mode, lang)}</span></div>
        </div>
        <div style={{ textAlign: "center" }}>
          <Ring value={d.confidence} color={col} label={t.ringLabel} />
          <div className="note">{t.ringNote}</div>
        </div>
      </div>
      <div className="tabs">
        {Object.entries(t.tabs).map(([key, label]) => (
          <button key={key} className={`tab ${tab === key ? "on" : ""}`} onClick={() => setTab(key)}>{label}</button>
        ))}
      </div>
      <AnimatePresence mode="wait">
        <motion.div key={tab} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
          {tab === "model" && (
            <>
              <Legend items={CLASSES.map((c) => [c, CLASS_COLORS[c]])} />
              <GroupedBars series={CLASSES.map((c) => ({ name: c, color: CLASS_COLORS[c] }))}
                groups={[...names.map((n) => ({ label: n, values: d.per_backbone[n].probs })),
                  { label: t.combined, values: d.combined_probs }]} refLine={0.5} refLabel={t.thr} />
              <div className="note">{t.modelNote}</div>
            </>
          )}
          {tab === "time" && (
            <>
              <Legend items={CLASSES.map((c) => [c, CLASS_COLORS[c]])} />
              <StackedBars rows={d.segment_probs} />
              <div className="note">{t.timeNote}</div>
            </>
          )}
          {tab === "env" && (
            <>
              <Legend items={[["outer (BPFO)", CLASS_COLORS.outer], ["inner (BPFI)", CLASS_COLORS.inner], ["ball (2×BSF)", CLASS_COLORS.ball]]} />
              <EnvelopeChart f={d.envelope.f} db={d.envelope.db} freqs={d.fault_freqs_hz} masked={d.envelope.masked} />
              <table className="t" style={{ marginTop: 8 }}>
                <thead><tr>{t.envCols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                <tbody>
                  {["outer", "inner", "ball"].map((f) => (
                    <tr key={f}><td>{f}</td><td>{d.fault_freqs_hz[f]}</td>
                      <td>{d.envelope.ambiguous.includes(f) ? t.shaftOverlap : d.envelope_db[f] ?? "-"}</td>
                      <td>{(d.envelope.masked[f] || []).join(", ") || "-"}</td></tr>
                  ))}
                </tbody>
              </table>
              <div className="note">{t.envNote(d.fault_freqs_hz.fr)}</div>
            </>
          )}
          {tab === "sig" && (
            <>
              <SignalLine y={d.signal.y} fs={d.signal.fs} />
              <div className="note">{t.sigNote}</div>
            </>
          )}
          {tab === "cwt" && (
            <>
              <div className="cwt">{d.cwt_images.map((src, i) => <img key={src} src={`/data/${src}`} alt={t.cwtAlt(i + 1)} />)}</div>
              <div className="note">{t.cwtNote}</div>
            </>
          )}
        </motion.div>
      </AnimatePresence>
    </motion.div>
  );
}

export default function Examples({ index, details }) {
  const lang = useLang(), t = T[lang];
  const runs = index.runs || [];
  const [ri, setRi] = useState(0);
  const [sel, setSel] = useState(null);
  if (!runs.length) return <p className="lead">{t.noData} <code>python export_web_results.py</code> {t.noDataB}</p>;
  const run = runs[ri];
  return (
    <>
      <div className="tabs">
        {runs.map((r, i) => (
          <button key={r.name} className={`tab ${i === ri ? "on" : ""}`} onClick={() => { setRi(i); setSel(null); }}>
            {pick(r.description, lang) || r.name}</button>
        ))}
      </div>
      <Summary run={run} />
      <div className="files">
        {run.files.map((f, i) => (
          <motion.button key={f.id} className={`fcard ${sel === f.id ? "sel" : ""}`} onClick={() => setSel(sel === f.id ? null : f.id)}
            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.06 * i }}>
            <div className="fn">{f.dataset} · {f.file}</div>
            <div className="vd" style={{ color: VCOL[f.verdict_kind] }}>{className(f.verdict, lang)}</div>
            <div className="note" style={{ marginTop: 0 }}>{t.trueLabel}: {f.true_label ? className(f.true_label, lang) : "-"}</div>
            <div style={{ marginTop: 8, display: "flex", gap: 6, flexWrap: "wrap" }}>
              <span className={`pill p-${f.match}`}>{t.match[f.match]}</span>
              <span className="pill" style={{ background: "rgba(59,130,246,.12)", color: "#93c5fd" }}>
                {pick(f.mode, lang)}{f.oof_fold != null ? ` · fold ${f.oof_fold}` : ""}</span>
            </div>
          </motion.button>
        ))}
      </div>
      <AnimatePresence mode="wait">{sel && details[sel] && <Detail key={sel} d={details[sel]} />}</AnimatePresence>
      <p className="note">{t.allShown(index.run_date, index.n_runs)}</p>
    </>
  );
}
