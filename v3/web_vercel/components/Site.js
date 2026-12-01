"use client";
import { useEffect, useState } from "react";
import Examples from "./Examples";
import { GroupedBars, Heat, Legend } from "./Charts";
import { CountUp, Reveal } from "./Reveal";
import { LangContext, T, pick } from "./i18n";

const SOURCES = [
  ["CWRU Bearing Data Center", "https://engineering.case.edu/bearingdatacenter", null],
  ["Paderborn University (PU) Bearing DataCenter", "https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter", null],
  ["MFPT Fault Data Sets", "https://www.mfpt.org/fault-data-sets/", null],
  ["HUST bearing dataset (Mendeley Data)", "https://data.mendeley.com/datasets/cbv7jyx4p9/3", "CC BY 4.0"],
  ["University of Ottawa UORED-VAFCLS (Mendeley Data)", "https://data.mendeley.com/datasets/y2px5tg92h/5", "CC BY 4.0"],
];
const KPI_KEYS = ["cv_oof_55_bearings", "hust_vote10_macro_f1", "hust_acc"];
const MODEL_COLORS = ["#3b82f6", "#22d3ee", "#a78bfa"];

export default function Site({ index, official: k, details }) {
  const [lang, setLang] = useState("vi");
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("lang");
      if (saved === "en" || saved === "vi") setLang(saved);
    } catch {}
  }, []);
  useEffect(() => {
    document.documentElement.lang = lang;
    try { window.localStorage.setItem("lang", lang); } catch {}
  }, [lang]);
  const t = T[lang];
  const rows = k ? k.main_table : [];
  const rng = (key) => [Math.min(...rows.map((r) => r[key])), Math.max(...rows.map((r) => r[key]))];

  return (
    <LangContext.Provider value={lang}>
      <nav className="top">
        <div className="wrap">
          <div className="brand"><span className="logo">⚙</span>{t.brand}</div>
          <div className="links"><a href="#pipeline">{t.nav.pipeline}</a><a href="#results">{t.nav.results}</a>
            <a href="#examples">{t.nav.examples}</a><a href="#limits">{t.nav.limits}</a><a href="#sources">{t.nav.sources}</a></div>
          <button className="lang" onClick={() => setLang(lang === "vi" ? "en" : "vi")}>{t.langBtn}</button>
        </div>
      </nav>
      <main className="wrap">
        <section>
          <Reveal>
            <div className="eyebrow">{t.eyebrow}</div>
            <h1>{t.h1a}<span className="grad">{t.h1b}</span></h1>
            <p className="lead">{t.lead}</p>
            {index.sample && <div className="banner">{t.sampleA}<code> export_web_results.py </code>{t.sampleB}</div>}
          </Reveal>
          {k && (
            <div className="kpis">
              {KPI_KEYS.map((key, i) => {
                const [lo, hi] = rng(key);
                const [title, sub] = t.kpis[i];
                return (
                  <Reveal key={key} delay={0.08 * i}>
                    <div className="kpi"><div className="k">{title}</div>
                      <div className="v"><CountUp to={lo} />–<CountUp to={hi} /></div>
                      <div className="s">{t.kpiRange} · {sub}</div></div>
                  </Reveal>
                );
              })}
            </div>
          )}
        </section>

        <section id="pipeline">
          <Reveal><div className="eyebrow">{t.pipeEyebrow}</div><h2>{t.pipeH}</h2></Reveal>
          <div className="pipeline">
            {t.pipe.map(([title, d], i) => (
              <Reveal key={i} delay={0.1 * i}>
                <div className="pstep"><div className="n">{i + 1}</div><h3>{title}</h3><p>{d}</p></div>
              </Reveal>
            ))}
          </div>
          <Reveal><p className="note">{t.pipeNote}</p></Reveal>
        </section>

        {k && (
          <section id="results">
            <Reveal><div className="eyebrow">{t.resEyebrow}</div><h2>{t.resH}</h2>
              <p className="lead">{t.resLead}</p></Reveal>
            <div className="grid2">
              <Reveal><div className="card"><div className="ctitle">{t.barsTitle}</div>
                <Legend items={rows.map((r, i) => [r.model, MODEL_COLORS[i]])} />
                <GroupedBars series={rows.map((r, i) => ({ name: r.model, color: MODEL_COLORS[i] }))}
                  groups={[["CV OOF", "cv_oof_55_bearings"], ["HUST F1", "hust_vote10_macro_f1"], ["HUST acc", "hust_acc"]]
                    .map(([l, c]) => ({ label: l, values: rows.map((r) => r[c]) }))}
                  refLine={k.chance_level} refLabel={t.chance} digits={3} />
              </div></Reveal>
              <Reveal delay={0.1}><div className="card"><div className="ctitle">{t.recallTitle}</div>
                <GroupedBars width={400} series={[{ name: "recall", color: "#3b82f6" }]}
                  groups={Object.entries(k.hust_recall_effnet).map(([c, v]) => ({ label: c, values: [v] }))} />
                <p className="note">{t.recallNote}</p>
              </div></Reveal>
            </div>
            <div className="grid2">
              <Reveal><div className="card"><div className="ctitle">{t.heatTitle}</div>
                <Heat rows={Object.entries(k.cv_per_fold_vote10).map(([n, v]) => ({ name: n, values: v }))}
                  cols={["fold 0", "fold 1", "fold 2", "fold 3", "fold 4"]} />
              </div></Reveal>
              {k.ottawa_helps_transfer && (
                <Reveal delay={0.1}><div className="card"><div className="ctitle">{t.ottawaTitle}</div>
                  <GroupedBars width={400} series={[{ name: "HUST", color: "#3b82f6" }]} yMax={0.7} digits={3}
                    groups={[{ label: t.ottawaJ0, values: [k.ottawa_helps_transfer.J0_hust] },
                      { label: t.ottawaJ2, values: [k.ottawa_helps_transfer.J2_hust] }]} />
                  <p className="note">{t.ottawaNote}</p>
                </div></Reveal>
              )}
            </div>
          </section>
        )}

        <section id="examples">
          <Reveal><div className="eyebrow">{t.exEyebrow}</div><h2>{t.exH}</h2>
            <p className="lead">{t.exLead}</p></Reveal>
          <Examples index={index} details={details} />
        </section>

        {k && (
          <section id="limits">
            <Reveal><div className="eyebrow">{t.limEyebrow}</div><h2>{t.limH}</h2></Reveal>
            <Reveal><div className="card"><ul className="lim">
              {pick(k.limitations, lang).map((g) => <li key={g}>{g}</li>)}
              <li>{t.limPU}</li>
              <li>{t.limConf}</li>
            </ul></div></Reveal>
          </section>
        )}

        <section id="sources">
          <Reveal><div className="eyebrow">{t.srcEyebrow}</div><h2>{t.srcH}</h2></Reveal>
          <Reveal><div className="card"><table className="t"><thead><tr><th>{t.srcCols[0]}</th><th>{t.srcCols[1]}</th></tr></thead><tbody>
            {SOURCES.map(([n, u, l]) => <tr key={n}><td><a href={u} target="_blank" rel="noreferrer">{n}</a></td><td>{l || t.srcTerms}</td></tr>)}
          </tbody></table>
            <p className="note">{t.srcNote}</p></div></Reveal>
        </section>
      </main>
      <footer><div className="wrap">{t.footer(index.run_date, index.n_runs, index.noise_seed ?? 42)}</div></footer>
    </LangContext.Provider>
  );
}
