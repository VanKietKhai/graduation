"use client";
// Hand-drawn SVG charts (no chart library), fed by the JSON from export_web_results.py.
import { motion } from "framer-motion";

export const CLASSES = ["normal", "outer", "inner", "ball"];
export const CLASS_COLORS = { normal: "#22c55e", outer: "#3b82f6", inner: "#f59e0b", ball: "#a855f7" };
const GRID = "#1c2843", MUTED = "#93a1b8";

export function Legend({ items }) {
  return (
    <div className="legend">
      {items.map(([name, color]) => (
        <span key={name}><i style={{ background: color }} />{name}</span>
      ))}
    </div>
  );
}

function yTicks(lo, hi, n = 5) {
  return Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);
}

/** Grouped bars: groups = [{label, values:[...]}], series = [{name,color}] */
export function GroupedBars({ groups, series, yMax = 1, height = 260, refLine, refLabel, digits = 2, width = 640 }) {
  const W = width, H = height, L = 40, R = 10, T = 18, B = 34;
  const gw = (W - L - R) / groups.length, bw = (gw * 0.78) / series.length;
  const Y = (v) => T + (H - T - B) * (1 - v / yMax);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img">
      {yTicks(0, yMax).map((t) => (
        <g key={t}>
          <line x1={L} x2={W - R} y1={Y(t)} y2={Y(t)} stroke={GRID} />
          <text x={L - 6} y={Y(t) + 4} fontSize="11" textAnchor="end" fill={MUTED}>{t.toFixed(1)}</text>
        </g>
      ))}
      {refLine != null && (
        <g>
          <line x1={L} x2={W - R} y1={Y(refLine)} y2={Y(refLine)} stroke={MUTED} strokeDasharray="4 4" />
          <text x={L + 4} y={Y(refLine) - 5} fontSize="11" fill={MUTED}>{refLabel}</text>
        </g>
      )}
      {groups.map((g, gi) => (
        <g key={g.label}>
          {g.values.map((v, si) => {
            const x = L + gi * gw + gw * 0.11 + si * bw;
            return (
              <g key={si}>
                <motion.rect x={x} width={bw - 3} rx="3" fill={series[si].color}
                  initial={{ y: Y(0), height: 0 }} whileInView={{ y: Y(v), height: Y(0) - Y(v) }}
                  viewport={{ once: true }} transition={{ duration: 0.7, delay: 0.05 * (gi * series.length + si) }} />
                <text x={x + (bw - 3) / 2} y={Y(v) - 4} fontSize="10.5" textAnchor="middle" fill="#cbd5e1">{v.toFixed(digits)}</text>
              </g>
            );
          })}
          <text x={L + gi * gw + gw / 2} y={H - 12} fontSize="12" textAnchor="middle" fill={MUTED}>{g.label}</text>
        </g>
      ))}
    </svg>
  );
}

/** Stacked bars per segment: rows = [[p_normal, p_outer, p_inner, p_ball], ...] */
export function StackedBars({ rows, height = 220 }) {
  const W = 640, H = height, L = 40, R = 10, T = 12, B = 30;
  const bw = (W - L - R) / Math.max(rows.length, 1);
  const Y = (v) => T + (H - T - B) * (1 - v);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img">
      {yTicks(0, 1).map((t) => (
        <g key={t}>
          <line x1={L} x2={W - R} y1={Y(t)} y2={Y(t)} stroke={GRID} />
          <text x={L - 6} y={Y(t) + 4} fontSize="11" textAnchor="end" fill={MUTED}>{t.toFixed(1)}</text>
        </g>
      ))}
      {rows.map((p, i) => {
        let acc = 0;
        return (
          <g key={i}>
            {p.map((v, j) => {
              const y0 = acc;
              acc += v;
              return (
                <motion.rect key={j} x={L + i * bw + 3} width={bw - 6} y={Y(acc)} height={Y(y0) - Y(acc)}
                  fill={CLASS_COLORS[CLASSES[j]]} initial={{ opacity: 0 }} whileInView={{ opacity: 1 }}
                  viewport={{ once: true }} transition={{ duration: 0.4, delay: 0.06 * i }} />
              );
            })}
            <text x={L + i * bw + bw / 2} y={H - 10} fontSize="11" textAnchor="middle" fill={MUTED}>{((i + 1) * 0.94).toFixed(1)}s</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Line: y per sample, fs converts to seconds */
export function SignalLine({ y, fs, height = 200 }) {
  const W = 640, H = height, L = 40, R = 10, T = 10, B = 28;
  const lo = Math.min(...y), hi = Math.max(...y), n = y.length;
  const X = (i) => L + ((W - L - R) * i) / Math.max(n - 1, 1);
  const Y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo || 1));
  const d = y.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const secs = n / fs;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img">
      <line x1={L} x2={W - R} y1={Y(0)} y2={Y(0)} stroke={GRID} />
      <motion.path d={d} fill="none" stroke="#60a5fa" strokeWidth="0.9" initial={{ pathLength: 0 }}
        whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.2, ease: "easeOut" }} />
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={f} x={L + (W - L - R) * f} y={H - 8} fontSize="11" textAnchor="middle" fill={MUTED}>{(secs * f).toFixed(2)}s</text>
      ))}
    </svg>
  );
}

/** Envelope spectrum + fault frequency lines (dotted = masked shaft-overlap harmonic) */
export function EnvelopeChart({ f, db, freqs, masked = {}, harmonics = 3, height = 260 }) {
  const W = 640, H = height, L = 40, R = 10, T = 12, B = 30;
  const fmax = f[f.length - 1], lo = Math.min(...db), hi = Math.max(...db);
  const X = (v) => L + ((W - L - R) * v) / fmax;
  const Y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo || 1));
  const d = f.map((v, i) => `${i ? "L" : "M"}${X(v).toFixed(1)} ${Y(db[i]).toFixed(1)}`).join("");
  const lines = [];
  for (const k of ["outer", "inner", "ball"]) {
    for (let h = 1; h <= harmonics; h++) {
      const x = h * freqs[k];
      if (x <= fmax) lines.push({ k, h, x, dot: (masked[k] || []).includes(h) });
    }
  }
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * fmax);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img">
      {lines.map((l) => (
        <line key={`${l.k}${l.h}`} x1={X(l.x)} x2={X(l.x)} y1={T} y2={H - B} stroke={CLASS_COLORS[l.k]}
          strokeDasharray={l.dot ? "1 4" : "5 4"} opacity={l.dot ? 0.5 : 0.9} />
      ))}
      <motion.path d={d} fill="none" stroke="#cbd5e1" strokeWidth="0.9" initial={{ pathLength: 0 }}
        whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.2 }} />
      {ticks.map((t) => (
        <text key={t} x={X(t)} y={H - 8} fontSize="11" textAnchor="middle" fill={MUTED}>{Math.round(t)} Hz</text>
      ))}
    </svg>
  );
}

/** Confidence ring (softmax score), mark at the threshold */
export function Ring({ value, color, threshold = 0.5, label = "softmax score" }) {
  const r = 52, c = 2 * Math.PI * r;
  const ta = threshold * 2 * Math.PI - Math.PI / 2;
  return (
    <svg viewBox="0 0 140 140" width="100%" style={{ maxWidth: 180 }} role="img">
      <circle cx="70" cy="70" r={r} fill="none" stroke="#1c2843" strokeWidth="12" />
      <motion.circle cx="70" cy="70" r={r} fill="none" stroke={color} strokeWidth="12" strokeLinecap="round"
        transform="rotate(-90 70 70)" strokeDasharray={c} initial={{ strokeDashoffset: c }}
        animate={{ strokeDashoffset: c * (1 - value) }} transition={{ duration: 1, ease: "easeOut" }} />
      <line x1={70 + 40 * Math.cos(ta)} y1={70 + 40 * Math.sin(ta)} x2={70 + 64 * Math.cos(ta)} y2={70 + 64 * Math.sin(ta)}
        stroke={MUTED} strokeWidth="2" />
      <text x="70" y="76" textAnchor="middle" fontSize="22" fontWeight="800" fill="#e6ebf3">{Math.round(value * 100)}%</text>
      <text x="70" y="95" textAnchor="middle" fontSize="9.5" fill={MUTED}>{label}</text>
    </svg>
  );
}

/** Heat map fold × model */
export function Heat({ rows, cols }) {
  const W = 640, L = 120, T = 6, ch = 38, H = T + rows.length * ch + 26;
  const cw = (W - L - 10) / cols.length;
  const col = (v) => `rgba(37,99,235,${Math.max(0.15, Math.min(1, (v - 0.55) / 0.42))})`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img">
      {rows.map((r, i) => (
        <g key={r.name}>
          <text x={L - 8} y={T + i * ch + ch / 2 + 4} fontSize="12" textAnchor="end" fill={MUTED}>{r.name}</text>
          {r.values.map((v, j) => (
            <g key={j}>
              <rect x={L + j * cw + 2} y={T + i * ch + 2} width={cw - 4} height={ch - 4} rx="6" fill={col(v)} />
              <text x={L + j * cw + cw / 2} y={T + i * ch + ch / 2 + 4} fontSize="12" textAnchor="middle" fill="#f8fafc">{v.toFixed(3)}</text>
            </g>
          ))}
        </g>
      ))}
      {cols.map((c, j) => (
        <text key={c} x={L + j * cw + cw / 2} y={H - 8} fontSize="12" textAnchor="middle" fill={MUTED}>{c}</text>
      ))}
    </svg>
  );
}
