// Static page: reads public/data at build time (next build). No server, no models.
import fs from "node:fs";
import path from "node:path";
import Site from "@/components/Site";

function readJson(rel, fallback) {
  const p = path.join(process.cwd(), "public", "data", rel);
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf-8")) : fallback;
}

export default function Page() {
  const index = readJson("index.json", { runs: [], sample: true, run_date: "-", n_runs: 0 });
  const official = readJson("official_results.json", null);
  const details = {};
  for (const r of index.runs) for (const f of r.files) details[f.id] = readJson(`files/${f.id}.json`, null);
  return <Site index={index} official={official} details={details} />;
}
