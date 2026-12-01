# Running the web demo (Streamlit, on the laptop)

Vietnamese version: `DEMO_GUIDE_vi.md`. The app itself has a VI / EN switch in the sidebar.

## 1. Install (once)
```
pip install streamlit
```
The other libraries (torch, torchvision, timm, scipy, PyWavelets, matplotlib, Pillow) are already there from v3 training.

## 2. Models
Download the 15 J2 run folders from Kaggle (each holds `best.pt`) into `code\v3\models_j2\`:

| Backbone | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| efficientnet_b0 | 20261120_173535 | 20261121_052412 | 20261121_052702 | 20261121_052415 | 20261121_053344 |
| resnet18 | 20261121_214103 | 20261121_195338 | 20261121_214055 | 20261121_214051 | 20261121_214101 |
| convnext_tiny | 20261122_060303 | 20261122_060310 | 20261122_060333 | 20261122_064103 | 20261122_063706 |

Full name: `<backbone>_cbam-none_hybrid_J2f3_cv<fold>_<timestamp>`.
Do **not** copy the 2 broken runs `_J2f3_cv1_20261120_173555` and `_cv2_20261120_182529`. If they are copied, the app
reports a duplicate fold and stops.

On load the app checks every checkpoint: hybrid, cbam none, concat, 58 features, run_tag J2f3, cv_folds_v3_j0.csv, jet
images. A missing fold, a duplicate fold or a different recipe stops the app with the reason.

## 3. Run
```
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\src1\code\v3
streamlit run web_demo.py
```
The browser opens http://localhost:8501. Open **Paths** in the sidebar, check the folders (add HUST), then press
**Save paths**. Next time the app reads `demo_config.json` again.

## 4. Pages
- **From file**
  - "Dataset files" tab: only files of bearings that J2 never trained on, i.e. HUST and the 13 old test bearings. Ottawa
    and the 55 CV bearings are locked automatically from `train_val_groups` in the checkpoints.
  - Two ways to pick files:
    - "Random, one file per class": from a seed. Fix the seed before the defense so nobody thinks the files were
      cherry-picked.
    - "Pick one file": manual choice.
  - Environmental noise can be added (test noise pool, seed 42). The signal goes through the same `load_and_mix` as the
    test store, so it matches the scored data sample for sample.
  - The result has 6 panels: signal (playable), CWT image, per-model probabilities, prediction over time, envelope
    spectrum, evidence table. `result.json` and `result.png` can be downloaded.
  - "608 rig file (WAV + JSON)" tab: locked until `rig_608.json` exists (section 5).
- **Live**: locked, waiting for the ESP32 serial packet format.
- **Official results**: reads the official numbers from `official_results.json`, nothing is recomputed.

### OOF mode (added 2026-11-24)
"Bearing type" has two options:
- **Unseen bearing:** HUST and the 13 old test bearings. No run trained on them. Diagnosed with all 15 models.
- **OOF:** the 55 CV bearings and Ottawa. Each bearing belongs to exactly one fold in the checkpoints' `cv_map`. The app
  uses only **the 3 models of that fold** (one per backbone), which never trained on it.
  - This is how CV OOF (~.80) is computed, so the results match the report.
  - That fold picked the epoch (early stopping), so the number is slightly optimistic. This bias is already in the .797.
  - To diagnose Ottawa, add its path under Paths.

Every result states its mode: the info box in the UI and the `mode` / `oof_fold` fields in the JSON.
**Do not mix the two types in one accuracy figure.** OOF answers "new bearing, same rig". Unseen answers "a different
rig or bearing".

## 5. Unlocking the 608 rig
`code\v3\rig_608.json` holds REAL values, counted/measured on the bearing or taken from a datasheet, not the assumed numbers
in the rig documentation:
```json
{"n_balls": <balls>, "ball_d_mm": <d>, "pitch_d_mm": <D>, "verified": true, "source": "<measured / datasheet ...>"}
```
Each rig recording needs 2 files:
- the piezo WAV;
- a JSON with `fs` and `rpm` (plus `label`, `load`, `gain` if known). fs must be ≥ 12 kHz.

The app warns when the WAV header fs differs from the JSON, when the WAV has several channels, and when ADC saturation is
suspected.

## 6. Verdict rule (fixed in advance, not tuned on results)
- Probabilities: 3 backbones × 5 folds. A 10-window segment (~0.94 s) averages the softmax, as in the official scoring.
- Confidence < 0.5 → "uncertain".
- Envelope spectrum 1000–5400 Hz, 3 harmonics ±3%, threshold 6 dB above the P90 floor within ±10 Hz:
  - Model says healthy but the spectrum has a peak → "uncertain".
  - Strongest peak matches the predicted fault → keep the result, shown as "envelope does not contradict (strongest peak
    at …)". This is not a confirmation: on 11/27 HUST B604 (ball) was predicted inner and its strongest peak was also inner
    (wording changed 11/27, rule unchanged).
  - Strongest peak is another fault → "uncertain".
  - No peak → keep the model result, "no clear envelope peak; verdict from the model".
- **Added 2026-11-24, after looking at the 4 seed-42 files:** a fault harmonic within ±3% of a shaft harmonic k×fr is not
  counted as evidence, because such a peak cannot be told apart from misalignment.
  - A fault with all 3 harmonics masked is marked "overlaps shaft harmonics". If there is no other peak, the app keeps the
    model verdict and shows "no envelope evidence … verdict from the model" (wording changed 11/25, rule unchanged).
  - PU (6203) has all 3 faults masked, since BPFO ≈ 3.05 fr, 2BSF ≈ 3.99 fr, BPFI ≈ 4.95 fr. On PU the envelope confirms
    nothing.
  - CWRU (6205): outer loses harmonics 2–3, inner 2–3, ball 3.
  - The rule never changes the model prediction; it only removes unfounded "confirmations".

## 7. Run time
On CPU each segment takes a few seconds because 15 models run. "Max segments" defaults to 6 (~5.6 s of signal); 0 runs the
whole file. Try the exact files you will show before the defense.

## 8. Quick check
```
python demo_core.py --selftest
```
It builds 15 fake models and fake data, then checks:
- the J2 recipe lock;
- the trained-bearing lock;
- that the demo signal matches the test store;
- the 608 geometry lock;
- one full diagnosis.

## 9. UI and the Vercel page (added 2026-11-24)

### 9.1 Streamlit UI
- Extra install: `pip install streamlit plotly` (tested: streamlit 1.67). A separate environment
  (`python -m venv .venv_demo`) avoids upgrading libraries shared with tensorflow/transformers.
- Run as before: `streamlit run web_demo.py`. Colours are in `.streamlit/config.toml`, so run from the `v3` folder.
- Diagnosis logic: `demo_core.py`. Plots: `demo_view.py`. All UI text (VI and EN): `texts.py`.
- The sidebar has a language switch (default Tiếng Việt) and a "Presentation mode" switch that turns off animations.
- Results stay when downloading files or switching tabs. "Clear results" starts over.

### 9.2 Export precomputed results for the Vercel page
1. Open `web_export_plan.json` and **fix** the runs: `kind` (`unseen` or `oof`), seed, SNR, number of segments. Once fixed,
   do not edit them after seeing results.
2. Run `python export_web_results.py`. It uses the same `demo_config.json` that the web demo saved.
3. Output goes to `web_vercel/public/data/`: `index.json`, one JSON per file and the CWT images. **Every** result is exported,
   wrong ones included.

### 9.3 Build and deploy to Vercel
Needs Node.js 18.18 or newer.
```
cd web_vercel
npm install
npm run build          # creates out/ (static site)
npx serve out          # preview at http://localhost:3000
```
Deploy one of two ways:
- **A, CLI:** `npm i -g vercel`, then `vercel` (preview) or `vercel --prod` (production) inside `web_vercel`.
- **B, GitHub:** push `web_vercel` (with `public/data`) to GitHub, then on vercel.com choose New Project and import the repo.
  Vercel detects Next.js.

Notes:
- The Vercel page is public. It only holds scored numbers, shortened signals and CWT images, no models or raw data.
- If `index.json` has `"sample": true` (exported with `--sample`), or there is no data yet, the page shows a yellow
  "SAMPLE DATA" banner. Do not share the link while it is visible.
- The page has a VI / EN switch at the top.
- The CWRU, PU and MFPT source links were written from memory; check them before sharing.
