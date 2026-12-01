# v3 guide: preparation, Kaggle schedule and commands (merged, 2026-11-11)

Training is finished (2026-11-22). This file records how the v3 runs were made. The Vietnamese original is
`TRAINING_GUIDE_V3_vi.md`; the Kaggle cells below are the same logic with English variable names.

Original plan: `results/ke_hoach_cai_thien_v3.md`. `code/v3/` is v2 plus the agreed additions. Every new option is
**off by default**, so old v2 commands give the same results and old best.pt files still load.

| File | Change |
|---|---|
| `prepare_data.py` | `--feature-set v3` (58 columns). `--image-mode phys3`. Order tracking `--order-revs`. `--split-mode cv` + `--holdout-datasets`. Ottawa/HUST through `--external-config` |
| `make_cv_folds.py` (new) | A1: 5 bearing-block folds, stratified by (dataset, class, damage type / fault size) |
| `dataset.py` | Fold-based train/val split; bearing ids for SupCon; SpecAugment fills 0 on phys3 images |
| `model.py` | A3 MixStyle (hook, no parameters); A4 SupCon projection head; `embed()` for A5 |
| `loss.py` | A4 `SupConLoss`: positives = same class, **different bearing** |
| `train.py` | `--cv-folds --fold`, `--mixstyle`, `--supcon`, `--run-tag`, `--phase cvsummary`; valreport saves `val_probs.npz` |
| `seq_pool.py` (new) | A5: gated attention pooling over 10 windows vs mean softmax |
| `config.py` | Matching fields |

Selftests (all PASS): `python prepare_data.py --selftest`, `python make_cv_folds.py --selftest`,
`python train.py --selftest`, `python seq_pool.py --selftest`.

---

## 1. Preparation on Windows (DONE 2026-11-11)

Kept for reference. PowerShell, one command per line.

**1.1 v3 features** for the v2 image stores (images are not rebuilt):
```powershell
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\codev3
python prepare_data.py --features-only --feature-set v3 --datasets pu --out-dir C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2 --features-out C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\features_v3 --test-noise pool
python prepare_data.py --features-only --feature-set v3 --datasets cwru mfpt --out-dir C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2_cm --features-out C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\features_v3 --test-noise pool
```

Result: train_val store clean, PU 230,280 rows and CWRU+MFPT 39,714 rows, 0 errors, 0 noise mismatches. The test store
(rerun with `--test-noise pool` on the evening of 11/11) is clean too: 0 errors, 0 noise mismatches.

The warning "402 / 102 manifest groups have no source file" in the PU command is expected: those are the CWRU+MFPT
records in the `cwt_v2` manifest, which the second command covers.

**1.2 Folds** (frozen, do NOT rerun):
```powershell
python make_cv_folds.py --data-root C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2 --k 5 --seed 42 --out cv_folds.csv
```

Result: 55 bearings, 333–414 files per fold. PU real-damage bearings in val:
- f0: KA16
- f1: KA22, KI21
- f2: KI18
- f3: KI14
- f4: KA04, KI16

Ball has only 3 bearings, so **folds 0 and 4 have no ball in val**. Prefer the **pooled out-of-fold** numbers.

**1.3 Upload to Kaggle:**

| Kaggle dataset | Content | Path |
|---|---|---|
| `codev3` | every v3 `*.py` + `cv_folds.csv` (next to `train.py`) | `/kaggle/input/datasets/hoangphuctrong/codev3/codev3/` |
| `dataset` | PU images (cwt_v2) | `/kaggle/input/datasets/hoangphuctrong/dataset/cwt_v2` |
| `datasetv2` | CWRU+MFPT images (cwt_v2_cm) | `/kaggle/input/datasets/hoangphuctrong/datasetv2/cwt_v2_cm` |
| `hpt123` | **v1** features (17 columns) | `/kaggle/input/datasets/hoangphuctrong/hpt123/dataset/` |
| `features-v3` | **v3** features (58 columns). **Upload before session 7**. Name must contain "v3" | zipped `features_v3` folder |

---

## 2. Stage A on Kaggle: 25 sessions (+12 backbone comparison sessions)

### 2.1 Each session

1. New notebook or reopen the old one. Training sessions use **GPU T4 x2** and Internet On. Pooling sessions (6, 12, 18, 24)
   only need **CPU**.
2. **Add Input** as in table 2.4.
3. Paste **Cell 1** and **Cell 2** (2.2, 2.3). Only edit the `SESSION = ...` line.
4. **Save Version → Save & Run All (Commit)**. Use the version name printed by Cell 1 (`VERSION NAME`).
5. Each training session runs exactly 1 fold, about 2–4 hours. If it dies, rerun the same `SESSION`.

### 2.2 Cell 1: SETUP

```python
# ======================= EDIT ONLY THESE LINES =======================
SESSION = 1       # 1..37 (table 2.4)
F_BEST = 'v1'     # after session 12: 'v3' if A2 >= A1 + 0.02
KEEP_MS = False   # after session 18: True if A3 (MixStyle) >= best step + 0.02
KEEP_SC = False   # after session 24: True if A4 (SupCon) >= best step + 0.02 (session 25 only)
NUM_WORKERS = 2   # image loader workers: 2 = less RAM (avoids exit 137), 4 = faster
# =====================================================================
import os, glob, shutil, json, shlex

def plan(n):
    ms = ['--mixstyle'] if KEEP_MS else []
    final = ms + (['--supcon', '0.2'] if KEEP_SC else [])            # final stage A recipe
    if 1 <= n <= 6:   return 'A1', 'v1', [], 'efficientnet_b0'
    if 7 <= n <= 12:  return 'A2', 'v3', [], 'efficientnet_b0'
    if 13 <= n <= 18: return 'A3', F_BEST, ['--mixstyle'], 'efficientnet_b0'
    if 19 <= n <= 24: return 'A4', F_BEST, ms + ['--supcon', '0.2'], 'efficientnet_b0'
    if n == 25:       return 'A5', F_BEST, final, 'efficientnet_b0'
    if 26 <= n <= 31: return 'M-resnet18', F_BEST, final, 'resnet18'          # backbone comparison
    if 32 <= n <= 37: return 'M-convnext', F_BEST, final, 'convnext_tiny'
    raise ValueError(f'SESSION must be in 1..37, got {n}')

STEP, FEAT_SET, FLAGS, MODEL = plan(SESSION)
START = {**{n: 1 for n in range(1, 25)}, 25: 25, **{n: 26 for n in range(26, 32)}, **{n: 32 for n in range(32, 38)}}[SESSION]
KIND = 'seqpool' if SESSION == 25 else ('pool' if (SESSION - START) % 6 == 5 else 'train')
FOLD = (SESSION - START) % 6 if KIND == 'train' else -1

def find_input(rel, maxdepth=9):
    out = []
    for d in range(maxdepth + 1):
        out += glob.glob('/kaggle/input/' + '*/' * d + rel)
    return sorted(set(out))

# ---- v3 code ----
news = [p for p in find_input('train.py') if 'phase_cvsummary' in open(p, encoding='utf-8').read()]
assert news, 'no v3 code -> Add Input the v3 code dataset'
shutil.rmtree('/kaggle/working/code_v3', ignore_errors=True)
shutil.copytree(os.path.dirname(news[0]), '/kaggle/working/code_v3')
os.chdir('/kaggle/working/code_v3')
CV = '/kaggle/working/code_v3/cv_folds.csv'
assert os.path.isfile(CV), 'cv_folds.csv missing from the code dataset -> upload it with the code'

# ---- images ----
DATA  = '/kaggle/input/datasets/hoangphuctrong/dataset/cwt_v2'
EXTRA = '/kaggle/input/datasets/hoangphuctrong/datasetv2/cwt_v2_cm'

# ---- physics features ----
if FEAT_SET == 'v1':
    SRC, FEAT = '/kaggle/input/datasets/hoangphuctrong/hpt123/dataset', '/kaggle/working/feat_v1'
    for root in ('cwt_v2', 'cwt_v2_cm'):
        for store in ('train_val', 'test'):
            dst = f'{FEAT}/{root}/{store}/features_{store}.csv'
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(f'{SRC}/{root}/features_{store}.csv', dst)
else:
    FEAT = '/kaggle/input/datasets/hoangphuctrong/features-v3/features_v3'   # v3 features (58 columns)
    f0 = f'{FEAT}/cwt_v2/train_val/features_train_val.csv'
    assert os.path.isfile(f0), f'{f0} not found -> Add Input the features-v3 dataset'
    ncol = len(open(f0, encoding='utf-8').readline().split(','))
    assert ncol >= 50, f'{f0} has only {ncol} columns -> old v2 features, not v3 (58)'
    print('v3 features:', ncol - 1, 'columns')
for root in ('cwt_v2', 'cwt_v2_cm'):
    p = f'{FEAT}/{root}/train_val/features_train_val.csv'
    print('OK     ' if os.path.isfile(p) else 'MISSING', p)

# ---- command and run name ----
TAG  = {'v1': 'f1', 'v3': 'f3'}[FEAT_SET]
BASE = ['--data-root', DATA, '--extra-roots', EXTRA, '--features-dir', FEAT, '--models', MODEL,
        '--input-mode', 'hybrid', '--cbam', 'none', '--epochs', '15', '--patience', '5', '--seed', '42',
        '--cv-folds', CV, '--run-tag', TAG, '--num-workers', str(NUM_WORKERS)] + FLAGS
def q(args): return ' '.join(shlex.quote(a) for a in args)
NAME = f'{MODEL}_cbam-none_hybrid' + ('_ms' if '--mixstyle' in FLAGS else '') + \
       (f"_sc{float(FLAGS[FLAGS.index('--supcon') + 1]):g}" if '--supcon' in FLAGS else '') + f'_{TAG}'

def find_runs():
    hits = glob.glob(f'/kaggle/working/runs_v2/{NAME}_cv*_2*/best.pt') + find_input(f'{NAME}_cv*_2*/best.pt')   # any depth, paths with spaces too
    out = {}
    for h in sorted(hits):
        k = int(os.path.basename(os.path.dirname(h)).split('_cv')[1].split('_')[0])
        out[k] = os.path.dirname(h)
    return out

print(f'\nSESSION {SESSION}: model {MODEL} | step {STEP} | job: {KIND} | fold: {FOLD if FOLD >= 0 else "-"} | features {FEAT_SET} | FLAGS {FLAGS}')
print('Run name:', NAME + (f'_cv{FOLD}_<timestamp>' if KIND == 'train' else '_cv*'))
print('Folds found:', sorted(find_runs()))
print('VERSION NAME:', f'v3-{STEP}-' + (f'fold{FOLD}' if KIND == 'train' else 'cv' if KIND == 'pool' else 'seqpool'))
```

### 2.3 Cell 2: RUN (no edits)

```python
if KIND == 'train':
    !python train.py {q(BASE)} --fold {FOLD}
    r = find_runs()[FOLD]
    print('RUN:', r)
    !python train.py --phase valreport --data-root {DATA} --extra-roots "{EXTRA}" --features-dir "{FEAT}" --run-dir "{r}"

elif KIND == 'pool':
    R = find_runs()
    assert sorted(R) == [0, 1, 2, 3, 4], f'only folds {sorted(R)} -> Add Input all 5 training versions of step {STEP}'
    RUNS = ' '.join(shlex.quote(R[k]) for k in range(5))   # quoted: paths with spaces still work
    !python train.py --phase cvsummary --run-dir {RUNS}

else:   # session 25: A5 attention pooling for the 5 folds of the final recipe
    R = find_runs()
    assert sorted(R) == [0, 1, 2, 3, 4], f'only folds {sorted(R)} -> Add Input all 5 versions of the final recipe'
    for k in range(5):
        r = R[k]
        !python seq_pool.py --data-root {DATA} --extra-roots "{EXTRA}" --features-dir "{FEAT}" --run-dir "{r}" --out-dir /kaggle/working/runs_v2 --num-workers {NUM_WORKERS}
```

### 2.4 Schedule of 37 sessions: inputs and outputs

Sessions 1–25 are stage A (A1, A2 required). Sessions 26–37 (optional) compare 3 backbones with the final recipe.

Every session needs 3 fixed inputs: `codev3`, `dataset`, `datasetv2`. The "Extra input" column lists only additions.

| SESSION | Step | Job | Extra input | Version name | Output (in `/kaggle/working/runs_v2/`) |
|---|---|---|---|---|---|
| 1 | A1 | train fold 0 | `hpt123` | `v3-A1-fold0` | `efficientnet_b0_cbam-none_hybrid_f1_cv0_<timestamp>/` |
| 2 | A1 | train fold 1 | `hpt123` | `v3-A1-fold1` | `..._hybrid_f1_cv1_<timestamp>/` |
| 3 | A1 | train fold 2 | `hpt123` | `v3-A1-fold2` | `..._hybrid_f1_cv2_<timestamp>/` |
| 4 | A1 | train fold 3 | `hpt123` | `v3-A1-fold3` | `..._hybrid_f1_cv3_<timestamp>/` |
| 5 | A1 | train fold 4 | `hpt123` | `v3-A1-fold4` | `..._hybrid_f1_cv4_<timestamp>/` |
| 6 | A1 | **pool** (CPU) | `hpt123` + output `v3-A1-fold0..4` | `v3-A1-cv` | `cv_efficientnet_b0_cbam-none_hybrid_f1/` |
| 7–11 | A2 | train fold 0–4 | `features-v3` | `v3-A2-fold0..4` | `..._hybrid_f3_cv{0..4}_<timestamp>/` |
| 12 | A2 | **pool** (CPU) | `features-v3` + output `v3-A2-fold0..4` | `v3-A2-cv` | `cv_..._hybrid_f3/` |
| 13–17 | A3 | train, MixStyle | features per `F_BEST` | `v3-A3-fold0..4` | `..._hybrid_ms_{f}_cv{0..4}_<timestamp>/` |
| 18 | A3 | **pool** (CPU) | + output `v3-A3-fold0..4` | `v3-A3-cv` | `cv_..._hybrid_ms_{f}/` |
| 19–23 | A4 | train, SupCon 0.2 | features per `F_BEST` | `v3-A4-fold0..4` | `..._hybrid[_ms]_sc0.2_{f}_cv{0..4}_<timestamp>/` |
| 24 | A4 | **pool** (CPU) | + output `v3-A4-fold0..4` | `v3-A4-cv` | `cv_..._sc0.2_{f}/` |
| 25 | A5 | attention pooling (GPU) | features per `F_BEST` + output of the 5 final-recipe folds | `v3-A5-seqpool` | `<fold k run>_seqpool_weights/` (5 folders) |
| 26–30 | M-resnet18 | train resnet18, folds 0–4, final recipe | features per `F_BEST` | `v3-M-resnet18-fold0..4` | `resnet18_cbam-none_hybrid[_ms][_sc0.2]_{f}_cv{0..4}_<timestamp>/` |
| 31 | M-resnet18 | **pool** (CPU) | features per `F_BEST` + output `v3-M-resnet18-fold0..4` | `v3-M-resnet18-cv` | `cv_resnet18_cbam-none_hybrid..._{f}/` |
| 32–36 | M-convnext | train convnext_tiny, folds 0–4, final recipe (4–6 h per session) | features per `F_BEST` | `v3-M-convnext-fold0..4` | `convnext_tiny_cbam-none_hybrid[_ms][_sc0.2]_{f}_cv{0..4}_<timestamp>/` |
| 37 | M-convnext | **pool** (CPU) | features per `F_BEST` + output `v3-M-convnext-fold0..4` | `v3-M-convnext-cv` | `cv_convnext_tiny_cbam-none_hybrid..._{f}/` |

Notes:
- `{f}` is `f1` if `F_BEST='v1'`, `f3` if `F_BEST='v3'`.
- "Features per `F_BEST`" means add `hpt123` for v1 or `features-v3` for v3.
- To add an output: Add Input → **Your Work** → the v3 notebook → pick the right **version**.

Output folders:
- **Training session:** `best.pt`, `history.csv`, `config_used.json`, `val_summary.csv`, `val_by_group.csv`, `val_probs.npz`.
- **Pooling session:** `cv_summary.csv` (mean ± std) and `cv_oof_by_group.csv` (per bearing, pooled out-of-fold).
- **Session 25:** `seq_pool_results.csv` (mean softmax vs attention per SNR / dataset) and `seq_pool.pt`.

### 2.4b Sessions 26–37 (backbone comparison)

- Only after `F_BEST`, `KEEP_MS`, `KEEP_SC` are fixed (after session 24, or session 12 if stopping early). Cell 1 picks the
  final recipe and only changes the model; Cell 2 is unchanged.
- EfficientNet-B0 is not retrained: use the pooled result of the best step.
- Same 5 folds, same recipe, so the comparison is fair; only a gap of 0.02 or more counts.

### 2.5 Decision after each pooling session

Compare the `vote 10, all` line of the new step with the best previous step. Keep a change only if it gains **0.02 or more**.

| After session | Condition | Edit in Cell 1 |
|---|---|---|
| 12 | A2 ≥ A1 + 0.02 | `F_BEST = 'v3'` (else keep `'v1'`) |
| 18 | A3 ≥ best step + 0.02 | `KEEP_MS = True` |
| 24 | A4 ≥ best step + 0.02 | `KEEP_SC = True` |

Without enough GPU time, stopping after session 12 (A1 + A2) still gives enough numbers for the report.

---

## 3. Stage B: rebuild the images ONCE (after stage A)

### 3.0 Needed before running

The script **stops** if the Ottawa/HUST config is missing, because the project rule is to never guess parameters. Needed:
1. The folder tree after unzipping: `tree /F <Ottawa folder> > ottawa.txt`, same for HUST.
2. Bearing geometry from the paper or the dataset page: number of balls, ball diameter, pitch diameter. Ottawa needs the
   bearing model; HUST needs 6204–6208.

These go into `external_datasets.json` next to `prepare_data.py`. Format:

```json
{"hust": {"file_regex": "...", "label_map": {"...": "inner"}, "geometry": {"6204": [8, 7.94, 33.5]}}}
```

The numbers in this example only show the format; they are not real values.

### 3.1 Build the v3 image store (PowerShell, ONE line per command, no `^`)

Run in the v3 code folder. Replace `<OTTAWA>` and `<HUST>` with the unzipped folders.

```powershell
python prepare_data.py --datasets cwru mfpt pu ottawa hust --split-mode cv --holdout-datasets hust --image-mode phys3 --test-noise pool --max-windows-per-file 20 --ottawa-dir "<OTTAWA>" --hust-dir "<HUST>" --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --workers 6
python prepare_data.py --features-only --feature-set v3 --datasets cwru mfpt pu ottawa hust --test-noise pool --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3"
python make_cv_folds.py --data-root "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --k 5 --seed 42 --base cv_folds.csv --out cv_folds_v3.csv
```

- `--max-windows-per-file 20`: same as the v2 store (PU 120 images per file = 20 windows x 6 SNR levels). Check
  `cwt_v2\prepare_info.json` first and use the number there if it differs.
- Features: stage A fixed **v3** (A2 0.799 > A1 0.771 + 0.02).
- `--split-mode cv`: every bearing (including the 13 old test bearings) goes to train_val with white noise.
  HUST goes to the test store with the 130-file noise pool (`pool`), like the v2 test store.
- `phys3`:
  - R is CWT log energy clipped to a fixed scale computed on train (`phys3_calib.json`, frozen).
  - G is TKEO then CWT.
  - B is the min-max version of R.
  - **Check before building the whole store:** compare a few clean K002 images with K004 and KI04. Healthy images must be
    clearly darker.
- Order tracking (`--order-revs 4`) is low priority. Only if time allows, into a separate store folder.

### 3.2 Training on Kaggle

Upload (updated 2026-11-16):
- Image dataset: the whole `cwt_v3` folder (`train_val/`, `test/`, `folds.csv`, `phys3_calib.json`, `prepare_info.json`;
  the `features_*.csv` files are already inside `train_val/` and `test/`, so no separate feature dataset is needed).
- Code dataset: the latest `v3` folder, with `cv_folds_v3.csv` and `external_datasets.json`.

Two steps, each 5 training sessions + 1 pooling session (two Kaggle accounts in parallel):
- `B1`: phys3 images, `cwru mfpt pu`. Measures the phys3 images alone.
- `B2`: adds `ottawa`. Measures the external data.

When comparing with A2: the v3 store is split with `cv`, so the 13 old test bearings are now in training. Compare only on the
55 old bearings (same val folds as A2) and state in the report that B has 13 extra training bearings.

**Cell 1 (stage B)**

```python
# ======================= EDIT ONLY THESE LINES =======================
STEP = 'J2'       # 2026-11-22: J2 = FINAL RECIPE (HUST scored for efficientnet_b0)
                  # phys3 images: 'B1' = cwru mfpt pu | 'B2' = + ottawa
                  # jet images (direction A, 11/18): 'J1' = cwru mfpt pu | 'J2' (11/21) = J0 + ottawa (cv_folds_v3_j0.csv)
                  # 'J0' (11/19) = J1 without the 13 old test bearings in training (cv_folds_v3_j0.csv)
MODEL = 'efficientnet_b0'   # 'efficientnet_b0' | 'resnet18' | 'convnext_tiny' (5 folds per model, 1 session per fold)
FOLD = 0          # 0..4 = train that fold | -1 = pooling | -2 = cross-rig Ottawa score (B1/J1/J0 only)
                  # -3 = score the 13 excluded bearings (J0/J2 only)
NUM_WORKERS = 2
# =====================================================================
import os, glob, shutil, json, shlex

def find_input(rel, maxdepth=9):
    out = []
    for d in range(maxdepth + 1):
        out += glob.glob('/kaggle/input/' + '*/' * d + rel)
    return sorted(set(out))

# ---- v3 code ----
news = [p for p in find_input('train.py') if 'def phase_crossreport' in open(p, encoding='utf-8').read()]
assert news, 'no v3 code from 11/18 (with crossreport) -> Add Input the new v3 code dataset'
shutil.rmtree('/kaggle/working/code_v3', ignore_errors=True)
shutil.copytree(os.path.dirname(news[0]), '/kaggle/working/code_v3')
os.chdir('/kaggle/working/code_v3')
CV = '/kaggle/working/code_v3/' + ('cv_folds_v3_j0.csv' if STEP in ('J0', 'J2') else 'cv_folds_v3.csv')   # 11/21: J0 beat J1 -> J2 built on J0
assert os.path.isfile(CV), f'{os.path.basename(CV)} missing from the code dataset'

# ---- v3 image store (found by prepare_info.json; B* = phys3, J* = jet) ----
IMG = {'B': 'phys3', 'J': 'jet'}[STEP[0]]
roots = [os.path.dirname(p) for p in find_input('prepare_info.json')
         if json.load(open(p, encoding='utf-8')).get('image_mode', 'jet') == IMG
         and json.load(open(p, encoding='utf-8')).get('split_mode') == 'cv']
assert len(roots) == 1, f'need exactly 1 v3 {IMG} store in Input, found: {roots}'
DATA_V3 = roots[0]
info = json.load(open(f'{DATA_V3}/prepare_info.json', encoding='utf-8'))
assert info.get('split_mode') == 'cv' and info.get('holdout') == ['hust'], info
for store in ('train_val', 'test'):
    p = f'{DATA_V3}/{store}/features_{store}.csv'
    assert os.path.isfile(p), f'{p} missing'
    assert len(open(p, encoding='utf-8').readline().split(',')) >= 50, f'{p} is not v3 features'

# ---- command and run name ----
assert MODEL in ('efficientnet_b0', 'resnet18', 'convnext_tiny'), MODEL
DS = {'B1': ['cwru', 'mfpt', 'pu'], 'B2': ['cwru', 'mfpt', 'pu', 'ottawa'],
      'J0': ['cwru', 'mfpt', 'pu'], 'J1': ['cwru', 'mfpt', 'pu'], 'J2': ['cwru', 'mfpt', 'pu', 'ottawa']}[STEP]
TAG = STEP + 'f3'
KIND = {-1: 'pool', -2: 'cross', -3: 'excluded'}.get(FOLD, 'train')
assert KIND != 'cross' or 'ottawa' not in DS, 'cross-rig Ottawa only for steps NOT trained on Ottawa (B1, J1)'
assert (KIND == 'excluded') <= (STEP in ('J0', 'J2')), 'FOLD = -3 only for J0/J2'
BASE = ['--data-root', DATA_V3, '--models', MODEL, '--input-mode', 'hybrid', '--cbam', 'none',
        '--epochs', '15', '--patience', '5', '--seed', '42', '--cv-folds', CV, '--run-tag', TAG,
        '--num-workers', str(NUM_WORKERS), '--datasets'] + DS
def q(args): return ' '.join(shlex.quote(a) for a in args)
NAME = f'{MODEL}_cbam-none_hybrid_{TAG}'

def find_runs():
    hits = glob.glob(f'/kaggle/working/runs_v2/{NAME}_cv*_2*/best.pt') + find_input(f'{NAME}_cv*_2*/best.pt')
    out = {}
    for h in sorted(hits):
        k = int(os.path.basename(os.path.dirname(h)).split('_cv')[1].split('_')[0])
        out[k] = os.path.dirname(h)
    return out

print(f'MODEL {MODEL} | STEP {STEP} | job: {KIND} | fold: {FOLD if FOLD >= 0 else "-"} | datasets: {DS}')
print('Image store:', DATA_V3, '| image_mode:', info.get('image_mode', 'jet'))
print('Folds found:', sorted(find_runs()))
SHORT = {'efficientnet_b0': '', 'resnet18': 'r18-', 'convnext_tiny': 'cnx-'}[MODEL]
print('VERSION NAME:', f'v3-{STEP}-{SHORT}' + {'train': f'fold{FOLD}', 'pool': 'cv', 'cross': 'cross-ottawa',
                                               'excluded': 'score-13'}[KIND])
```

**Cell 2 (stage B)**

```python
if KIND == 'train':
    !python train.py {q(BASE)} --fold {FOLD}
    r = find_runs()[FOLD]
    print('RUN:', r)
    !python train.py --phase valreport --data-root "{DATA_V3}" --run-dir "{r}"
else:
    R = find_runs()
    if KIND != 'excluded':
        assert sorted(R) == [0, 1, 2, 3, 4], f'only folds {sorted(R)} -> Add Input all 5 training versions of step {STEP}'
    RUNS = ' '.join(shlex.quote(R[k]) for k in sorted(R))
    if KIND == 'excluded':  # J0: the available folds score the 13 old test bearings (never trained), mean softmax
        print('Scoring with folds:', sorted(R))
        !python train.py --phase crossreport --cross-excluded --data-root "{DATA_V3}" --num-workers {NUM_WORKERS} --run-dir {RUNS}
    elif KIND == 'pool':
        !python train.py --phase cvsummary --run-dir {RUNS}
    else:   # cross-rig: 5 models score Ottawa (never trained) + 5-fold ensemble
        !python train.py --phase crossreport --cross-datasets ottawa --data-root "{DATA_V3}" --num-workers {NUM_WORKERS} --run-dir {RUNS}
```

The cross-rig session (`FOLD = -2`) writes to `/kaggle/working/runs_v2/cross_ottawa_<run name>/`: `val_by_group.csv`,
`val_summary.csv`, `val_probs.npz` of the ensemble and `<run>_cross_probs.npz` per fold. Ottawa in the `train_val` store
has white noise (HUST has environmental noise), so the number comparable with HUST is the `clean` level. Once seen,
Ottawa is a development set, not a test set.

### 3.1b Direction A (11/18): rebuild the v3 store with jet images

B1 (phys3) was worse than A2. The jet store keeps the split, folds and features; only the images change. On Windows, ONE
line per command:

```powershell
python prepare_data.py --datasets cwru mfpt pu ottawa hust --split-mode cv --holdout-datasets hust --image-mode jet --test-noise pool --max-windows-per-file 20 --ottawa-dir "C:\Users\Admin\Downloads\Ottawa" --hust-dir "C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset" --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3_jet" --workers 6 --min-free-gb 28
python -X utf8 compare_stores.py --old "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --new "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3_jet" --copy-features
```

- If command 2 prints `MATCH` for `folds.csv`, both manifests and `prepare_info.json`, the features are copied;
  `cv_folds_v3.csv` is reused as is. On `DIFFER`, run the `--features-only` command (3.1) with the jet store as `--out-dir`.
- Optional: add `--ref-v2 "<cwt_v2>" "<cwt_v2_cm>" --images 300` to compare pixels with the old stage A jet store.
- Upload `cwt_v3_jet` as a new Kaggle dataset, then use Cell 1 with `STEP = 'J1'` (or `'J2'`).

Decision rules (fixed in advance, on the 55 old bearings, 10-window vote pooled out-of-fold, computed from `val_probs.npz`):
1. J1 not worse than A2 by more than 0.02 -> use the jet store. J1 also worse -> the 13 extra bearings are the cause: stop and discuss.
2. (Revised 11/21, J0 beat J1 by +.030 on 68 bearings.) J2 = J0 + Ottawa, same `cv_folds_v3_j0.csv`. J2 is the final recipe
   unless it is worse than J0 by more than 0.02 on the 55 old bearings; otherwise J0. Before J2, run `STEP='J0'`, `FOLD=-2`
   (cross-rig Ottawa) as a baseline.
3. The effect of phys3 in the report = B1 - J1.

Do NOT run `--phase test` (3.3) until the final recipe is fixed (B1, B2, J1 or J2).

### 3.1c Step J0 (11/19): J1 without the 13 old test bearings in training

B1 and J1 were both ~0.05 below A2 on the 43 shared bearings and dropped on the same bearings (IR_21 -> ball; KI05, KI07,
mfpt IRF_vload_1 -> normal). The suspect is the 13 old test bearings now in training. J0 tests this.

1. On Windows, in the v3 code folder with both `cv_folds_v3.csv` and `cv_folds.csv` (the 55 stage A blocks):
   ```powershell
   python -X utf8 make_j0_folds.py --cv cv_folds_v3.csv --base cv_folds.csv --out cv_folds_v3_j0.csv
   ```
   It must print exactly 13 `fold -1` lines. Upload a new code dataset version with `cv_folds_v3_j0.csv` and `make_j0_folds.py`.
2. Cell 1: `STEP = 'J0'`, run `FOLD = 0` and `FOLD = 3` first (2 sessions). The training log must show the line
   `[CV] dropping 13 groups with a negative fold` (older code printed `[CV] LOẠI 13 khối`).
3. Reading rule (fixed in advance): J0 brings IR_21 back to >= .8 and KI07 to >= .4 -> the 13 bearings are the cause; then run
   folds 1, 2, 4. J0 still drops -> the cause is a difference in building the v3 store; stop and investigate.
4. With 5 folds: a pooling session (`FOLD = -1`) and a session scoring the 13 bearings (`FOLD = -3`, Add Input all 5 J0
   training versions). Compare J0 with J1 on ALL 68 bearings: J1 scores the 13 bearings by CV, J0 scores them as an external
   set. Rule: keep J1 (keeps the 13 bearings) unless J0 beats J1 by 0.02 or more on 68 bearings. J2 waits for this.
   RESULT 11/21: J0 .808, J1 .778 -> J0 wins, J2 is built on J0.

### 3.3 Score HUST ONCE

The official HUST number is the **5-fold ensemble**, fixed now, before seeing any result.

FIXED 2026-11-22 00:58 (Vietnam time), before scoring HUST: official result = 5-fold **J2** ensemble. J0 on HUST is only a side
experiment ("does adding Ottawa help on a third rig"); it does not replace J2 even if higher.

```python
# Run Cell 1 (STEP = 'J2' or 'J0'), NOT Cell 2, then this cell. One session per STEP.
# /kaggle/input is read-only -> copy the 5 runs to /kaggle/working first (phase test writes test/ and TEST_DONE.json into the run).
R0 = find_runs()
assert sorted(R0) == [0, 1, 2, 3, 4], f'only folds {sorted(R0)} -> Add Input all 5 training versions of step {STEP}'
R = {}
for k, src in R0.items():
    dst = '/kaggle/working/runs_v2/' + os.path.basename(src)
    if not os.path.isdir(dst):
        shutil.copytree(src, dst)
    R[k] = dst
    print(k, os.path.basename(dst))
for k in range(5):
    !python train.py --phase test --data-root "{DATA_V3}" --vote 10 --run-dir "{R[k]}"
# 11/23: one ensemble folder per run name, so scoring several models in ONE session does not trip the lock
!python train.py --phase test --ensemble --data-root "{DATA_V3}" --out-dir "/kaggle/working/runs_v2/hust_{NAME}" --run-dir {' '.join(shlex.quote(R[k]) for k in range(5))}
```

Safety locks:
- `train.py` refuses to score a CV run on the old test store (13 bearings), which was used for decisions.
- Each run can be tested only once (`TEST_DONE.json`).

---

## 4. Honest notes for the report

- 0.41 (EfficientNet-B0 v1) remains the official held-out result. Every stage A v3 number is **CV after the test was seen**.
- In each fold, val both picks the best epoch (early stopping) and is reported, so CV numbers are slightly optimistic. The bias
  is the same for every step, so **comparisons between steps** stay fair.
- CWRU Normal has a single physical bearing (split by its 4 loads), so the CWRU normal score does not measure transfer to new
  bearings.
- A5 learns on vectors of training images the model already fits, so its real gain on new data may be smaller.
