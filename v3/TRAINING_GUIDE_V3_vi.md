# Hướng dẫn chạy v3: chuẩn bị, lịch chạy Kaggle và lệnh (gộp, 11/11/2026)

Bản gốc tiếng Việt, giữ để tra cứu. Bản tiếng Anh: `TRAINING_GUIDE_V3.md`. Code hiện tại in `[CV] dropping 13 groups with a negative fold` thay cho `[CV] LOẠI 13 khối`, và `compare_stores.py` in `MATCH` / `DIFFER` thay cho `KHỚP` / `LỆCH`.

Kế hoạch gốc: `results/ke_hoach_cai_thien_v3.md`. Thư mục `code/v3/` là bản v2 cộng thêm các mục đã chốt. Mọi tùy chọn
mới đều **tắt theo mặc định**, nên lệnh v2 cũ vẫn cho kết quả như trước, và best.pt cũ vẫn nạp được.

| File | Thay đổi |
|---|---|
| `prepare_data.py` | Đặc trưng `--feature-set v3` (58 cột). Ảnh `--image-mode phys3`. Order tracking `--order-revs`. Chia `--split-mode cv` + `--holdout-datasets`. Đọc thêm Ottawa/HUST qua `--external-config` |
| `make_cv_folds.py` (mới) | A1: chia khối vòng bi thành 5 fold, phân tầng theo (bộ, lớp, kiểu hư hỏng / cỡ lỗi) |
| `dataset.py` | Chia train/val theo fold; mảng mã vòng bi cho SupCon; SpecAugment tô 0 với ảnh phys3 |
| `model.py` | A3 MixStyle (hook, không thêm tham số); A4 đầu chiếu SupCon; `embed()` cho A5 |
| `loss.py` | A4 `SupConLoss`: cặp dương = cùng lớp, **khác vòng bi** |
| `train.py` | `--cv-folds --fold`, `--mixstyle`, `--supcon`, `--run-tag`, `--phase cvsummary`; valreport lưu `val_probs.npz` |
| `seq_pool.py` (mới) | A5: gated attention pooling trên 10 cửa sổ, so với trung bình softmax |
| `config.py` | Các trường mới tương ứng |

Selftest (đã chạy, PASS cả 4): `python prepare_data.py --selftest`, `python make_cv_folds.py --selftest`,
`python train.py --selftest`, `python seq_pool.py --selftest`.

---

## 1. Chuẩn bị trên Windows (ĐÃ XONG ngày 11/11)

Ghi lại để tra cứu. Các lệnh dưới đây chạy trong PowerShell, mỗi lệnh một dòng.

**1.1 Đặc trưng v3** cho kho ảnh v2 (không tạo lại ảnh):
```powershell
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\codev3
python prepare_data.py --features-only --feature-set v3 --datasets pu --out-dir C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2 --features-out C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\features_v3 --test-noise pool
python prepare_data.py --features-only --feature-set v3 --datasets cwru mfpt --out-dir C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2_cm --features-out C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\features_v3 --test-noise pool
```

Kết quả: kho train_val sạch, PU 230.280 dòng và CWRU+MFPT 39.714 dòng, 0 lỗi, 0 file nhiễu lệch. Kho test (chạy lại với `--test-noise pool` tối 11/11) cũng sạch: 0 lỗi, 0 file nhiễu lệch.

Cảnh báo "402 / 102 nhóm không tìm thấy file gốc" ở lệnh PU là bình thường: đó là các bản ghi CWRU+MFPT trong manifest
`cwt_v2`, và lệnh thứ hai đã tính phần này.

**1.2 Chia fold** (đóng băng, KHÔNG chạy lại):
```powershell
python make_cv_folds.py --data-root C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v2 --k 5 --seed 42 --out cv_folds.csv
```

Kết quả: 55 vòng bi, mỗi fold 333–414 file. PU mỏi thật ở val:
- f0: KA16
- f1: KA22, KI21
- f2: KI18
- f3: KI14
- f4: KA04, KI16

Ball chỉ có 3 vòng bi nên **fold 0 và fold 4 không có ball trong val**. Vì vậy hãy ưu tiên số **gộp out-of-fold**.

**1.3 Upload lên Kaggle:**

| Dataset Kaggle | Nội dung | Đường dẫn |
|---|---|---|
| `codev3` | toàn bộ `*.py` của v3 + `cv_folds.csv` (cùng thư mục với `train.py`) | `/kaggle/input/datasets/hoangphuctrong/codev3/codev3/` |
| `dataset` | ảnh PU (cwt_v2) | `/kaggle/input/datasets/hoangphuctrong/dataset/cwt_v2` |
| `datasetv2` | ảnh CWRU+MFPT (cwt_v2_cm) | `/kaggle/input/datasets/hoangphuctrong/datasetv2/cwt_v2_cm` |
| `hpt123` | đặc trưng **v1** (17 cột) | `/kaggle/input/datasets/hoangphuctrong/hpt123/dataset/` |
| `features-v3` | đặc trưng **v3** (58 cột). **Upload trước Phiên 7**. Tên phải chứa "v3" | thư mục `features_v3` đã nén |

---

## 2. Giai đoạn A trên Kaggle: 25 phiên (+12 phiên so sánh backbone)

### 2.1 Cách làm mỗi phiên

1. Tạo notebook mới hoặc mở bản cũ. Phiên train dùng **GPU T4 x2** và Internet On. Phiên gộp (6, 12, 18, 24) chỉ cần
   **CPU**.
2. **Add Input** theo bảng 2.4.
3. Dán **Ô 1** và **Ô 2** (mục 2.2, 2.3). Chỉ sửa dòng `PHIEN = ...`.
4. Bấm **Save Version → Save & Run All (Commit)**. Tên version lấy từ dòng `TÊN VERSION NÊN ĐẶT` mà Ô 1 in ra.
5. Mỗi phiên train chạy đúng 1 fold, khoảng 2–4 giờ. Nếu phiên chết giữa chừng thì chạy lại đúng `PHIEN` đó.

### 2.2 Ô 1: SETUP

```python
# ======================= CHỈ SỬA CÁC DÒNG NÀY =======================
PHIEN  = 1        # 1..37 (xem bảng 2.4)
F_BEST = 'v1'     # sau phiên 12: đổi thành 'v3' nếu A2 >= A1 + 0,02
GIU_MS = False    # sau phiên 18: True nếu A3 (MixStyle) >= bước tốt nhất + 0,02
GIU_SC = False    # sau phiên 24: True nếu A4 (SupCon) >= bước tốt nhất + 0,02 (chỉ dùng cho phiên 25)
NUM_WORKERS = 2   # số worker đọc ảnh: 2 = ít RAM hơn (chống exit 137), 4 = nhanh hơn
# ====================================================================
import os, glob, shutil, json, shlex

def plan(n):
    ms = ['--mixstyle'] if GIU_MS else []
    final = ms + (['--supcon', '0.2'] if GIU_SC else [])            # công thức cuối của giai đoạn A
    if 1 <= n <= 6:   return 'A1', 'v1', [], 'efficientnet_b0'
    if 7 <= n <= 12:  return 'A2', 'v3', [], 'efficientnet_b0'
    if 13 <= n <= 18: return 'A3', F_BEST, ['--mixstyle'], 'efficientnet_b0'
    if 19 <= n <= 24: return 'A4', F_BEST, ms + ['--supcon', '0.2'], 'efficientnet_b0'
    if n == 25:       return 'A5', F_BEST, final, 'efficientnet_b0'
    if 26 <= n <= 31: return 'M-resnet18', F_BEST, final, 'resnet18'          # so sánh backbone
    if 32 <= n <= 37: return 'M-convnext', F_BEST, final, 'convnext_tiny'
    raise ValueError(f'PHIEN phải trong 1..37, đang là {n}')

STEP, FEAT_SET, FLAGS, MODEL = plan(PHIEN)
START = {**{n: 1 for n in range(1, 25)}, 25: 25, **{n: 26 for n in range(26, 32)}, **{n: 32 for n in range(32, 38)}}[PHIEN]
KIND = 'seqpool' if PHIEN == 25 else ('gop' if (PHIEN - START) % 6 == 5 else 'train')
FOLD = (PHIEN - START) % 6 if KIND == 'train' else -1

def find_input(rel, maxdepth=9):
    out = []
    for d in range(maxdepth + 1):
        out += glob.glob('/kaggle/input/' + '*/' * d + rel)
    return sorted(set(out))

# ---- code v3 ----
news = [p for p in find_input('train.py') if 'phase_cvsummary' in open(p, encoding='utf-8').read()]
assert news, 'Chưa có code v3 -> Add Input dataset code v3'
shutil.rmtree('/kaggle/working/code_v3', ignore_errors=True)
shutil.copytree(os.path.dirname(news[0]), '/kaggle/working/code_v3')
os.chdir('/kaggle/working/code_v3')
CV = '/kaggle/working/code_v3/cv_folds.csv'
assert os.path.isfile(CV), 'Thiếu cv_folds.csv trong dataset code -> upload cùng code'

# ---- ảnh ----
DATA  = '/kaggle/input/datasets/hoangphuctrong/dataset/cwt_v2'
EXTRA = '/kaggle/input/datasets/hoangphuctrong/datasetv2/cwt_v2_cm'

# ---- đặc trưng vật lý ----
if FEAT_SET == 'v1':
    SRC, FEAT = '/kaggle/input/datasets/hoangphuctrong/hpt123/dataset', '/kaggle/working/feat_v1'
    for root in ('cwt_v2', 'cwt_v2_cm'):
        for store in ('train_val', 'test'):
            dst = f'{FEAT}/{root}/{store}/features_{store}.csv'
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(f'{SRC}/{root}/features_{store}.csv', dst)
else:
    FEAT = '/kaggle/input/datasets/hoangphuctrong/features-v3/features_v3'   # đặc trưng v3 (58 cột)
    f0 = f'{FEAT}/cwt_v2/train_val/features_train_val.csv'
    assert os.path.isfile(f0), f'Không thấy {f0} -> Add Input dataset features-v3'
    ncol = len(open(f0, encoding='utf-8').readline().split(','))
    assert ncol >= 50, f'{f0} chỉ có {ncol} cột -> đặc trưng v2 cũ, không phải v3 (58)'
    print('Đặc trưng v3:', ncol - 1, 'cột')
for root in ('cwt_v2', 'cwt_v2_cm'):
    p = f'{FEAT}/{root}/train_val/features_train_val.csv'
    print('OK   ' if os.path.isfile(p) else 'THIẾU', p)

# ---- lệnh và tên run ----
TAG  = {'v1': 'f1', 'v3': 'f3'}[FEAT_SET]
BASE = ['--data-root', DATA, '--extra-roots', EXTRA, '--features-dir', FEAT, '--models', MODEL,
        '--input-mode', 'hybrid', '--cbam', 'none', '--epochs', '15', '--patience', '5', '--seed', '42',
        '--cv-folds', CV, '--run-tag', TAG, '--num-workers', str(NUM_WORKERS)] + FLAGS
def q(args): return ' '.join(shlex.quote(a) for a in args)
NAME = f'{MODEL}_cbam-none_hybrid' + ('_ms' if '--mixstyle' in FLAGS else '') + \
       (f"_sc{float(FLAGS[FLAGS.index('--supcon') + 1]):g}" if '--supcon' in FLAGS else '') + f'_{TAG}'

def find_runs():
    hits = glob.glob(f'/kaggle/working/runs_v2/{NAME}_cv*_2*/best.pt') + find_input(f'{NAME}_cv*_2*/best.pt')   # tìm ở mọi cấp, kể cả thư mục có dấu cách
    out = {}
    for h in sorted(hits):
        k = int(os.path.basename(os.path.dirname(h)).split('_cv')[1].split('_')[0])
        out[k] = os.path.dirname(h)
    return out

print(f'\nPHIÊN {PHIEN}: model {MODEL} | bước {STEP} | việc: {KIND} | fold: {FOLD if FOLD >= 0 else "-"} | đặc trưng {FEAT_SET} | FLAGS {FLAGS}')
print('Tên run:', NAME + (f'_cv{FOLD}_<thời gian>' if KIND == 'train' else '_cv*'))
print('Đã có fold:', sorted(find_runs()))
print('TÊN VERSION NÊN ĐẶT:', f'v3-{STEP}-' + (f'fold{FOLD}' if KIND == 'train' else 'cv' if KIND == 'gop' else 'seqpool'))
```

### 2.3 Ô 2: CHẠY (không cần sửa gì)

```python
if KIND == 'train':
    !python train.py {q(BASE)} --fold {FOLD}
    r = find_runs()[FOLD]
    print('RUN:', r)
    !python train.py --phase valreport --data-root {DATA} --extra-roots "{EXTRA}" --features-dir "{FEAT}" --run-dir "{r}"

elif KIND == 'gop':
    R = find_runs()
    assert sorted(R) == [0, 1, 2, 3, 4], f'Mới có fold {sorted(R)} -> Add Input đủ 5 version train của bước {STEP}'
    RUNS = ' '.join(shlex.quote(R[k]) for k in range(5))   # bọc nháy: đường dẫn có dấu cách vẫn chạy
    !python train.py --phase cvsummary --run-dir {RUNS}

else:   # phiên 25: A5 attention pooling cho 5 fold của công thức cuối
    R = find_runs()
    assert sorted(R) == [0, 1, 2, 3, 4], f'Mới có fold {sorted(R)} -> Add Input đủ 5 version của công thức cuối'
    for k in range(5):
        r = R[k]
        !python seq_pool.py --data-root {DATA} --extra-roots "{EXTRA}" --features-dir "{FEAT}" --run-dir "{r}" --out-dir /kaggle/working/runs_v2 --num-workers {NUM_WORKERS}
```

### 2.4 Lịch 37 phiên: Add Input và output

Phiên 1–25 là giai đoạn A (bắt buộc làm A1, A2). Phiên 26–37 (tùy chọn) so sánh 3 backbone với công thức cuối.

Phiên nào cũng cần 3 input cố định: `codev3`, `dataset`, `datasetv2`. Cột "Thêm" chỉ ghi phần thêm vào.

| PHIEN | Bước | Việc | Thêm Input | Tên version | Output (trong `/kaggle/working/runs_v2/`) |
|---|---|---|---|---|---|
| 1 | A1 | train fold 0 | `hpt123` | `v3-A1-fold0` | `efficientnet_b0_cbam-none_hybrid_f1_cv0_<thời gian>/` |
| 2 | A1 | train fold 1 | `hpt123` | `v3-A1-fold1` | `..._hybrid_f1_cv1_<thời gian>/` |
| 3 | A1 | train fold 2 | `hpt123` | `v3-A1-fold2` | `..._hybrid_f1_cv2_<thời gian>/` |
| 4 | A1 | train fold 3 | `hpt123` | `v3-A1-fold3` | `..._hybrid_f1_cv3_<thời gian>/` |
| 5 | A1 | train fold 4 | `hpt123` | `v3-A1-fold4` | `..._hybrid_f1_cv4_<thời gian>/` |
| 6 | A1 | **gộp** (CPU) | `hpt123` + output `v3-A1-fold0..4` | `v3-A1-cv` | `cv_efficientnet_b0_cbam-none_hybrid_f1/` |
| 7–11 | A2 | train fold 0–4 | `features-v3` | `v3-A2-fold0..4` | `..._hybrid_f3_cv{0..4}_<thời gian>/` |
| 12 | A2 | **gộp** (CPU) | `features-v3` + output `v3-A2-fold0..4` | `v3-A2-cv` | `cv_..._hybrid_f3/` |
| 13–17 | A3 | train, MixStyle | đặc trưng theo `F_BEST` | `v3-A3-fold0..4` | `..._hybrid_ms_{f}_cv{0..4}_<thời gian>/` |
| 18 | A3 | **gộp** (CPU) | + output `v3-A3-fold0..4` | `v3-A3-cv` | `cv_..._hybrid_ms_{f}/` |
| 19–23 | A4 | train, SupCon 0,2 | đặc trưng theo `F_BEST` | `v3-A4-fold0..4` | `..._hybrid[_ms]_sc0.2_{f}_cv{0..4}_<thời gian>/` |
| 24 | A4 | **gộp** (CPU) | + output `v3-A4-fold0..4` | `v3-A4-cv` | `cv_..._sc0.2_{f}/` |
| 25 | A5 | attention pooling (GPU) | đặc trưng theo `F_BEST` + output 5 fold của công thức cuối | `v3-A5-seqpool` | `<run fold k>_seqpool_weights/` (5 thư mục) |
| 26–30 | M-resnet18 | train resnet18, fold 0–4, công thức cuối | đặc trưng theo `F_BEST` | `v3-M-resnet18-fold0..4` | `resnet18_cbam-none_hybrid[_ms][_sc0.2]_{f}_cv{0..4}_<thời gian>/` |
| 31 | M-resnet18 | **gộp** (CPU) | đặc trưng theo `F_BEST` + output `v3-M-resnet18-fold0..4` | `v3-M-resnet18-cv` | `cv_resnet18_cbam-none_hybrid..._{f}/` |
| 32–36 | M-convnext | train convnext_tiny, fold 0–4, công thức cuối (4–6 giờ/phiên) | đặc trưng theo `F_BEST` | `v3-M-convnext-fold0..4` | `convnext_tiny_cbam-none_hybrid[_ms][_sc0.2]_{f}_cv{0..4}_<thời gian>/` |
| 37 | M-convnext | **gộp** (CPU) | đặc trưng theo `F_BEST` + output `v3-M-convnext-fold0..4` | `v3-M-convnext-cv` | `cv_convnext_tiny_cbam-none_hybrid..._{f}/` |

Ghi chú cho bảng:
- `{f}` là `f1` nếu `F_BEST='v1'`, hoặc `f3` nếu `F_BEST='v3'`.
- "Đặc trưng theo `F_BEST`" nghĩa là thêm `hpt123` nếu dùng v1, hoặc `features-v3` nếu dùng v3.
- Cách add output: Add Input → tab **Your Work** → notebook v3 → chọn đúng **version**.

Nội dung từng thư mục output:
- **Phiên train:** `best.pt`, `history.csv`, `config_used.json`, `val_summary.csv`, `val_by_group.csv`, `val_probs.npz`.
- **Phiên gộp:** `cv_summary.csv` (trung bình ± độ lệch) và `cv_oof_by_group.csv` (từng vòng bi, gộp out-of-fold).
- **Phiên 25:** `seq_pool_results.csv` (mean-softmax vs attention theo SNR / bộ) và `seq_pool.pt`.

### 2.4b Ghi chú cho phiên 26–37 (so sánh backbone)

- Chỉ làm sau khi `F_BEST`, `GIU_MS`, `GIU_SC` đã chốt (sau phiên 24, hoặc sau phiên 12 nếu dừng sớm). Ô 1 tự lấy công
  thức cuối và chỉ đổi model; Ô 2 giữ nguyên.
- EfficientNet-B0 không cần train lại: dùng kết quả gộp của bước tốt nhất.
- Cùng 5 fold, cùng công thức nên so sánh công bằng; hơn từ 0,02 trở lên mới coi là khác.

### 2.5 Quyết định sau mỗi phiên gộp (gửi mình bảng in ra)

So sánh dòng `vote 10, all` của bước mới với bước tốt nhất trước đó. Chỉ giữ thay đổi nếu tăng **từ 0,02 trở lên**.

| Sau phiên | Điều kiện | Sửa trong Ô 1 |
|---|---|---|
| 12 | A2 ≥ A1 + 0,02 | `F_BEST = 'v3'` (ngược lại giữ `'v1'`) |
| 18 | A3 ≥ bước tốt nhất + 0,02 | `GIU_MS = True` |
| 24 | A4 ≥ bước tốt nhất + 0,02 | `GIU_SC = True` |

Nếu GPU không đủ, có thể dừng sau phiên 12 (A1 + A2). Như vậy vẫn đủ số liệu cho báo cáo.

---

## 3. Giai đoạn B: tạo lại ảnh MỘT lần (sau khi giai đoạn A xong)

### 3.0 Cần từ bạn trước khi chạy

Script **dừng hẳn** nếu thiếu cấu hình của Ottawa/HUST, vì quy tắc dự án là không đoán thông số. Mình cần:
1. Cây thư mục sau khi giải nén: `tree /F <thư mục Ottawa> > ottawa.txt`, tương tự cho HUST. Gửi 2 file txt.
2. Hình học vòng bi từ bài báo hoặc trang dữ liệu: số bi, đường kính bi, đường kính vòng chia. Ottawa cần mã vòng bi;
   HUST cần thông số cho 6204–6208.

Từ đó mình viết file `external_datasets.json`, đặt cạnh `prepare_data.py`. Mẫu:

```json
{"hust": {"file_regex": "...", "label_map": {"...": "inner"}, "geometry": {"6204": [8, 7.94, 33.5]}}}
```

Các số trong mẫu chỉ là ví dụ định dạng, chưa phải số thật.

### 3.1 Tạo kho ảnh v3 (PowerShell, mỗi lệnh MỘT dòng, không dùng `^`)

Chạy trong thư mục code v3. Thay `<OTTAWA>` và `<HUST>` bằng thư mục đã giải nén.

```powershell
python prepare_data.py --datasets cwru mfpt pu ottawa hust --split-mode cv --holdout-datasets hust --image-mode phys3 --test-noise pool --max-windows-per-file 20 --ottawa-dir "<OTTAWA>" --hust-dir "<HUST>" --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --workers 6
python prepare_data.py --features-only --feature-set v3 --datasets cwru mfpt pu ottawa hust --test-noise pool --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3"
python make_cv_folds.py --data-root "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --k 5 --seed 42 --base cv_folds.csv --out cv_folds_v3.csv
```

- `--max-windows-per-file 20`: giống kho v2 (PU 120 ảnh/file = 20 cửa sổ x 6 mức SNR). Kiểm tra lại trong
  `cwt_v2\prepare_info.json` trước khi chạy; nếu khác thì dùng đúng số ở đó.
- Đặc trưng: giai đoạn A đã chốt **v3** (A2 0.799 > A1 0.771 + 0.02).

- `--split-mode cv`: mọi vòng bi (kể cả 13 vòng bi test cũ) vào kho train_val với nhiễu trắng.
  HUST vào kho test, dùng bể 130 file nhiễu (`pool`), giống kho test cũ.
- `phys3`:
  - Kênh R là log-năng lượng CWT, cắt theo thang cố định tính trên train (`phys3_calib.json`, đóng băng).
  - Kênh G là TKEO rồi CWT.
  - Kênh B là bản min-max của R.
  - **Kiểm tra trước khi tạo cả kho:** so vài ảnh K002 với K004 và KI04 ở mức sạch. Ảnh lành phải tối hơn rõ.
- Order tracking (`--order-revs 4`) là ưu tiên thấp. Chỉ thử nếu còn thời gian, và tạo vào một thư mục kho riêng.

### 3.2 Train trên Kaggle

Upload lên Kaggle (cập nhật 16/11):
- Dataset ảnh: cả thư mục `cwt_v3` (gồm `train_val/`, `test/`, `folds.csv`, `phys3_calib.json`, `prepare_info.json`; hai file
  `features_*.csv` nằm sẵn trong `train_val/` và `test/` nên KHÔNG cần dataset đặc trưng riêng).
- Dataset code: thư mục `v3` mới nhất, có `cv_folds_v3.csv` và `external_datasets.json`.

Hai bước, mỗi bước 5 phiên train + 1 phiên gộp (có thể chạy song song trên 2 tài khoản):
- `B1`: ảnh phys3, bộ `cwru mfpt pu`. Đo riêng tác dụng của ảnh phys3.
- `B2`: thêm `ottawa`. Đo tác dụng của dữ liệu ngoài.

Lưu ý khi so với A2: kho v3 chia theo `cv`, nên 13 vòng bi test cũ nay cũng nằm trong tập train. Vì vậy chỉ so trên 55 vòng bi cũ
(cùng fold val với A2) và ghi rõ trong báo cáo là B có thêm 13 vòng bi train.

**Ô 1 (giai đoạn B)**

```python
# ======================= CHỈ SỬA CÁC DÒNG NÀY =======================
BUOC = 'J2'       # 22/11: J2 = CÔNG THỨC CUỐI (đã chấm HUST cho efficientnet_b0)
                  # ảnh phys3: 'B1' = cwru mfpt pu | 'B2' = thêm ottawa
                  # ảnh jet (hướng A, 18/11): 'J1' = cwru mfpt pu | 'J2' (21/11) = J0 + ottawa (cv_folds_v3_j0.csv)
                  # 'J0' (19/11) = như J1 nhưng BỎ 13 vòng bi test cũ khỏi train (cv_folds_v3_j0.csv)
MODEL = 'efficientnet_b0'   # 'efficientnet_b0' | 'resnet18' | 'convnext_tiny' (mỗi model 5 fold, 1 phiên/fold)
FOLD = 0          # 0..4 = train fold đó | -1 = phiên gộp | -2 = chấm chéo Ottawa (chỉ cho B1/J1/J0)
                  # -3 = chấm 13 vòng bi bị loại (chỉ cho J0/J2)
NUM_WORKERS = 2
# ====================================================================
import os, glob, shutil, json, shlex

def find_input(rel, maxdepth=9):
    out = []
    for d in range(maxdepth + 1):
        out += glob.glob('/kaggle/input/' + '*/' * d + rel)
    return sorted(set(out))

# ---- code v3 ----
news = [p for p in find_input('train.py') if 'def phase_crossreport' in open(p, encoding='utf-8').read()]
assert news, 'Chưa có code v3 bản 18/11 (có crossreport) -> Add Input dataset code v3 mới'
shutil.rmtree('/kaggle/working/code_v3', ignore_errors=True)
shutil.copytree(os.path.dirname(news[0]), '/kaggle/working/code_v3')
os.chdir('/kaggle/working/code_v3')
CV = '/kaggle/working/code_v3/' + ('cv_folds_v3_j0.csv' if BUOC in ('J0', 'J2') else 'cv_folds_v3.csv')   # 21/11: J0 thắng J1 -> J2 dựng trên J0
assert os.path.isfile(CV), f'Thiếu {os.path.basename(CV)} trong dataset code'

# ---- kho ảnh v3 (tự tìm theo prepare_info.json; B* = phys3, J* = jet) ----
ANH = {'B': 'phys3', 'J': 'jet'}[BUOC[0]]
roots = [os.path.dirname(p) for p in find_input('prepare_info.json')
         if json.load(open(p, encoding='utf-8')).get('image_mode', 'jet') == ANH
         and json.load(open(p, encoding='utf-8')).get('split_mode') == 'cv']
assert len(roots) == 1, f'Cần đúng 1 kho v3 ảnh {ANH} trong Input, đang thấy: {roots}'
DATA_V3 = roots[0]
info = json.load(open(f'{DATA_V3}/prepare_info.json', encoding='utf-8'))
assert info.get('split_mode') == 'cv' and info.get('holdout') == ['hust'], info
for store in ('train_val', 'test'):
    p = f'{DATA_V3}/{store}/features_{store}.csv'
    assert os.path.isfile(p), f'Thiếu {p}'
    assert len(open(p, encoding='utf-8').readline().split(',')) >= 50, f'{p} không phải đặc trưng v3'

# ---- lệnh và tên run ----
assert MODEL in ('efficientnet_b0', 'resnet18', 'convnext_tiny'), MODEL
DS = {'B1': ['cwru', 'mfpt', 'pu'], 'B2': ['cwru', 'mfpt', 'pu', 'ottawa'],
      'J0': ['cwru', 'mfpt', 'pu'], 'J1': ['cwru', 'mfpt', 'pu'], 'J2': ['cwru', 'mfpt', 'pu', 'ottawa']}[BUOC]
TAG = BUOC + 'f3'
KIND = {-1: 'gop', -2: 'cheo', -3: 'loai'}.get(FOLD, 'train')
assert KIND != 'cheo' or 'ottawa' not in DS, 'Chấm chéo Ottawa chỉ cho bước KHÔNG train trên Ottawa (B1, J1)'
assert (KIND == 'loai') <= (BUOC in ('J0', 'J2')), 'FOLD = -3 chỉ dùng cho J0/J2'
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

print(f'MODEL {MODEL} | BƯỚC {BUOC} | việc: {KIND} | fold: {FOLD if FOLD >= 0 else "-"} | bộ: {DS}')
print('Kho ảnh:', DATA_V3, '| image_mode:', info.get('image_mode', 'jet'))
print('Đã có fold:', sorted(find_runs()))
SHORT = {'efficientnet_b0': '', 'resnet18': 'r18-', 'convnext_tiny': 'cnx-'}[MODEL]
print('TÊN VERSION NÊN ĐẶT:', f'v3-{BUOC}-{SHORT}' + {'train': f'fold{FOLD}', 'gop': 'cv', 'cheo': 'cheo-ottawa',
                                              'loai': 'cham-13'}[KIND])
```

**Ô 2 (giai đoạn B)**

```python
if KIND == 'train':
    !python train.py {q(BASE)} --fold {FOLD}
    r = find_runs()[FOLD]
    print('RUN:', r)
    !python train.py --phase valreport --data-root "{DATA_V3}" --run-dir "{r}"
else:
    R = find_runs()
    if KIND != 'loai':
        assert sorted(R) == [0, 1, 2, 3, 4], f'Mới có fold {sorted(R)} -> Add Input đủ 5 version train của bước {BUOC}'
    RUNS = ' '.join(shlex.quote(R[k]) for k in sorted(R))
    if KIND == 'loai':      # J0: các fold đã có chấm 13 vòng bi test cũ (chưa từng train), trung bình softmax các fold
        print('Chấm bằng các fold:', sorted(R))
        !python train.py --phase crossreport --cross-excluded --data-root "{DATA_V3}" --num-workers {NUM_WORKERS} --run-dir {RUNS}
    elif KIND == 'gop':
        !python train.py --phase cvsummary --run-dir {RUNS}
    else:   # chấm chéo giàn: 5 model chấm Ottawa (chưa từng train) + ensemble 5 fold
        !python train.py --phase crossreport --cross-datasets ottawa --data-root "{DATA_V3}" --num-workers {NUM_WORKERS} --run-dir {RUNS}
```

Phiên chấm chéo (`FOLD = -2`) ghi vào `/kaggle/working/runs_v2/cross_ottawa_<tên run>/`: `val_by_group.csv`,
`val_summary.csv`, `val_probs.npz` của ensemble và `<run>_cross_probs.npz` của từng fold. Ottawa trong kho `train_val`
mang nhiễu trắng (HUST mang nhiễu môi trường), nên con số so được với HUST là mức `clean`. Sau khi đã xem kết quả,
Ottawa là tập phát triển, không còn là tập test.

### 3.1b Hướng A (18/11): tạo lại kho v3 bằng ảnh jet

B1 (phys3) kém A2. Kho jet giữ nguyên chia tập, fold, đặc trưng; chỉ đổi ảnh. Trên Windows, mỗi lệnh MỘT dòng:

```powershell
python prepare_data.py --datasets cwru mfpt pu ottawa hust --split-mode cv --holdout-datasets hust --image-mode jet --test-noise pool --max-windows-per-file 20 --ottawa-dir "C:\Users\Admin\Downloads\Ottawa" --hust-dir "C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset" --out-dir "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3_jet" --workers 6 --min-free-gb 28
python -X utf8 compare_stores.py --old "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3" --new "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\cwt_v3_jet" --copy-features
```

- Lệnh 2 in `KHỚP` cho `folds.csv`, hai manifest và `prepare_info.json` thì đã chép xong đặc trưng; `cv_folds_v3.csv`
  dùng lại nguyên. Nếu `LỆCH` thì chạy lệnh `--features-only` (mục 3.1) với `--out-dir` là kho jet.
- Tùy chọn: thêm `--ref-v2 "<cwt_v2>" "<cwt_v2_cm>" --images 300` để so điểm ảnh với kho jet cũ của giai đoạn A.
- Upload `cwt_v3_jet` thành dataset Kaggle mới, rồi dùng Ô 1 với `BUOC = 'J1'` (hoặc `'J2'`).

Luật chọn (đặt trước, so trên 55 vòng bi cũ, vote 10 gộp out-of-fold, mình tính từ `val_probs.npz`):
1. J1 không kém A2 quá 0,02 -> dùng kho jet. J1 cũng kém -> nguyên nhân là 13 vòng bi thêm: dừng lại bàn.
2. (Sửa 21/11, J0 đã thắng J1 +.030 trên 68 vòng bi.) J2 = J0 + Ottawa, cùng `cv_folds_v3_j0.csv`. J2 là công thức cuối nếu không kém J0 quá 0,02 trên 55 vòng bi cũ; ngược lại J0. Trước J2 chạy `BUOC='J0'`, `FOLD=-2` (chấm chéo Ottawa) làm mốc.
3. Tác dụng của phys3 trong báo cáo = B1 - J1.

KHÔNG chạy `--phase test` (mục 3.3) cho tới khi đã chốt công thức cuối (B1, B2, J1 hoặc J2).

### 3.1c Bước J0 (19/11): J1 bỏ 13 vòng bi test cũ khỏi train

B1 và J1 cùng kém A2 khoảng 0,05 trên 43 vòng bi chung, và tụt ở cùng các vòng bi (IR_21 thành ball; KI05, KI07,
mfpt IRF_vload_1 thành normal). Nghi phạm là 13 vòng bi test cũ nay nằm trong train. J0 kiểm tra điều này.

1. Trên Windows, trong thư mục code v3 có cả `cv_folds_v3.csv` và `cv_folds.csv` (55 khối của giai đoạn A):
   ```powershell
   python -X utf8 make_j0_folds.py --cv cv_folds_v3.csv --base cv_folds.csv --out cv_folds_v3_j0.csv
   ```
   Phải in đúng 13 dòng `fold -1`. Upload version mới của dataset code có `cv_folds_v3_j0.csv` và `make_j0_folds.py`.
2. Ô 1: `BUOC = 'J0'`, chạy `FOLD = 0` và `FOLD = 3` trước (2 phiên). Log train phải có dòng `[CV] LOẠI 13 khối`.
3. Luật đọc kết quả (đặt trước): J0 đưa IR_21 về >= .8 và KI07 về >= .4 -> thủ phạm là 13 vòng bi; khi đó chạy nốt
   fold 1, 2, 4. J0 vẫn tụt -> thủ phạm là khác biệt khi tạo kho v3, dừng lại soi tiếp.
4. Khi đủ 5 fold: phiên gộp (`FOLD = -1`) và phiên chấm 13 vòng bi (`FOLD = -3`, Add Input đủ 5 version train J0).
   So J0 với J1 trên CẢ 68 vòng bi: J1 chấm 13 vòng bi bằng CV, J0 chấm chúng như tập ngoài. Luật: giữ J1 (giữ 13
   vòng bi) trừ khi J0 hơn J1 từ 0,02 trở lên trên 68 vòng bi. J2 tạm dừng cho tới khi có kết luận này. KẾT QUẢ 21/11: J0 .808, J1 .778 -> J0 thắng, J2 dựng trên J0.

### 3.3 Chấm HUST MỘT lần

Con số chính thức trên HUST là **ensemble 5 fold**. Quy định này được chốt ngay từ bây giờ, trước khi thấy kết quả.

CHỐT 22/11/2026 00:58 (giờ VN), trước khi chấm HUST: kết quả chính thức = ensemble 5 fold **J2**. J0 chấm HUST chỉ là thí nghiệm phụ ("thêm Ottawa có giúp sang giàn thứ ba không"), không thay J2 dù cao hơn.

```python
# Chạy Ô 1 (đặt BUOC = 'J2' hoặc 'J0'), KHÔNG chạy Ô 2, rồi chạy ô này. Mỗi BUOC một phiên riêng.
# /kaggle/input chỉ đọc -> chép 5 run sang /kaggle/working trước (phase test ghi test/ và TEST_DONE.json vào run).
R0 = find_runs()
assert sorted(R0) == [0, 1, 2, 3, 4], f'Mới có fold {sorted(R0)} -> Add Input đủ 5 version train của bước {BUOC}'
R = {}
for k, src in R0.items():
    dst = '/kaggle/working/runs_v2/' + os.path.basename(src)
    if not os.path.isdir(dst):
        shutil.copytree(src, dst)
    R[k] = dst
    print(k, os.path.basename(dst))
for k in range(5):
    !python train.py --phase test --data-root "{DATA_V3}" --vote 10 --run-dir "{R[k]}"
# 23/11: thư mục ensemble riêng theo tên run -> chấm nhiều model trong CÙNG một phiên không bị khóa nhầm
!python train.py --phase test --ensemble --data-root "{DATA_V3}" --out-dir "/kaggle/working/runs_v2/hust_{NAME}" --run-dir {' '.join(shlex.quote(R[k]) for k in range(5))}
```

Các khóa an toàn:
- `train.py` chặn chấm run CV trên kho test cũ (13 vòng bi), vì kho đó đã được dùng để ra quyết định.
- Mỗi run chỉ được test một lần (`TEST_DONE.json`).

---

## 4. Ghi chú trung thực cho báo cáo

- 0,41 (EfficientNet-B0 v1) vẫn là kết quả held-out chính thức. Mọi số của v3 ở giai đoạn A là **CV sau khi đã xem test**.
- Trong mỗi fold, val vừa dùng để chọn epoch tốt nhất (early stopping) vừa dùng để báo cáo, nên số CV hơi lạc quan.
  Độ lạc quan này như nhau cho mọi bước, nên **so sánh giữa các bước** vẫn công bằng.
- CWRU Normal chỉ có 1 vòng bi vật lý (chia theo 4 mức tải), nên điểm của lớp normal ở CWRU không đo khả năng tổng quát
  sang vòng bi mới.
- A5 học trên vector của ảnh train mà mô hình đã khớp, nên lợi ích thật có thể nhỏ hơn trên dữ liệu mới.
