# AIP491 v4.1 – Hướng dẫn chạy (xử lý dữ liệu → train → chọn mô hình → chấm HUST)

> **v4.2 (09/12/2026):** các bước chấm nhiễu trắng và mô hình hybrid nằm trong `HUONG_DAN_V42.md` (chạy theo tên phiên).

Cập nhật 07/12/2026. Code gồm **2 phần**. Giữ nguyên 4 thư mục đặt **cạnh nhau** trong cùng một thư mục cha,
vì các script tìm nhau theo đường dẫn tương đối (`../pipeline`, `../data_audit`).

```
AIP491_v41_code\
├─ HUONG_DAN_CHAY.md        ← file này
│
│  PHẦN 1 – XỬ LÝ DỮ LIỆU
├─ data_audit\              kiểm kê dữ liệu thô (đã chạy 01/12)
│    audit_data.py            đọc 5 bộ, gán nhãn, ghi audit_files.csv
│    visualize_data.py        vẽ hình minh họa dữ liệu (không bắt buộc)
├─ data_split\              chia 5 fold theo vòng bi (đã chạy và KHÓA 04/12)
│    make_folds.py, ve_hinh_fold.py
│    split_out\               files_folds.csv (SHA256 1c363ae5…), rounds.csv, fold_report.md, kiem_tra_fold.png
├─ pipeline\                kho cửa sổ 1D + CWT dùng chung (train dùng lại các file này)
│    cwt_core.py              resample 12 kHz, cắt cửa sổ, trộn nhiễu, z-score, co giãn, CWT GPU, ảnh 224×224
│    noise.py                 nhiễu trắng / nhiễu môi trường (130 file)
│    build_store.py           dữ liệu thô → store_v41 (chạy 1 lần)
│    dataset.py               đọc kho, chia vòng, gọt PU, lấy mẫu cân bằng, Dataset
│    preview_batch.py         xem thử ảnh và thống kê lô train
│    selftest.py              36 kiểm tra
│    files_folds.csv, audit_files.csv   bản khóa, build_store.py đọc từ đây
│
│  PHẦN 2 – TRAIN
└─ model\
     cbam.py, models.py       CBAM có cổng + 4 backbone
     engine.py, evaluate.py   tiện ích, đánh giá, macro-F1 (không cần sklearn)
     train.py                 train 1 mô hình × 1 vòng, chấm fold test
     summarize.py             gộp kết quả, áp quy tắc chọn 4.5, KHÓA selection.json
     score_hust.py            chấm HUST ĐÚNG 1 LẦN
     chi_so_phu.py            chỉ số phụ (đều 4 bộ, vote10) để báo cáo, có cột cấp 1 / cấp 2
     known_split.py           chia CẤP 1 (vòng bi đã biết, bản ghi mới)
     baseline_dac_trung.py    kiểm tra chẩn đoán: mô hình đơn giản trên đặc trưng RMS, kurtosis, phổ bao
     phan_tich_theo_bo.py     phân tích theo bộ, ma trận nhầm lẫn, vòng bi sai nhiều
     check_zero_power.py      chẩn đoán cửa sổ / đoạn nhiễu công suất 0
     selftest_model.py        64 kiểm tra
     kaggle_run.ipynb         notebook Kaggle
     luu_tru/chay_dot_A.bat   chạy pha A trên máy (Windows) nếu không dùng Kaggle
```

> Mỗi file chỉ để **một chỗ**. Không chép file của `model\` vào `pipeline\` (hoặc ngược lại): bản cũ sẽ bị gọi nhầm.

---

## 0. Cài đặt (1 lần)

```
pip install numpy scipy pandas pywavelets matplotlib torch torchvision
```

- Trên máy Windows của bạn **không import scikit-learn** (NumPy 1.26 + pyarrow bị xung đột). Code đã không dùng sklearn.
- Mở **Anaconda Prompt**, `cd` vào đúng thư mục trước khi chạy từng lệnh dưới đây.

---

## PHẦN 1 – XỬ LÝ DỮ LIỆU

### Bước 1.1 – Kiểm kê (ĐÃ CHẠY 01/12, chỉ chạy lại nếu dữ liệu thô thay đổi)

```
cd AIP491_v41_code\data_audit
python audit_data.py --out ket_qua_kiem_ke
```
Đường dẫn 5 bộ mặc định là đường dẫn trên máy bạn (đổi bằng `--cwru`, `--mfpt`, `--pu`, `--ottawa`, `--hust`).
Kết quả: `audit_files.csv`, `audit_summary.csv`, `audit_report.md`. Script **chỉ đọc**, không sửa dữ liệu gốc.

### Bước 1.2 – Chia 5 fold theo vòng bi (ĐÃ KHÓA, KHÔNG chạy lại)

```
cd ..\data_split
python make_folds.py --audit-csv ..\data_audit\ket_qua_kiem_ke\audit_files.csv --out split_out
```
Chỉ để tái lập. Kết quả phải ra đúng SHA256 `1c363ae5…` của `files_folds.csv`; khác là có gì đó đã đổi.
Bước này **chưa** gọt PU: hình `kiem_tra_fold.png` đếm toàn bộ cửa sổ.

### Bước 1.3 – Kiểm tra pipeline

```
cd ..\pipeline
python selftest.py
```
Phải in `SELFTEST PASS (36 kiem tra)`.

### Bước 1.4 – Tạo kho cửa sổ 1D (ĐÃ CHẠY 06/12; chỉ chạy lại nếu mất kho)

```
python build_store.py --out store_v41
```
- Thư mục nhiễu mặc định `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master` (đổi bằng `--noise-root`).
- Script dừng nếu `files_folds.csv` khác bản khóa hoặc file gốc đã đổi so với lúc kiểm kê.
- Kết quả đúng: **125,201 cửa sổ**, `manifest.csv` SHA256 `ad38e16b…`, noise bank **130 file**, khoảng 1 GB.
- `store_v41\` gồm: `windows.f32`, `manifest.csv`, `noise_bank.npz`, `store_info.json`.

### Bước 1.5 – Xem thử (không bắt buộc)

```
python dataset.py --store store_v41               # thống kê 5 vòng
python preview_batch.py --store store_v41 --round 1   # ảnh CWT đã tăng cường + thống kê lô
cd ..\model
python check_zero_power.py --store ..\pipeline\store_v41   # kỳ vọng: 0 cửa sổ công suất 0; 5/130 file nhiễu có đoạn lặng (đã xử lý)
```

---

## PHẦN 2 – TRAIN

### Bước 2.1 – Kiểm tra phần train

```
cd AIP491_v41_code\model
python selftest_model.py
```
Phải in `SELFTEST MODEL PASS (86 kiem tra)` (chạy trên CPU, vài phút; từ v4.2).

### Bước 2.2 – Chuẩn bị Kaggle (khuyến nghị)

1. Dataset riêng tư cho **kho**: tải cả thư mục `store_v41` (4 file).
2. Dataset riêng tư cho **code**: tải 2 thư mục `pipeline\` (chỉ các file `.py`) và `model\`.
   Mỗi lần code đổi: vào dataset code → **New Version** → tải file mới lên.
3. Mở `kaggle_run.ipynb` trên Kaggle → **Add Input** 2 dataset trên → **Accelerator = GPU**, **Internet = On**.
4. Notebook tự tìm thư mục theo nội dung file, không phụ thuộc tên dataset.

Ô tham số (ô duy nhất cần sửa):
```python
BACKBONE = "resnet18"        # resnet18 | efficientnet_b0 | convnext_tiny | resnet50
ROUNDS   = [0, 1, 2, 3, 4]   # các vòng chạy lần lượt trong phiên
EXTRA    = ""                # tham số thêm cho train.py
SESSION_H = 11.5             # Kaggle GPU tối đa 12 h/phiên
```
Bấm **Save Version → Save & Run All (Commit)**. Xong thì vào tab Output tải `ket_qua_<BACKBONE>.zip`.
Vòng nào đã xong thì phiên sau tự bỏ qua. Mỗi vòng khoảng 25–35 phút (T4/P100) với ResNet18 / EffNet-B0.

### Bước 2.3 – Pha A: 3 mô hình × 5 vòng (đang làm)

| Lần | BACKBONE | ROUNDS | EXTRA |
|---|---|---|---|
| 1 | `resnet18` | `[0,1,2,3,4]` | `""` |
| 2 | `efficientnet_b0` | `[0,1,2,3,4]` | `""` |
| 3 | `convnext_tiny` | `[0,1,2,3,4]` | `""` |

Chạy trên máy thay vì Kaggle: `luu_tru/chay_dot_A.bat` (chép ra cạnh `train.py` trước khi chạy) (cần `..\pipeline\store_v41`; chạy lại bao nhiêu lần cũng được, tự tiếp tục từ `last.pt`).
Lệnh lẻ: `python train.py --store ..\pipeline\store_v41 --backbone resnet18 --round 0`.

**Chạy thử** (`EXTRA="--epochs 2 --samples 4000"`) tự có đuôi `_thu` và **không** được tính vào kết quả.

### Bước 2.4 – Gộp kết quả và CHỐT mô hình thắng

1. Giải nén mọi file `ket_qua_*.zip` vào **một** thư mục `model\runs\` (mỗi lần chạy là 1 thư mục con).
2. Xem trước (không khóa):
   ```
   python summarize.py --runs runs --preview
   ```
3. Khi đủ 15 lần chạy chính thức:
   ```
   python summarize.py --runs runs
   ```
   Ghi `runs\selection.json` + `runs\summary.md`. **Chỉ ghi được 1 lần**; sau đó không chọn lại.
4. Chỉ số phụ để báo cáo (không dùng để chọn):
   ```
   python chi_so_phu.py --runs runs
   python phan_tich_theo_bo.py --runs runs --group resnet18_cbam1_pre1_bal1
   ```

### Bước 2.5 – Pha B: các đối chứng trên mô hình thắng (giả sử `W` là backbone thắng)

| Đối chứng | BACKBONE | ROUNDS | EXTRA | Thư mục kết quả |
|---|---|---|---|---|
| B1 không CBAM | `W` | `[0,1,2,3,4]` | `"--cbam off"` | `W_cbam0_pre1_bal1_r*` |
| B2 train từ đầu | `W` | `[0,1,2,3,4]` | `"--pretrained off"` | `W_cbam1_pre0_bal1_r*` |
| B3 gộp không cân bằng | `W` | `[0,1,2,3,4]` | `"--balance off"` | `W_cbam1_pre1_bal0_r*` |
| B4 train đơn bộ CWRU | `W` | `[-1]` | `"--train-sets cwru"` | `W_cbam1_pre1_bal1_dscwru_rall` |

B4 train trên toàn bộ CWRU, không có val nên giữ epoch cuối; “test” của nó là MFPT + PU + Ottawa.

### Bước 2.5b – Cấp 1: vòng bi đã biết, bản ghi mới

Mọi vòng bi có mặt ở cả train, val, test. PU chia theo **lần đo** (mỗi vòng bi × điều kiện: 12 lần đo train, 4 val, 4 test);
CWRU, MFPT, Ottawa chia mỗi file thành 5 **khối thời gian**, bỏ 2 cửa sổ ở mỗi ranh giới để không có mẫu chung.
Nhiễu giữ như cũ: train nhiễu trắng, test nhiễu môi trường.

Xem trước cách chia trên kho thật (không train, khoảng 1 phút):
```
python known_split.py --store ..\pipeline\store_v41
```
Phải in `doan mau chong nhau: 0` cho cả 5 vòng.

Kaggle: `BACKBONE = <mô hình thắng>`, `ROUNDS = [0,1,2,3,4]`, `EXTRA = "--protocol known"`. Kết quả: `<nhóm>_known_r*`.
Chạy thử trước: `ROUNDS = [0]`, `EXTRA = "--protocol known --epochs 2 --samples 4000"`.
Cấp 1 **không** dùng để chọn mô hình và **không** chấm HUST (summarize.py, score_hust.py tự bỏ qua).

### Bước 2.5c – Kiểm tra chẩn đoán bằng mô hình đơn giản (trên máy, CPU)

```
python baseline_dac_trung.py --store ..\pipeline\store_v41
python baseline_dac_trung.py --store ..\pipeline\store_v41 --protocol known
```
Khoảng 10–30 phút mỗi lệnh. Chỉ chấm không nhiễu. Kết quả là 2 file `runs\baseline_bearing.json`, `runs\baseline_known.json`
(hoặc chép phần bảng TRUNG BINH cuối log).

### Bước 2.6 – Pha C: chấm HUST ĐÚNG 1 LẦN

Chỉ chạy khi pha A và B **xong hết**. Liệt kê **mọi** nhóm trong **cùng một** lệnh:
```
python score_hust.py --store ..\pipeline\store_v41 --runs runs --i-confirm-final-hust ^
  --groups W_cbam1_pre1_bal1,W_cbam0_pre1_bal1,W_cbam1_pre0_bal1,W_cbam1_pre1_bal0,W_cbam1_pre1_bal1_dscwru
```
- Kiểm tra `best.pt` của nhóm thắng trùng SHA256 lúc chọn; sau đó ghi `runs\HUST_DA_CHAM.lock` và **từ chối chấm lại**.
- Chỉ chấm nhóm test HUST (6206–6208), nhiễu môi trường, 6 mức SNR. Kết quả ở `runs\hust\<nhóm>\`.

---

## Kết quả mỗi lần chạy (`runs\<tên>\`)

| File | Nội dung |
|---|---|
| `config.json` | Toàn bộ tham số, số cửa sổ / vòng bi mỗi lớp của train-val-test, SHA256 kho và code |
| `history.csv` | Từng epoch: loss, acc, F1 val ở từng SNR, γ của CBAM, thời gian |
| `best.pt` | Trọng số được chọn (trung bình trượt 3 epoch của F1 val) |
| `last.pt` | Để chạy tiếp khi bị ngắt (không cần tải về) |
| `preds_test.csv.gz` | Xác suất 4 lớp cho từng cửa sổ test × 6 SNR |
| `metrics_test.json` | Chỉ số 1 (TB 6 SNR), 0/−5/−10 dB, recall ball, F1 từng SNR |

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `ImportError ... pyarrow / numpy` | Không cài / import scikit-learn; dùng code hiện tại (không cần sklearn) |
| `MemoryError` trong DataLoader trên Windows | Giảm `--workers 1` hoặc `0` |
| `[canh bao] thu muc pipeline ... co file cua phan mo hinh` | Xóa các file của `model\` nằm lạc trong `pipeline\` |
| `khong tim thay thu muc pipeline` | Thêm `--pipeline <đường dẫn pipeline>` |
| `selection.json da ton tai` | Đúng thiết kế: đã chốt thì không chọn lại |
| `HUST da duoc cham` | Đúng thiết kế: HUST chỉ chấm 1 lần |
| Kaggle `NameError` | Chép lại **cả 4 ô** của notebook mới, không trộn ô cũ và mới |
