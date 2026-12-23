# Hướng dẫn tổng: từ dữ liệu thô đến demo (AIP491)

Cập nhật 20/12/2026. File này gom mọi bước vào **một chỗ**, theo đúng thứ tự đã làm, và chỉ giữ lại các lệnh của **hệ cuối v8 + P3**.
Chi tiết từng phiên bản (lý do, quy tắc nhận/loại, cách đọc log) vẫn nằm trong [`docs/huong_dan/`](huong_dan/). Số liệu nằm trong [`BAO_CAO_KET_QUA.md`](BAO_CAO_KET_QUA.md).

> **Đọc trước:** các bước có chữ **ĐÃ KHÓA** đã chạy xong và đã ghi file khóa (SHA256). **Không chạy lại** khi bảo vệ; chỉ chạy lại để tái lập trên máy mới. Riêng HUST đã chấm **một lần** (18/12) và code sẽ từ chối chấm lần hai.

---

## 1. Hệ thống làm gì

Chẩn đoán 4 tình trạng vòng bi (Normal, Outer, Inner, Ball) từ tín hiệu rung, trên vòng bi **chưa từng gặp**.

| Thành phần | Vai trò |
|---|---|
| CWT-CNN v8 (chính) | Ảnh CWT 224×224 + 53 đặc trưng vật lý → ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny. Train với nhiễu màu + nhiễu thật (NOISEX-92, Nonspeech). |
| P3 (bổ trợ) | Phổ đường bao theo bậc lỗi (BPFO/BPFI/BSF), chuẩn hóa theo nền máy khỏe, mô hình nhỏ. |
| Quyết định | Theo **bản ghi** 22 cửa sổ (~2 giây): tổng log-xác suất của CNN, cộng 1:1 với log-xác suất P3. |

Kết quả chính (accuracy bản ghi, trung bình đều 4 bộ, sạch đến 0 dB):

| Tình huống | v8 + P3 | Chỉ CNN v8 |
|---|---|---|
| Vòng bi chưa gặp (CWRU, MFPT, PU, Ottawa; 5 vòng) | .778 | .720 |
| Máy khác, HUST (hệ hiện tại chấm 1 lần) | .730 [.60, .85] | .483 |

---

## 2. Bố cục thư mục

### 2.1 Trong repo GitHub (nhánh `aip491-code-v9`)

```text
src/data_audit/   kiểm kê dữ liệu thô (audit_data.py), thông số vòng bi Ottawa
src/data_split/   chia 5 vòng theo vòng bi (make_folds.py) -> files_folds.csv (đã khóa)
src/pipeline/     kho cửa sổ 1D, CWT dùng chung, nhiễu, chia nhiễu v8, dataset, selftest
src/model/        mô hình, train/evaluate, chọn phiên bản, chỉ số bản ghi, P3, HUST, selftest
src/demo/         demo Gradio (đóng gói mô hình, suy luận, giao diện)
docs/             báo cáo, lịch sử phiên bản, hướng dẫn từng phiên bản (docs/huong_dan/)
```

Các file trong `src/model/` phải nằm **cùng một thư mục** vì chúng import nhau theo tên. Bảng file theo vai trò: [`src/model/README.md`](../src/model/README.md).

### 2.2 Trên máy Windows đang dùng (bố cục thật lúc chạy)

```text
C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\
  raw_data\              dữ liệu thô CWRU / MFPT / PU
  pipeline\store_v41\    kho cửa sổ 1D (đã khóa) - CHỈ dùng kho này, không dùng code trong pipeline\
  pipeline1\             code pipeline ĐÚNG (bản mới nhất = src/pipeline của repo)
  code\                  = các file của src/model (để thẳng trong code\, không có code\model)
    noise_v8\noise_split.json   bản chia nhiễu v8 (đã khóa)
    result\                     mọi lần chạy, file khóa, kết quả P3 và HUST
    demo\                       = src/demo + demo_models\ (gói mô hình 863 MB, không có trên git)
```

> Thư mục `pipeline\` (không có số 1) là **bản cũ**. Nếu code báo lỗi kiểu `cannot import name 'eval_window_v8' from 'noise'` là đang dùng nhầm bản cũ: xem mục 9.

Biến môi trường dùng trong các lệnh dưới đây (gõ trong Anaconda Prompt, mỗi cửa sổ mới gõ lại; hoặc lưu hẳn bằng `conda env config vars set`, xem mục 3):

```bat
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
set STORE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
```

---

## 3. Cài đặt (một lần)

Có **hai môi trường** tách nhau, vì Gradio của demo kéo pandas 3 lên, có thể làm hỏng môi trường đang train.

| Môi trường | Dùng cho | Cài |
|---|---|---|
| Anaconda đang dùng (base) | xử lý dữ liệu, train, chấm, P3, HUST, đóng gói demo | `pip install numpy scipy pandas pywavelets matplotlib torch torchvision` |
| `aip491_demo` | chỉ để **mở demo** (Windows, Mac Apple, Mac Intel) | xem dưới |

```bat
conda create -n aip491_demo python=3.11 -y
conda activate aip491_demo
pip install -r C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\demo\requirements_demo.txt
conda env config vars set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
conda deactivate
conda activate aip491_demo
echo %AIP491_PIPELINE%
```

Dòng `echo` phải in ra đường dẫn `pipeline1`. Lưu ý: trên Windows phải gõ **cả** `conda env config vars set ...`; gõ riêng `AIP491_PIPELINE=...` sẽ báo "is not recognized".

Ghi chú:
- Code **không dùng scikit-learn** (trên máy này `import sklearn` bị lỗi do NumPy 1.26 xung đột pyarrow).
- Demo ghim torch 2.2.2 / torchvision 0.17.2 / NumPy < 2 vì đó là bản cuối PyTorch còn chạy trên Mac chip Intel.

---

## 4. Kiểm tra code trước khi chạy (CPU, dữ liệu giả lập)

```bat
python %AIP491_PIPELINE%\selftest.py      &REM SELFTEST PASS (99 kiem tra), ~1 phut
python selftest_model.py                  &REM SELFTEST MODEL PASS (269 kiem tra), ~30-50 phut
python demo\selftest_demo.py              &REM SELFTEST DEMO PASS, ~15 phut (chay trong moi truong aip491_demo)
```

Chỉ cần chạy lại khi chép code mới về máy. Trong repo có thể chạy gộp bằng `pytest` (bộ nhanh < 1 phút: `pytest tests -m "not cham"`), xem [tests/README.md](../tests/README.md).

---

## 5. Phần dữ liệu (ĐÃ KHÓA)

| Bước | Lệnh | Kết quả | Chi tiết |
|---|---|---|---|
| 5.1 Kiểm kê | `python src\data_audit\audit_data.py --out ket_qua_kiem_ke` | `audit_files.csv` | [HUONG_DAN_CHAY.md](huong_dan/HUONG_DAN_CHAY.md) bước 1.1 |
| 5.2 Chia 5 vòng theo vòng bi | `python make_folds.py --audit-csv ...\audit_files.csv --out split_out` | `files_folds.csv` (SHA256 `1c363ae5…`) | bước 1.2 |
| 5.3 Kho cửa sổ 1D | `python %AIP491_PIPELINE%\build_store.py --out store_v41` | `store_v41\` (12 kHz, cửa sổ 2048) | bước 1.4 |
| 5.4 Chia nhiễu v8 | `python %AIP491_PIPELINE%\chia_nhieu.py --store %STORE% --out noise_v8 --chia` rồi `--kiem-tra` | `noise_v8\noise_split.json` (SHA256 `a1a4cf33…`): train 94, val 17, **test = trọn Noise15 (15 file)**, loại 4 file trùng | [HUONG_DAN_V8.md](huong_dan/HUONG_DAN_V8.md) L7–L8 |

Nguyên tắc chống rò rỉ: chia theo **vòng bi** trước khi cắt cửa sổ (69 nhóm, mỗi nhóm chỉ ở một vòng test); nhiễu Noise15 không bao giờ được nạp khi train/val; thống kê chuẩn hóa chỉ lấy từ train.

---

## 6. Train và chọn mô hình v8 (ĐÃ KHÓA)

### 6.1 Train (Kaggle GPU, mỗi phiên một tên riêng; hoặc máy có GPU)

Mỗi mô hình × 5 vòng. Trên Kaggle dùng `src/model/kaggle_run.ipynb`, đặt:

| Phiên | BACKBONE | EXTRA |
|---|---|---|
| K15_V8_A2_R18 | resnet18 | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026` |
| K16_V8_EFF | efficientnet_b0 | như trên |
| K16_V8_CNX | convnext_tiny | như trên |

Lệnh lẻ tương đương trên máy (một vòng):

```bat
python train.py --store %STORE% --out result --backbone resnet18 --round 0 --hybrid on --recipe v8 --noise-split noise_v8\noise_split.json --seed 2026
```

Kết quả: `result\<backbone>_cbam1_pre1_bal0_hyb1_v8_r<vòng>\` (best.pt, history.csv, metrics_test_p2.json, preds_test_p2.csv.gz).

### 6.2 Chọn và khóa

```bat
python summarize.py --runs result --v8 --preview     &REM xem truoc
python summarize.py --runs result --v8               &REM ghi selection_v8.json (1 lan)
python chi_so_ban_ghi.py --runs result --noise noise15
```

`result\selection_v8.json` giữ SHA256 của 15 `best.pt`. Demo và HUST đều kiểm tra lại SHA này.

---

## 7. Nhánh P3 và chấm HUST (ĐÃ KHÓA)

```bat
REM 7.1 P3 pilot + khoa (CPU)
python p3_pilot.py --store %STORE% --runs result --out result\p3_pilot
python p3_khoa_ci.py --p3 result\p3_pilot --runs result --store %STORE%

REM 7.2 Gop P3 voi CNN v8 tren giao thuc 2 (Noise15)
python p3_giao_thuc2.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json --groups resnet18_cbam1_pre1_bal0_hyb1_v8,efficientnet_b0_cbam1_pre1_bal0_hyb1_v8,convnext_tiny_cbam1_pre1_bal0_hyb1_v8 --out result\p3_p2_v8

REM 7.3 HUST: H1 chuan bi P3 (khong tinh diem) -> H2 cham CNN DUNG 1 LAN -> H3 ket qua
python p3_hust.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json --chuan-bi
python score_hust.py ... --i-confirm-final-hust      &REM lenh day du do H1 in ra; da chay 18/12, khong chay lai
python p3_hust.py --runs result --cham

REM 7.4 (phu) ghep 3 CNN + P3, chi bao cao
python ghep_ensemble.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json
```

File khóa: `result\p3_pilot\P3_KHOA.json`, `result\HUST_DA_CHAM.lock`, `result\p3_hust\P3_HUST_DA_CHAM.lock`. Chi tiết: [HUONG_DAN_P3.md](huong_dan/HUONG_DAN_P3.md), [HUONG_DAN_HUST.md](huong_dan/HUONG_DAN_HUST.md).

Các phiên bản đã thử nhưng **không nhận** (v7, v9a, v9b) vẫn có code và hướng dẫn để tái lập; tóm tắt ở [LICH_SU_PHIEN_BAN.md](LICH_SU_PHIEN_BAN.md).

---

## 8. Demo

### 8.1 Đóng gói mô hình (một lần, môi trường base, đã làm 18/12)

```bat
python demo\xuat_mo_hinh_demo.py --store %STORE% --runs result --p3 result\p3_pilot --p3-p2 result\p3_p2_v8 --noise-split noise_v8\noise_split.json --out demo\demo_models
```

Dòng cuối phải có **`DAT`** (P3 trùng ≥ 99,9%, CNN và gộp ≥ 99%). Gói `demo\demo_models\` lấy dữ liệu từ:

| Phần | Nguồn |
|---|---|
| 15 trọng số CNN | `result\<nhóm v8>_r0..r4\best.pt` (kiểm SHA với `selection_v8.json`) |
| P3 | `result\p3_pilot` (fit lại từng vòng, khớp 100%) |
| Kết quả tham chiếu | `preds_test_p2.csv.gz`, `result\p3_p2_v8`, `result\hust\*`, `result\p3_hust` |
| 77 mẫu (53 trong miền, 24 HUST) + nền khỏe HUST | `store_v41` |
| Nhiễu Noise15 | phần test của `noise_split.json` |

Nguồn gốc ghi trong `demo_models\demo_manifest.json`. Sau khi đóng gói, demo **chỉ đọc** `demo_models\`, không cần `result\` hay `store_v41\`.

### 8.2 Mở demo

```bat
conda activate aip491_demo
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\demo
python app.py
```

(hoặc bấm đúp `chay_demo.bat`; trên Mac: `./chay_demo.sh`). Trình duyệt mở `http://127.0.0.1:7860`. Lần đầu mất 10–30 giây để kiểm SHA gói.

Cách dùng nhanh:
- **Mẫu có sẵn:** mẫu trong miền chỉ dùng mô hình của đúng vòng mà vòng bi đó nằm ở phần test (chống rò rỉ); mẫu HUST dùng trung bình 5 vòng.
- **Tải tệp lên:** `.npz .npy .mat .csv .txt .wav`, ≤ 50 MB, ≥ 2 giây; nhập tần số lấy mẫu, tốc độ quay, loại vòng bi (không có thông số vòng bi thì chỉ chạy CNN).
- **Nhiễu:** bỏ tích ô *Tín hiệu sạch* thì thanh SNR và nguồn nhiễu (Noise15 / trắng) mới mở; đổi xong bấm lại **Chẩn đoán**.

Chi tiết giao diện và giới hạn cần nói khi bảo vệ: [`src/demo/README.md`](../src/demo/README.md).

### 8.3 Chép sang MacBook

1. Chép `src/demo` (kèm `demo_models/`), `src/model`, `src/pipeline` giữ nguyên bố cục repo (hoặc đặt `AIP491_MODEL`, `AIP491_PIPELINE`).
2. Tạo môi trường `aip491_demo` như mục 3 (`python=3.11`, cùng requirements).
3. Kiểm tra: `python3 suy_luan.py --kiem-tra --gioi-han 10` → mỗi tỉ lệ trùng ≥ 99%.
4. Mở: `./chay_demo.sh`.

---

## 9. Lỗi hay gặp

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| `cannot import name 'eval_window_v8' from 'noise' (...\pipeline\noise.py)` | đang dùng thư mục pipeline **cũ** | đặt `AIP491_PIPELINE` trỏ tới `pipeline1` (mục 3) |
| `'AIP491_PIPELINE' is not recognized` | gõ thiếu `set` / `conda env config vars set` | gõ đủ cả dòng |
| `'chay_demo.bat' is not recognized` | tệp .bat chưa có trong thư mục (ứng dụng chat chặn tải .bat) | chạy `python app.py`, hoặc lấy `chay_demo.bat` từ GitHub `src/demo/` |
| Thanh nhiễu bị mờ | ô *Tín hiệu sạch* đang tích | bỏ tích |
| Demo báo SHA không khớp | gói `demo_models` bị sửa hoặc chép thiếu | chép lại nguyên thư mục, hoặc đóng gói lại (8.1, thêm `--ghi-de`) |
| `import sklearn` làm sập Python | NumPy 1.26 + pyarrow | không cần sklearn; code không dùng |
| `MemoryError` khi train trên Windows | nhiều worker chép kho nhiễu | giữ mặc định 2 worker |
| Code gọi nhầm file cũ | cùng một file nằm ở hai thư mục (`code\` và `pipeline1\`) | mỗi file chỉ để một chỗ |
| `score_hust.py` từ chối chạy | HUST đã chấm (`HUST_DA_CHAM.lock`) | đúng thiết kế; không chấm lại |

---

## 10. Không đưa lên GitHub

Dữ liệu thô, `store_v41\`, kho nhiễu, `result\`, mọi `*.pt`, `demo_models\`, file zip (xem `.gitignore`). Sao lưu các thư mục này riêng (ổ ngoài / Drive), nhất là `result\` vì chứa các file khóa.
