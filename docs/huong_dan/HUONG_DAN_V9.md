# Hướng dẫn chạy v9 (17/12/2026)

Kế hoạch: https://claude.ai/artifact/9pk2ykcXeVPEcHBPXSs3PX
v9 = phiên bản cuối trước HUST. Phần A (v9a) chạy được ngay tại máy bạn. Phần B (v9b) sẽ được gửi sau.

## Phần A. v9a: hiệu chỉnh theo nền máy khỏe (trên 15 mô hình v8 đã khóa)

Không train lại. Không sửa file nào của v8. Code chỉ đọc `best.pt` (kiểm SHA256 với `selection_v8.json`).

### L0_CAPNHAT_V9A: chép file mới

| File | Chép vào |
|---|---|
| `noise.py`, `selftest.py` | `pipeline1\` (ghi đè) |
| `hieu_chinh_khoe.py` (mới), `selftest_model.py` | `code\` (ghi đè) |

Mỗi cửa sổ cmd mới phải chạy lại 2 dòng:

```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
set STORE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41
```

Kiểm tra tự động (CPU, dữ liệu giả lập):

```
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
python selftest.py
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
python selftest_model.py
```

Phải thấy `SELFTEST PASS (80 kiem tra)` và `SELFTEST MODEL PASS (224 kiem tra)` (nếu đã chép cả file của phần B thì là 90 và 238). Phần model mất khoảng 15–25 phút.

### L11_V9A_CHON: chọn biến thể H0/H1/H2 bằng VAL (không đọc file test nào)

```
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
python hieu_chinh_khoe.py --store %STORE% --runs result --noise-split noise_v8\noise_split.json --chon
```

- Chạy GPU, khoảng 1–2 giờ cho 15 mô hình. Mỗi lần chạy in 1 dòng: `val goc ... | H0 ... H1 ... H2 ... | thieu moc ...`.
- Ghi `<run>\v9a_lop_cuoi.npz` (15 file) và `result\bien_the_v9a.json` (khóa 1 lần, không chọn lại được).
- `thieu moc [...]` = máy không có vòng bi normal ngoài fold test ở vòng đó, phải dùng mốc gộp. Đây là thông tin để báo cáo, không phải lỗi.
- Không cần `--preview` (preview tốn đúng bằng thời gian chạy thật).

### L12_V9A_CHAM: chấm test giao thức 2 (Noise15), 1 lần

```
python hieu_chinh_khoe.py --store %STORE% --runs result --noise-split noise_v8\noise_split.json --cham
```

- Mỗi lần chạy in `tai lap goc xx.xx%`. Số này phải ≥ 99,90% (lớp cuối gốc tái lập đúng `preds_test_p2` của v8). Nếu thấp hơn, code tự dừng.
- Ghi `<run>\preds_test_p2_v9a.csv.gz` và `metrics_test_p2_v9a.json`. Không ghi đè được.

### L13_V9A_QUYET_DINH

```
python hieu_chinh_khoe.py --runs result --quyet-dinh
```

Quy tắc chốt trước: nhận v9a nếu biến thể ≠ H0 **và** TB 3 mô hình acc bản ghi đều bộ (sạch..0 dB) ≥ v8 + 0,02 (≈ .7397) **và** Chỉ số 1 ≥ v8 − 0,005 (≈ .5883). Ghi `result\selection_v9a.json` + `summary_v9a.md`.

Gửi lại cho Claude: toàn bộ log của 3 bước (hoặc `bien_the_v9a.json` + `summary_v9a.md`).

### Chống rò rỉ (đã có trong code + selftest)

- Mốc khỏe chỉ lấy cửa sổ normal của vòng bi train (bước chọn) hoặc train + val (bước chấm); có assert theo nhóm vòng bi test.
- Mốc được trộn nhiễu như val (kho val, SNR val, seed cố định). Cửa sổ fit lớp cuối dùng kho train (kiểu `v9tr`).
- Noise15 chỉ mở ở bước `--cham`, sau khi biến thể đã khóa.

## Phần B. v9b: CWT theo bậc quay (kéo giãn về 900 v/ph trước CWT)

v9b = v8 (bản A2) + một bước: mỗi đoạn tín hiệu được kéo giãn về 900 v/ph trước CWT và 53 đặc trưng. Cách làm cho mỗi cửa sổ (train, val, test, HUST dùng cùng một hàm `dataset.order_window`):

1. Hệ số f = 900 × (tăng cường ±10%) / rpm, làm tròn k/200. Ví dụ PU 1500 v/ph có f = 0,6; Ottawa 2190 v/ph có f = 0,41.
2. Lấy đoạn gốc dài 2048 × f + 64 mẫu. Ví dụ 1293 mẫu ở 1500 v/ph. *Sửa so với kế hoạch: đoạn gốc NGẮN hơn 2048, không phải dài hơn. Chỉ PU 900 v/ph khi được tăng cường lên trên 1,0 mới cần nối sang cửa sổ kế tiếp.*
3. Trộn nhiễu trên đoạn gốc (nguồn nhiễu giữ như v8), rồi mới kéo giãn.
4. Riêng B2 (`--bang-tan cat`): lọc thông thấp 2,47 kHz.
5. Cắt giữa 2048 mẫu. Nhánh đặc trưng nhận rpm hiệu dụng = rpm × f.

Đã kiểm tra:
- Code mới cho ra cửa sổ của v5–v8 **trùng từng byte** với code trước v9 (1.224 cửa sổ train/val/test, 6 kiểu nhiễu).
- Xung lỗi giả lập ở 1500, 1800 và 2190 v/ph sau khi kéo giãn đều cách nhau đúng 224 mẫu (= 60 × 12000 / (3,57 × 900)).

### L0_CAPNHAT_V9B: chép file mới

| File | Chép vào |
|---|---|
| `dataset.py`, `selftest.py` | `pipeline1\` (ghi đè) |
| `engine.py`, `train.py`, `evaluate.py`, `score_hust.py`, `summarize.py`, `hieu_chinh_khoe.py`, `selftest_model.py`, `kaggle_run.ipynb` | `code\` (ghi đè) |

Selftest phải ra `SELFTEST PASS (90 kiem tra)` (pipeline) và `SELFTEST MODEL PASS (238 kiem tra)` (model).

Kaggle: cập nhật 2 dataset. Dataset code cần các file model mới, giữ `noise_split.json` cạnh `train.py`. Dataset pipeline cần `dataset.py` mới. Kho dữ liệu `store_v41` giữ nguyên.

### Các phiên Kaggle (GPU T4/P100, mỗi phiên một tên riêng)

| PHIEN | BACKBONE | EXTRA | Khi nào |
|---|---|---|---|
| K17_V9B_B1_R18 | resnet18 | `--hybrid on --recipe v9 --bang-tan full --noise-split noise_split.json --seed 2026` | ngay, song song với B2 |
| K17_V9B_B2_R18 | resnet18 | `--hybrid on --recipe v9 --bang-tan cat --noise-split noise_split.json --seed 2026` | ngay |
| K18_V9B_EFF | efficientnet_b0 | như trên, `--bang-tan` = biến thể thắng ở L14 | chỉ khi L14 in "di tiep: CO" |
| K18_V9B_CNX | convnext_tiny | như trên | chỉ khi L14 in "di tiep: CO" |

Giải nén zip vào `code\result` (thư mục chạy nằm trực tiếp trong `result\`).

### L14_V9B_BIEN_THE: chọn B1/B2 theo VAL và kiểm tra điều kiện đi tiếp

```
python summarize.py --runs result --v9b-bien-the
```

- Chọn bằng val (macro-F1 EMA tại epoch được chọn, trung bình 5 vòng). Chênh dưới 0,005 coi là hòa và ưu tiên B2.
- Điều kiện đi tiếp: điểm val của biến thể thắng ≥ điểm val của ResNet18 v8. Code tự tính lại mốc này từ `history.csv` (khoảng .5563).
- Không đạt thì dừng v9b, giữ v8 và báo cáo kết quả âm.
- Ghi `bien_the_v9b.json` một lần. Bước này không đọc file test.

### L15_V9B_QUYET_DINH (sau K18)

```
python summarize.py --runs result --v9 --preview
python summarize.py --runs result --v9
```

Quy tắc chốt trước: nhận v9b nếu TB 3 mô hình Chỉ số 1 (giao thức 2) ≥ v8 + 0,01 (.6033) **và** acc bản ghi đều bộ ≥ v8 − 0,005 (.7147). Code ghi `selection_v9.json` và `summary_v9.md`.

### Sau v9

Chấm HUST một lần trên bộ cuối cùng, kèm các nhóm đối chứng. `score_hust.py` tự kéo giãn các nhóm v9b theo config của từng nhóm. Nếu cả v9a và v9b đều được nhận, phải áp biến thể H đã chốt lên v9b (không chọn lại). Phần code cho bước đó sẽ được gửi sau khi có kết quả.
