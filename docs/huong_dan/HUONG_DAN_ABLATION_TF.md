# Hướng dẫn ablation biểu diễn tín hiệu (22/12/2026)

Kế hoạch: https://claude.ai/artifact/6BtebEe6dZUrNwWTfmJ7qR

Câu hỏi cần trả lời: “Vì sao chọn CWT Morlet?”. Giữ nguyên công thức v8 trên ResNet18 (5 vòng, test nhiễu Noise15), chỉ đổi bước biến cửa sổ thành ảnh:

| Mã | Biểu diễn | Nhóm kết quả |
|---|---|---|
| T0 | CWT `morl` | `resnet18_cbam1_pre1_bal0_hyb1_v8` (đã có, **không chạy lại**) |
| T1 | CWT `mexh` | `resnet18_cbam1_pre1_bal0_hyb1_v8_tf-mexh` |
| T2 | CWT `cmor1.5-1.0` (lấy độ lớn) | `..._v8_tf-cmor` |
| T3 | STFT (Hann 256 mẫu, bước 16, các bin 50–5400 Hz) | `..._v8_tf-stft` |
| T4 (làm sau cùng) | CNN 1D trên cửa sổ thô 2048 mẫu + 53 đặc trưng | `cnn1d_cbam0_pre0_bal0_hyb1_v8` |

Mọi thứ khác giữ nguyên: dải 50–5400 Hz (wavelet: 128 thang đo theo tần số trung tâm của từng wavelet; STFT: 114 bin tuyến tính), log1p, cắt p1–p99 từng ảnh, jet, 224×224, 53 đặc trưng, GatedCBAM, ImageNet, công thức v8, seed 2026.

**Đây là thí nghiệm sau HUST, chỉ để báo cáo.** Hệ cuối vẫn là v8 + P3. Không chấm HUST cho các biến thể này (`score_hust.py` tự từ chối, kể cả CNN 1D). Luật báo cáo chốt trước: |Δ| < .01 hoặc khoảng tin cậy 95% chứa 0 thì ghi “tương đương”.

## L0_CAPNHAT_TF: chép file mới

| File | Chép vào |
|---|---|
| `cwt_core.py`, `selftest.py` | `pipeline1\` (ghi đè) |
| `train.py`, `evaluate.py`, `score_hust.py`, `models.py`, `engine.py`, `ablation_tf.py` (mới), `selftest_model.py` | `code\` (ghi đè) |

Mặc định `morl` cho ảnh **trùng từng bit** với trước (selftest kiểm tra), nên các kết quả cũ và demo không bị ảnh hưởng.

```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
python %AIP491_PIPELINE%\selftest.py      &REM SELFTEST PASS (102 kiem tra), ~1 phut
python selftest_model.py                  &REM SELFTEST MODEL PASS, ~30-50 phut
```

## K19_TF: 3 phiên Kaggle (ResNet18, ~2 giờ mỗi phiên, chạy song song được)

1. Cập nhật dataset code trên Kaggle: thay `cwt_core.py` trong thư mục pipeline và `train.py`, `evaluate.py` trong thư mục model. Giữ `noise_split.json` như lần chạy v8.
2. Trong `kaggle_run.ipynb`, đặt `BACKBONE = "resnet18"`, `ROUNDS = [0, 1, 2, 3, 4]` và:

| Phiên (`PHIEN`) | `EXTRA` |
|---|---|
| `K19_TF_MEXH` | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026 --bieu-dien mexh` |
| `K19_TF_CMOR` | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026 --bieu-dien cmor` |
| `K19_TF_STFT` | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026 --bieu-dien stft` |

Log đầu mỗi vòng phải có dòng `ablation bieu dien: mexh (sau HUST, chi bao cao)` và tên thư mục kết thúc bằng `_v8_tf-mexh_r<vòng>`. Nhớ bật GPU (T4). `cmor` chạy 2 lượt lọc (phần thực, phần ảo) nên chậm hơn morl một chút.

3. Tải `ket_qua_<PHIEN>.zip`, giải nén các thư mục `*_v8_tf-*_r*` vào thẳng `code\result\` (không lồng thêm thư mục).

## K19_TF_CNN1D: CNN 1D (làm sau cùng, ~1–2 giờ T4)

T4 là mô hình khác hẳn: ResNet 1D (4 tầng × 2 khối, 64–128–256–512 kênh, lớp đầu rộng 64 mẫu bước 8 kiểu WDCNN, ~3,9 triệu tham số) đọc thẳng cửa sổ z-score, cộng nhánh 53 đặc trưng như v8. Không ImageNet, không CBAM, mọi tham số học với lr đầu 1e-3 (không có phần pretrained). SpecAugment không áp dụng được (không có ảnh) nên thay bằng che một đoạn thời gian (xác suất 0,5, tối đa 10% độ dài), đúng phần thời gian của SpecAugment. Các điểm này đã chốt trước khi chạy.

| Phiên | `BACKBONE` | `EXTRA` |
|---|---|---|
| `K19_TF_CNN1D` | `cnn1d` | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026 --cbam off --pretrained off` |

Cần cập nhật thêm `models.py`, `engine.py` trong dataset code Kaggle. Sau khi giải nén vào `code\result\`, tổng hợp bằng `python ablation_tf.py --runs result --bien-the mexh,cmor,stft,cnn1d`.

## L17_TF: tổng hợp (CPU, vài phút)

```
python ablation_tf.py --runs result
```

- Kiểm tra trước: đủ 5 vòng cho T0 và từng biến thể, config đúng (recipe v8, seed 2026, cùng bản chia nhiễu, `bieu_dien` khớp tên nhóm), mọi nhóm chấm **cùng** các cửa sổ test.
- Ghi `result\ablation_tf\ablation_tf.md`, `ablation_tf.csv`, `ablation_tf_info.json`. Không ghi file khóa nào; chạy lại bao nhiêu lần cũng được.
- Bảng gồm Chỉ số 1, accuracy bản ghi đều bộ (sạch..0 dB), bản ghi gộp chung, macro-F1 0/−5/−10 dB, recall ball; mỗi biến thể có Δ so với T0, KTC 95% bootstrap ghép cặp theo vòng bi và kết luận.
- Biến thể chưa đủ 5 vòng được liệt kê là “chưa đủ” và bỏ qua.

Gửi lại `ablation_tf.md` để cập nhật báo cáo và tài liệu bảo vệ.

## Tùy chọn: ghép P3 cho từng biến thể (CPU)

```
python p3_giao_thuc2.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json ^
    --out result\p3_p2_tf --groups resnet18_cbam1_pre1_bal0_hyb1_v8_tf-mexh,resnet18_cbam1_pre1_bal0_hyb1_v8_tf-cmor,resnet18_cbam1_pre1_bal0_hyb1_v8_tf-stft
```

Dùng thư mục `--out` mới (`result\p3_p2_tf`), không ghi vào `result\p3_p2_v8`.
