# Kết quả các bản trước và thí nghiệm phụ

Số gốc của các bảng trong [docs/BAO_CAO_KET_QUA.md](../../docs/BAO_CAO_KET_QUA.md). Hệ cuối nằm ở thư mục cha, không ở đây. File chép nguyên từ máy chạy, trừ `config.json` đã che tên tài khoản Kaggle trong khóa `store`.

## Các lần chạy (`chay/<nhóm>_r0` đến `_r4`)

Chỉ số 1 = `macro_f1_mean_snr` trong file test, trung bình 5 vòng. Nhóm bắt đầu bằng tên mô hình (`resnet18`, `efficientnet_b0`, `convnext_tiny`).

| Bản | Đuôi tên nhóm | File test | ResNet18 / EfficientNet-B0 / ConvNeXt |
|---|---|---|---|
| v4.1 | `_cbam1_pre1_bal1` | `metrics_test.json` | .381 / .367 / .395 |
| v4.1, nhiễu trắng | như trên | `metrics_test_white.json` | .502 / .475 / .496 |
| v4.2 | `_cbam1_pre1_bal1_hyb1` | `metrics_test.json` | .420 / .433 / .408 |
| v4.2, vòng bi đã biết | `_cbam1_pre1_bal1_hyb1_known` | `metrics_test.json` | .604 / .583 / .570 |
| v5 | `_cbam1_pre1_bal1_hyb1_v5` | `metrics_test.json` | .546 / .515 / .546 |
| v6 | `_cbam1_pre1_bal0_hyb1_v6` | `metrics_test.json` | .560 / .558 / .557 |
| v6, giao thức 2 | như trên | `metrics_test_p2.json` | .562 / .551 / .557 |
| v5 bỏ CBAM (B1) | `_cbam0_pre1_bal1_hyb1_v5` | `metrics_test.json` | .548 / .527 / .538 |
| v5 bỏ ImageNet (B2) | `_cbam1_pre0_bal1_hyb1_v5` | `metrics_test.json` | .553 / .513 / .528 |
| v5 bỏ cân bằng lớp (B3) | `_cbam1_pre1_bal0_hyb1_v5` | `metrics_test.json` | .567 / .549 / .565 |
| v7 | `_cbam1_pre1_bal0_hyb1_v7` | `metrics_test.json` | .565 / .570 / .562 |
| Chỉ train CWRU (B4), test 3 bộ khác | `_cbam1_pre1_bal1_hyb1_dscwru_rall` (1 lần chạy) | `metrics_test.json` | .167 / .177 / .176 |
| v9b, đủ dải tần | `_cbam1_pre1_bal0_hyb1_v9_full` | `metrics_test_p2.json` | .560 / dừng sớm / dừng sớm |
| v9b, cắt dải tần | `_cbam1_pre1_bal0_hyb1_v9_cat` | `metrics_test_p2.json` | .552 / – / – |

`resnet18_..._v8_du6` và `_v8_du12` là lần thử khuếch đại dải tần; chỉ có cấu hình và lịch sử train, điểm nằm ở `thu_cnn_sau_hust/`.

## Các thư mục khác

| Thư mục | Nội dung | Mục trong BAO_CAO |
|---|---|---|
| `khoa/` | File khóa chọn phiên bản v4.1 đến v6, v9a, v9b | 3, 8 |
| `tong_hop/` | Bảng tổng hợp từng bản, accuracy bản ghi v5 và v6 (giao thức 1) | 3 |
| `p3_pilot/` | v6 + P3 giao thức 1 (.778 [.715, .840]): đăng ký trước, khóa P3 (SHA256), dự đoán từng bản ghi, khoảng tin cậy | 4 |
| `p3_p2_v6/` | v6 + P3 giao thức 2 (.780), kèm dự đoán từng bản ghi | 4 |
| `ensemble_v8/` | Ghép 3 CNN v8 | 10 |
| `ab_phieu_p3/` | Thử giảm phiếu P3, dừng ở val | 12 |
| `thu_cnn_sau_hust/` | Hai lần thử cải thiện CNN sau HUST, không đạt | 14 |
