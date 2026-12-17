# Hướng dẫn chạy v5 (11/12/2026)

v5 = giữ nguyên mô hình hybrid v4.2, chỉ đổi **cách train** (bật bằng `--recipe v5`):

1. Nhiễu màu tổng hợp khi train: trắng 20%, hồng 20%, nâu 20%, phổ ngẫu nhiên 40%. Sinh bằng công thức, không dùng file nhiễu thật.
2. Val dùng cùng hỗn hợp nhiễu màu (10/0/−10 dB, cố định theo mã cửa sổ).
3. Sampler không lặp: mỗi vòng bi rút lần lượt hết hàng đợi rồi mới xáo lại; tối đa 2 lần/cửa sổ/epoch.
4. Seed tăng cường theo từng lần rút: cửa sổ rút 2 lần sẽ khác nhau.
5. SpecAugment trên ảnh CWT khi train (xác suất 0,5; che 1 dải thời gian + 1 dải tần số, mỗi dải ≤ 10%).

Không có `--recipe v5` thì code chạy **giống hệt v4.2** (đã so khớp: dự đoán test và lịch sử train trùng 100%).
Test (fold test, nhiễu môi trường 130 file, 6 mức SNR) và HUST không đổi gì.

## File thay đổi (9 file)

| Thư mục | File |
|---|---|
| pipeline | noise.py, dataset.py, selftest.py |
| model | train.py, engine.py, summarize.py, score_hust.py, selftest_model.py, kaggle_run.ipynb |

Bản code trước v5 được sao lưu ở `aip491_v4/backup_truoc_v5/`.

## Các phiên

| Phiên | Ở đâu | Việc |
|---|---|---|
| L0_CAPNHAT_V5 | máy bạn | Chép 9 file đè lên file cũ (pipeline vào thư mục pipeline, model vào `code\`). Chạy `python selftest.py` (pipeline, phải ra **SELFTEST PASS (55 kiem tra)**) và `python selftest_model.py` (phải ra **SELFTEST MODEL PASS (104 kiem tra)**). Cập nhật dataset code trên **từng** tài khoản Kaggle. |
| K9_V5_R18 | Kaggle | `BACKBONE = "resnet18"`, `EXTRA = "--hybrid on --recipe v5"`, `ROUNDS = [0,1,2,3,4]` (~1,5 h) |
| K9_V5_EFF | Kaggle | `BACKBONE = "efficientnet_b0"`, cùng EXTRA (~2,5 h) |
| K9_V5_CNX | Kaggle | `BACKBONE = "convnext_tiny"`, cùng EXTRA (~3,5 h) |
| L4_CHON_V5 | máy bạn | Giải nén 3 zip vào `code\result\`, chạy `python summarize.py --runs result --v5 --preview`, gửi bảng để đối chiếu, rồi chạy lại **không** có `--preview` để khóa `selection_v5.json`. |

Ba phiên K9 chạy song song được trên 3 tài khoản. Kiểm tra trước khi chạy: dòng đầu log phải có tên `..._hyb1_v5_r0`. Nếu Kaggle báo `unrecognized arguments: --recipe v5` thì tài khoản đó chưa cập nhật dataset code.

Log mỗi vòng có thêm dòng `lap mau epoch 0: trung binh ... lan/cua so, toi da ...`; với v5 số tối đa phải là 2 (trừ khi cả lớp chạm trần).

## Quy tắc nhận v5 (đã chốt trước)

v5 thay v4.2 cho **cả 3 model** nếu trung bình Chỉ số 1 của 3 model v5 ≥ trung bình 3 model v4.2 + 0,01 (0,4201 + 0,01 = 0,4301). Chạy đúng một lần; `selection_v5.json` ghi một lần, không ghi đè.

## Sau khi khóa

- B1–B3 (tắt CBAM / không pretrained / không cân bằng) × 3 model trên bộ thắng. Nếu v5 thắng thì EXTRA thêm `--recipe v5`.
- L3_HUST: một lệnh duy nhất cho cả 3 model, ví dụ khi v5 thắng:
  `python score_hust.py --store <store_v41> --runs result --groups resnet18_cbam1_pre1_bal1_hyb1_v5,efficientnet_b0_cbam1_pre1_bal1_hyb1_v5,convnext_tiny_cbam1_pre1_bal1_hyb1_v5 --i-confirm-final-hust`
  (nhóm nào nằm trong `final_groups` của `selection_v5.json` thì liệt kê nhóm đó).
