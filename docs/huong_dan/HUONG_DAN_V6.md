# Hướng dẫn chạy v6 (12/12/2026)

v6 = v5 + 2 thay đổi, bật bằng `--recipe v6` (kế hoạch: https://claude.ai/artifact/9oX4r6zMZxr3WpWGHu5Cbp):

- **A. Tắt cân bằng lớp:** `--recipe v6` tự đặt `--balance off`.
- **B. Chọn checkpoint mới:**
  - Giữ trọng số EMA (decay 0,999).
  - Mỗi epoch, đo log-loss val chia đều cho các lớp có mặt, ở 10/0/−10 dB.
  - Tính trung bình trượt 3 epoch, chọn epoch có log-loss **nhỏ nhất**.
  - Dừng sớm vẫn là tối thiểu 8 epoch, patience 5.

Mỗi run vẫn lưu `best_f1.pt` theo **quy tắc cũ** và chấm test cả hai checkpoint:

- `metrics_test.json` / `preds_test.csv.gz` là kết quả chính thức (quy tắc mới).
- `metrics_test_quytaccu.json` / `preds_test_quytaccu.csv.gz` chỉ dùng để báo cáo tác dụng của B, **không** dùng để quyết định.

Mọi phần khác giữ nguyên v5: dữ liệu, nhiễu màu, sampler, SpecAugment, fold, test và HUST. Không có `--recipe v6` thì code chạy y như cũ (v4.2/v5).

## File thay đổi (7 file, tất cả trong `code\`)

| File | Thay đổi |
|---|---|
| train.py | `--recipe v6`, EMA, chọn checkpoint theo log-loss, `best_f1.pt`, chấm test 2 checkpoint |
| engine.py | thêm `balanced_nll` và lớp `Ema` |
| summarize.py | thêm `--v6` → `selection_v6.json` (cần `selection_v5.json`) |
| score_hust.py | đọc `selection_v6.json` trước; từ chối nếu có run `_v6` mà chưa khóa |
| chi_so_cong_bang.py | tự thêm 3 nhóm v6 nếu đã có |
| selftest_model.py | thêm 19 kiểm tra v6 |
| kaggle_run.ipynb | không nén `best_f1.pt` vào zip; in thêm điểm quy tắc cũ |

Thư mục `pipeline1\` **không đổi**. Bản code trước v6 được sao lưu ở `aip491_v4/backup_truoc_v6/`.

## Các phiên

| Phiên | Ở đâu | Việc |
|---|---|---|
| L0_CAPNHAT_V6 | máy bạn | 1. Chép 7 file đè lên file cũ trong `code\`. 2. `set AIP491_PIPELINE=...\pipeline1` rồi chạy `python selftest_model.py`, phải ra **SELFTEST MODEL PASS (123 kiem tra)**. 3. Tạo phiên bản mới cho dataset code trên **cả 2** tài khoản Kaggle. |
| K13_V6_R18 | Kaggle tài khoản 1 | `PHIEN = "K13_V6_R18"`, `BACKBONE = "resnet18"`, `ROUNDS = [0,1,2,3,4]`, `EXTRA = "--hybrid on --recipe v6 --seed 2026"` (~2,5–3 h) |
| K13_V6_EFF | Kaggle tài khoản 2 | `PHIEN = "K13_V6_EFF"`, `BACKBONE = "efficientnet_b0"`, cùng EXTRA (~2,5–3 h) |
| K13_V6_CNX | Kaggle tài khoản 1 (sau R18) | `PHIEN = "K13_V6_CNX"`, `BACKBONE = "convnext_tiny"`, cùng EXTRA (~4–5 h) |
| L5_CHON_V6 | máy bạn | Giải nén 3 zip vào `code\result\`. Chạy `python summarize.py --runs result --v6 --preview` và gửi bảng cho mình đối chiếu. Sau đó chạy lại **không** có `--preview` để khóa `selection_v6.json`. |
| L3_HUST | máy bạn | Chấm HUST một lần, một lệnh: `python score_hust.py --store <store_v41> --runs result --i-confirm-final-hust --groups <3 nhóm final_groups trong selection_v6.json>,<nhóm đối chứng>` |

**Kiểm tra trước khi chạy:**

- Dòng đầu log phải có `..._bal0_hyb1_v6_r0`, và có dòng `--recipe v6: tu dat --balance off`.
- Mỗi epoch in thêm `nll_ema ...`.
- Nếu Kaggle báo `invalid choice: 'v6'` thì tài khoản đó chưa cập nhật dataset code.

**Thời gian:** mỗi epoch của v6 chạy val 2 lần (một cho EMA, một cho quy tắc cũ), cuối mỗi vòng chấm test 2 lần. Vì vậy mỗi phiên sẽ dài hơn B3 khoảng 15–25%. Thời gian B3 trước đây là 118 / 130 / 220 phút.

**Quy tắc nhận (đã đăng ký trước):**

- Trung bình Chỉ số 1 của 3 model v6 ≥ trung bình 3 nhóm v5 + 0,01 (= 0,5456) thì nhận v6 cho cả 3 model.
- Không đạt thì giữ v5 và báo cáo là kết quả âm.
- Chỉ chạy một lần, không chạy lại với seed khác.
