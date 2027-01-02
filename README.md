# Bearing Fault Diagnosis with CWT and Transfer Learning

Đồ án tốt nghiệp: chẩn đoán lỗi vòng bi từ tín hiệu rung (CWRU, MFPT, PU, Ottawa; kiểm tra máy ngoài HUST) bằng Continuous Wavelet Transform (CWT) và Transfer Learning.

**Đọc kết quả:** [docs/TONG_KET_DU_AN.md](docs/TONG_KET_DU_AN.md) - tổng kết dự án: hệ cuối, so sánh, lý do chọn, giới hạn.

**Chạy code:** [docs/HUONG_DAN_TONG.md](docs/HUONG_DAN_TONG.md) - hướng dẫn tổng: cài đặt, dữ liệu, train, P3, HUST, demo, lỗi hay gặp.

**Thuật ngữ:** [docs/THUAT_NGU.md](docs/THUAT_NGU.md) - giải thích mọi tên gọi và ký hiệu riêng (Chỉ số 1, P3, nền A/B, giao thức 1/2, τ...).

| Accuracy bản ghi (sạch đến 0 dB, trung bình 3 mô hình) | Trong miền | HUST (máy khác) | SDUST (máy khác, chấm 31/12) |
|---|---|---|---|
| CNN v8, không P3 | .720 | .483 | .414 |
| P3, không CNN | .730 | .712 | .833 |
| v6 + P3 (đối chứng) | .780 | .776 | – |
| **v8 + P3 (hệ cuối)** | **.778** [.712, .841] | **.730** [.601, .852] | **.733** [.684, .799] |

- **Accuracy bản ghi:** tỉ lệ đoán đúng trên từng bản ghi 22 cửa sổ (≈ 2 giây), trung bình các mức sạch, 10, 5, 0 dB; trong miền lấy trung bình đều 4 bộ dữ liệu. Trong ngoặc là khoảng tin cậy 95%.
- **CNN v8:** CNN đọc ảnh CWT kèm 53 đặc trưng vật lý, công thức train phiên bản 8. **P3:** nhánh phổ bao theo tần số lỗi của vòng bi, so với mốc máy khỏe, ghép 1:1 với CNN.
- **Trong miền:** vòng bi chưa gặp của 4 bộ đã train. **HUST:** máy khác, không dùng khi train.
- **SDUST:** máy thứ hai chưa từng dùng, luật khóa trước, chấm một lần. P3 giúp CNN rất nhiều (+.319), nhưng ở máy này hệ ghép kém P3 riêng .100. Đủ kết quả và giới hạn: [ket_qua/sdust/](ket_qua/sdust/README.md).

**Ba seed:** train lại v8 với seed 2027 và 2028 rồi ghép P3 cho .774 và .773. Trung bình 3 seed là .775 ± .003, nên số chính .778 giữ nguyên. Chi tiết: [ket_qua/seed/](ket_qua/seed/README.md).

**Mạng lớn hơn:** ResNet50, EfficientNet-B3, ConvNeXt-Small ghép P3 đạt trung bình .776, không hơn 3 mạng nhỏ (.778) mà chậm gấp khoảng 2 lần. Chi tiết: [ket_qua/mo_hinh_lon/](ket_qua/mo_hinh_lon/README.md).

v8 được chốt bằng dữ liệu trong miền trước khi chấm HUST, nên số chính là .730. Khoảng tin cậy trong miền [.712, .841] chứa .75, nên chưa khẳng định được mục tiêu 75%. Giải thích: [tổng kết mục 4 và 5](docs/TONG_KET_DU_AN.md).

## Trạng thái

- Hệ cuối: **v8 (CWT-CNN, mô hình chính) + P3 (nhánh vật lý bổ trợ)**.
- Lịch sử phiên bản (mỗi bản đổi file nào, kết quả ra sao): [docs/LICH_SU_PHIEN_BAN.md](docs/LICH_SU_PHIEN_BAN.md).
- Dữ liệu: CWRU, MFPT, PU (Paderborn), Ottawa (train/val/test theo vòng bi, 5 vòng); HUST là tập ngoài; hệ v8 + P3 chấm một lần ngày 18/12 (73,0%, số chính), chấm thêm một lần ngày 23/12 cho hiệu chỉnh τ = 0,5 (82,7%, cải tiến sau); tính cả hệ cũ tháng 11 là 3 lần xem (tổng kết mục 6 và 6b).
- Bài toán chính: 4 lớp - Normal, Outer, Inner, Ball. Mô hình: CWT + 53 đặc trưng vật lý (hybrid), ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny.
- Hướng dẫn chạy từng phiên bản: [docs/huong_dan/](docs/huong_dan/).
- Sổ đăng ký thí nghiệm (mỗi nhóm run một dòng, kèm nguồn số): [docs/EXPERIMENT_REGISTRY.csv](docs/EXPERIMENT_REGISTRY.csv).
- Phụ lục, mọi phiên bản v4.1 → v9 và HUST: [docs/BAO_CAO_KET_QUA.md](docs/BAO_CAO_KET_QUA.md).
- Kết quả chính của hệ cuối dùng trong demo (số liệu, cấu hình, file khóa): [ket_qua/](ket_qua/README.md).
- Demo (Gradio, chạy trên Windows và MacBook): [src/demo/README.md](src/demo/README.md).

## Pipeline mục tiêu

`NPZ rung thô -> manifest và split theo file -> chuẩn hóa/windowing -> CWT scalogram -> transfer learning -> đánh giá -> demo`

Nguyên tắc quan trọng nhất: chia train/validation/test theo **vòng bi** (69 vòng bi, 5 vòng; `src/pipeline/files_folds.csv`) trước khi tạo sliding windows. Mọi file và cửa sổ của cùng một vòng bi chỉ nằm ở một tập.

## Cấu trúc

```text
src/data_audit/  Kiểm kê dữ liệu gốc (audit_data.py), thông số vòng bi Ottawa, vẽ hình dữ liệu
src/data_split/  Chia 5 fold theo vòng bi (make_folds.py) -> files_folds.csv (đã khóa SHA256)
src/pipeline/    Kho cửa sổ 1D (build_store.py), CWT dùng chung (cwt_core.py), nhiễu (noise.py, chia_nhieu.py),
                 dataset/sampler (dataset.py), selftest.py; files_folds.csv + audit_files.csv là đầu vào đã khóa
src/demo/        Demo Gradio: đóng gói mô hình đã khóa, suy luận CNN v8 + P3, giao diện (README riêng)
src/model/       Mô hình, train/evaluate, chọn phiên bản (summarize.py), chỉ số bản ghi, nhánh P3,
                 HUST (p3_hust.py + score_hust.py), selftest_model.py - bảng file theo vai trò: src/model/README.md
ket_qua/         Kết quả chính của hệ cuối (v8 + P3): số liệu, cấu hình, file khóa
docs/            Tổng kết, báo cáo kết quả, thuật ngữ, literature matrix, hướng dẫn chạy, kết quả kiểm kê dữ liệu;
                 docs/luu_tru/ = tài liệu tuần 1 (backlog, outline, kế hoạch demo cũ, configs/base.yaml), chỉ để tham khảo
tests/           Kiểm thử pytest: bộ nhanh (test_nhanh.py) + bọc 3 bộ selftest (tests/README.md); CI ở .github/workflows
```

Không đưa lên git: dữ liệu gốc, kho cửa sổ `store_v41/`, kho nhiễu, thư mục kết quả đầy đủ `result/` (bản gọn ở `ket_qua/`), trọng số `*.pt`, file zip (xem `.gitignore`).

## Kiểm thử nhanh (CPU, dữ liệu giả lập)

```bash
pytest tests -m "not cham"                      # kiem tra nhanh (25), < 1 phut - xem tests/README.md
cd src/pipeline && python selftest.py          # SELFTEST PASS (99 kiem tra), ~1 phut
cd ../model && python selftest_model.py         # SELFTEST MODEL PASS (285 kiem tra), ~30-50 phut
cd ../demo && python selftest_demo.py           # SELFTEST DEMO PASS, ~15 phut
```

Code model tự tìm `src/pipeline` (thư mục cùng cấp); có thể đặt biến môi trường `AIP491_PIPELINE` để trỏ nơi khác.
Code model chỉ dùng numpy/pandas/torch (không cần scikit-learn).

## Môi trường dự kiến

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nhiệm vụ Tuần 1 (lưu trữ): [docs/luu_tru/WEEK_01.md](docs/luu_tru/WEEK_01.md).
