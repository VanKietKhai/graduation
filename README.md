# Bearing Fault Diagnosis with CWT and Transfer Learning

Đồ án tốt nghiệp: chẩn đoán lỗi vòng bi từ tín hiệu rung CWRU bằng Continuous Wavelet Transform (CWT) và Transfer Learning.

## Trạng thái

- Phiên bản code hiện tại: **v9** (v9a hiệu chỉnh theo nền máy khỏe, v9b CWT theo bậc quay), đang chạy thực nghiệm; HUST chưa chấm.
- Dữ liệu: CWRU, MFPT, PU (Paderborn), Ottawa (train/val/test theo vòng bi, 5 vòng); HUST là tập ngoài, chấm một lần.
- Bài toán chính: 4 lớp - Normal, Outer, Inner, Ball. Mô hình: CWT + 53 đặc trưng vật lý (hybrid), ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny.
- Hướng dẫn chạy từng phiên bản: [docs/huong_dan/](docs/huong_dan/) (mới nhất: `HUONG_DAN_V9.md`).
- Báo cáo kết quả tổng hợp v4.1 → v8 (trước v9 và HUST): [docs/BAO_CAO_KET_QUA.md](docs/BAO_CAO_KET_QUA.md).

## Pipeline mục tiêu

`NPZ rung thô -> manifest và split theo file -> chuẩn hóa/windowing -> CWT scalogram -> transfer learning -> đánh giá -> demo`

Nguyên tắc quan trọng nhất: chia train/validation/test theo **file gốc trước khi tạo sliding windows**. Không được đưa các windows từ cùng một file vào nhiều split.

## Cấu trúc

```text
src/data_audit/  Kiểm kê dữ liệu gốc (audit_data.py), thông số vòng bi Ottawa, vẽ hình dữ liệu
src/data_split/  Chia 5 fold theo vòng bi (make_folds.py) -> files_folds.csv (đã khóa SHA256)
src/pipeline/    Kho cửa sổ 1D (build_store.py), CWT dùng chung (cwt_core.py), nhiễu (noise.py, chia_nhieu.py),
                 dataset/sampler (dataset.py), selftest.py; files_folds.csv + audit_files.csv là đầu vào đã khóa
src/model/       Mô hình, train/evaluate, chọn mô hình (summarize.py), HUST (score_hust.py), chỉ số bản ghi,
                 nhánh P3, v9a (hieu_chinh_khoe.py), notebook Kaggle, selftest_model.py
configs/         Cấu hình thí nghiệm ban đầu (tuần 1)
docs/            Backlog, outline báo cáo, kế hoạch demo, literature matrix, hướng dẫn chạy, kết quả kiểm kê dữ liệu
tests/           (dành cho kiểm thử pytest; selftest hiện nằm trong src/pipeline và src/model)
```

Không đưa lên git: dữ liệu gốc, kho cửa sổ `store_v41/`, kho nhiễu, thư mục kết quả `result/`, trọng số `*.pt`, file zip (xem `.gitignore`).

## Kiểm thử nhanh (CPU, dữ liệu giả lập)

```bash
cd src/pipeline && python selftest.py          # SELFTEST PASS (90 kiem tra), ~1 phut
cd ../model && python selftest_model.py         # SELFTEST MODEL PASS (238 kiem tra), ~20-40 phut
```

Code model tự tìm `src/pipeline` (thư mục cùng cấp); có thể đặt biến môi trường `AIP491_PIPELINE` để trỏ nơi khác.
Code model chỉ dùng numpy/pandas/torch (không cần scikit-learn).

## Môi trường dự kiến

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Chi tiết nhiệm vụ và tiêu chí hoàn thành Tuần 1: [docs/WEEK_01.md](docs/WEEK_01.md).
