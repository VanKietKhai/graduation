# Bearing Fault Diagnosis with CWT and Transfer Learning

Đồ án tốt nghiệp: chẩn đoán lỗi vòng bi từ tín hiệu rung CWRU bằng Continuous Wavelet Transform (CWT) và Transfer Learning.

## Trạng thái

- Branch hiện tại: `khari`
- Giai đoạn: Tuần 1 - khởi tạo tái lập được
- Dataset nguồn: `../data1/raw/CWRU_Bearing_NumPy/Data` (không commit dữ liệu vào repository)
- Bài toán chính: 4 lớp - Normal, Inner Race (IR), Outer Race (OR), Ball/Rolling Element (B)

## Pipeline mục tiêu

`NPZ rung thô -> manifest và split theo file -> chuẩn hóa/windowing -> CWT scalogram -> transfer learning -> đánh giá -> demo`

Nguyên tắc quan trọng nhất: chia train/validation/test theo **file gốc trước khi tạo sliding windows**. Không được đưa các windows từ cùng một file vào nhiều split.

## Cấu trúc

```text
configs/     Cấu hình thí nghiệm có version
docs/        Backlog, outline báo cáo, kế hoạch demo, literature matrix
src/         Mã nguồn pipeline (sẽ triển khai từ tuần 2)
tests/       Kiểm thử tái lập và chống data leakage
```

## Môi trường dự kiến

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Chi tiết nhiệm vụ và tiêu chí hoàn thành Tuần 1: [docs/WEEK_01.md](docs/WEEK_01.md).
