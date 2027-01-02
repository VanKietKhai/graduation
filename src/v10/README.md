# src/v10 – CNN ResNet18 chủ đạo, P3 xác minh (lộ trình 02/01/2027)

**Trạng thái: đã viết code và chạy smoke-test trên CPU với kho giả lập. CHƯA train, CHƯA có kết quả v10.** Hệ chính thức vẫn là v8 + P3.

Thư mục này chỉ *import* code v8 (`model/`, `pipeline/`), không sửa file nào của v8. Kết quả ghi riêng vào `ket_qua_v10/`. Đây không phải nhánh "v10" cũ tháng 12/2026 (bỏ từng bộ dữ liệu, đã đóng 31/12); tên lần chạy mới bắt đầu bằng `v10_b<bước>_`.

## File

| File | Việc | Cơ chế → tác động kỳ vọng → cách đo |
|---|---|---|
| `khoa_hust_v10.py` | Khóa cứng HUST 6206–6208 | Đọc tín hiệu, nhãn, file kết quả cũ hoặc import module chấm HUST đều báo lỗi. Không có tùy chọn mở khóa |
| `lay_mau_v10.py` | Bước 1a, cân bộ dữ liệu | PU 45 % mỗi epoch (v8: 87,5–88,9 %) → bớt học thuộc máy PU, lỗi bi tăng từ ~2,5 % lên 10–14 % lượt rút → val F1, dev |
| `loss_v10.py` | Bước 1b, loss bù lớp | Cộng τ·log(tỷ lệ lớp) lúc train, τ = 0,5 → đẩy điểm lỗi bi lên → recall lỗi bi |
| `doi_pho_v10.py` | Bước 1c, đổi phổ 1D | Nghiêng phổ hoặc nâng/hạ một dải 6–12 dB, xác suất 0,5, trước khi trộn nhiễu → bớt bám vào cộng hưởng của một máy → dev |
| `anh_v10.py` | Bước 2, ảnh 3 kênh | R = CWT gốc; G = phổ bao theo thời gian (lọc trên 1500 Hz → Hilbert → STFT 10–500 Hz); B = CWT dải cao → thấy nhịp va đập thay vì chỉ thấy dải cộng hưởng → dev, −10 dB |
| `mixstyle_v10.py` | Bước 3, MixStyle Layer 1 và 2 | Trộn trung bình/độ lệch kênh giữa 2 mẫu khác bộ → bớt dấu vết riêng của máy → dev và độ lệch giữa các vòng |
| `ghep_cong_v10.py` | Ghép có cổng với P3 đã khóa | S = a_CNN + w·b_P3; kiểm SHA `p3_r0..r4.npz`; cảnh báo khi đỉnh BPFO/BPFI/2×BSF mâu thuẫn với CNN |
| `train_v10.py` | Train, chỉ lưu theo val | Tắt hết công tắc (`--buoc 0`) thì trọng số trùng v8 |
| `cham_dev_v10.py` | Chấm val + HUST 6204/6205, so với v8 cùng vòng | Tự kiểm: v8 r0 và r2 phải ra lại 0,710 và 0,417 |
| `selftest_v10r.py` | Smoke-test và checklist rò rỉ | `--phan nhanh`, `buoc`, `cham`, `v8 --mo-hinh <tên>` |

## Chạy trên laptop

Giải nén thành `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\v10` (cạnh `code`, `pipeline1`, `pipeline`). Trong Anaconda Prompt:

```bat
cd /d C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\v10
1_chay_thu.bat      :: khoảng 1–2 phút, không train; in hình dạng ảnh, tỷ lệ PU, thời gian ước lượng
2_buoc1.bat         :: Bước 1, r0 và r2, rồi chấm dev. CHỈ chạy sau khi đã duyệt
```

Cả hai dùng các cài đặt mặc định của `--buoc 1`. Tắt riêng một phần: `--eq-p 0`, `--la-tau 0`, `--can-bo tat`. Máy tắt giữa chừng: chạy lại lệnh train đó kèm `--tiep-tuc`.

## Chạy trên Kaggle T4 (Bước 1)

1. Tải `code_v10_moi.zip` (v10 + model + pipeline + noise_split.json) lên Kaggle thành một dataset; gắn dataset đó và kho `store_v41`.
2. Import `kaggle_v10_buoc1.ipynb`, chọn GPU T4 x2, Internet On, Save & Run All. Hai GPU train song song 4 lần (r0, r2; có và không đổi phổ).
3. Tải `ket_qua_V10_B1.zip` về thư mục Downloads, chạy `3_cham_kaggle.bat` trên laptop để chấm val và dev 6204/6205.

**EfficientNet-B0 và ConvNeXt-Tiny** (duyệt 02/01/2027): dataset `code_v10_3mohinh.zip`, notebook `kaggle_v10_3mohinh.ipynb`, phiên `V10_B1_EFF` và `V10_B1_CNX`. Đủ 3 file `ket_qua_V10_B1*.zip` thì chạy `4_cham_3_mo_hinh.bat`. Quy tắc: một cấu hình chung cho cả 3; tiêu chí dưới đây tính trên trung bình 3 mô hình trong từng vòng, thêm điều kiện ít nhất 2/3 mô hình tăng trên dev; báo cáo cả 3.

Laptop RTX 3050 Ti đo được khoảng 3,2 phút/epoch (`1_chay_thu.bat`, 02/01/2027).

## Tiêu chí đạt (đề xuất, chốt trước khi train; `TIEU_CHI` trong `cham_dev_v10.py`)

So với mốc cùng vòng: dev sạch..0 dB tăng ≥ 0,05; không vòng nào tụt quá 0,02; dev −10 dB không tụt quá 0,02; val F1 không giảm; recall lỗi bi trên dev > 0.

Mốc ResNet18 v8 trên dev (TB 6205 và 6204, 6 mức nhiễu): r0 .710, r1 .519, r2 .417, r3 .495, r4 .509; recall lỗi bi = 0 ở cả 5 vòng.

## Giới hạn phải nhớ

- Dev chỉ có 7 vòng bi, 1 vòng bi lỗi bi (15 bản ghi). Chênh lệch giữa các vòng v8 đã là .29, nên 2 vòng chỉ đủ để loại ý tưởng kém, chưa đủ để kết luận ý tưởng tốt.
- HUST 6206–6208 đã được xem 3 lần ở hệ cũ. Lần chấm ở Bước 4 là "chấm một lần cho v10", không phải "chưa từng chấm".
- P3 trên HUST dùng bản ghi khỏe của 6204/6205 làm mốc; cũng chính 6204/6205 được dùng để chọn cấu hình.

## Giàn 608 (ESP32) – chỉ ghi cấu trúc, chưa làm

1. Zero-shot trước: ≥ 15 s tín hiệu khỏe của chính vòng 608 → ~7 bản ghi làm nền khỏe cho P3 (cần tối thiểu 5); khai hình học 608 và tốc độ quay; không train gì.
2. Chỉ khi zero-shot không đủ: few-shot, học lại riêng lớp cuối của CNN với vài bản ghi mỗi lớp, chia theo lần tháo lắp để không rò rỉ.
