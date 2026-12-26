# Giàn 608 với hệ v8 + P3

Đọc bản thu do web giám sát của giàn xuất ra, chẩn đoán bằng CNN v8 + P3, và cho mô hình làm quen với giàn. Không train lại v8, không sửa web giám sát, không ghi đè mô hình gốc.

| Tệp | Việc |
|---|---|
| `ban_thu.py` | Đọc `piezo.wav` + `thong_tin.json`, tìm mẫu hỏng, chỉ giữ các đoạn 1,96 s sạch |
| `thich_nghi.py` | Tạo mốc máy khoẻ cho P3, AdaBN (ResNet18, EfficientNet-B0), fine-tune (ConvNeXt-Tiny) |
| `danh_gia.py` | Chấm trước và sau thích nghi trên cùng tập test, tự loại bản thu đã dùng để mồi |

Cần gói mô hình `src/demo/demo_models/` (cách đóng gói: [README của demo](../demo/README.md), bước 1). Trên Mac, chép thư mục này từ máy Windows sang.

## Bước 1. Thu bản sạch

Nạp firmware 1.000.000 baud, chạy web giám sát với `--baud 1000000`, chọn nhãn và mã vòng bi, rồi cắt 10 giây. Kiểm tra:

```bash
cd src/gian_608
python ban_thu.py ~/Documents/GianThu608/du_lieu_web
```

Mỗi bản thu cần dưới 0,1% mẫu hỏng. Bản 10 giây sạch cho 5 bản ghi. Đoạn hỏng nhiều hơn mức này bị bỏ, vì xung do rớt byte trông giống xung lỗi vòng bi.

## Bước 2. Tạo mốc máy khoẻ (làm được ngay với vòng bi b01)

```bash
python thich_nghi.py nen --khoe ~/Documents/GianThu608/du_lieu_web/normal_b01_cat10s_...
```

Từ đây P3 so với chính giàn này thay vì mốc gộp của các máy khác. Bản thu làm mốc không được dùng lại để kiểm tra.

## Bước 3. Mở demo

```bash
cd ../demo
python app.py --gian ~/Documents/GianThu608/du_lieu_web
```

Vào tab **Giàn 608**, cắt 10 giây ở web giám sát, bấm **Làm mới**, chọn bản thu trên cùng rồi bấm **Chẩn đoán**.

## Bước 4. AdaBN và fine-tune (khi có vòng bi lỗi)

```bash
python thich_nghi.py adabn    --ban-thu <các bản thu mồi>
python thich_nghi.py finetune --ban-thu <các bản thu mồi, đủ 4 lớp>
python danh_gia.py --ban-thu ~/Documents/GianThu608/du_lieu_web
```

- **AdaBN** không dùng nhãn để học, nhưng từ chối chạy nếu mọi bản thu đều cùng một lớp. Khi chỉ có vòng bi khoẻ, BatchNorm sẽ chỉnh theo riêng lớp đó và dễ làm lệch mô hình.
- **Fine-tune** cần nhãn đủ 4 lớp. Mặc định chỉ học lớp cuối; `--pham-vi tang_cuoi` học cả tầng cuối của backbone. Nên chạy trên máy có GPU.
- Để có số đo đáng tin, mỗi lớp cần ít nhất 2 vòng bi: một để mồi, một để test. `danh_gia.py` tự loại mọi vòng bi đã dùng để fine-tune, nhận ra vòng bi qua nhãn và **mã vòng bi**, nên phải đặt mã khác nhau cho từng vòng bi.
- Trên HUST, AdaBN và học lại lớp cuối không giúp hệ ghép CNN + P3 ([TONG_KET mục 6b](../../docs/TONG_KET_DU_AN.md), [BAO_CAO mục 14](../../docs/BAO_CAO_KET_QUA.md)). Vì vậy demo mặc định dùng mô hình gốc; chỉ đổi khi `danh_gia.py` cho thấy bản thích nghi tốt hơn trên giàn.

Kiểm thử: `pytest tests/test_gian_608.py` (bản thu và trọng số giả lập). Chưa có số đo nào trên bản thu thật của giàn.
