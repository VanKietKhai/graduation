# Ba seed của v8 + P3 trong miền (01/01/2027)

Câu hỏi: số chính 77,8% có phải do may mắn khi chọn seed 2026 không? Cách làm: train lại v8 với seed 2027 và 2028 (3 CNN × 5 vòng × 2 seed = 30 lần), chỉ đổi seed, rồi ghép 1:1 với P3 đã khóa. P3 giữ nguyên ở cả 3 seed.

Luật chốt trước khi train (31/12/2026): báo cả 3 seed, không chọn seed cao nhất. Nếu trung bình 3 seed thấp hơn .778 quá 1 điểm phần trăm thì số chính trong miền đổi thành trung bình 3 seed. Không chấm HUST hay SDUST với seed mới.

## Kết quả

Accuracy bản ghi, trung bình đều 4 bộ, sạch/10/5/0 dB, 5 vòng, 3 CNN. P3 riêng là .730.

| | Seed 2026 (đã khóa) | Seed 2027 | Seed 2028 | Trung bình 3 seed | Độ lệch chuẩn giữa seed |
|---|---|---|---|---|---|
| CNN v8 | .720 | .714 | .715 | .716 [.649, .779] | .003 |
| **v8 + P3** | **.778** | .774 | .773 | **.775 [.710, .837]** | .003 |
| ResNet18 + P3 | .774 | .770 | .769 | .771 | .003 |
| EfficientNet-B0 + P3 | .772 | .772 | .767 | .770 | .003 |
| ConvNeXt-Tiny + P3 | .789 | .780 | .783 | .784 | .005 |

- **Số chính giữ nguyên .778**: trung bình 3 seed chỉ thấp hơn .003, dưới ngưỡng .010. Seed 2026 là seed cao nhất trong ba seed.
- Ghép cao hơn CNN +.059 [.003, .120] và cao hơn P3 +.045 [.024, .067]. Cả 9/9 cặp (seed, CNN) đều tăng so với CNN và so với P3.
- Xét riêng từng CNN, chỉ ConvNeXt-Tiny có khoảng tin cậy của mức tăng so với CNN nằm hẳn trên 0 (+.079 [.019, .142]).
- Ở mức cửa sổ, macro-F1 (Chỉ số 1) của CNN đổi theo seed nhiều hơn: .593, .576, .574.

## Giới hạn

- Khoảng tin cậy lấy lại mẫu theo vòng bi và chứa .75, nên vẫn chưa khẳng định được mục tiêu 75%. Nguồn dao động lớn là vòng bi và vòng chia (vòng 2 khoảng .70, vòng 1 khoảng .86), không phải seed.
- Ba seed chỉ cho ước lượng thô của độ lệch chuẩn. Chưa đo dao động do seed của P3, và chưa có seed khác cho v6 trở về trước.
- Kết quả này không nói gì về máy lạ.

## File

| File | Nội dung |
|---|---|
| `ban_ghi_seed2027.csv.gz`, `ban_ghi_seed2028.csv.gz` | Quyết định của CNN, P3 và hệ ghép trên từng bản ghi test |
| `tinh_3_seed.py` | Tính lại mọi số accuracy ở trên |
| `macro_f1_cua_so.csv` | Chỉ số 1 của 30 lần train, tính lại từ xác suất từng cửa sổ |
| `cau_hinh/` | 30 cấu hình train (đã che tên tài khoản Kaggle). So với v8 chỉ khác seed |

Kiểm tra: chạy lại seed 2026 trùng 100% kết quả đã khóa; P3 tái lập trùng 100%; quyết định của CNN tính lại từ xác suất cửa sổ trùng 188.352/188.352 bản ghi. Trọng số và xác suất từng cửa sổ (110 MB) không đưa lên GitHub.
