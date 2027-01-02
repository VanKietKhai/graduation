# CNN lớn hơn có tốt hơn không? (02/01/2027)

Ba mạng lớn hơn cùng họ được train theo đúng công thức v8 (seed 2026, 5 vòng, 15 lần train) rồi ghép 1:1 với P3 đã khóa. Chỉ đổi mạng CNN. Luật chốt trước khi train: [`quy_tac_mo_hinh_lon.json`](../../src/model/quy_tac_mo_hinh_lon.json). Bản lớn chỉ được gọi là tốt hơn khi CNN + P3 cao hơn ít nhất .010 và khoảng tin cậy 95% của mức chênh nằm trên 0.

## Kết quả

**Chưa chứng minh được bản lớn tốt hơn ở cả 3 cặp.** Hệ cuối và số chính .778 giữ nguyên.

Accuracy bản ghi, trung bình đều 4 bộ, sạch/10/5/0 dB, 5 vòng. P3 riêng là .730.

| Mô hình | Tham số | CNN | CNN + P3 | CPU, ms mỗi bản ghi | Phút train mỗi vòng |
|---|---|---|---|---|---|
| ResNet18 | 11,2 triệu | .741 | .774 | 401 | 31 |
| ResNet50 | 24,2 triệu | .722 | .775 | 968 | 50 |
| EfficientNet-B0 | 4,2 triệu | .726 | .772 | 377 | 39 |
| EfficientNet-B3 | 11,0 triệu | .723 | .769 | 697 | 65 |
| ConvNeXt-Tiny | 27,9 triệu | .692 | .789 | 917 | 59 |
| ConvNeXt-Small | 49,6 triệu | .715 | .785 | 1996 | 161 |
| **Trung bình bản nhỏ** | | .720 | **.778** | | |
| **Trung bình bản lớn** | | .720 | **.776** | | |

Mức chênh bản lớn trừ bản nhỏ [khoảng tin cậy 95%]:

| Cặp | CNN | CNN + P3 |
|---|---|---|
| ResNet50 − ResNet18 | −.019 [−.032, −.005] | +.001 [−.007, +.009] |
| EfficientNet-B3 − B0 | −.003 [−.022, +.021] | −.003 [−.010, +.005] |
| ConvNeXt-Small − Tiny | +.024 [−.005, +.055] | −.004 [−.011, +.004] |
| Trung bình 3 cặp | +.001 [−.013, +.015] | −.002 [−.006, +.003] |

- Bản lớn tốn gấp 1,9–2,4 lần thời gian CPU và 1,6–2,7 lần thời gian train.
- Vòng 2 vẫn yếu nhất, khoảng .70 ở cả 6 mạng, nên tăng cỡ mạng không gỡ được điểm yếu này.

## Giới hạn

- Mỗi mạng lớn chỉ có một seed. Khoảng tin cậy lấy lại mẫu theo vòng bi, không gồm dao động do seed. ResNet18 seed 2026 là seed cao nhất trong ba seed (.741, .725, .716), nên mức −.019 của ResNet50 một phần có thể do seed.
- Siêu tham số giữ như v8, không dò riêng cho mạng lớn. Kết luận là "lớn hơn không giúp trong công thức này", không phải "mạng lớn luôn kém".
- Chỉ đo trong miền. Không chấm HUST hay SDUST cho mạng lớn.
- Khi suy luận, họ ConvNeXt dùng FP32 từ 23/12/2026; ConvNeXt-Tiny seed 2026 được chấm trước đó trên T4 với FP16.
- Thời gian CPU đo trên laptop của nhóm, chỉ gồm CNN và 53 đặc trưng, chưa gồm CWT và P3.

## File

| File | Nội dung |
|---|---|
| `ban_ghi_mo_hinh_lon.csv.gz` | Quyết định của CNN, P3 và hệ ghép trên từng bản ghi test |
| `tinh_lai.py` | Tính lại độ chính xác và khoảng tin cậy |
| `so_sanh_mo_hinh_lon.csv`, `ket_luan.json` | Kết quả `ghep_mo_hinh_lon.py` ghi trên laptop |
| `macro_f1_cua_so.csv` | Chỉ số 1 của 15 lần train |
| `cau_hinh/` | 15 cấu hình train (đã che tên tài khoản Kaggle) |

Kiểm tra: P3 tái lập trùng 100%; quyết định của CNN tính lại từ xác suất cửa sổ trùng 94.176/94.176 bản ghi; 15 cấu hình chỉ khác bản nhỏ ở mạng CNN.
