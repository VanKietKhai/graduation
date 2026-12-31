# Bằng chứng cho các con số của hệ cuối (31/12/2026)

Tính lại từ file gốc, không train thêm, không đổi hệ cuối.

## 1. Khoảng tin cậy trong miền của v8 + P3

Bootstrap ghép cặp theo vòng bi (69 vòng bi, 2000 lần, seed 2026), phân tầng theo vòng và bộ dữ liệu. Độ chính xác bản ghi, đều 4 bộ, trung bình sạch/10/5/0 dB, trung bình 3 CNN. Script `ktc_v8_p3.py`, bảng đủ từng mô hình `ktc_v8_p3.txt`.

| Chỉ số | Giá trị | KTC 95% |
|---|---|---|
| CNN v8 | .720 | [.652, .782] |
| P3 | .730 | [.665, .792] |
| **v8 + P3** | **.778** | **[.712, .841]** |
| v8 + P3 trừ CNN | +.059 | [+.001, +.120] |
| v8 + P3 trừ P3 | +.048 | [+.026, +.070] |

Xét từng CNN, mức tăng so với CNN chỉ rõ ở ConvNeXt (+.097 [.034, .162]); ResNet18 và EfficientNet-B0 có khoảng tin cậy chứa 0. Khoảng [.715, .840] và mức tăng +.066 trong tài liệu cũ là của **v6 + P3, giao thức 1**. Các khoảng này chưa gồm dao động do seed.

## 2. Mốc so sánh đơn giản

| Cách đoán | Trong miền | HUST |
|---|---|---|
| Luôn đoán một lớp (lớp lợi nhất) | .377 (vòng ngoài) | .265 |
| CNN v8 | .720 | .483 |
| P3 | .730 | .712 |
| Luật vật lý, không học | chưa tính | .750 |
| **v8 + P3** | **.778** | **.730** |

Trên HUST, luật vật lý không học (.750) và P3 với nền gộp (.871) cao hơn hệ cuối. Cả hai là quan sát sau khi chấm.

## 3. Số cửa sổ trong một bản ghi (chỉ CNN)

| Cửa sổ | 1 | 5 | 11 | 22 (đang dùng) | 44 |
|---|---|---|---|---|---|
| Thời gian (s) | 0,17 | 0,51 | 1,02 | 1,96 | 3,84 |
| Mọi file | .674 | .706 | .714 | .720 | – |
| Chỉ file đủ 44 cửa sổ | .664 | .696 | .705 | .708 | .712 |

Từ 11 cửa sổ trở lên kết quả đổi dưới 1 điểm, nên số 22 không phải do chọn may. Bảng đủ: `do_nhay_cua_so.txt`, `do_nhay_cua_so.csv`.

## 4. Độ nhạy cảm biến

Nhân tín hiệu với 0,1 hoặc 10: xác suất của CNN lệch tối đa 0,0001 (thử trên ResNet18 vòng 0, tín hiệu giả lập). Ở P3 chỉ 1 trong 57 đặc trưng đổi (log RMS, đúng 1 đơn vị). Nếu nền khỏe đo bằng cùng cảm biến thì độ lệch này bị trừ mất; nếu dùng nền gộp thì không.
