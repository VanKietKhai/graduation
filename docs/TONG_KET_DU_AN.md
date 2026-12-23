# Tổng kết dự án AIP491: chẩn đoán lỗi vòng bi bằng CWT-CNN

Cập nhật: 23/12/2026. Đây là bản đọc chính, chỉ giữ hệ cuối và hai bản cần để so sánh. Các phiên bản khác, bảng đầy đủ và cách tính nằm ở phụ lục: [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md).

## 1. Kết luận chính

- **Hệ cuối là v8 + P3:** CNN đọc ảnh CWT Morlet kèm 53 đặc trưng vật lý, ghép 1:1 với nhánh vật lý P3.
- **Trong miền (vòng bi mới, 4 bộ dữ liệu): accuracy bản ghi .778.** Tính gộp chung mọi bản ghi thì là .744.
- **Trên máy khác (HUST): .730**, khoảng tin cậy 95% là [.601, .852].
- **P3 là phần giúp nhiều nhất khi sang máy mới:** CNN riêng chỉ đạt .483 trên HUST.
- Khó khăn lớn nhất còn lại là **vòng bi chưa từng thấy**, không phải thiếu dung lượng mô hình.

## 2. Bài toán và dữ liệu

Phân loại tín hiệu rung thành 4 lớp: bình thường, lỗi vòng ngoài, lỗi vòng trong, lỗi bi.

| Phần | Dữ liệu | Cách dùng |
|---|---|---|
| Trong miền | CWRU, MFPT, PU, Ottawa: 69 vòng bi | Chia 5 fold **theo vòng bi**, xoay 5 vòng: 3 fold train, 1 val, 1 test |
| Máy khác | HUST: 12 vòng bi 6206–6208, 170 bản ghi mỗi mức nhiễu | Chỉ để kiểm tra. Bản ghi khỏe của 6204/6205 dùng làm mốc cho P3 |
| Nhiễu | NOISEX-92 và Nonspeech cho train/val; toàn bộ Noise15 cho test | 6 mức: sạch, 10, 5, 0, −5, −10 dB |

Không vòng bi nào vừa ở train vừa ở test, và nhiễu test không xuất hiện khi train.

## 3. Hệ cuối

1. Đưa tín hiệu về 12 kHz, cắt cửa sổ 2048 mẫu, chuẩn hóa từng cửa sổ.
2. Biến đổi CWT Morlet (128 thang, 50–5400 Hz) thành ảnh 224×224.
3. CNN (ResNet18, EfficientNet-B0 hoặc ConvNeXt-Tiny) đọc ảnh, ghép với 53 đặc trưng vật lý.
4. P3 phân tích phổ bao theo tần số lỗi của vòng bi, so với mốc máy khỏe.
5. Cộng log-xác suất của CNN và P3 theo tỉ lệ 1:1 trên một bản ghi 22 cửa sổ (khoảng 2 giây).

Demo dùng đúng hệ này, mặc định ResNet18. Khi đóng gói, demo tự so 462 lượt với kết quả đã khóa và trùng 100%.

## 4. So sánh với hai bản quan trọng

Accuracy bản ghi, trung bình sạch đến 0 dB, 5 vòng và 3 mô hình. Cột cuối là macro-F1 theo cửa sổ của riêng CNN, trung bình 0/−5/−10 dB.

| Phiên bản | Trong miền | HUST | CNN khi nhiễu mạnh |
|---|---|---|---|
| CNN v8, không P3 | .720 | .483 | .553 |
| v6 + P3 | .780 | .776 | .492 |
| **v8 + P3 (hệ cuối)** | **.778** | **.730** | **.553** |

- **P3 có ích không?** Có. P3 thêm .058 trong miền và .248 trên HUST (KTC 95% của mức tăng trên HUST: [.156, .340]).
- **Train với nhiễu đa dạng (v8) có ích không?** Có với CNN trong miền, nhất là khi nhiễu mạnh. Chưa thấy lợi ích ở hệ ghép: hai bản ngang nhau trong miền, và v6 + P3 cao hơn trên HUST.

Từng mô hình của hệ cuối:

| Mô hình | Trong miền: CNN | Trong miền: CNN + P3 | HUST: CNN | HUST: CNN + P3 |
|---|---|---|---|---|
| ResNet18 | .741 | .774 | .500 | .760 |
| EfficientNet-B0 | .726 | .772 | .459 | .737 |
| ConvNeXt-Tiny | .692 | .789 | .490 | .694 |
| **Trung bình** | **.720** | **.778** | **.483** | **.730** |

Hệ cuối theo mức nhiễu (trong miền, trung bình 3 mô hình):

| | Sạch | 10 dB | 5 dB | 0 dB | −5 dB | −10 dB |
|---|---|---|---|---|---|---|
| CNN v8 | .741 | .724 | .712 | .702 | .669 | **.626** |
| v8 + P3 | **.771** | **.772** | **.788** | **.783** | **.728** | .588 |

Hệ cuối theo bộ dữ liệu (sạch đến 0 dB): MFPT .944, Ottawa .835, PU .744, CWRU .640.

## 5. Vì sao chọn v8

Luật được đặt ngày 14/12, trước khi có kết quả v8, và chỉ xét CNN trong miền vì CWT-CNN là phương pháp chính.

| Điều kiện (trung bình 3 mô hình) | v6 | Ngưỡng | v8 |
|---|---|---|---|
| Chỉ số 1 (macro-F1 cửa sổ, 6 mức nhiễu) tăng ít nhất .01 | .557 | ≥ .567 | .593, đạt |
| Accuracy bản ghi không giảm quá .005 | .705 | ≥ .700 | .720, đạt |

| Thời điểm | Việc |
|---|---|
| 17/12, 11:09 | Khóa quyết định chọn v8 (`selection_v8.json`) |
| 18/12, 01:08 | Đăng ký trước: v8 là nhóm chính, v6 là đối chứng |
| 18/12, 01:09–01:33 | Chấm HUST một lượt cho v8, v6 và v9b |
| 18/12, 01:39 | Ghép P3, ra điểm cho mọi nhóm |

v6 + P3 cao hơn trên HUST nhưng không được đổi thành hệ cuối, vì như vậy là chọn mô hình theo tập kiểm tra. Kết quả này được giữ lại để báo cáo đầy đủ. Với 12 vòng bi, chưa kết luận được bản nào tổng quát tốt hơn; khoảng tin cậy cho riêng chênh lệch giữa hai bản ghép chưa được tính.

## 6. Ablation wavelet

Chỉ đổi wavelet của CWT, giữ nguyên công thức v8 trên ResNet18. Số là Chỉ số 1 và chênh lệch so với Morlet [KTC 95%].

| Wavelet | Chỉ số 1 | Chênh lệch |
|---|---|---|
| Morlet (đang dùng) | .603 | |
| Mexican hat | .571 | −.032 [−.060, −.008] |
| Complex Morlet | .597 | −.007 [−.020, +.004] |

Mexican hat kém hơn; chưa phát hiện khác biệt giữa Morlet và Complex Morlet. Bảng này chỉ so các wavelet trong CWT, nên không kết luận được CWT tốt hơn hay kém hơn các cách biểu diễn tín hiệu khác.

## 7. Giới hạn

1. **HUST không hoàn toàn mới với nhóm.** Hệ hiện tại chỉ được chấm trên HUST một lần, sau khi đã chốt mô hình. Nhưng một hệ cũ, trước khi làm lại từ đầu ngày 1/12, đã được đánh giá trên HUST vào tháng 11/2026 và có thí nghiệm thích nghi trên đó. Nhóm vì vậy đã biết CNN yếu ở lỗi bi trên HUST trước khi thiết kế P3.
2. **CNN riêng không nhận ra lỗi bi trên HUST** (recall 0). Phần nhận ra được là nhờ P3.
3. **P3 cũng có mặt hại.** Ở −10 dB, hệ ghép thấp hơn CNN riêng (.588 so với .626). Trong miền, recall lỗi bi giảm từ .82–.87 xuống khoảng .50 sau khi ghép. Đã thử tự giảm phiếu P3 khi nhiễu mạnh, nhưng bộ đoán nhiễu báo nhầm 22,9% bản ghi nhiễu nhẹ trên val (cho phép 10%), nên dừng trước khi mở test ([phụ lục mục 13](BAO_CAO_KET_QUA.md)).
4. **Số chính trên HUST không phải số cao nhất.** P3 riêng với mốc khỏe gộp (nền B) đạt .871, luật vật lý không học đạt .750. Cả hai chỉ là quan sát sau khi chấm.
5. **Fold test trong miền đã được dùng lại** qua nhiều phiên bản, nên điểm trong miền có thể hơi lạc quan. Accuracy bản ghi được chọn làm chỉ số chính sau khi đã xem kết quả v5.
6. **Dữ liệu chưa cân đối:** PU chiếm khoảng 88% số cửa sổ; CWRU chỉ có 1 vòng bi bình thường, ghi ở tần số lấy mẫu khác với file lỗi.
7. **Kết quả chưa đồng đều:** vòng 2 đạt .700, vòng 3 và 4 khoảng .75, trong khi vòng 0 và 1 trên .83. Mỗi cấu hình chỉ train với một seed.

## 8. Hướng tiếp theo

- Thu thêm dữ liệu từ máy mới, nhất là lỗi bi, để kiểm chứng lại v6 + P3 và v8 + P3.
- Làm bộ đoán mức nhiễu ít báo nhầm hơn để giảm phiếu P3 khi nhiễu mạnh, rồi kiểm tra trên dữ liệu mới.
- Kiểm tra trên giàn 608 khi có đủ thông số vòng bi.

## 9. Tìm bằng chứng ở đâu

| Cần gì | Ở đâu |
|---|---|
| Số liệu, cấu hình, file khóa của hệ cuối | [ket_qua/](../ket_qua/README.md) |
| Kết quả HUST đầy đủ | [p3_hust_ket_qua.md](../ket_qua/hust/p3_hust_ket_qua.md) |
| Luật và quyết định chọn v8 | [summary_v8.md](../ket_qua/trong_mien/summary_v8.md), [selection_v8.json](../ket_qua/khoa/selection_v8.json) |
| Precision, recall, ma trận nhầm lẫn, độ trễ | [so_bao_ve.md](../ket_qua/bao_ve/so_bao_ve.md) |
| Mọi phiên bản đã thử (phụ lục) | [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md), [LICH_SU_PHIEN_BAN.md](LICH_SU_PHIEN_BAN.md), [EXPERIMENT_REGISTRY.csv](EXPERIMENT_REGISTRY.csv) |
| Cài đặt, train, chấm, chạy demo | [HUONG_DAN_TONG.md](HUONG_DAN_TONG.md), [demo](../src/demo/README.md) |

Trọng số, kho nhiễu và tín hiệu gốc không nằm trong repo.
