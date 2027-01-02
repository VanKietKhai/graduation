# Tổng kết dự án AIP491: chẩn đoán lỗi vòng bi bằng CWT-CNN

Cập nhật: 23/12/2026. Đây là bản đọc chính, chỉ giữ hệ cuối và hai bản cần để so sánh. Các phiên bản khác, bảng đầy đủ và cách tính nằm ở phụ lục: [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md).

**Thuật ngữ dùng trong file này** (bảng đầy đủ: [THUAT_NGU.md](THUAT_NGU.md)):

| Thuật ngữ | Nghĩa ngắn |
|---|---|
| Cửa sổ / bản ghi | Cửa sổ = 2048 mẫu ở 12 kHz (≈ 0,17 s). Bản ghi = 22 cửa sổ liên tiếp (≈ 1,96 s), kết luận bằng tổng log-xác suất |
| Accuracy bản ghi | Tỉ lệ bản ghi đoán đúng, trung bình sạch/10/5/0 dB, trung bình đều 4 bộ dữ liệu, 5 vòng |
| Chỉ số 1 | Macro-F1 (trung bình đều F1 của 4 lớp) theo cửa sổ, trung bình 6 mức nhiễu và 5 vòng; dùng để nhận/loại phiên bản CNN |
| P3 (nhánh phổ bao) | Nhánh vật lý chạy song song với CNN: đo phổ bao tại tần số lỗi của vòng bi, so với mốc máy khỏe, rồi ghép 1:1 với CNN |
| Nền A / nền B | Mốc máy khỏe cho P3. A = 30 bản ghi khỏe của chính máy HUST (6204, 6205), là nền chính. B = bản ghi khỏe của các bộ train/val, chỉ tham chiếu |
| τ | Hiệu chỉnh xác suất CNN theo tỉ lệ lớp lúc train, p × (1 / tỉ lệ lớp)^τ; τ = 0,5 là cải tiến sau HUST |
| Giao thức 2 | Nhiễu test chỉ lấy từ Noise15, kho nhiễu không có trong train/val (áp dụng từ v8) |
| KTC 95% | Khoảng tin cậy 95%, bootstrap theo vòng bi |
| Trong miền / HUST | Trong miền = vòng bi mới của 4 bộ đã train. HUST = máy khác, không dùng khi train |

## 1. Kết luận chính

- **Hệ cuối là v8 + P3:** CNN đọc ảnh CWT Morlet kèm 53 đặc trưng vật lý, ghép 1:1 với nhánh vật lý P3.
- **Trong miền (vòng bi mới, 4 bộ dữ liệu): accuracy bản ghi .778.** Tính gộp chung mọi bản ghi thì là .744.
- **Trên máy khác (HUST): .730**, khoảng tin cậy 95% là [.601, .852]. Đây vẫn là số chính.
- **Cải tiến sau (23/12): hiệu chỉnh CNN τ = 0,5** theo tỉ lệ lớp lúc train, chọn trên HUST 6204/6205. HUST 6206–6208 đạt .827 (khoảng tin cậy 95%: .681–.957), trong miền .781. Đây là kết quả sau khi đã xem HUST nên cần xác nhận trên dữ liệu mới (mục 6b); SDUST đã xác nhận chiều tăng (mục 6c).
- **Máy lạ thứ hai (SDUST, 31/12): .733**, khoảng tin cậy 95% là [.684, .799]. Luật khóa trước, chấm một lần. Có τ = 0,5 thì đạt .813 (mục 6c).
- **P3 là phần giúp nhiều nhất khi sang máy mới:** CNN riêng chỉ đạt .483 trên HUST và .414 trên SDUST. Trên SDUST, P3 đứng riêng (.833) còn cao hơn hệ ghép.
- Khó khăn lớn nhất còn lại là **vòng bi chưa từng thấy**, không phải thiếu dung lượng mô hình.

## 2. Bài toán và dữ liệu

Phân loại tín hiệu rung thành 4 lớp: bình thường, lỗi vòng ngoài, lỗi vòng trong, lỗi bi.

| Phần | Dữ liệu | Cách dùng |
|---|---|---|
| Trong miền | CWRU, MFPT, PU, Ottawa: 69 vòng bi | Chia 5 fold **theo vòng bi**, xoay 5 vòng: 3 fold train, 1 val, 1 test |
| Máy khác | HUST: 12 vòng bi 6206–6208, 170 bản ghi mỗi mức nhiễu | Chỉ để kiểm tra. Bản ghi khỏe của 6204/6205 dùng làm mốc cho P3; từ 23/12, 6204/6205 còn dùng để chọn τ và so các biến thể (mục 6b) |
| Nhiễu | NOISEX-92 và Nonspeech cho train/val; toàn bộ Noise15 cho test | 6 mức: sạch, 10, 5, 0, −5, −10 dB |

Không vòng bi nào vừa ở train vừa ở test, và nhiễu test không xuất hiện khi train.

## 3. Hệ cuối

1. Đưa tín hiệu về 12 kHz, cắt cửa sổ 2048 mẫu, chuẩn hóa từng cửa sổ.
2. Biến đổi CWT Morlet (128 thang, 50–5400 Hz) thành ảnh 224×224.
3. CNN (ResNet18, EfficientNet-B0 hoặc ConvNeXt-Tiny) đọc ảnh, ghép với 53 đặc trưng vật lý.
4. P3 phân tích phổ bao theo tần số lỗi của vòng bi, so với mốc máy khỏe.
5. Cộng log-xác suất của CNN và P3 theo tỉ lệ 1:1 trên một bản ghi 22 cửa sổ (khoảng 2 giây).

Demo dùng hệ này, mặc định ResNet18, và thêm một bước trước khi gộp: xác suất CNN được hiệu chỉnh τ = 0,5 (mục 6b), rồi mới gộp 1:1 với P3. Lúc đóng gói (bản chưa có τ), demo tự so 462 lượt với kết quả đã khóa và trùng 100%. Kiểm tra ngày 23/12: tắt τ thì khớp 360/360 với kết quả cũ, bật τ thì khớp 144/144 với lần chấm HUST có τ.

## 4. So sánh với hai bản quan trọng

Accuracy bản ghi, trung bình sạch đến 0 dB, 5 vòng và 3 mô hình. Cột cuối là macro-F1 theo cửa sổ của riêng CNN, trung bình 0/−5/−10 dB.

| Phiên bản | Trong miền | HUST | CNN khi nhiễu mạnh |
|---|---|---|---|
| CNN v8, không P3 | .720 | .483 | .553 |
| v6 + P3 | .780 | .776 | .492 |
| **v8 + P3 (hệ cuối)** | **.778** | **.730** | **.553** |
| v8 + P3 + τ = 0,5 (cải tiến sau, mục 6b) | .781 | .827 | chưa đo |

- **P3 có ích không?** Có. P3 thêm .058 trong miền và .248 trên HUST (KTC 95% của mức tăng trên HUST: [.156, .340]).
- **Vì sao P3 giúp nhiều nhất trên HUST?** P3 đo đỉnh tại tần số lỗi, tính từ tốc độ quay và kích thước của chính vòng bi đang kiểm tra, nên không phụ thuộc vào hình dạng ảnh CWT của các máy đã train. Số đo ủng hộ: một luật vật lý không học đạt .750 trên HUST, còn CNN riêng đạt .483. Mức tăng .248 chia theo lớp: bình thường +.102, bi +.070, vòng trong +.040, vòng ngoài +.036. Việc CNN yếu vì hình dạng ảnh đổi theo máy là cách giải thích, chưa được kiểm chứng riêng. Chi tiết: [HOI_DAP_DU_AN.md, câu 10](HOI_DAP_DU_AN.md).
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
| v8 + P3 + τ = 0,5 | .780 | .772 | .790 | .784 | .716 | .566 |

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

## 6. Giới hạn

1. **HUST không hoàn toàn mới với nhóm.** Hệ v8 + P3 được chấm trên HUST một lần sau khi chốt (18/12). Ngày 23/12 chấm thêm một lần cho τ và các biến thể đã đăng ký trước. Tính cả hệ cũ, tập 6206–6208 đã được xem 3 lần. Ngoài ra, một hệ cũ, trước khi làm lại từ đầu ngày 1/12, đã được đánh giá trên HUST vào tháng 11/2026 và có thí nghiệm thích nghi trên đó. Nhóm vì vậy đã biết CNN yếu ở lỗi bi trên HUST trước khi thiết kế P3.
2. **CNN riêng không nhận ra lỗi bi trên HUST** (recall 0, kể cả khi có τ). Phần nhận ra được là nhờ P3. Có τ, hệ ghép tăng recall bi từ .340 lên .936, đổi lại vòng ngoài giảm từ .750 xuống .685.
3. **P3 cũng có mặt hại.** Ở −10 dB, hệ ghép thấp hơn CNN riêng (.588 so với .626). Trong miền, recall lỗi bi giảm từ .82–.87 xuống khoảng .50 sau khi ghép; có τ thì lên .584 (từ .499), nhưng −5 dB giảm từ .728 xuống .716 và −10 dB từ .588 xuống .566. Đã thử tự giảm phiếu P3 khi nhiễu mạnh, nhưng bộ đoán nhiễu báo nhầm 22,9% bản ghi nhiễu nhẹ trên val (cho phép 10%), nên dừng trước khi mở test ([phụ lục mục 12](BAO_CAO_KET_QUA.md)).
4. **Số chính trên máy lạ không phải số cao nhất.** Trên SDUST, P3 riêng đạt .833 và luật vật lý đạt .791, đều cao hơn hệ ghép .733. Trên HUST, P3 riêng với mốc khỏe gộp (nền B) đạt .871, luật vật lý không học đạt .750. Cả hai chỉ là quan sát sau khi chấm.
5. **Fold test trong miền đã được dùng lại** qua nhiều phiên bản, nên điểm trong miền có thể hơi lạc quan. Accuracy bản ghi được chọn làm chỉ số chính sau khi đã xem kết quả v5.
6. **Dữ liệu chưa cân đối:** PU chiếm khoảng 88% số cửa sổ; CWRU chỉ có 1 vòng bi bình thường, ghi ở tần số lấy mẫu khác với file lỗi.
7. **Kết quả chưa đồng đều:** vòng 2 đạt .700, vòng 3 và 4 khoảng .75, trong khi vòng 0 và 1 trên .83.
8. **Chưa chắc đã vượt 75%:** số trong miền .778 có khoảng tin cậy 95% [.712, .841], khoảng này chứa .75, nên chưa khẳng định được là đã đạt mục tiêu 75%. Cách tính và mốc so sánh: [`ket_qua/bang_chung/`](../ket_qua/bang_chung/README.md).
9. **Seed và độ dao động:** đến v5 dùng seed 42, từ v6 dùng seed 2026. Riêng v8 đã train thêm seed 2027 và 2028: v8 + P3 đạt .778, .774, .773, trung bình .775, độ lệch chuẩn .003 ([`ket_qua/seed/`](../ket_qua/seed/README.md)). Các phiên bản khác chỉ có một seed. Chênh lệch giữa các phiên bản liền nhau (thường .01–.04) nhỏ hơn độ lệch giữa 5 vòng (.10–.13), nên nhiều mức tăng chưa tách được khỏi dao động ngẫu nhiên. Thay bằng mạng lớn hơn cùng họ cũng không tăng: v8 + P3 trung bình .776 so với .778 ([`ket_qua/mo_hinh_lon/`](../ket_qua/mo_hinh_lon/README.md)).
10. **Lỗi bi chỉ có ở CWRU (4 vòng bi) và Ottawa (5 vòng bi).** PU và MFPT không có lỗi bi, nên mô hình học lỗi bi từ ít máy.
11. **Vòng 2 không có MFPT trong test**, nên điểm "đều bộ" của vòng này là trung bình 3 bộ, không phải 4. CWRU normal (1 vòng bi) nằm ở fold 2, nên ở vòng 1 và vòng 2 tập train không có mẫu CWRU normal nào.
12. **CBAM không được ràng buộc theo vòng quay.** Cửa sổ 2048 mẫu ở 12 kHz dài 0,17 s, phủ khoảng 3,9–5,5 vòng quay với phần lớn dữ liệu; riêng PU ở 900 v/ph chỉ phủ 2,56 vòng (khoảng 22% số cửa sổ). Khối chú ý không có ràng buộc nào về "3 vòng quay". Bỏ CBAM (ablation B1 trên v5) đổi Chỉ số 1 lần lượt +.002 / +.013 / −.008 cho ResNet18 / EffNet / ConvNeXt, tức không đo được tác dụng. Vì vậy không nên nói CBAM "học được chu kỳ 3 vòng quay".

## 6b. Cải tiến sau HUST: hiệu chỉnh τ = 0,5 (23/12/2026)

Lớp bi chỉ chiếm khoảng 2,6% dữ liệu train nên CNN hiếm khi đoán lỗi bi và lấn át P3. Cách sửa: nhân xác suất CNN của từng lớp với (1 / tỉ lệ lớp lúc train)^τ rồi chuẩn hóa lại, không train lại. τ được chọn trong {0; 0,5; 1} trên HUST 6204/6205 và fold val trong miền theo luật khóa trước. 6206–6208 chỉ chấm một lần ở cuối. Chi tiết: [GIAI_THICH_CAC_CON_SO.md](GIAI_THICH_CAC_CON_SO.md) mục 5 và 6.

| Accuracy bản ghi, sạch..0 dB | CNN + P3 (số chính) | + τ = 0,5 (cải tiến sau) |
|---|---|---|
| Trong miền | .778 | .781 |
| HUST 6206–6208 | .730 | .827 (khoảng tin cậy 95%: .681–.957) |

- Mức tăng trên HUST là +.097, khoảng tin cậy 95% từ +.016 đến +.150. Recall lỗi bi tăng từ .340 lên .936.
- **Đánh đổi:** recall vòng ngoài trên HUST giảm từ .750 xuống .685. Trong miền giảm nhẹ khi nhiễu mạnh: −5 dB từ .728 xuống .716, −10 dB từ .588 xuống .566.
- **Giảm phiếu P3 khi nhiễu gần −10 dB (23/12/2026):** khi bộ dò báo nhiễu rất nặng, P3 không được tính phiếu. Trên fold test trong miền, hệ có τ tăng từ .716 lên .733 ở −5 dB và từ .566 lên .582 ở −10 dB; sạch đến 0 dB từ .781 lên .786. Bộ dò chỉ nhận ra 34% bản ghi −10 dB. Chưa đo trên HUST 6206–6208, nên .730 và .827 là của hệ gộp 1:1.
- Lần chấm HUST ngày 23/12/2026 dùng code ở commit 545475f, khớp SHA256 trong dang_ky_truoc.json. Sau đó tn_adabn.py và tn_dev_hust.py được đổi để ConvNeXt chạy FP32, nên SHA của hai file này không còn khớp; kết quả đã chấm không đổi.
- τ không làm CNN riêng nhận ra lỗi bi trên HUST. Nó chỉ giúp CNN bớt cản P3.
- Phải báo cả .730 và .827: lỗi bỏ sót lỗi bi được phát hiện từ chính 6206–6208, và tập 6204/6205 dùng để chọn τ chỉ có 7 vòng bi (1 vòng bi lỗi bi).

**Các cách đã thử cùng đợt và bị loại** (điểm trên 6204/6205 / fold val trong miền):

| Cách | Kết quả | Lý do loại |
|---|---|---|
| Đổi trọng số CNN khi gộp (0,75) | .714 / .736 | Tăng quá ít so với mốc .711 |
| P3 hai tầng (biến thể điểm cao nhất) | .856 / .496 | Trong miền tụt mạnh |
| AdaBN | Tốt nhất khi không áp dụng (α = 0) | Không có lợi khi gộp với P3; ConvNeXt dùng LayerNorm nên không áp dụng được |

Code: `src/model/tn_*.py` ([README mục 9](../src/model/README.md)).

## 6c. Máy lạ thứ hai: SDUST (31/12/2026)

SDUST là máy chưa từng dùng để train hay chọn gì. Hệ v8 + P3 đã khóa, luật đưa lên GitHub trước, chấm một lần: 10 vòng bi 6205, 5 tốc độ, 450 bản ghi mỗi mức nhiễu.

| Accuracy bản ghi, sạch..0 dB | HUST 6206–6208 | SDUST |
|---|---|---|
| CNN riêng | .483 | .414 |
| P3 riêng | .712 | .833 |
| **CNN + P3 (số chính)** | **.730** | **.733** [.684, .799] |
| CNN + P3, τ = 0,5 | .827 | .813 [.765, .877] |
| Luật vật lý, không học | .750 | .791 |

- **P3 giúp CNN trên cả hai máy lạ:** trên SDUST +.319, khoảng tin cậy 95% từ +.264 đến +.380.
- **τ = 0,5 được xác nhận** trên máy không dùng để chọn τ: accuracy +.080, recall lỗi bi từ .221 lên .557.
- **CNN chưa giúp P3 trên máy lạ.** Trên SDUST hệ ghép kém P3 riêng .100 [−.131, −.065], vì CNN không nhận ra bản ghi lỗi bi nào. Lợi ích của việc ghép so với P3 riêng mới chỉ thấy rõ trong miền (+.048).
- **P3 cần đúng thông số vòng bi.** Tài liệu SDUST ghi 9 bi, tín hiệu cho thấy 10 bi. Dùng thông số trong tài liệu thì hệ ghép chỉ đạt .535.
- Chỉ có 1 vòng bi khỏe, vừa làm mốc vừa được chấm ở tải khác, nên recall bình thường có thể lạc quan. Đủ giới hạn: [ket_qua/sdust](../ket_qua/sdust/README.md).

## 7. Hướng tiếp theo

- Thu thêm dữ liệu từ máy mới, nhất là lỗi bi, để kiểm chứng lại v6 + P3, v8 + P3 và τ = 0,5.
- Làm bộ đoán mức nhiễu ít báo nhầm hơn để giảm phiếu P3 khi nhiễu mạnh, rồi kiểm tra trên dữ liệu mới.
- Kiểm tra trên giàn 608 khi có đủ thông số vòng bi.
- τ = 0,5 đã đưa vào demo nhưng là cải tiến sau HUST; các cách cùng đợt đã bị loại (AdaBN, P3 hai tầng, trọng số CNN .75, mục 6b). SDUST đã xác nhận τ có ích trên máy không dùng để chọn τ (mục 6c), nhưng số chính vẫn là hệ không τ.

## 8. Tìm bằng chứng ở đâu

| Cần gì | Ở đâu |
|---|---|
| Số liệu, cấu hình, file khóa của hệ cuối | [ket_qua/](../ket_qua/README.md) |
| Kết quả SDUST đầy đủ | [ket_qua/sdust](../ket_qua/sdust/README.md) |
| Kết quả HUST đầy đủ | [p3_hust_ket_qua.md](../ket_qua/hust/p3_hust_ket_qua.md) |
| Luật và quyết định chọn v8 | [summary_v8.md](../ket_qua/trong_mien/summary_v8.md), [selection_v8.json](../ket_qua/khoa/selection_v8.json) |
| Precision, recall, ma trận nhầm lẫn, độ trễ | [so_bao_ve.md](../ket_qua/bao_ve/so_bao_ve.md) |
| Giải thích từng con số, hỏi đáp | [GIAI_THICH_CAC_CON_SO.md](GIAI_THICH_CAC_CON_SO.md), [HOI_DAP_DU_AN.md](HOI_DAP_DU_AN.md) |
| Mọi phiên bản đã thử (phụ lục) | [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md), [LICH_SU_PHIEN_BAN.md](LICH_SU_PHIEN_BAN.md), [EXPERIMENT_REGISTRY.csv](EXPERIMENT_REGISTRY.csv) |
| Cài đặt, train, chấm, chạy demo | [HUONG_DAN_TONG.md](HUONG_DAN_TONG.md), [demo](../src/demo/README.md) |

Trọng số, kho nhiễu và tín hiệu gốc không nằm trong repo.
