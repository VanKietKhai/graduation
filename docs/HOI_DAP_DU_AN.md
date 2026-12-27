# Hỏi đáp về dự án AIP491

Cập nhật: 23/12/2026. File này gom các câu hỏi đã đặt ra khi kiểm tra và cải tiến hệ chẩn đoán lỗi vòng bi, kèm câu trả lời ngắn. Câu nào được trả lời nhiều lần thì chỉ giữ bản mới nhất đã đính chính.

Nguồn và lý do chọn từng con số nằm ở [GIAI_THICH_CAC_CON_SO.md](GIAI_THICH_CAC_CON_SO.md).

**Quy ước**
- **Bản ghi**: 22 cửa sổ liên tiếp, khoảng 1,96 giây.
- **Trong miền**: CWRU, MFPT, PU, Ottawa, với vòng bi chưa gặp khi train.
- **HUST**: máy khác, chấm trên vòng bi 6206–6208. Vòng bi 6204/6205 chỉ dùng để lấy mốc khỏe và chọn tham số.
- Nếu không ghi khác, điểm là accuracy theo bản ghi, trung bình các mức sạch, 10, 5 và 0 dB, trung bình 3 mô hình CNN.
- Đường dẫn `result/`, `result_tn/` tính từ thư mục `code` trên máy chạy; bản sao trên GitHub nằm trong `ket_qua/`.
- Tên gọi và ký hiệu riêng (nền A/B, τ, G0–G2, GD0–GD7...): [THUAT_NGU.md](THUAT_NGU.md).

## Tóm tắt

| Hệ | Trong miền | HUST |
|---|---|---|
| CNN riêng | 72,0% | 48,3% |
| P3 riêng (nền A trên HUST) | 73,0% | 71,2% |
| CNN + P3 | **77,8%** | **73,0%** (số chính) |
| CNN + P3 + τ = 0,5 | 78,1% | 82,7% (cải tiến sau) |

Với HUST phải báo cáo cả hai số 73,0% và 82,7%. Lý do ở câu 5.

---

## Phần 1. Số liệu và rò rỉ dữ liệu

### 1. Số 78% và 73% lấy từ đâu, tính thế nào?

- **78%** (chính xác là 77,8%): `result/p3_p2_v8/p3_p2_ket_qua.md`, tính trên fold test của 5 vòng, trung bình đều các bộ dữ liệu.
- **73,0%**: `result/p3_hust/p3_hust_ket_qua.md`, tính trên HUST 6206–6208 với mốc khỏe nền A.

Cả hai là accuracy theo bản ghi, không phải F1. CNN gom 22 cửa sổ bằng cách cộng log-xác suất, không đếm phiếu.

### 2. Có rò rỉ dữ liệu không?

- **Không có dữ liệu trùng giữa các tập.** Đã băm 125.201 cửa sổ: không có cửa sổ, file hay vòng bi nào nằm ở hai tập, trong cả 5 vòng.
- **Số 78% có rò rỉ ở mức chọn lựa.** Các fold test từng được dùng để quyết định nhận v8 và giữ P3, nên con số này có thể lạc quan. Chưa đo được lạc quan bao nhiêu.
- **Số 73% không thấy rò rỉ dữ liệu.** Không bước nào dùng 6206–6208 để train hay chỉnh tham số. Nhưng một hệ cũ đã được chấm trên HUST ngày 29/11, trước khi thiết kế P3.

### 3. Chia tập trước hay cắt cửa sổ trước?

Chia trước, theo vòng bi, rồi mới cắt cửa sổ. Vì vậy hai cửa sổ chồng nhau không thể rơi vào hai tập khác nhau.

### 4. Nhiễu dùng khi test có tách khỏi nhiễu khi train không?

Có. Nhiễu chia theo file: train 94, val 17, test 15 file Noise15. Khi test, code lấy tín hiệu 1D gốc, trộn nhiễu, chuẩn hóa từng cửa sổ, rồi mới làm CWT.

Một điểm cần nói rõ: Noise15 có một file nhiễu trắng, còn lúc train có nhiễu trắng tổng hợp. Vì vậy "nhiễu chưa từng thấy" đúng theo file, chưa chắc đúng theo loại nhiễu.

### 5. Vì sao phải báo cáo cả 73,0% và 82,7%?

73,0% được chấm trước, theo cấu hình đã chốt. 82,7% có sau, khi thêm τ = 0,5. Giá trị τ được chọn trên 6204/6205, nhưng lỗi "bỏ sót lỗi bi" lại được phát hiện từ chính 6206–6208, và tập này đã được xem 3 lần. Nếu chỉ ghi 82,7%, hội đồng có thể nói kết quả đã được tối ưu theo tập test.

> Câu mẫu: "Hệ ban đầu đạt 73,0% trên HUST. Sau khi hiệu chỉnh mất cân bằng lớp (τ = 0,5, chọn trên 6204/6205), kết quả là 82,7%. Do tập kiểm tra đã được xem trước đó, con số này cần được xác nhận thêm trên dữ liệu độc lập."

### 6. Vì sao có chỗ ghi trong miền 0,736, chỗ khác ghi 77,8%?

Hai số đo trên tập khác nhau nên không so trực tiếp được. 0,736 đo trên fold **val** với **6** mức nhiễu. 77,8% đo trên fold **test** với **4** mức nhiễu.

### 7. Kiểm tra độc lập từng mẫu cho kết quả gì?

Đã chạy 18 bản ghi với 3 CNN và đoạn nhiễu Noise15 mới, hệ CNN + P3 chưa có τ:

| Trạng thái | Trong miền, số lượt đúng | HUST, số lượt đúng |
|---|---|---|
| Sạch | 24/30 | 21/24 |
| 0 dB | 24/30 | 17/24 |
| −5 dB | 25/30 | 18/24 |
| −10 dB | 20/30 | 18/24 |

Khi dùng lại seed nhiễu cũ ở 0 dB, kết luận khớp 100% với kết quả đã khóa. Mẫu này nhỏ, chỉ để kiểm quy trình, không thay cho số tổng.

---

## Phần 2. Cách hệ hoạt động

### 8. Khi test, CNN và P3 chạy thế nào?

Chạy song song trên cùng bản ghi, rồi gộp một lần:
1. CNN đoán từng cửa sổ, chỉnh τ = 0,5, gom 22 cửa sổ thành một bộ xác suất 4 lớp.
2. P3 đọc phổ bao của cả bản ghi và cho ra một bộ xác suất 4 lớp khác.
3. Nhân hai xác suất ở từng lớp rồi chuẩn hóa. Lớp cao nhất là kết luận.

Đây không phải bỏ phiếu: bên nào chắc chắn hơn thì ảnh hưởng mạnh hơn.

### 9. P3 là gì và có vai trò gì?

P3 là nhánh chẩn đoán dựa trên vật lý vòng bi. Khi vòng bi hỏng, các cú va đập lặp lại theo tần số tính được từ tốc độ quay và kích thước vòng bi. P3 đo đỉnh phổ bao tại các tần số đó, tạo 57 đặc trưng, so với mốc máy khỏe, rồi một bộ phân loại nhỏ cho ra xác suất 4 lớp.

Vai trò của P3 là bổ sung cho CNN: tăng từ 72,0% lên 77,8% trong miền, và từ 48,3% lên 73,0% trên HUST.

Hạn chế: P3 cần biết tốc độ quay và kích thước vòng bi, và yếu khi nhiễu rất mạnh. Ở −10 dB trong miền, hệ gộp đạt 58,8%, thấp hơn CNN riêng (62,6%).

"P3" là tên nội bộ. Trong báo cáo nên gọi là "nhánh phổ bao theo tần số lỗi".

### 10. Vì sao P3 giúp điểm trên HUST tăng nhiều như vậy?

Trên HUST, thêm P3 làm accuracy tăng từ 48,3% lên 73,0%, tức +24,8 điểm (KTC 95%: 15,6 đến 34,0). Trong miền chỉ tăng 5,8 điểm. P3 giúp nhiều hơn hẳn khi gặp máy lạ, vì ba lý do:

1. **P3 dựa vào quy luật vật lý, vốn không đổi giữa các máy.** CNN học hình dạng ảnh CWT của các máy trong tập train, nên sang máy khác thì hình dạng đó đổi theo. P3 đo đỉnh tại tần số lỗi, tính từ tốc độ quay và kích thước của chính vòng bi đang kiểm tra. Bằng chứng: chỉ một luật vật lý cố định, không học và không cần mốc khỏe, đã đạt 75,0% trên HUST, cao hơn CNN riêng.
2. **P3 so với mốc khỏe của chính máy HUST.** Đặc trưng được đo là "lệch bao nhiêu so với lúc máy khỏe", nên bớt phụ thuộc vào nền rung riêng của từng máy. Mốc này lấy từ vòng bi 6204/6205, không lấy từ các vòng bi dùng để chấm.
3. **P3 và CNN sai ở những chỗ khác nhau.** CNN bỏ sót toàn bộ lỗi bi, còn P3 nhận ra hết. Ở vòng ngoài và vòng trong, hệ gộp tốt hơn cả hai nhánh đứng riêng.

Mức tăng đến từ cả bốn lớp (recall trên HUST, nền A, chưa có τ):

| Lớp | CNN riêng | P3 riêng | CNN + P3 | Đóng góp vào mức tăng (điểm) |
|---|---|---|---|---|
| Bình thường | 51,5% | 83,3% | 90,0% | +10,2 |
| Vòng ngoài | 61,5% | 56,7% | 75,0% | +3,6 |
| Vòng trong | 69,4% | 51,1% | 84,4% | +4,0 |
| Bi | 0,0% | 100,0% | 34,0% | +7,0 |

Lớp bình thường đóng góp nhiều nhất: CNN hay báo nhầm máy khỏe thành lỗi, và P3 sửa được phần lớn. Lỗi bi mới tăng tới 34,0% vì CNN vẫn cản P3; τ = 0,5 đưa lên 93,6% (xem câu 14).

**Phần nào đã đo, phần nào là giải thích:**
- **Đã đo:** mức tăng tổng và theo từng lớp, luật vật lý đạt 75,0%, và việc hai nhánh sai ở những lớp khác nhau.
- **Giải thích, chưa kiểm chứng riêng:** CNN yếu vì hình dạng ảnh CWT đổi theo máy (lý do 1), và tác dụng của mốc khỏe lấy từ chính máy HUST (lý do 2). Với lý do 2, số đo còn chưa ủng hộ rõ: khi P3 đứng riêng, mốc gộp (nền B, 87,1%) lại cao hơn nền A (71,2%).
- HUST chỉ có 12 vòng bi, nên cần kiểm tra thêm trên máy khác.

### 11. Nền A và nền B là gì?

Là hai mốc máy khỏe để P3 so sánh. Mỗi mốc gồm trung bình và độ lệch chuẩn của 57 đặc trưng, tính từ các bản ghi vòng bi khỏe, không thêm nhiễu.

| | Nền A | Nền B |
|---|---|---|
| Lấy từ | Chính máy HUST: 30 bản ghi khỏe của 6204 và 6205 | Bản ghi khỏe của các bộ train và val, gộp chung |
| Cần đo máy mới trước | Có | Không |
| P3 riêng trên HUST | 71,2% | 87,1% |
| Gộp với CNN, chưa τ | 73,0% | 70,5% |

Nền A được chốt làm nền chính trước khi chấm. Đổi sang B sau khi thấy 87,1% là chọn theo tập test.

### 12. Vì sao P3 nền B đạt 87,1% nhưng gộp với CNN lại còn 70,5%?

Gần như chỉ vì lỗi bi. Trên bản ghi lỗi bi của HUST, CNN chỉ cho lớp bi trung bình khoảng 4%, nên khi nhân xác suất, nó lấn át P3.

| Recall trên HUST, chưa τ | P3 (A) | Gộp A | P3 (B) | Gộp B |
|---|---|---|---|---|
| Bình thường | 83,3% | 90,0% | 93,3% | 87,6% |
| Vòng ngoài | 56,7% | 75,0% | 68,9% | 69,1% |
| Vòng trong | 51,1% | 84,4% | 88,9% | 90,7% |
| **Bi** | **100%** | **34,0%** | **100%** | **24,5%** |

Với nền A, CNN bù lại được nhờ sửa đúng nhiều bản ghi vòng ngoài và vòng trong. P3 nền B vốn đã tốt ở các lớp này nên CNN gần như chỉ làm hỏng thêm. Không phải do khác tập, khác cách tính hay CNN quá tự tin.

### 13. Nếu bỏ cả nền A và nền B thì P3 học thế nào?

- **Bỏ A và B không đổi cách P3 học.** Hai mốc này chỉ dùng khi test trên máy mới. P3 học từ dữ liệu có nhãn của 4 bộ trong miền, trong đó mỗi bộ được so với mốc khỏe của chính nó (bộ nào thiếu bản ghi khỏe trong một vòng thì dùng mốc gộp).
- **Bỏ hẳn mọi mốc khỏe** thì phải train lại P3 trên đặc trưng thô. Trên tập val, cách này kém hơn: trung bình khoảng 67,5% so với 74,4%. Trên HUST thì chưa đo.
- Có một luật vật lý không cần học và không cần mốc, đạt 75,0% trên HUST. Nhưng nó chỉ nhận đúng 43,3% máy khỏe.

### 14. Vì sao τ = 0,5 cải thiện nhiều như vậy?

Lớp bi chỉ chiếm khoảng 2,6% dữ liệu train, nên CNN học thói quen "lỗi bi rất hiếm" và lấn át P3. τ = 0,5 nhân mỗi lớp với 1/√(tỉ lệ lớp), nâng lớp bi lên gần 4 lần so với vòng ngoài và vòng trong. Nhiều bản ghi lỗi bi nằm sát ranh giới nên được sửa đúng cùng lúc.

| Trên HUST | Chưa τ | τ = 0,5 |
|---|---|---|
| Accuracy | 73,0% | 82,7% |
| Recall bi | 34,0% | 93,6% |
| Recall vòng ngoài | 75,0% | 68,5% |
| −5 dB | 64,5% | 69,2% |
| −10 dB | 60,8% | 62,0% |

τ không làm CNN giỏi hơn: trên HUST, CNN riêng vẫn không nhận ra bản ghi lỗi bi nào. Nó chỉ giúp CNN bớt cản P3. Mức tăng 9,7 điểm có khoảng tin cậy 95% từ 1,6 đến 15,0 điểm. Trong miền chỉ tăng từ 77,8% lên 78,1%, và giảm nhẹ ở −5 và −10 dB.

---

## Phần 3. Các hướng tối ưu đã xét

### 15. Công thức huấn luyện v9 có nên dùng không?

Không. v9 chạy được mà không cần sửa code, nhưng ResNet18 đã chạy đủ 5 vòng và thua v8: macro-F1 0,560 so với 0,603.

### 16. AdaBN có giúp CNN trên máy lạ không?

Không đủ để dùng. Trên 6204/6205, CNN riêng chỉ nhích từ 0,530 lên 0,551 (ResNet18) và từ 0,461 lên 0,476 (EfficientNet-B0). Khi gộp với P3, kết quả tốt nhất là không áp dụng AdaBN. ConvNeXt dùng LayerNorm nên không áp dụng được. Tác động lên 6206–6208 chưa đo. Số gốc: `ket_qua/sau_hust/tau_adabn/gd4_adabn.json`.

### 17. Lớp bi quá ít thì xử lý thế nào?

`store_v41` có 3.038 cửa sổ lỗi bi, so với 43.051 vòng trong và 48.088 vòng ngoài. Cách đang dùng là τ = 0,5, không cần train lại. Bật cân bằng lớp khi train đã thử và làm macro-F1 kém hơn. Class weights và focal loss chưa thử.

Gốc vấn đề còn ở dữ liệu: chỉ có 9 vòng bi lỗi bi, từ 2 giàn.

### 18. Nhiễu nặng −5 và −10 dB đã giải quyết được chưa?

Chưa. Trên HUST, τ giúp tăng nhẹ, nhưng trong miền lại giảm: −5 dB từ 72,8% xuống 71,6%, −10 dB từ 58,8% xuống 56,6%. Trong các biến thể gộp đã đăng ký trước, P3 hai tầng tốt nhất ở nhiễu nặng trên HUST (72,9% và 70,0%), nhưng bị loại vì làm hỏng kết quả trong miền. Gộp bản ghi dài hơn (44 cửa sổ) không giúp ở −5 dB. Lọc nhiễu trước CWT chưa thử.

Ngày 23/12/2026 có thêm bước giảm phiếu P3: khi bộ dò báo nhiễu gần −10 dB, P3 không được tính phiếu. Luật khoá trước khi đo, chọn trên fold val và HUST 6204/6205. Kết quả trên fold test trong miền, hệ có τ:

| Mức nhiễu | Gộp 1:1 | Có giảm phiếu |
|---|---|---|
| Sạch đến 0 dB | 78,1% | 78,6% |
| −5 dB | 71,6% | 73,3% |
| −10 dB | 56,6% | 58,2% |

Mức tăng còn nhỏ vì bộ dò chỉ nhận ra 34% bản ghi −10 dB. Ở −10 dB, hệ vẫn thua CNN riêng (62,6%). Bước này chưa đo trên HUST 6206–6208, nên các số HUST trong tài liệu đều là của hệ gộp 1:1.

### 19. Ba hướng cho giàn thật khác nhau thế nào?

| | Hướng 1: hai tầng, P3 chủ đạo | Hướng 2: giữ CNN, học lại đầu ra | Hướng 3: CNN + P3 + τ |
|---|---|---|---|
| Sửa code | Vừa | Nhiều | Ít |
| HUST | 78,7% | Chưa đo | 82,7% |
| Trong miền, fold val | 0,736 → 0,496 | Chưa đo | Giữ 0,736 |
| Vấn đề chính | Hỏng kết quả trong miền | Chỉ có 1 vòng bi lỗi bi để học lại | Recall vòng ngoài giảm |

**Đã chọn Hướng 3** và đưa vào demo. Các mức kỳ vọng 80–95% trên giàn thật đều chưa xác minh được, vì chưa có dữ liệu giàn 608.

### 20. Tốc độ quay sai thì ảnh hưởng ra sao?

Mới đo cho hệ hai tầng trên 6204/6205, với tốc độ sai cố định:

| Sai số | 0% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|
| Accuracy | 0,856 | 0,859 | 0,850 | 0,760 | 0,599 |

Nên đo tốc độ quay với sai số dưới 2%. Trường hợp tốc độ dao động trong lúc đo thì chưa thử.

---

## Phần 4. Demo và giàn thử

### 21. Đưa τ = 0,5 vào demo thì thay đổi gì?

Chỉ bước tính xác suất CNN, các số độ chính xác hiển thị và một file nhỏ chứa tỉ lệ lớp (`ty_le_lop.json`). Mô hình và bố cục giao diện giữ nguyên. Đã kiểm tra: khớp 144/144 trường hợp với lần chấm HUST có τ, và khi tắt τ thì khớp 360/360 với kết quả cũ.

### 22. Demo báo đúng "Lỗi bi" nhưng đồng thuận 0/22 là sao?

Không phải lỗi phần mềm. 0/22 nghĩa là không cửa sổ nào CNN tự chọn "lỗi bi", còn kết luận đúng là nhờ P3. Độ tin cậy, ví dụ 77,0%, là xác suất của lớp được chọn cho một bản ghi, không phải accuracy của hệ.

### 23. Giàn ESP32 là giàn nào?

Là giàn thử của nhóm, dùng vòng bi 608, đo bằng cảm biến piezo qua mạch ESP32. Nó khác với HUST, vốn là bộ dữ liệu công khai. Hiện chưa có bản ghi nào từ giàn này.

### 24. Cần đo gì từ giàn 608?

- Tần số lấy mẫu thật và tốc độ quay của từng lần đo.
- Nhãn: bình thường, vòng ngoài, vòng trong hoặc bi.
- Vòng bi khỏe ít nhất 10 giây, để P3 có mốc khỏe của chính giàn này.
- Vòng bi dùng để kiểm tra phải tách riêng với vòng bi dùng để chỉnh hệ.

Nên đo thử một file bình thường ngắn và kiểm tra trước khi đo hàng loạt.

---

## Những điều chưa làm được

1. Chưa kiểm tra trên giàn 608.
2. Nhiễu nặng −5 và −10 dB chưa được giải quyết xong. Bước giảm phiếu P3 chỉ giúp tăng nhẹ (câu 18).
3. CNN riêng vẫn yếu trên máy lạ (48,3%).
4. HUST chỉ có 12 vòng bi và đã được xem 3 lần, nên 82,7% cần xác nhận trên dữ liệu mới.
5. GPU laptop thỉnh thoảng trả sai vài cửa sổ khi chạy ConvNeXt ở FP16 (13 trên 1.220 lần thử lặp). FP32 không sai lần nào trong 610 lần, nên các script chấm điểm đã chuyển ConvNeXt sang FP32. Chưa rõ gốc là driver hay phần cứng. Lần chấm HUST có τ được tính 2 lần để đối chiếu.
