# Giải thích các con số của dự án AIP491

Cập nhật: 23/12/2026. File này trả lời ba câu hỏi cho từng con số: **nó là gì, lấy từ file nào, và vì sao chọn nó**.

Đường dẫn `result/`, `result_tn/` tính từ thư mục `code` trên máy chạy. Các số chỉ có trong tài liệu mà chưa có file gốc trên GitHub được liệt kê ở [TONG_KET_DU_AN.md](TONG_KET_DU_AN.md) mục 6.

Bản sao trên GitHub: file `result_tn/` của τ và AdaBN → [`ket_qua/sau_hust/tau_adabn/`](../ket_qua/sau_hust/tau_adabn/); `result/p3_p2_v8/p3_p2_ket_qua.csv` → [`ket_qua/trong_mien/p3_p2_ket_qua.csv`](../ket_qua/trong_mien/p3_p2_ket_qua.csv); `result/p3_hust/p3_hust_ket_qua.md` → [`ket_qua/hust/p3_hust_ket_qua.md`](../ket_qua/hust/p3_hust_ket_qua.md). Riêng `result_tn/du_doan_hust.pkl` (dự đoán từng bản ghi, 50 MB) chỉ có trên máy chạy.

Tên gọi và ký hiệu riêng (Chỉ số 1, P3, nền A/B, τ, GD0–GD7...): xem [THUAT_NGU.md](THUAT_NGU.md).

Cột "Căn cứ" dùng bốn nhãn:

| Nhãn | Nghĩa |
|---|---|
| **Đo** | Có thí nghiệm so sánh, kết quả ủng hộ lựa chọn |
| **Chốt trước** | Lý do hoặc luật được ghi trong kế hoạch hoặc code trước khi chạy |
| **Tính** | Suy ra được bằng phép tính, chưa có thí nghiệm so sánh |
| **Chưa rõ** | Không tìm thấy lý do hay thí nghiệm trong các tài liệu đã đối chiếu |

## 1. Các con số chính

| Con số | Ý nghĩa | Nguồn |
|---|---|---|
| **77,8%** | Trong miền, vòng bi chưa gặp, hệ v8 + P3 | `result/p3_p2_v8/p3_p2_ket_qua.csv` |
| **73,0%** | Máy khác (HUST 6206–6208), hệ v8 + P3. **Số chính của HUST** vì được chốt trước. KTC 95%: 60,1–85,2% | `result/p3_hust/p3_hust_ket_qua.md` |
| **82,7%** | HUST sau khi thêm hiệu chỉnh τ = 0,5. **Kết quả cải tiến sau**. KTC 95%: 68,1–95,7% | `result_tn/ket_qua_hust.md` |
| **78,1%** | Trong miền sau khi thêm τ = 0,5 | `result_tn/tau_trong_mien.csv` |
| **48,3%** | HUST khi chỉ dùng CNN, chưa hiệu chỉnh | `result/p3_hust/p3_hust_ket_qua.md` |

**Phải báo cáo cả 73,0% và 82,7%.** Giá trị τ được chọn trên HUST 6204/6205, không dùng 6206–6208. Nhưng 6206–6208 đã được xem trước đó, và lỗi "bỏ sót lỗi bi" cũng được phát hiện từ chính tập này. Vì vậy 82,7% cần được xác nhận thêm trên dữ liệu độc lập.

### Các số trên được tính thế nào

1. Một **bản ghi** gồm 22 cửa sổ liên tiếp, dài khoảng 1,96 giây. Hệ đưa ra một kết luận cho mỗi bản ghi.
2. Accuracy = số bản ghi đoán đúng / tổng số bản ghi.
3. Lấy trung bình 4 mức nhiễu: sạch, 10, 5 và 0 dB. Mức −5 và −10 dB được báo cáo riêng.
4. Trong miền: lấy trung bình đều các bộ dữ liệu, rồi trung bình 5 vòng chia dữ liệu. HUST: tính trên 170 bản ghi mỗi mức nhiễu, từ 12 vòng bi.
5. Cuối cùng lấy trung bình 3 mô hình CNN.

**Vì sao trung bình đều các bộ?** Bộ PU chiếm khoảng 88% số cửa sổ. Nếu gộp chung, điểm gần như chỉ là điểm của PU. Khi gộp chung, hệ v8 + P3 đạt 74,4%, nên cần báo kèm số này. Cách tính trung bình đều được chọn làm chỉ số chính sau khi đã xem kết quả v5.

## 2. Các con số ở đầu vào

| Con số | Ý nghĩa | Vì sao chọn | Căn cứ |
|---|---|---|---|
| **12 kHz** | Tần số lấy mẫu chung | Các bộ gốc ghi ở 12 đến 97,7 kHz. Đưa về cùng 12 kHz thì mọi máy có chung thang tần số | Chốt trước |
| **2048 mẫu** | Độ dài cửa sổ, bằng 170,7 ms | Chứa 3,9–5,5 vòng quay ở phần lớn dữ liệu, đủ để thấy va đập lặp lại. Ngoại lệ: PU ở 900 vòng/phút chỉ có 2,56 vòng, chiếm khoảng 22% số cửa sổ trong miền | Tính |
| **1024 mẫu** | Bước trượt, chồng nhau 50% | Quy định của đề tài; không có thí nghiệm so với bước khác | Chưa rõ |
| **z-score từng cửa sổ** | Đưa trung bình về 0, độ lệch chuẩn về 1 | Loại bỏ khác biệt độ lợi cảm biến giữa các máy. Cảm biến piezo đo bằng điện áp nên bước này là bắt buộc | Chốt trước |
| **Morlet** | Wavelet của CWT | Quy định của đề tài: phương pháp chính là CWT Morlet, dùng từ đầu. Không có căn cứ để nói Morlet là wavelet tốt nhất | Chốt trước |
| **50–5400 Hz** | Dải tần của ảnh | 5400 Hz bằng 90% giới hạn Nyquist (6000 Hz). Ở 50 Hz, một cửa sổ vẫn chứa khoảng 8,5 chu kỳ | Tính |
| **128 thang, chia log** | Số hàng tần số | Chia log cho độ phân giải tương đối đều giữa tần số thấp và cao. Chưa thử số thang khác | Chưa rõ |
| **p1–p99** | Cắt biên độ trên từng ảnh, sau log(1+\|W\|) | Tránh vài xung nhiễu lớn đẩy toàn bộ phổ xuống nền tối | Chốt trước |
| **224×224, jet** | Kích thước và bảng màu ảnh | Đúng đầu vào của mạng đã huấn luyện trên ImageNet | Chốt trước |
| **53 đặc trưng** | Đặc trưng vật lý ghép với ảnh | Macro-F1 trung bình 3 mô hình tăng từ 0,381 lên 0,420 | Đo |
| **6 mức nhiễu** | Sạch, 10, 5, 0, −5, −10 dB | Đo từ điều kiện tốt đến rất xấu. Nhiễu được trộn vào tín hiệu 1D, trên từng cửa sổ, trước chuẩn hóa và CWT | Chốt trước |
| **94 / 17 / 15 file** | Nhiễu cho train / val / test | Toàn bộ 15 file Noise15 chỉ dùng khi test. 4 file bị loại vì trùng nội dung | Chốt trước |

## 3. Các con số khi chia dữ liệu và huấn luyện

| Con số | Ý nghĩa | Vì sao chọn | Căn cứ |
|---|---|---|---|
| **69 vòng bi, 5 fold** | Mỗi vòng dùng 3 fold train, 1 val, 1 test | Chia theo vòng bi, không theo ảnh, nên vòng bi test chưa từng xuất hiện khi train | Chốt trước |
| **50% nhiễu thật** | Tỉ lệ cửa sổ train dùng nhiễu thật, còn lại là nhiễu màu | Trên val của ResNet18: 50% đạt 0,5563; 100% đạt 0,5438; 0% đạt 0,5420 | Đo |
| **Không cân bằng lớp** | Giữ tỉ lệ lớp tự nhiên khi train | Macro-F1 tăng ở cả 3 mô hình (+0,021 / +0,034 / +0,020). Mặt trái: lớp bi chỉ chiếm khoảng 2,6%, và τ ở mục 5 xử lý phần này | Đo |
| **3 mô hình CNN** | ResNet18, EfficientNet-B0, ConvNeXt-Tiny | Báo cáo cả ba, không chỉ chọn mô hình có điểm cao nhất | Chốt trước |
| **CBAM** | Module chú ý kênh + không gian | Yêu cầu của đề tài. Khi bỏ CBAM, macro-F1 đổi +0,002 / +0,013 / −0,008, nên **chưa đo được lợi ích** | Đo |
| **Label smoothing 0,1** | Làm mềm nhãn | Có ghi trong kế hoạch v4.1, không kèm thí nghiệm so sánh | Chưa rõ |
| **25 epoch, tối thiểu 8, patience 5** | Giới hạn train và dừng sớm | Không tìm thấy thí nghiệm so sánh | Chưa rõ |
| **Batch 64, learning rate 1e-4 / 1e-3, weight decay 0,05, dropout 0,2** | Siêu tham số; 1e-4 cho phần thân, 1e-3 cho phần đầu | Không tìm thấy thí nghiệm so sánh | Chưa rõ |

Cấu hình đầy đủ nằm trong `config.json` của từng lần chạy.

## 4. Các con số của bước ghép CNN + P3

| Con số | Ý nghĩa | Vì sao chọn | Căn cứ |
|---|---|---|---|
| **22 cửa sổ** | Độ dài một bản ghi: 2048 + 21 × 1024 = 23.552 mẫu, khoảng 1,96 s | Định nghĩa bản ghi khoảng 2 giây được chốt ngày 14/12. Không có thí nghiệm so với số cửa sổ khác trên toàn bộ dữ liệu | Chưa rõ |
| **57 đặc trưng P3** | 26 đặc trưng cho mỗi phổ × 2 phổ + 5 đại lượng chung | Đo đỉnh phổ bao đúng tại tần số lỗi của vòng ngoài, vòng trong và bi | Chốt trước |
| **Tỉ lệ 1:1** | log p CNN + log p P3, trọng số bằng nhau | Chốt trước để không dò trọng số trên test. Khi thử lại trên 6204/6205, trọng số tốt nhất 0,75 chỉ tăng từ 0,711 lên 0,714, dưới ngưỡng nhận 0,02 | Đo |
| **30 bản ghi khỏe** | Mốc máy khỏe cho HUST (nền A) | Lấy từ 6204/6205, không thuộc tập test | Chốt trước |
| **+0,03 và 10/15** | Ngưỡng nhận P3: tăng ít nhất 0,03 và tăng ở ít nhất 10/15 cặp mô hình–vòng | Kết quả thật: +0,0655 và 13/15 | Chốt trước |

P3 giúp tăng từ 72,0% lên 77,8% trong miền, và từ 48,3% lên 73,0% trên HUST.

## 5. Con số τ = 0,5

**Vấn đề:** lớp bi chỉ chiếm khoảng 2,6% dữ liệu train, nên CNN hiếm khi đoán "lỗi bi".

**Cách sửa:** với mỗi mô hình, nhân xác suất từng lớp với (1 / tỉ lệ lớp khi train)^τ rồi chuẩn hóa lại. Không phải train lại. τ = 0 là không sửa, τ = 1 là sửa hết mức.

Ba giá trị được đăng ký trước là 0, 0,5 và 1. Điểm dưới đây là accuracy bản ghi, trung bình 6 mức nhiễu và 3 mô hình:

| τ | HUST 6204/6205 (dùng để chọn) | Trong miền, fold val (điều kiện giữ) | Quyết định |
|---|---|---|---|
| 0 | 0,711 | 0,736 | Mốc |
| **0,5** | **0,749** | **0,736** | **Chọn**: tăng 0,038 và không làm giảm trong miền |
| 1 | 0,665 | 0,725 | Loại: điểm chọn thấp hơn mốc, trong miền giảm quá 0,01 |

Luật nhận được khóa trước khi đo: điểm chọn phải tăng ít nhất 0,02, trong miền giảm không quá 0,01, báo nhầm máy khỏe tăng không quá 0,05. Nguồn: `result_tn/quy_tac.json` và `result_tn/gd5_ball.json`.

### Các cách khác đã thử

| Cách | HUST 6204/6205 | Trong miền, fold val | Kết luận |
|---|---|---|---|
| Đổi trọng số CNN (0,75) | 0,714 | 0,736 | Không nhận: tăng quá ít |
| Hệ hai tầng, biến thể điểm cao nhất | 0,856 | 0,496 | Không nhận: trong miền tụt mạnh |
| AdaBN | Tốt nhất khi không áp dụng (α = 0) | Không đổi | Không nhận |

## 6. Các con số đầu ra

### Theo từng mô hình (sạch đến 0 dB)

| Mô hình | Trong miền: CNN | CNN + P3 | Thêm τ = 0,5 | HUST: CNN | CNN + P3 | Thêm τ = 0,5 |
|---|---|---|---|---|---|---|
| ResNet18 | 74,1% | 77,4% | 77,5% | 50,0% | 76,0% | 83,2% |
| EfficientNet-B0 | 72,6% | 77,2% | 78,0% | 45,9% | 73,7% | 83,4% |
| ConvNeXt-Tiny | 69,2% | 78,9% | 78,9% | 49,0% | 69,4% | 81,5% |
| **Trung bình** | **72,0%** | **77,8%** | **78,1%** | **48,3%** | **73,0%** | **82,7%** |

### Khi nhiễu mạnh (CNN + P3)

| | Trong miền, chưa τ | Trong miền, τ = 0,5 | HUST, chưa τ | HUST, τ = 0,5 |
|---|---|---|---|---|
| −5 dB | 72,8% | 71,6% | 64,5% | 69,2% |
| −10 dB | 58,8% | 56,6% | 60,8% | 62,0% |

τ giúp trên HUST nhưng làm giảm nhẹ kết quả trong miền khi nhiễu mạnh.

### Tỉ lệ nhận ra từng lớp trên HUST (recall, sạch đến 0 dB)

| Lớp | Chưa τ | τ = 0,5 |
|---|---|---|
| Bình thường | 90,0% | 89,4% |
| Vòng ngoài | 75,0% | 68,5% |
| Vòng trong | 84,4% | 81,7% |
| Bi | 34,0% | **93,6%** |

Lỗi bi tăng mạnh, đổi lại vòng ngoài giảm 6,5 điểm phần trăm. Báo nhầm máy khỏe gần như không đổi: 10,0% và 10,6%.

## 7. Đọc các con số trong demo

Ví dụ: mẫu HUST `6207_B7`, tín hiệu sạch, ResNet18. Đáp án thật là lỗi bi.

| Lớp | CNN (đã có τ) | P3 | Gộp |
|---|---|---|---|
| Bình thường | 13,3% | 0,0% | 0,0% |
| Vòng ngoài | 28,0% | 17,4% | 22,2% |
| Vòng trong | 38,1% | 0,5% | 0,8% |
| Bi | 20,6% | 82,2% | **77,0%** |

- **Độ tin cậy 77,0%** là xác suất của lớp được chọn sau khi gộp: nhân xác suất CNN với P3 ở từng lớp rồi chia cho tổng. Lớp bi: 0,206 × 0,822 / 0,219 ≈ 0,77.
- 77,0% **không phải** accuracy của hệ. Nó chỉ nói về một bản ghi này.
- **Đồng thuận 0/22** nghĩa là không cửa sổ nào CNN tự chọn "lỗi bi". Kết luận đúng là nhờ P3. Đây không phải lỗi phần mềm, mà là điểm yếu thật của CNN trên máy lạ.

## 8. Những số dễ bị nhầm

| Số | Vì sao dễ nhầm |
|---|---|
| **0,736 và 77,8%** | Đều là "trong miền" của cùng hệ. 0,736 đo trên fold **val**, trung bình **6** mức nhiễu. 77,8% đo trên fold **test**, trung bình **4** mức nhiễu |
| **87,1%** | P3 đứng riêng với mốc khỏe gộp (nền B) trên HUST. Cao hơn số chính, nhưng chỉ là số tham chiếu nên không được đổi sang sau khi đã xem kết quả |
| **0,593 và 72,0%** | Đều là CNN v8 trong miền. 0,593 là macro-F1 theo **cửa sổ**, 6 mức nhiễu. 72,0% là accuracy theo **bản ghi**, 4 mức nhiễu |
| **0,797** | Kết quả của hệ cũ, đo trên chính tập dùng để dừng sớm. Không so được với hệ hiện tại |

## 9. Giới hạn phải nói kèm

1. HUST 6206–6208 đã được xem 3 lần: hệ cũ (tháng 11), hệ v8 + P3 (18/12), và lần thêm τ (23/12).
2. HUST chỉ có 12 vòng bi, nên khoảng tin cậy rộng.
3. Tập 6204/6205 dùng để chọn τ chỉ có 7 vòng bi, trong đó 1 vòng bi lỗi bi.
4. Fold test trong miền đã được dùng lại qua nhiều phiên bản, nên 77,8% có thể hơi lạc quan.
5. Hệ cuối v8 + P3 đã thử 3 seed trong miền: 77,8%, 77,4%, 77,3%, trung bình 77,5% (`ket_qua/seed/`). Các phiên bản khác và số trên HUST, SDUST chỉ có một seed.
6. Chưa có số liệu nào từ giàn 608.
