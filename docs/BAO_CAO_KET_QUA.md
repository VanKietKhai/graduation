# Phụ lục kết quả AIP491: mọi phiên bản v4.1 → v9 và HUST

**Bản đọc chính, gọn hơn: [TONG_KET_DU_AN.md](TONG_KET_DU_AN.md).** File này giữ toàn bộ phiên bản đã thử để tra cứu. Mọi tên gọi và ký hiệu (Chỉ số 1, giao thức 1/2, nền A/B, cấp 1/2, A0–A3, B1–B4, G0–G2, GD0–GD7, τ...) được giải thích ở [THUAT_NGU.md](THUAT_NGU.md).

Cập nhật: 23/12/2026. Nhánh code: `aip491-code-v9`. v9 đã thử (không nhận, xem mục 8). Hệ v8 + P3 **đã chấm HUST một lần** sau khi chốt (mục 9); ngày 23/12 chấm thêm một lần cho τ = 0,5 và các biến thể (mục 13).

## 1. Tóm tắt

- **Phương pháp chính:** CWT-CNN lai (ảnh CWT + 53 đặc trưng vật lý), chạy trên cả 3 mô hình ResNet18, EfficientNet-B0 và ConvNeXt-Tiny. Không chọn một mô hình duy nhất.
- **Phiên bản đang dùng: v8**, tức v6 cộng nhiễu đa dạng khi train (50% nhiễu thật + 50% nhiễu màu). v8 được chấm bằng **giao thức 2**: nhiễu test chỉ lấy từ bộ Noise15, bộ này không bao giờ xuất hiện trong train/val.
  - Chỉ số 1 (macro-F1 theo cửa sổ, TB 6 SNR), TB 3 mô hình: **.5933**. Mốc A0 (v6 chấm lại bằng giao thức 2) là .5566.
  - Accuracy theo bản ghi, đều bộ, sạch..0 dB: **.720** (A0 .705).
- **Gộp với nhánh P3** (phổ bao theo bậc lỗi + nền khỏe) ở mức bản ghi: **≈ .78** theo bản ghi, đều bộ. Con số này vượt mốc 75% theo ước lượng điểm, nhưng chưa chắc chắn về thống kê. Đo theo kiểu gộp chung thì vẫn ≈ .74–.75.
- **Lỗi lớn nhất còn lại là vòng bi chưa từng thấy**, không phải nhiễu: vòng bi đã biết đạt ~.98 sạch, vòng bi mới chỉ .69–.74.

## 2. Dữ liệu và giao thức đánh giá

| Tập | Dữ liệu | Dùng để |
|---|---|---|
| Train | 3/5 fold vòng bi của CWRU + MFPT + PU + Ottawa | Train CNN và P3 |
| Val | 1 fold kế tiếp | Dừng sớm, chọn checkpoint, chọn biến thể |
| Test (trong miền) | 1 fold còn lại = vòng bi chưa từng thấy | Chấm; xoay 5 vòng, mỗi vòng bi test đúng 1 lần (69 vòng bi) |
| HUST (ngoài miền) | 6206–6208 chấm; 6204/6205 chỉ dùng bản ghi normal làm mốc khỏe | v8 + P3 chấm **một lần** sau khi chốt (18/12/2026); thêm một lần 23/12 cho τ (mục 13). Tính cả hệ cũ tháng 11: đã xem 3 lần |

- **Chia theo vòng bi** (69 nhóm, mỗi nhóm nằm ở đúng 1 fold). Danh sách fold đã khóa SHA256 trong `src/pipeline/files_folds.csv`. Kho cửa sổ `manifest.csv` có SHA `ad38e16b…`.
- **SNR:** sạch, 10, 5, 0, −5, −10 dB. Nhiễu trộn trên từng cửa sổ và cố định theo seed.
- **Giao thức 1 (v4.1–v7):** test dùng nhiễu môi trường, gồm 130 file NOISEX-92, Noise15 và Nonspeech. Train/val chỉ dùng nhiễu tổng hợp (trắng/màu).
- **Giao thức 2 (từ v8):** test chỉ dùng **toàn bộ Noise15** (15 file). Train/val được dùng nhiễu thật, nhưng chỉ từ NOISEX-92 và Nonspeech, chia theo file thành train 94 / val 17. Có 4 file bị loại:
  - NOISEX white và babble, vì trùng nội dung với Noise15 n101/n102 (lưu ở 16 kHz);
  - 2 file Nonspeech là bản sao y hệt của file khác.

  Bản chia nhiễu đã khóa với SHA `a1a4cf33…`. **Số của giao thức 1 và giao thức 2 không được so với nhau.**
- **Hai chỉ số:**
  - *Chỉ số 1* = macro-F1 theo cửa sổ (2048 mẫu ở 12 kHz), TB 6 SNR, TB 5 vòng. Đây là chỉ số dùng để nhận/loại phiên bản từ v4.1 đến v8.
  - *Accuracy theo bản ghi* = 22 cửa sổ liên tiếp (≈ 2 s), cộng log-xác suất; lấy TB đều 4 bộ, ở sạch/10/5/0 dB. Đây là chỉ số cho mục tiêu 75%. Luôn báo kèm số gộp chung.

## 3. Hành trình các phiên bản

Mỗi phiên bản có ngưỡng nhận chốt trước, chạy đúng một lần và được khóa bằng file `selection_*.json` có SHA256 của `best.pt`.

File từng lần chạy của v4.1, v4.2, v5, v6, v7: [`ket_qua/lich_su/`](../ket_qua/lich_su/README.md).

| Phiên bản | Thay đổi so với bản trước | Chỉ số 1 (R18 / EFF / CNX) | TB | Bản ghi đều bộ (TB) | Quyết định |
|---|---|---|---|---|---|
| v4.1 | CWT + GatedCBAM, lấy mẫu cân bằng, train nhiễu trắng | .381 / .367 / .395 | .381 | – | Khóa `selection.json` |
| v4.2 | + 53 đặc trưng vật lý (lai) | .420 / .433 / .408 | .420 | – | Nhận |
| v5 | Nhiễu màu tổng hợp khi train/val, sampler không hoàn lại, SpecAugment | .546 / .515 / .546 | .536 | .723 | Nhận (ngưỡng .430) |
| v6 | v5 + bỏ cân bằng lớp + EMA, chọn checkpoint theo log-loss | .560 / .558 / .557 | .559 | .713 | Nhận (ngưỡng .546) |
| v7 | v6 + 14 đặc trưng tần số lỗi theo hình học vòng bi | .565 / .570 / .562 | .566 | – | **Không nhận** (cần ≥ .5686): kết quả âm |
| v6 + P3 (giao thức 1) | Gộp 1:1 với nhánh P3 ở mức bản ghi | – | – | **.778** | Pilot ĐI TIẾP (cần Δ ≥ +.03, ≥ 10/15 cặp tăng) |
| A0 (giao thức 2) | v6 chấm lại bằng Noise15 | .562 / .551 / .557 | .557 | .705 | Mốc của v8 |
| **v8** | v6 + 50% nhiễu thật (kho train) + 50% nhiễu màu v8 | **.603 / .584 / .592** | **.593** | **.720** | **Nhận** (ngưỡng .5666 và sàn .700) |

Ghi chú:
- Bảng có hai số .778 khác nhau: v6 + P3 chấm theo giao thức 1 (pilot P3, mục 4), còn v8 + P3 chấm theo giao thức 2. v6 + P3 chấm theo giao thức 2 là .780. Chỉ so các số cùng giao thức.
- Từ v6, seed đổi từ 42 sang 2026 và mỗi cấu hình chỉ train một seed, nên chênh lệch v5 → v6 gồm cả phần dao động do seed. Độ lệch chuẩn giữa 5 vòng của Chỉ số 1 là .10–.13, lớn hơn phần lớn các mức tăng giữa hai phiên bản liền nhau.
- Ở v6, mức tăng đến từ việc bỏ cân bằng lớp. Quy tắc checkpoint EMA/log-loss mới không giúp (quy tắc cũ cho .5659). Đây là kết quả âm và được báo cáo như vậy.
- Ở mức bản ghi, v6 không tốt hơn v5 (.713 so với .723). Hai chỉ số không luôn đi cùng chiều.
- Biến thể v8 được chọn bằng VAL trên ResNet18:
  - A2 (50% nhiễu thật): .5563, thắng.
  - A3 (100% nhiễu thật): .5438.
  - A1 (chỉ nhiễu màu): .5420.

  Chỉ số 1 trên test của hai đối chứng: A1 .5485, A3 .5885.
- v8 theo bản ghi: R18 .741 / EFF .726 / CNX .692. Riêng ConvNeXt không tăng.
- v8 giảm mạnh lỗi "sụp về normal" ở −5/−10 dB: còn khoảng .08/.10, trước đó là .14–.33. Recall lớp ball lên .64–.70.

## 4. Nhánh P3 và kết quả gộp

P3 là nhánh bổ sung, không thay CNN. Cách làm:
- Tính phổ bao chuẩn hóa theo bậc lỗi (BPFO/BPFI/BSF/tần số quay).
- z-score theo nền khỏe của từng bộ, lấy từ train + val.
- Gộp log-xác suất 1:1 với CNN ở mức bản ghi.

Pilot đã khóa trong `P3_KHOA.json` (22 file).

**Giao thức 1** (bootstrap ghép cặp theo vòng bi, 69 vòng bi, 2000 lần):

| Chỉ số | ResNet18 | EfficientNet-B0 | ConvNeXt-Tiny | TB |
|---|---|---|---|---|
| v6 riêng, bản ghi đều bộ | .718 | .712 | .708 | .713 |
| P3 riêng | .730 | .730 | .730 | .730 |
| **v6 + P3** | **.769** | **.782** | **.783** | **.778** (KTC 95% .715–.840) |
| Δ gộp − v6 (KTC 95%) | +.051 (−.012, .120) | +.070 (.011, .135) | +.076 (.012, .149) | +.066 (.005, .133) |
| v6 + P3, gộp chung | .745 | .741 | .748 | ≈ .745 |

Gộp tốt hơn cả P3 riêng: +.048, KTC .031–.067. Xác suất bản ghi đều bộ < .75 là khoảng 19%.

**Giao thức 2** (chỉ báo cáo):
- v6 + P3: .769 / .781 / .789, TB .780.
- v8 + P3: R18 .774 / EFF .772 / CNX .789, TB **.778**. Gộp chung .746 / .736 / .749.
- CNN càng tốt thì phần P3 bù thêm càng nhỏ, và trần hiện tại khoảng .78.

**Theo bộ** (v6 / P3 / v6+P3, giao thức 1, TB 3 mô hình):

| Bộ | v6 | P3 | v6+P3 |
|---|---|---|---|
| MFPT | .904 | .863 | .956 |
| Ottawa | .805 | .748 | .832 |
| PU | .678 | .720 | .745 |
| CWRU | .536 | .618 | .629 |

**Theo SNR** (v6+P3): sạch .778, 10 dB .785, 5 dB .781, 0 dB .768, −5 dB .670, −10 dB .545.

**Theo vòng** (v6+P3): .830 / .868 / .709 / .722 / .762. Vòng 2 và 3 vẫn dưới .75.

## 5. Thí nghiệm đối chứng (ablation)

File gốc của cấp 1, B1 đến B4 và v4.1 nhiễu trắng: [`ket_qua/lich_su/`](../ket_qua/lich_su/README.md).

| Thí nghiệm | Kết quả | Ý nghĩa |
|---|---|---|
| Cấp 1: vòng bi đã biết, bản ghi mới (v4.2) | Chỉ số 1 .604 / .583 / .570; sạch .98–.99 | Hở .15–.18 so với vòng bi mới, nên lỗi nằm ở vòng bi mới |
| MLP 56 đặc trưng (sạch) | Accuracy cấp 1 .96, cấp 2 .69 | Mốc so sánh; cùng một khoảng cách theo vòng bi |
| B1: bỏ CBAM (v5) | +.002 / +.013 / −.008 | CBAM không có tác dụng đo được. CBAM ở đây là CBAM chuẩn (chú ý kênh + không gian) có cổng γ; không có ràng buộc nào theo chu kỳ quay, nên mục tiêu ban đầu "CBAM tập trung vào chu kỳ 3 vòng quay" chưa được hiện thực |
| B2: không dùng ImageNet (v5) | +.007 / −.002 / −.018 | Pretrain chỉ có ích cho ConvNeXt |
| B3: bỏ cân bằng lớp (v5) | +.021 / +.034 / +.020, tăng ở 14/15 vòng | Thành nền của v6 (qua phiên bản mới chốt trước) |
| B4: chỉ train CWRU, test 3 bộ khác | Chỉ số 1 .167 / .177 / .176 | Một bộ dữ liệu không đủ để tổng quát |
| v4.1 chấm lại bằng nhiễu trắng | .502 / .475 / .496 (nhiễu môi trường .381 / .367 / .395) | Nhiễu môi trường khó hơn nhiều; số .797 của v3 cũ không so được |
| Tái lập (ConvNeXt cấp 1 chạy 2 lần) | .5700 và .5696 | Dao động giữa các lần chạy khoảng .001–.01 |

## 6. Chống rò rỉ và các khóa

- Không có rò rỉ cứng:
  - `round_split` có assert;
  - 69 nhóm vòng bi, mỗi nhóm thuộc đúng 1 fold;
  - không có file trùng SHA trong 2452 file;
  - z-score theo từng cửa sổ, thống kê đặc trưng chỉ lấy từ train;
  - tiến trình nạp dữ liệu khi train không mang kho nhiễu test.
- Giao thức 2 thêm các chốt chặn:
  - kho nhiễu có vai trò train/val/test và assert theo vai trò;
  - Noise15 chỉ được mở sau khi train và val đã xong;
  - phát hiện nhiễu trùng nội dung bằng NCC 2 tầng.
- Các file khóa nằm trong `code\result` trên máy chạy: `selection.json`, `selection_v42.json`, `selection_v5.json`, `selection_v6.json`, `selection_v8.json`, `bien_the_v8.json`, `P3_KHOA.json`, `noise_split.json`. Sau khi chấm HUST (18/12/2026) có thêm `HUST_DA_CHAM.lock` và `P3_HUST_DA_CHAM.lock`; từ đó `score_hust.py` từ chối chấm lại. Lần chấm thêm 23/12 (τ và các biến thể, mục 13) dùng khóa riêng `result_tn/TN_HUST_DA_CHAM.lock`.

## 7. Giới hạn cần ghi trung thực

1. **Fold test đã được dùng lại** qua nhiều phiên bản (v4.1 → v8, P3). Ngưỡng nhận đều chốt trước, nhưng việc chọn hướng đi tiếp vẫn chịu ảnh hưởng từ số test đã thấy. HUST 6206–6208 không dùng để chọn phiên bản v8 + P3: số .730 là lần chấm 18/12. Ngày 23/12 tập này được chấm thêm một lần cho τ (mục 13); tính cả hệ cũ tháng 11 là 3 lần xem (ghi chú ở mục 9).
2. **Chỉ số theo bản ghi (đều bộ, sạch..0 dB) được chọn sau khi đã xem số v5.** Phải luôn báo kèm số gộp chung (≈ .74–.75) và Chỉ số 1.
3. **Khoảng tin cậy còn rộng**, và có thể hẹp hơn thực tế:
   - chỉ có 69 vòng bi test;
   - MFPT chỉ có 1 nhóm mỗi vòng;
   - khoảng chưa tính dao động khi train lại.
4. **CWRU normal chỉ có 1 vòng bi, ghi ở 48 kHz**, trong khi file lỗi ở 12 kHz, nên có nguy cơ mô hình học theo dấu vết lấy mẫu. Recall CWRU normal chỉ .01–.12.
5. **PU chiếm khoảng 88% số cửa sổ**, nên Chỉ số 1 và số gộp chung gần như là điểm của PU.
6. **Vòng 2 và 3 vẫn dưới .75**, và ở −10 dB chỉ đạt khoảng .55.
7. **Train P3 dùng PU đã giới hạn số cửa sổ** (pu_cap). Đây là điểm khác kế hoạch, đã được ghi lại.
8. **Kết quả âm:** quy tắc checkpoint EMA/log-loss (v6) và v7 (+.0073, tăng 11/15 vòng, dưới ngưỡng).
9. **5/130 file nhiễu có đoạn im lặng.** Các đoạn này bị loại khi rút, nên trọng số lấy mẫu theo file bị lệch nhẹ.
10. **Chỉ v8 có 3 seed** (2026, 2027, 2028: v8 + P3 trong miền .778, .774, .773, xem `ket_qua/seed/`). Các cấu hình khác chỉ có một seed (42 đến v5, 2026 từ v6). Khoảng tin cậy bootstrap theo vòng bi không gồm dao động do seed.
11. **Lỗi bi chỉ có ở CWRU (4 vòng bi) và Ottawa (5 vòng bi)**; PU và MFPT không có lỗi bi.
12. **Vòng 2 không có MFPT trong test** (MFPT chỉ có 4 nhóm, nằm ở fold 0, 1, 3, 4), nên điểm đều bộ của vòng 2 là trung bình 3 bộ. CWRU normal chỉ có ở fold 2, nên train của vòng 1 và 2 không có CWRU normal.
13. **CBAM không gắn với vòng quay.** Cửa sổ 2048 mẫu phủ khoảng 3,9–5,5 vòng quay với phần lớn dữ liệu, riêng PU 900 v/ph chỉ 2,56 vòng (khoảng 22% cửa sổ). Không có ràng buộc "3 vòng quay" trong code. Ablation B1 (bỏ CBAM, v5): Δ Chỉ số 1 = +.002 / +.013 / −.008 (R18 / EFF / CNX), không đo được tác dụng.

## 8. v9 (đã thử, không được nhận)

| Phiên bản | Ý tưởng | Kết quả test (giao thức 2, TB 3 mô hình) | Quyết định |
|---|---|---|---|
| v9a | Hiệu chỉnh theo nền máy khỏe trên v8 (biến thể H1 chọn theo val) | Chỉ số 1 .570 (v8 .593), bản ghi .708 (v8 .720) | Không nhận. Val tăng +.014 nhưng test giảm |
| v9b | Kéo giãn về 900 v/ph trước CWT (B1 giữ dải tần, chọn theo val) | ResNet18: Chỉ số 1 .560 (v8 .603), bản ghi .711 (v8 .741) | Dừng sớm sau ResNet18: EffNet + ConvNeXt phải đạt ≥ .625 mới có thể nhận, không thể. Dừng **sau khi** xem test ResNet18 |

Hệ cuối giữ nguyên **v8 + P3**.

## 9. HUST (máy khác, hệ v8 + P3 chấm một lần 18/12/2026)

**Ghi chú:** ngày 23/12 tập này được chấm thêm một lần cho τ = 0,5 và các biến thể đã đăng ký trước (mục 13), nên tính cả hệ cũ thì 6206–6208 đã được xem 3 lần. Một hệ cũ của nhóm, trước khi làm lại từ đầu ngày 1/12, đã được đánh giá trên HUST vào tháng 11/2026 và có thí nghiệm thích nghi trên đó. Vì vậy HUST không hoàn toàn mới với nhóm. Điểm HUST không được dùng để chọn giữa v6 và v8: v8 được khóa ngày 17/12, trước lần chấm này.

Giao thức 2 (nhiễu Noise15), 12 vòng bi 6206–6208, 170 bản ghi mỗi SNR. P3 được chốt trước (SHA256) lúc 01:08, trước khi `score_hust.py` mở HUST.
Nền khỏe chính A = 30 bản ghi normal sạch 6204/6205 (không thuộc test). Chỉ báo cáo, không có ngưỡng.

**Số chính (chốt trước): accuracy bản ghi v8 + P3 (A), TB sạch..0 dB, TB 3 mô hình = .730, CI 95% [.601, .852].**

| Nhóm | CNN riêng | CNN + P3 (A) | Δ | CNN + P3 (B) |
|---|---|---|---|---|
| v8 ResNet18 | .500 | .760 | +.260 | .722 |
| v8 EfficientNet-B0 | .459 | .737 | +.278 | .724 |
| v8 ConvNeXt-Tiny | .490 | .694 | +.204 | .671 |
| **TB v8 (chính)** | **.483** [.301, .647] | **.730** | **+.248** [.156, .340] | .705 |
| v6 (đối chứng) R18 / EFF / CNX | .519 / .466 / .534 | .809 / .832 / .688 (TB .776) | | |
| v9b ResNet18 (đối chứng) | .493 | .718 | | |
| P3 riêng: nền A / nền B | | .712 / .871 | | |
| Luật vật lý không học | | .750 | | |

Điểm chính để viết báo cáo:
- **CNN đứng riêng không tổng quát sang máy mới** (.48 theo bản ghi, macro-F1 cửa sổ .35–.40). **Lớp ball: recall 0 ở mọi mô hình CNN, mọi SNR.**
- **P3 cứu được phần lớn**: gộp tăng +.25 (CI không chứa 0), ball từ 0 lên .16–.49 (P3 riêng: ball 1.00).
- v8 không hơn v6 trên HUST theo bản ghi: CNN riêng Δ −.024, CI [−.057, .009]; sau khi ghép P3, v6 cao hơn (.776 so với .730, chưa tính CI). v8 bền hơn ở −5/−10 dB (v6 sụp về normal).
- **Ghi trung thực**: (1) P3 với nền gộp B (.871) và luật vật lý không học (.750) **cao hơn** số chính. Số chính vẫn là A vì đã chốt trước; B và luật chỉ là quan sát sau, không được dùng để chọn. (2) Chỉ 12 vòng bi (3/lớp) nên CI rộng ±.12. (3) D của HUST là giá trị xấp xỉ.
- Hướng giải thích: tri thức vật lý (tần số lỗi theo hình học vòng bi) chuyển sang máy mới tốt hơn đặc trưng ảnh CWT học từ 4 rig. Đây là lý do cho thiết kế lai CNN + P3.

Chi tiết: [`ket_qua/hust/p3_hust_ket_qua.md`](../ket_qua/hust/p3_hust_ket_qua.md). Lần chấm τ (mục 13) tính lại khoảng tin cậy của .730 bằng một lần bootstrap khác và ra [.605, .852]; chênh ở chữ số thứ ba là do lấy mẫu ngẫu nhiên, số chính vẫn ghi [.601, .852].

## 10. Hướng B: ensemble 3 CNN v8 + P3 (phân tích phụ, sau HUST)

Quy tắc chốt trước: trung bình đều log_softmax bản ghi của 3 CNN, cộng log p P3 (1:1), không dò trọng số. Chỉ báo cáo.
Kiểm tra: số ghép riêng từng mô hình trùng đúng kết quả cũ (trong miền .774/.772/.789, HUST .760/.737/.694).

| Acc bản ghi (sạch..0 dB) | Trong miền (giao thức 2) | HUST (sau khi chấm) |
|---|---|---|
| TB 3 CNN riêng | .720 | .483 |
| Ensemble 3 CNN | .734 (Δ +.015 [.006, .024]) | .538 (Δ +.055 [.017, .098]) |
| TB 3 mô hình ghép riêng (CNN + P3) | .778 | .730 |
| **Ensemble 3 CNN + P3** | **.782** (Δ +.003 [.002, .005]) | **.728** (Δ −.002 [−.015, .011]) |

Kết luận: ghép 3 CNN có ích khi **không** có P3 (+.015 trong miền, +.055 trên HUST). Khi đã có P3 thì lợi ích gần như mất
(+.003 trong miền, ≈ 0 trên HUST): P3 đã bù đúng phần mà các CNN cùng sai. Ensemble tốn gấp 3 lần tính toán nên
**không đổi hệ cuối**: 1 CNN v8 + P3 là đủ (dùng cho demo).

## 11. Bảng train / val / test của hệ cuối v8 (+ P3)

Chia theo vòng bi, 5 vòng; mỗi vòng 3 phần train, 1 val, 1 test; số là TB 5 vòng. Giao thức 2 (test nhiễu Noise15).

| | ResNet18 | EfficientNet-B0 | ConvNeXt-Tiny | TB |
|---|---|---|---|---|
| Train acc (tại epoch chọn, mẫu train có tăng cường + nhiễu) | .878 | .843 | .827 | .849 |
| Epoch chọn (vòng 0–4) | 18, 3, 14, 5, 6 | 6, 3, 14, 9, 8 | 9, 0, 12, 3, 6 | |
| Val: macro-F1 cửa sổ (trọng số EMA, nhiễu kho val) | .556 | .543 | .557 | .552 |
| Test: Chỉ số 1 (macro-F1 cửa sổ, 6 SNR) | .603 | .584 | .592 | .593 |
| Test: acc bản ghi, CNN riêng | .741 | .726 | .692 | .720 |
| Test: acc bản ghi, CNN + P3 | .774 | .772 | .789 | .778 |
| HUST: acc bản ghi, CNN + P3 (số chính chốt trước) | .760 | .737 | .694 | .730 |

Train acc (~.85) cao hơn rõ so với val/test (.55–.60 theo cửa sổ): khoảng cách là do **vòng bi mới**, không phải do thiếu học.
Vòng 1 chọn epoch rất sớm (0–3) ở cả 3 mô hình: val vòng 1 kém đại diện (ghi ở mục giới hạn). Val và test cửa sổ dùng nhiễu khác nhau
(val: kho val; test: Noise15), nên không so trực tiếp hai con số.

## 12. Thử giảm phiếu P3 khi nhiễu mạnh (A + B, sau HUST, 23/12/2026)

**Kết quả: dừng ở val, không mở test.** Hệ cuối giữ nguyên v8 + P3 ghép 1:1.

Mục tiêu là để P3 không còn làm giảm điểm ở −10 dB (.626 xuống .588). Phương án B đoán bản ghi có bị nhiễu mạnh (−5/−10 dB) hay không từ 57 đặc trưng P3, rồi giảm phiếu P3 theo xác suất đó. Luật được ghi ra file trước khi chọn; mỗi vòng chỉ chọn trên fold val của mình.

| Điều kiện để mở test (trung bình 5 vòng, trên val) | Ngưỡng | Kết quả |
|---|---|---|
| AUC phân biệt −10 dB với sạch đến 0 dB | ≥ .85 | .943, đạt |
| Bản ghi từ sạch đến 0 dB bị báo nhầm là nhiễu mạnh | ≤ 10% | **22,9%, không đạt** |

| Vòng | AUC | Báo nhầm | Bắt đúng −5 / −10 dB | w_thấp chọn (B) | Điểm val: 1:1 → B |
|---|---|---|---|---|---|
| 0 | .914 | 25,8% | .84 / .94 | 0 | .774 → .827 |
| 1 | .937 | 30,8% | .91 / .95 | 1 (giữ 1:1) | .659 → .659 |
| 2 | .958 | 29,0% | .90 / .97 | .25 | .777 → .790 |
| 3 | .959 | 14,4% | .76 / .93 | .25 | .740 → .744 |
| 4 | .946 | 14,6% | .85 / .89 | .25 | .730 → .756 |

- Bộ đoán xếp hạng nhiễu tốt nhưng báo nhầm quá nhiều ở dải nhiễu nhẹ, đúng dải tính điểm chính.
- Điểm val của B là điểm trên chính tập dùng để chọn w, nên lạc quan và không phải bằng chứng B tốt hơn. Vòng 1 không muốn giảm phiếu P3.
- Không nới ngưỡng 10% hay đổi mốc quyết định sau khi đã thấy kết quả. Muốn thử lại cần luật mới và dữ liệu mới.

Nguồn: [`ket_qua/lich_su/ab_phieu_p3/`](../ket_qua/lich_su/ab_phieu_p3/). Code: `src/model/gop_theo_nhieu.py`.

## 13. Hiệu chỉnh τ = 0,5 và các biến thể (sau HUST, 23/12/2026)

**Cải tiến sau, chỉ báo cáo. Số chính HUST vẫn là .730.** Giải thích đầy đủ: [GIAI_THICH_CAC_CON_SO.md](GIAI_THICH_CAC_CON_SO.md) mục 5–6, [HOI_DAP_DU_AN.md](HOI_DAP_DU_AN.md) câu 14–21.

Nhân xác suất CNN từng lớp với (1 / tỉ lệ lớp lúc train)^τ, chuẩn hóa lại, rồi vẫn gộp 1:1 với P3. Ba giá trị đăng ký trước: 0, 0,5, 1. Luật khóa trước (`result_tn/quy_tac.json`): điểm chọn tăng ≥ .02, trong miền giảm ≤ .01, báo nhầm máy khỏe tăng ≤ .05. Chọn trên HUST 6204/6205 + fold val trong miền (TB 6 SNR, 3 mô hình); 6206–6208 chấm một lần ở cuối.

| τ | 6204/6205 (chọn) | Trong miền, fold val | Quyết định |
|---|---|---|---|
| 0 | .711 | .736 | Mốc |
| **0,5** | **.749** | **.736** | **Chọn** |
| 1 | .665 | .725 | Loại |

Kết quả (accuracy bản ghi, sạch..0 dB):

| Mô hình | Trong miền CNN + P3 | + τ | HUST CNN + P3 | + τ |
|---|---|---|---|---|
| ResNet18 | .774 | .775 | .760 | .832 |
| EfficientNet-B0 | .772 | .780 | .737 | .834 |
| ConvNeXt-Tiny | .789 | .789 | .694 | .815 |
| **TB** | **.778** | **.781** | **.730** | **.827** [.681, .957] |

- HUST: Δ +.097 [+.016, +.150]; recall bi .340 → .936; vòng ngoài .750 → .685; vòng trong .844 → .817; bình thường .900 → .894 (báo nhầm máy khỏe 10,0% → 10,6%).
- Nhiễu mạnh (CNN + P3): trong miền −5 dB .728 → .716, −10 dB .588 → .566; HUST −5 dB .645 → .692, −10 dB .608 → .620.
- Biến thể bị loại (điểm 6204/6205 / fold val): đổi trọng số CNN 0,75 (.714 / .736, tăng quá ít); P3 hai tầng (.856 / .496, trong miền tụt mạnh); AdaBN (tốt nhất ở α = 0). Trên HUST 6206–6208 (chấm cùng lần, chỉ báo cáo): trọng số .75 đạt .784, CNN chỉ quyết khỏe/lỗi .713, hai tầng .787. AdaBN không được chấm trên HUST.
- Giới hạn: 6206–6208 đã xem 3 lần và lỗi bỏ sót lỗi bi được phát hiện từ chính tập này; 6204/6205 chỉ 7 vòng bi (1 vòng bi lỗi bi). .827 cần xác nhận trên dữ liệu độc lập.
- Demo dùng τ = 0,5 trước khi gộp; `suy_luan.py --kiem-tra` chạy với τ = 0 để so với kết quả đã khóa.

Nguồn, trong [`ket_qua/sau_hust/tau_adabn/`](../ket_qua/sau_hust/tau_adabn/):

- HUST: `ket_qua_hust.csv`, `ket_qua_hust.md`. Khóa lần chấm: `TN_HUST_DA_CHAM.lock`. Đăng ký trước: `dang_ky_truoc.json`, `quy_tac.json`.
- Chọn τ: `gd5_ball.json`. τ trên fold test trong miền: `tau_trong_mien.csv`. AdaBN: `gd4_adabn.json`.
- Dự đoán từng bản ghi (`du_doan_hust.pkl`, 50 MB) chỉ có trên máy chạy; SHA256 ghi trong file khóa.
- GPU laptop đôi khi trả kết quả sai, chưa rõ nguyên nhân. Vì vậy các phép đo CNN trên HUST được tính hai lần và đối chiếu; thống kê AdaBN và cache CNN trong miền chỉ tính một lần.

Code: `src/model/tn_*.py`.

## 14. Hai lần thử cải thiện CNN (sau HUST, 23–24/12/2026)

**Cả hai không đạt luật đặt trước, hệ cuối không đổi.** Không chấm HUST 6206–6208 cho hai lần thử này. Điểm là accuracy bản ghi, trung bình 6 SNR; hệ ghép ở đây đã có τ = 0,5.

| Cách thử | CNN riêng trên 6204/6205 | Hệ ghép | Vì sao loại |
|---|---|---|---|
| Học lại lớp cuối với 4 file HUST (cấu hình tốt nhất) | .655 → .750 | .779 → .742 | Hệ ghép giảm |
| Tăng giảm dải tần ngẫu nhiên khi train, ±6 dB (ResNet18) | .530 → .468 | .781 → .781 | CNN giảm |
| Như trên, ±12 dB | .530 → .429 | .781 → .769 | CNN và hệ ghép đều giảm |

- Hai cách dùng phép chia khác nhau nên mốc v8 khác nhau (.655 và .530), không so ngang được.
- Với dải tần ngẫu nhiên, điểm val trong miền nhích từ .697 lên .711 và .714, nhưng CNN báo nhầm máy khỏe HUST nhiều hơn: 66% lên 83% và 97%. Điểm trong miền tăng không có nghĩa là tốt hơn trên máy lạ.

Nguồn: [`ket_qua/lich_su/thu_cnn_sau_hust/`](../ket_qua/lich_su/thu_cnn_sau_hust/). Code chạy chỉ có trên máy chạy.
