# Thuật ngữ và ký hiệu dùng trong dự án

Bảng tra cho mọi tên gọi riêng xuất hiện trong README, `docs/` và `ket_qua/`. Số liệu cụ thể nằm ở [TONG_KET_DU_AN.md](TONG_KET_DU_AN.md).

## Dữ liệu và cách chia

| Thuật ngữ | Nghĩa |
|---|---|
| **Cửa sổ** | Một đoạn tín hiệu 2048 mẫu ở 12 kHz (≈ 0,17 giây). Mô hình CNN đoán nhãn cho từng cửa sổ. Hai cửa sổ liền nhau chồng 1024 mẫu. |
| **Bản ghi** | 22 cửa sổ liên tiếp trong cùng một file (≈ 1,96 giây). Kết luận của bản ghi = lớp có tổng log-xác suất của 22 cửa sổ lớn nhất. |
| **Fold, vòng** | 69 vòng bi được chia thành 5 fold (`src/pipeline/files_folds.csv`). Vòng r: test = fold r, val = fold r+1, train = 3 fold còn lại. Mỗi vòng bi nằm ở fold test đúng một lần. |
| **Trong miền** | Kiểm tra trên vòng bi chưa gặp nhưng thuộc 4 bộ đã dùng khi train (CWRU, MFPT, PU, Ottawa). |
| **HUST, máy khác** | Bộ dữ liệu của một giàn thử khác, không dùng khi train. 6206–6208 (12 vòng bi) để chấm; 6204/6205 chỉ để lấy mốc máy khỏe và chọn tham số sau HUST. |
| **Cấp 1 / cấp 2** | Cấp 1: vòng bi đã gặp khi train, chỉ bản ghi là mới (nhóm có đuôi `_known`). Cấp 2: vòng bi hoàn toàn mới (cách chia chính). |
| **Đều bộ / gộp chung** | Đều bộ: tính điểm riêng từng bộ dữ liệu rồi lấy trung bình, mỗi bộ nặng như nhau. Gộp chung: tính trên mọi bản ghi, nên PU (88% dữ liệu) gần như quyết định điểm. Fold test vòng 2 không có MFPT nên "đều bộ" ở vòng đó là trung bình 3 bộ. |
| **SNR, mức nhiễu** | Tỉ số tín hiệu trên nhiễu, tính bằng dB. 6 mức: sạch, 10, 5, 0, −5, −10 dB; số càng nhỏ nhiễu càng nặng. Nhiễu trộn vào tín hiệu 1D trước khi chuẩn hóa và CWT. |
| **NOISEX-92, Nonspeech, Noise15** | Ba kho nhiễu thật. Từ v8: NOISEX-92 và Nonspeech cho train/val (94 / 17 file), toàn bộ Noise15 (15 file) chỉ dùng khi test. |
| **Giao thức 1 / giao thức 2** | Cách chọn nhiễu khi test. Giao thức 1 (v4.1–v7): nhiễu môi trường từ cả 3 kho. Giao thức 2 (từ v8): chỉ Noise15, kho này không bao giờ có trong train/val. Số của hai giao thức không so trực tiếp với nhau. |
| **p2v** | Bảng phụ của v8: chấm fold test bằng nhiễu của kho val thay cho Noise15, để đo chênh lệch do loại nhiễu. Chỉ báo cáo. |

## Chỉ số

| Thuật ngữ | Nghĩa |
|---|---|
| **Macro-F1** | Trung bình đều điểm F1 của 4 lớp, nên lớp hiếm (lỗi bi) nặng như lớp nhiều. |
| **Chỉ số 1** | Macro-F1 theo cửa sổ, trung bình 6 mức nhiễu, rồi trung bình 5 vòng. Dùng để nhận hoặc loại từng phiên bản CNN từ v4.1 đến v8. |
| **Accuracy bản ghi** | Tỉ lệ bản ghi đoán đúng, trung bình 4 mức sạch/10/5/0 dB, đều bộ, 5 vòng. Chỉ số cho mục tiêu 75%. |
| **Recall lớp X** | Trong các mẫu thật sự thuộc lớp X, tỉ lệ được đoán đúng là X. |
| **Báo nhầm máy khỏe** | Tỉ lệ bản ghi máy khỏe bị đoán là có lỗi. |
| **KTC 95%** | Khoảng tin cậy 95%, tính bằng bootstrap: lấy mẫu lại theo vòng bi 2000 lần. Hai lần bootstrap khác nhau có thể lệch nhau ở chữ số thứ ba (ví dụ .730 có KTC [.601, .852] trong `p3_hust_ci.csv` và [.605, .852] trong lần chấm τ). |
| **Δ** | Chênh lệch giữa hai hệ, ví dụ Δ +.248 = hệ ghép cao hơn CNN riêng 0,248. |
| **R18 / EFF / CNX** | ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny. |

## Mô hình

| Thuật ngữ | Nghĩa |
|---|---|
| **CWT Morlet** | Biến đổi wavelet liên tục với wavelet Morlet: biến cửa sổ 1D thành ảnh thời gian–tần số 128 × 2048, rồi thu về ảnh màu 224 × 224. |
| **Lai (hybrid), 53 đặc trưng** | CNN đọc ảnh CWT và ghép thêm 53 đặc trưng vật lý tính từ tín hiệu (biên độ, độ nhọn, phổ bao...) trước lớp phân loại. Bật bằng `--hybrid on`. |
| **CBAM, GatedCBAM, γ** | CBAM: khối chú ý theo kênh và theo không gian của ảnh. GatedCBAM: y = x + γ·(CBAM(x) − x), γ học được và bắt đầu từ 0, đặt sau 2 tầng cuối. Không có ràng buộc nào buộc CBAM bám theo chu kỳ quay. |
| **P3, nhánh phổ bao** | Nhánh thứ hai chạy song song với CNN. Tính phổ bao của tín hiệu tại các tần số lỗi của chính vòng bi đó (BPFO, BPFI, BSF, tần số quay), so với mốc máy khỏe, rồi phân loại bằng mô hình nhỏ (hồi quy logistic hoặc MLP). Có 57 đặc trưng. |
| **BPFO / BPFI / BSF / FTF** | Tần số va đập khi lỗi ở vòng ngoài / vòng trong / viên bi / vòng cách, tính từ số bi, đường kính bi, đường kính vòng chia và tốc độ quay (`src/model/hinh_hoc_vong_bi.py`). |
| **Mốc máy khỏe, nền A / nền B** | Trung bình và độ lệch chuẩn của đặc trưng P3 trên bản ghi máy khỏe, dùng để chuẩn hóa. Nền A: 30 bản ghi khỏe của chính máy HUST (6204, 6205), là nền chính đã chốt. Nền B: bản ghi khỏe của các bộ train/val gộp lại, chỉ để tham chiếu. |
| **Ghép 1:1** | Cộng log-xác suất bản ghi của CNN và của P3 với trọng số bằng nhau, rồi lấy lớp lớn nhất. |
| **Luật vật lý không học** | Đo độ cao đỉnh phổ bao tại BPFO, BPFI và 2×BSF; nếu cả ba dưới một ngưỡng cố định thì là máy khỏe, ngược lại chọn lỗi có đỉnh cao nhất (`p3_dac_trung.rule_predict`). Không học từ dữ liệu, chỉ để tham chiếu. |
| **τ (tau)** | Hiệu chỉnh xác suất CNN theo tỉ lệ lớp lúc train: p × (1 / tỉ lệ lớp)^τ rồi chuẩn hóa lại. τ = 0 là không đổi; τ = 0,5 được chọn sau HUST. |
| **AdaBN** | Cập nhật thống kê BatchNorm theo dữ liệu máy mới, không dùng nhãn. Không áp dụng được cho ConvNeXt (dùng LayerNorm). |
| **EMA** | Trung bình trượt của trọng số mô hình trong lúc train (hệ số 0,999), dùng từ v6. |
| **Luật checkpoint cũ (quytaccu)** | Cách chọn epoch của v4.1–v5 (trung bình trượt 3 epoch của macro-F1 val). File `metrics_test_quytaccu.json` là điểm test khi chọn theo luật này, chỉ báo cáo. |

## Phiên bản và thí nghiệm

| Ký hiệu | Nghĩa |
|---|---|
| **v4.1 … v9** | Các phiên bản công thức train CNN (`--recipe`). Hệ cuối là v8 + P3. Bảng đầy đủ: [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md) mục 3. |
| **A0 / A1 / A2 / A3** | Các biến thể nhiễu của v8 trên ResNet18. A0: v6 chấm lại bằng giao thức 2 (mốc). A1: chỉ nhiễu màu tổng hợp. A2: 50% nhiễu thật + 50% nhiễu màu (được chọn). A3: 100% nhiễu thật. |
| **B1 / B2 / B3 / B4 (ablation v5)** | B1: bỏ CBAM. B2: không dùng trọng số ImageNet. B3: bỏ cân bằng lớp. B4: chỉ train CWRU, test 3 bộ còn lại. |
| **v9a, H0 / H1 / H2** | v9a: hiệu chỉnh đầu ra CNN theo mốc máy khỏe. H0–H2 là ba cách hiệu chỉnh; H1 được chọn trên val. Không được nhận. |
| **v9b, B1 / B2 (v9)** | v9b: kéo giãn tín hiệu về 900 vòng/phút trước CWT. Ở v9, B1 = giữ đủ dải tần (`_v9_full`), B2 = lọc thấp 2,47 kHz (`_v9_cat`). Khác với B1/B2 của ablation v5. |
| **Nhóm (tên thư mục chạy)** | `<mô hình>_cbam{0,1}_pre{0,1}_bal{0,1}_hyb1_<bản>_r<vòng>`: cbam = có CBAM, pre = có ImageNet, bal = có cân bằng lớp, hyb1 = lai, r = vòng 0–4. Đuôi `_env0` / `_env100` = A1 / A3; `_dscwru_rall` = B4; `_du6` / `_du12` = thử khuếch đại dải tần ±6 / ±12 dB sau HUST. |
| **K…, L… (tên phiên)** | Tên phiên chạy trong hướng dẫn: K = phiên GPU trên Kaggle, L = lệnh chạy trên máy cá nhân. |
| **Khóa (`selection_*.json`, `*.lock`)** | File ghi quyết định và SHA256 của trọng số hoặc kết quả, tạo một lần. Script từ chối chạy lại hoặc chấm lại khi khóa đã có. |
| **Đăng ký trước** | Ghi luật chọn và ngưỡng ra file trước khi xem điểm test. |
| **GD0–GD7** | Các bước của đợt cải tiến sau HUST (`src/model/tn_*.py`): GD0 khóa luật; GD1 tính sẵn dự đoán trên 6204/6205; GD2 thử cách ghép; GD3 P3 hai tầng; GD4 AdaBN; GD5 τ; GD6 train lại (không làm); GD7 chấm 6206–6208 một lần. |
| **D1 / D2** | Hai cách dùng 6204/6205 ở GD1–GD5: D1 lấy mốc trên 6204 và đo trên 6205, D2 ngược lại. Điểm chọn = trung bình D1 và D2. |
| **G0 / G1 / G2** | Cách ghép CNN với P3 ở GD2. G0: ghép 1:1 (hệ chính). G1: giảm trọng số CNN còn 0,75. G2: CNN chỉ quyết khỏe hay lỗi, P3 quyết loại lỗi. |
| **2T (P3 hai tầng)** | Tầng 1 so bản ghi với mốc khỏe để báo có lỗi hay không; tầng 2 chọn loại lỗi. Biến thể của GD3, không được nhận. |
| **Giảm phiếu P3** | Khi bộ dò nhiễu báo bản ghi gần −10 dB, giảm trọng số P3 trong phép ghép (`tn_giam_p3.py`). Có trong demo, tắt được. |
| **A + B (giảm phiếu P3 theo val)** | Thử nghiệm sớm hơn của ý trên (`gop_theo_nhieu.py`): dừng ở val vì bộ dò báo nhầm 22,9%. Không liên quan tới nền A/B. |
