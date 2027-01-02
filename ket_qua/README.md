# Kết quả chính của hệ cuối (dùng trong demo)

Hệ cuối: **CWT Morlet + CNN v8, ghép 1:1 với nhánh vật lý P3**. Các file ở đây chép nguyên từ máy chạy thí nghiệm, trừ 15 `config.json` đã che tên tài khoản Kaggle trong khóa `store`.

## Accuracy bản ghi (khoảng 2 giây, trung bình sạch/10/5/0 dB)

| Mô hình | Trong miền: CNN | Trong miền: CNN + P3 | HUST: CNN | HUST: CNN + P3 |
|---|---|---|---|---|
| ResNet18 (mặc định trong demo) | .741 | .774 | .500 | .760 |
| EfficientNet-B0 | .726 | .772 | .459 | .737 |
| ConvNeXt-Tiny | .692 | .789 | .490 | .694 |
| **Trung bình** | .720 | **.778** | .483 | **.730** [.601, .852] |

- Trong miền: trung bình đều 4 bộ CWRU, MFPT, PU, Ottawa, 5 vòng chia theo vòng bi, nhiễu test Noise15. Fold test đã dùng lại qua nhiều phiên bản nên số này có thể hơi lạc quan.
- HUST: máy khác, 12 vòng bi, hệ hiện tại chấm một lần ngày 18/12/2026 (một hệ cũ của nhóm đã chấm HUST hồi tháng 11). Trong ngoặc là khoảng tin cậy 95%.
- Trên HUST, CNN riêng không nhận ra lỗi bi (recall 0); phần nhận ra được là nhờ P3. Các nhóm đối chứng v6 + P3 với ResNet18 và EfficientNet-B0 cao hơn v8 (.809, .832), P3 riêng với nền gộp (B) đạt .871. Số chính vẫn là .730 vì đã chốt trước khi chấm. Bảng đầy đủ: `hust/p3_hust_ket_qua.md`.

## Các thư mục

| Thư mục | Nội dung |
|---|---|
| `khoa/` | File khóa: `selection_v8.json` (SHA256 của 15 `best.pt`), `selection_v9.json`, `bien_the_v8.json`, `noise_split.json`, `HUST_DA_CHAM.lock` |
| `cnn_v8/` | 15 lần chạy (3 mô hình × 5 vòng). Mỗi thư mục: `config.json`, `history.csv`, `phien.json` (phiên Kaggle), `preds_test_p2.csv.gz` (xác suất 4 lớp của từng cửa sổ test, nguồn của mọi số trong miền), `metrics_test_p2.json` (số chính), `metrics_test_p2v.json` (test với nhiễu của val, chỉ tham chiếu), `metrics_test_p2_quytaccu.json` (chọn epoch theo quy tắc cũ, chỉ tham chiếu) |
| `trong_mien/` | Tổng hợp v8, accuracy bản ghi, kết quả ghép P3 |
| `bang_chung/` | Khoảng tin cậy của v8 + P3 trong miền, mốc so sánh đơn giản, độ nhạy theo số cửa sổ và độ nhạy cảm biến ([README](bang_chung/README.md)) |
| `seed/` | v8 + P3 trong miền với 3 seed 2026, 2027, 2028 ([README](seed/README.md)) |
| `mo_hinh_lon/` | ResNet50, EfficientNet-B3, ConvNeXt-Small so với 3 mạng nhỏ ([README](mo_hinh_lon/README.md)) |
| `hust/` | Đăng ký trước, kết quả, khoảng tin cậy, khóa HUST và `preds_hust_p2_*.csv.gz` (xác suất từng cửa sổ của 3 CNN v8) |
| `sdust/` | Chấm hệ đã khóa trên máy lạ thứ hai SDUST, 31/12 ([README](sdust/README.md)) |
| `bao_ve/` | `so_bao_ve.md`: precision/recall/F1 từng lớp, ma trận nhầm lẫn, độ trễ CPU; các file `.csv` là bảng số tương ứng |
| `sau_hust/` | Thí nghiệm sau HUST (23/12): luật và kết quả giảm phiếu P3 khi nhiễu gần −10 dB (`quy_tac_giam_p3.json`, `giam_p3_chon.json`, `giam_p3_test.json`). Thư mục con `tau_adabn/`: file gốc của τ = 0,5 và AdaBN (luật khóa, đăng ký trước, khóa lần chấm, kết quả HUST, chọn τ, τ trong miền, AdaBN) |
| `lich_su/` | Số gốc của v4.1, v4.2, v5, v6, v7, v9, ablation và các thí nghiệm phụ ([README](lich_su/README.md)) |
| `demo/` | Manifest gói demo, danh sách mẫu, kết quả tự kiểm tra (462 lượt so, trùng 100% với kết quả đã khóa) |

Không kèm trọng số (`best.pt`: 15 file, 0,87 GB; file ConvNeXt 112 MB vượt giới hạn 100 MB của GitHub), cache đặc trưng P3 (`.npz`), gói `demo_models/`, kho nhiễu và mẫu tín hiệu. Vì vậy chỉ clone repo thì chưa chạy được demo; cách tạo gói xem `src/demo/README.md`.

Giải thích và giới hạn: [docs/TONG_KET_DU_AN.md](../docs/TONG_KET_DU_AN.md). Mọi phiên bản: [docs/BAO_CAO_KET_QUA.md](../docs/BAO_CAO_KET_QUA.md).
