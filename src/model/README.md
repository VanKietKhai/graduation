# src/model – mô hình, huấn luyện, đánh giá

Thư mục này cần `../pipeline/` nằm cùng cấp (hoặc biến môi trường `AIP491_PIPELINE` trỏ tới thư mục pipeline).
Các file nằm **cùng một thư mục** vì chúng import lẫn nhau theo tên (`import engine`, `import p3_pilot` ...);
dời vào thư mục con sẽ làm hỏng lệnh chạy trong các hướng dẫn. Bảng dưới đây chia file theo **vai trò**.

Hướng dẫn chạy từng bước: [`docs/huong_dan/`](../../docs/huong_dan/). Lịch sử phiên bản: [`docs/LICH_SU_PHIEN_BAN.md`](../../docs/LICH_SU_PHIEN_BAN.md).

## Lệnh train hệ cuối (CNN v8)

```bash
python train.py --store <store_v41> --out result --backbone resnet18 --round 0 \
    --hybrid on --recipe v8 --noise-split noise_split.json --seed 2026
```

`--backbone` là `resnet18`, `efficientnet_b0` hoặc `convnext_tiny`; `--round` từ 0 đến 4 (vòng r: test = fold r, val = fold r+1). Nhánh P3 và chấm HUST xem [`HUONG_DAN_V8.md`](../../docs/huong_dan/HUONG_DAN_V8.md) và [`HUONG_DAN_HUST.md`](../../docs/huong_dan/HUONG_DAN_HUST.md). Thuật ngữ: [`docs/THUAT_NGU.md`](../../docs/THUAT_NGU.md).

Lộ trình v10 (CNN chủ đạo, P3 xác minh; chưa train) nằm riêng ở [`src/v10/`](../v10/README.md) và chỉ import các file dưới đây, không sửa chúng.

## 1. Lõi mô hình

| File | Việc |
|---|---|
| `cbam.py` | Khối CBAM (kênh + không gian) có cổng γ khởi tạo 0 |
| `models.py` | `build_model(...)`: ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny (+ResNet50), CBAM ở 2 tầng sâu nhất, nhánh hybrid 53 đặc trưng vật lý |
| `mo_hinh_lon.py` | 2 mạng lớn hơn để so sánh: EfficientNet-B3, ConvNeXt-Small (ResNet50 có sẵn trong `models.py`). Ở file riêng vì SHA của `models.py` đã khóa trong `quy_tac_sdust.json` |
| `dac_trung_torch.py` | 53 đặc trưng vật lý (biên độ, đường bao) tính bằng torch cho nhánh hybrid |
| `hinh_hoc_vong_bi.py` | Hình học vòng bi và tần số lỗi BPFO/BPFI/BSF/FTF cho từng bộ dữ liệu (kể cả HUST) |
| `engine.py` | Phần dùng chung: tìm pipeline, dự đoán, macro-F1, bảng rpm, SHA của code |

## 2. Huấn luyện và chấm test (4 bộ trong miền)

| File | Việc |
|---|---|
| `train.py` | Train 1 mô hình × 1 vòng (`--recipe v5…v9`), tự chấm fold test |
| `evaluate.py` | Chấm lại fold test từ `best.pt` (giao thức 1 env, giao thức 2 Noise15, bảng phụ valpool) |
| `kaggle_run.ipynb` | Notebook Kaggle: sửa ô tham số (BACKBONE, ROUNDS, EXTRA) rồi Run All |
| `kaggle_v8_seed.ipynb` | Notebook Kaggle train lại v8 với seed 2027 và 2028 để đo dao động do seed (chỉ sửa dòng PHIEN) |
| `ghep_seed.py` | Ghép 30 lần train seed 2027, 2028 với P3 đã khóa, so 3 seed. Chỉ trong miền, không chấm HUST hay SDUST |
| `quy_tac_mo_hinh_lon.json` | Luật so sánh 3 CNN lớn hơn, khóa trước khi train |
| `kaggle_v8_lon.ipynb` | Notebook Kaggle train ResNet50, EfficientNet-B3, ConvNeXt-Small theo công thức v8 (chỉ sửa dòng PHIEN) |
| `ghep_mo_hinh_lon.py` | Ghép 3 CNN lớn với P3 đã khóa, so từng cặp với bản nhỏ theo luật trên |
| `luu_tru/chay_dot_A.bat`, `luu_tru/cham_nhieu_trang.bat` | Lưu trữ: lệnh chạy hàng loạt v4.1 trên Windows. Hệ cuối không dùng; muốn chạy lại thì chép ra cạnh `train.py` |

## 3. Chọn phiên bản và khóa kết quả (quy tắc chốt trước)

| File | Việc |
|---|---|
| `summarize.py` | Gộp 15 lần chạy, áp quy tắc nhận/loại từng phiên bản, ghi `selection_*.json` một lần (`--v42` … `--v8`, `--v9b-bien-the`, `--v9`, `--v9 --dung-som`) |

## 4. Chỉ số và phân tích (chỉ đọc, không đổi mô hình)

| File | Việc |
|---|---|
| `chi_so_ban_ghi.py` | **Chỉ số chính mốc 75%**: accuracy theo bản ghi 22 cửa sổ (~2 s), trung bình đều 4 bộ, sạch..0 dB |
| `chi_so_phu.py`, `chi_so_cong_bang.py` | Chỉ số phụ: trung bình đều bộ, vote10 |
| `phan_tich_theo_bo.py` | Bảng theo bộ dữ liệu, ma trận nhầm |
| `baseline_dac_trung.py` | Mốc so sánh đơn giản (MLP/kNN trên đặc trưng) |
| `known_split.py` | Chia "cấp 1" (vòng bi đã biết, bản ghi mới) |
| `check_zero_power.py` | Kiểm tra cửa sổ/đoạn nhiễu im lặng |
| `ablation_tf.py` | Tổng hợp ablation wavelet của CWT (mexh / cmor so với morl, sau HUST, chỉ báo cáo): bootstrap ghép cặp theo vòng bi → `result\ablation_tf\ablation_tf.md` |
| `trich_so_bao_ve.py` | Gom số bổ sung cho bảo vệ (chỉ đọc `result\`): per-class P/R/F1, weighted-F1, ma trận nhầm (cửa sổ, bản ghi, v8+P3, HUST), số cửa sổ từng vòng, gamma CBAM, độ trễ CPU → `result\so_bao_ve\so_bao_ve.md` |

## 5. Nhánh P3 (phổ đường bao theo bậc lỗi, bổ trợ cho CNN)

| File | Việc |
|---|---|
| `p3_dac_trung.py` | 57 đặc trưng phổ đường bao chuẩn hóa theo bậc lỗi + luật vật lý |
| `p3_pilot.py` | Pilot P3 + gộp 1:1 với CNN (giao thức 1), chốt biến thể trên val |
| `p3_khoa_ci.py` | Khóa SHA kết quả P3 + khoảng tin cậy bootstrap theo vòng bi |
| `p3_giao_thuc2.py` | P3 trên giao thức 2 (Noise15), gộp với v6/v8 – chỉ báo cáo |

## 6. Phiên bản v9 (đã thử, không được nhận – giữ để báo cáo)

| File | Việc |
|---|---|
| `hieu_chinh_khoe.py` | v9a: hiệu chỉnh theo nền máy khỏe trên v8 đã khóa (`--chon` / `--cham` / `--quyet-dinh`) |
| (trong `train.py`, `pipeline/dataset.py`) | v9b: kéo giãn về 900 v/ph trước CWT (`--recipe v9 --bang-tan full|cat`) |

## 7. HUST – máy ngoài, chấm đúng 1 lần

| File | Việc |
|---|---|
| `p3_hust.py` | H1 `--chuan-bi`: P3 trên HUST + chốt trước (không tính chỉ số). H3 `--cham`: gộp CNN + P3, báo cáo + bootstrap, 1 lần |
| `score_hust.py` | H2: chấm CNN trên HUST đúng 1 lần (ghi `HUST_DA_CHAM.lock`) |

| `ghep_ensemble.py` | Hướng B (phân tích phụ): ghép 3 CNN v8 + P3, trọng số cố định chốt trước; trong miền + HUST **sau khi chấm** (đọc file đã lưu, không chấm lại) |
| `gop_theo_nhieu.py` | Thí nghiệm bổ sung A + B: giảm phiếu P3 khi bản ghi bị nhiễu mạnh. Mỗi vòng chọn trọng số trên val của mình, khóa, rồi chấm test một lần. Không đổi hệ cuối |

Thứ tự: `summarize.py --v9 --dung-som` → `p3_hust.py --chuan-bi` → `score_hust.py ...` (lệnh do H1 in ra) → `p3_hust.py --cham`.
Chi tiết: [`docs/huong_dan/HUONG_DAN_HUST.md`](../../docs/huong_dan/HUONG_DAN_HUST.md).

## 7b. SDUST – máy mới thứ hai, luật khóa trước, đã chấm một lần (31/12)

| File | Việc |
|---|---|
| `quy_tac_sdust.json` | Luật khóa trước: SHA256 của code, dữ liệu, 15 trọng số; hình học vòng bi; giả thuyết H1, H2 |
| `cham_sdust.py` | `--kiem` kiểm tra, không in điểm; `--cham` chấm một lần hệ đã khóa, báo cáo + bootstrap |
| `../pipeline/tao_kho_sdust.py` | Tạo kho cửa sổ SDUST từ file .mat gốc |

Hướng dẫn: [`HUONG_DAN_SDUST.md`](../../docs/huong_dan/HUONG_DAN_SDUST.md).

## 8. Kiểm thử

| File | Việc |
|---|---|
| `selftest_model.py` | 285 kiểm tra trên CPU với kho giả lập (gồm luồng HUST H1 → score_hust → H3). Chạy: `python selftest_model.py` |

## 9. Thí nghiệm cải tiến sau HUST (`tn_*.py`, kết quả ghi vào `result_tn/`)

Chỉ báo cáo, không đổi hệ cuối (HUST .730 vẫn là số chính). Chọn mọi thứ trên HUST 6204/6205; 6206–6208 chỉ chấm một lần ở cuối.
Hệ cuối (v8 + P3) không cần các file này; chúng chỉ để chạy lại và đối chiếu thí nghiệm sau HUST. Các file này giữ nguyên từng byte như bản trên laptop vì SHA của `tn_quy_tac.py` và file chấm đã ghi trong đăng ký trước (`.gitattributes`: `src/model/tn_*.py -text`). Không định dạng lại.

| File | Việc |
|---|---|
| `tn_chung.py` | Hàm dùng chung cho GD1–GD7; chỉ đọc kết quả cũ, ghi vào `result_tn/` |
| `tn_quy_tac.py` | GD0: khóa quyết định và luật chọn trước khi đo điểm dev nào |
| `tn_dev_hust.py` | GD1: cache dev 6204/6205 và fold val trong miền (không đọc 6206–6208) |
| `tn_dung_cache.py` | Thay cache dev bằng bản tính hai lần để đối chiếu |
| `tn_danh_gia.py` | Ngữ cảnh đo, điểm và luật chọn, dùng chung cho GD2, GD3, GD5, GD7 |
| `tn_gop.py` | GD2: thử cách gộp CNN + P3 (G0/G1/G2) |
| `tn_hai_tang.py` | GD3: P3 hai tầng và độ nhạy rpm |
| `tn_adabn.py` | GD4: AdaBN và thích nghi thống kê đặc trưng (không đọc nhãn) |
| `tn_ball.py` | GD5: hiệu chỉnh logit theo tỷ lệ lớp (τ), chọn τ = 0,5 |
| `tn_cham_cuoi.py` | GD7: chấm 6206–6208 đúng một lần. **Đã chấm xong, không chạy lại** |
| `tn_tau_trong_mien.py` | Đo τ = 0,5 trên fold test trong miền (giao thức 2), chỉ báo cáo |
| `tn_kiem_demo_tau.py` | Kiểm tra demo (τ = 0,5) cho cùng quyết định với lần chấm GD7 trên mẫu HUST có sẵn |
| `tn_giam_p3.py` | Giảm phiếu P3 khi bộ dò báo nhiễu gần −10 dB: khóa luật, chọn trên fold val + 6204/6205, chấm fold test trong miền; `--xuat` ghi `bo_do_nhieu.npz` cho demo. Kết quả: `ket_qua/sau_hust/` |

Các file tìm `result/`, `result_tn/` và `demo/` ngay cạnh mình (bố cục thư mục `code` trên laptop). Trong repo, demo nằm ở `src/demo`, nên chạy `tn_kiem_demo_tau.py` từ thư mục `code` của laptop.

## Kết quả mỗi lần chạy (`result/<backbone>_cbam1_pre1_bal0_hyb1_<phiên bản>_r<vòng>/`)

`config.json` (tham số, SHA manifest/code/bản chia nhiễu) · `history.csv` · `best.pt` · `preds_test*.csv.gz` · `metrics_test*.json`
(`_p2` = giao thức 2, Noise15). Thư mục `result/` và `*.pt` không đưa lên git.
