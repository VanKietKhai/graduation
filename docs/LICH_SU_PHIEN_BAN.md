# Lịch sử phiên bản code

Mỗi phiên bản có: kế hoạch (chốt trước khi chạy), file thay đổi, hướng dẫn chạy và kết quả. Số liệu chi tiết: [BAO_CAO_KET_QUA.md](BAO_CAO_KET_QUA.md).
Chỉ số: **Chỉ số 1** = macro-F1 cửa sổ, TB 6 SNR; **bản ghi** = accuracy bản ghi 22 cửa sổ, đều 4 bộ, sạch..0 dB (TB 3 mô hình).

| Phiên bản | Nội dung | File chính | Hướng dẫn | Kết quả |
|---|---|---|---|---|
| v4.1 | CWT + CNN, 3 backbone, chia theo vòng bi 5 vòng | `model/train.py`, `models.py`, `cbam.py`, `pipeline/*` | `HUONG_DAN_CHAY.md` | Chỉ số 1 ≈ .38 |
| v4.2 | Hybrid: CWT + 53 đặc trưng vật lý | `dac_trung_torch.py`, `models.py` | `HUONG_DAN_V42.md` | ≈ .42 |
| v5 | Nhiễu màu khi train, sampler mới | `pipeline/noise.py`, `dataset.py`, `train.py` | `HUONG_DAN_V5.md` | .536 – nhận |
| v6 | v5 + tắt cân bằng lớp + EMA | `train.py`, `summarize.py` | `HUONG_DAN_V6.md` | .559 – nhận |
| v7 | + 14 đặc trưng bậc lỗi | `hinh_hoc_vong_bi.py` | `HUONG_DAN_V7.md` | .566 < .569 – **không nhận** |
| P3 | Nhánh phổ đường bao theo bậc lỗi, gộp 1:1 với CNN | `p3_*.py` | `HUONG_DAN_P3.md` | bản ghi v6+P3 .778 (v6 .713) |
| v8 | Nhiễu đa dạng + nhiễu thật trong train; giữ trọn Noise15 cho test (giao thức 2) | `pipeline/chia_nhieu.py`, `noise.py`, `train.py` | `HUONG_DAN_V8.md` | Chỉ số 1 .593, bản ghi .720 – **nhận** (v8+P3 .778) |
| v9a | Hiệu chỉnh theo nền máy khỏe trên v8 | `hieu_chinh_khoe.py` | `HUONG_DAN_V9.md` (phần A) | Chỉ số 1 .570, bản ghi .708 – **không nhận** |
| v9b | Kéo giãn về 900 v/ph trước CWT | `train.py`, `pipeline/dataset.py` | `HUONG_DAN_V9.md` (phần B) | ResNet18 .560 (v8 .603) – **dừng sớm** |
| HUST | Hệ hiện tại chấm máy ngoài 1 lần: v8 + P3, đối chứng v6 và v9b | `p3_hust.py`, `score_hust.py`, `summarize.py --dung-som` | `HUONG_DAN_HUST.md` | **Đã chấm 18/12**: v8+P3 bản ghi .730 [.60, .85]; CNN riêng .483; ball CNN = 0 |
| B (phụ) | Ghép 3 CNN v8 + P3, trọng số cố định | `ghep_ensemble.py` | `HUONG_DAN_HUST.md` (mục Hướng B) | Trong miền .782 (+.003 so với ghép riêng), HUST .728 (≈ 0) – không đổi hệ cuối |
| Demo | Giao diện Gradio dùng đúng hệ cuối v8 + P3: mẫu có sẵn (chống rò rỉ theo vòng), tải tệp từ giàn khác, thanh nhiễu; Windows + Mac | `src/demo/*` | `src/demo/README.md` | Không đổi kết quả; tự kiểm tra khớp kết quả đã khóa khi đóng gói |
| Demo UI 2 | Dashboard tối / sáng (header, thanh bên, lưới thẻ), skeleton khi chạy, hiệu ứng nút; dạng sóng 1D, dải 22 cửa sổ + bỏ phiếu đa số (chỉ hiển thị), Grad-CAM nhánh ảnh CWT | `src/demo/giao_dien/*`, `giai_thich.py`, `app.py` | `src/demo/README.md` (mục Giao diện) | `suy_luan.py` không đổi nên kết quả vẫn khớp; selftest demo thêm 14 kiểm tra |

| A + B (sau HUST) | Giảm phiếu P3 khi bản ghi bị nhiễu mạnh | `gop_theo_nhieu.py` | `HUONG_DAN_AB.md` | Báo nhầm 22,9% trên val (cho phép 10%) – **dừng, không mở test**; không đổi hệ cuối |
| Cải tiến sau HUST (τ) | GD0–GD7 trên dev 6204/6205; hiệu chỉnh logit CNN τ = 0,5 theo tỷ lệ lớp lúc train, chấm 6206–6208 một lần | `model/tn_*.py` | `src/model/README.md` mục 9 | HUST .730 → .827 (sau HUST, chỉ báo cáo; .730 vẫn là số chính). Trong miền test sạch..0 dB: R18 .775 / EFF .780 / CNX .789 (gần như không đổi). AdaBN không giúp |
| Demo τ | Demo dùng CNN đã hiệu chỉnh τ = 0,5 rồi vẫn gộp 1:1 với P3; tỷ lệ lớp lấy từ `demo_models/ty_le_lop.json` (kiểm SHA với `best.pt`) | `demo/suy_luan.py`, `xuat_mo_hinh_demo.py` (`--chi-ty-le-lop`), `giao_dien/the_html.py` | `src/demo/README.md` | `--kiem-tra` chạy với τ = 0 nên vẫn so được với kết quả đã khóa |
| ConvNeXt FP32 + giảm phiếu P3 (sau HUST) | ConvNeXt suy luận FP32 (`engine.fp16_duoc`); giảm phiếu P3 khi bộ dò báo nhiễu gần −10 dB, có trong demo (tắt được) | `model/engine.py`, `score_hust.py`, `tn_giam_p3.py`, `demo/suy_luan.py`, `giao_dien/*` | `src/demo/README.md` (mục Giảm phiếu P3) | Fold test trong miền có τ: −5 dB .716 → .733, −10 dB .566 → .582, sạch..0 dB .781 → .786; chưa đo trên HUST 6206–6208 |
| SDUST (máy mới) | Chấm hệ đã khóa v8 + P3 trên máy thứ hai chưa từng dùng, luật khóa trước. Lần `--kiem` đầu trên máy thật dừng nhầm vì code so chuỗi SHA với danh sách một phần tử; đã sửa 1 dòng so SHA của `noise_split.json` trước khi chấm, luật giữ nguyên | `cham_sdust.py`, `quy_tac_sdust.json`, `pipeline/tao_kho_sdust.py` | `HUONG_DAN_SDUST.md` | Đã chấm một lần: CNN + P3 .733, CNN .414, P3 .833, có τ .813; H1 và H2 đạt; hệ ghép kém P3 riêng .100 ([ket_qua/sdust](../ket_qua/sdust/README.md)) |
| Seed 2027, 2028 | Train lại v8, chỉ đổi seed, để đo dao động | `kaggle_v8_seed.ipynb`, `ghep_seed.py` | Ghi trong notebook | Đã train 30/30. Chỉ số 1 trung bình 3 CNN: .593 (2026), .576 (2027), .574 (2028). v8 + P3: .778, .774, .773, trung bình .775 – **số chính giữ nguyên** (`ket_qua/seed/`) |
| Mô hình lớn hơn | ResNet50, EfficientNet-B3, ConvNeXt-Small theo công thức v8, so từng cặp với bản nhỏ cùng họ | `mo_hinh_lon.py`, `quy_tac_mo_hinh_lon.json`, `kaggle_v8_lon.ipynb`, `ghep_mo_hinh_lon.py` | Ghi trong notebook | 15/15 lần train. CNN + P3 trung bình .776 so với .778 của bản nhỏ – **chưa chứng minh được tốt hơn**, giữ 3 mạng nhỏ (`ket_qua/mo_hinh_lon/`) |
| v10 (CNN chủ đạo, P3 xác minh) | Cân bộ PU 45 %, loss bù lớp, đổi phổ 1D; ảnh 3 kênh; MixStyle; ghép có cổng với P3 đã khóa. Chọn bằng val và HUST 6204/6205, khóa cứng 6206–6208 | `src/v10/*` | `src/v10/README.md` | **Chưa train.** Mới có code và smoke-test trên CPU |
| Kiểm thử + registry | `tests/` (pytest bộ nhanh + bọc selftest), CI GitHub Actions, `docs/EXPERIMENT_REGISTRY.csv` điền từ báo cáo | `tests/*`, `.github/workflows/tests.yml` | `tests/README.md` | Không đổi kết quả |

Hệ cuối dùng để chấm HUST: **v8 (CNN chính) + P3 (bổ trợ)**.

## Nhật ký commit (nhánh `aip491-code-v9`)

| Ngày | Commit | Nội dung |
|---|---|---|
| 17/12 | `d43c3e9` | Đưa toàn bộ code v9 lên (pipeline, model, data_audit, data_split, hướng dẫn) |
| 17/12 | `96eda0b` | Selftest: nới sai số so khớp khi chạy GPU (AMP fp16) |
| 17/12 | `cdcab5e` | Báo cáo kết quả v4.1 → v8 |
| 18/12 | `930ef76` | Chấm HUST: `p3_hust.py`, `summarize.py --v9 --dung-som`, selftest 257 kiểm tra, `HUONG_DAN_HUST.md` |
| 18/12 | `ffa964d` | Sắp xếp tài liệu: README theo vai trò file, lịch sử phiên bản |
| 18/12 | `af9d745` | Báo cáo: thêm v9 và kết quả HUST |
| 18/12 | `f54653b` | Hướng B: `ghep_ensemble.py` (ensemble 3 CNN + P3, chỉ báo cáo), selftest thêm 3 kiểm tra |
| 18/12 | `45d8688` | Báo cáo mục 10: kết quả hướng B |
| 18/12 | `9b7f202` | Báo cáo mục 11: bảng train/val/test hệ cuối |
| 18/12 | `96f7bb3` | Demo Gradio: `xuat_mo_hinh_demo.py`, `suy_luan.py`, `app.py`, `selftest_demo.py`, chạy được trên Windows và Mac |
| 18/12 | `3a37c5f` | Tài liệu: trỏ tới demo trong README và lịch sử phiên bản |
| 18/12 | `22d14c2` | Demo: `giai_thich.py` (Grad-CAM nhánh ảnh CWT) |
| 18/12 | `62362dc` | Demo: giao diện dashboard mới (`giao_dien/`), `app.py` chỉ còn phần khởi động |
| 18/12 | `9c1bb71` | Demo: selftest thêm 14 kiểm tra cho Grad-CAM và giao diện mới |
| 18/12 | `18d9663` | Tài liệu: hướng dẫn giao diện demo mới |
| 20/12 | `844588c`, `6ee9323` | Hướng dẫn tổng `docs/HUONG_DAN_TONG.md`; README trỏ tới; demo README thêm cách đặt `AIP491_PIPELINE` và chạy `python app.py` |
| 22/12 | `ad64260` | `trich_so_bao_ve.py`: gom số còn thiếu cho bảo vệ (chỉ đọc kết quả đã khóa) |
| 22/12 | `0901179` | `docs/EXPERIMENT_REGISTRY.csv`: 64 dòng, mỗi nhóm run một dòng, kèm nguồn số |
| 22/12 | `8371a07` | `tests/` (pytest: 25 kiểm tra nhanh + bọc 3 selftest) và CI GitHub Actions |
| 22/12 | `7519a36` | Ablation biểu diễn: `make_tf`, `--bieu-dien`, `ablation_tf.py`, selftest |
| 22/12 | `e06966e` | Thêm một biến thể ablation ngoài CWT (đã gỡ 23/12) |
| 22/12 | `2f8737b` | Tài liệu: `HUONG_DAN_ABLATION_TF.md`, README (tests, registry, sửa câu "chia theo file" thành "theo vòng bi"), lịch sử phiên bản |
| 22/12 | `7bd54e8` | selftest_model: ngưỡng tái lập evaluate theo thiết bị (CPU 1e-4, GPU AMP 2e-2) |
| 22/12 | `190dae3` | Sửa 9 chỗ mâu thuẫn giữa tài liệu và code (BAO_CAO, README, pipeline README, configs/base.yaml, LITERATURE_MATRIX) |
| 22/12 | `a585282`, `90bcbc5`, `ea926f1`, `9479b00`, `7166df4` | Dọn code: rút gọn docstring và comment trong 49 file `.py` (pipeline, model, demo, data_audit, data_split, tests). Không đổi logic (AST trùng bản trước); giữ nguyên `p3_dac_trung.py`, `p3_pilot.py` (khóa SHA trong P3_KHOA.json) và mã 7 hàm nhiễu cũ trong `noise.py` (selftest kiểm SHA) |
| 22/12 | `088ee31` | ablation_tf.py: tiêu đề ghi đúng backbone (--backbone) |
| 23/12 | `6a4f7a4` | Kết quả ablation biểu diễn: BAO_CAO mục 12, registry, LITERATURE_MATRIX |
| 23/12 | `b2f3315` | Thu hẹp phạm vi về CWT-CNN: gỡ các biến thể ablation không dùng CWT khỏi code, kiểm thử, registry và báo cáo; còn morl / mexh / cmor. Hệ cuối không đổi |
| 23/12 | `77200cb` | `ket_qua/`: kết quả chính của hệ cuối dùng trong demo (số liệu, cấu hình, file khóa; không kèm trọng số) |
| 23/12 | `e24774b` | `docs/TONG_KET_DU_AN.md`: bản đọc chính (hệ cuối, so với CNN v8 và v6 + P3, giới hạn); BAO_CAO thành phụ lục; ghi chú HUST tháng 11 |
| 23/12 | `704d538` | Thí nghiệm bổ sung A + B: `gop_theo_nhieu.py` (giảm phiếu P3 khi nhiễu mạnh), selftest thêm 16 kiểm tra; chưa có kết quả |
| 23/12 | `634e0a1` | Kết quả A + B: dừng ở val, giữ ghép 1:1; BAO_CAO mục 13, TONG_KET mục 7 và 8 |
| 23/12 | `ac86c49`, `7f4f651` | Demo: CNN hiệu chỉnh τ = 0,5 (`ty_le_lop.json`, `--chi-ty-le-lop`), giao diện và README ghi rõ τ |
| 23/12 | `545475f`, `9338fad` | 12 file `tn_*` (GD0–GD7) giữ nguyên byte; model README mục 9, lịch sử phiên bản |
| 24/12 | `2a34990` | `ket_qua/sau_hust/tau_adabn/`: file gốc của τ = 0,5 trên HUST và AdaBN (chép nguyên byte); tài liệu trỏ tới nguồn |
| 24/12 | `2123a81` | `ket_qua/lich_su/`: số gốc v4.1, v4.2, v5, v6, v9, thí nghiệm phụ; BAO_CAO mục 14 (hai lần thử CNN sau HUST, không đạt) |
| 24/12 | `f0ee34c` | `ket_qua/lich_su/chay/`: số gốc ablation v5 (45 lần chạy), v7 (15), chỉ train CWRU (3) |
| 27/12 | `e0efef2`, `91c3ba4` | Bỏ link riêng tư trong hướng dẫn; thêm `docs/THUAT_NGU.md` (giải thích mọi tên gọi, ký hiệu) và trỏ tới từ README, TONG_KET, BAO_CAO |
| 27/12 | `1d070e0`, `d375609` | Sửa lệch nhỏ (.781, hai số .778, đường dẫn kết quả, registry); bổ sung giới hạn (CBAM, seed, lỗi bi, vòng 2, KTC chứa .75) |
| 27/12 | `f755f2f` | Dọn: file .bat cũ vào `src/model/luu_tru/`, tài liệu tuần 1 và `configs/base.yaml` vào `docs/luu_tru/`; bỏ import và biến không dùng (không đổi hành vi); requirements bỏ scikit-learn, seaborn, PyYAML |
