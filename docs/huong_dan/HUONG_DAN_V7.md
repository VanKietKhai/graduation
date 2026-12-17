# Hướng dẫn chạy v7 (13/12/2026)

v7 = v6 giữ nguyên, cộng thêm **14 đặc trưng tần số lỗi** tính từ hình học vòng bi. Bật bằng `--recipe v7` (kế hoạch: https://claude.ai/artifact/CYivvBvzUAwE6etWTqnEvh).

Cách tính, cho mỗi cửa sổ (cùng một hàm cho train / val / test / HUST):

1. **Chọn dải cộng hưởng.** Lọc tín hiệu qua 7 dải 1 octave từ 500 đến 5.800 Hz. Lấy đường bao của từng dải, rồi chọn dải có kurtosis đường bao lớn nhất. Bước này không dùng nhãn.
2. **Phổ bao.** Tính phổ bao của dải đó (zero-pad 8192 điểm) và đổi trục tần số sang bậc trục.
3. **Đo đỉnh.** Lấy độ cao đỉnh so với nền tại các bậc sau:
   - 1, 2, 3 × BPFO;
   - 1, 2, 3 × BPFI;
   - 1, 2 × (2 BSF);
   - FTF;
   - dải biên BPFI ± 1 bậc trục.
4. **Đặc trưng bổ sung:** 2 tỉ số trội (BPFO/BPFI, BSF/BPFO), chỉ số dải được chọn và kurtosis của dải đó.

Nhánh đặc trưng tăng từ 53 lên **67**. Mọi thứ khác y như v6:

- dữ liệu, nhiễu màu, sampler, SpecAugment;
- tắt cân bằng lớp;
- EMA và quy tắc chọn checkpoint theo log-loss, `best_f1.pt` đối chứng;
- seed 2026, fold, test.

Không có `--recipe v7` thì code chạy y như cũ (v4.2, v5, v6). Mô hình v6 đã khóa nạp và cho kết quả y hệt như trước (đã kiểm tra trong selftest).

## Bảng hình học vòng bi (`hinh_hoc_vong_bi.py`)

| Bộ | n bi | d | D | BPFO / BPFI / BSF / FTF (bậc) | Nguồn |
|---|---|---|---|---|---|
| CWRU (đầu dẫn động 6205) | 9 | 0,3126 in | 1,537 in | 3,585 / 5,415 / 2,357 / 0,398 | tài liệu CWRU |
| MFPT | 8 | 0,235 in | 1,245 in | 3,245 / 4,755 / 2,555 / 0,406 | tài liệu MFPT |
| PU 6203 | 8 | 6,75 mm | 28,55 mm | 3,054 / 4,946 / 1,997 / 0,382 | tài liệu Paderborn |
| Ottawa 6203 | 8 | 6,77 mm | 28,50 mm | 3,050 / 4,950 / 1,986 / 0,381 | Sehri và cộng sự 2023, Bảng 2 |
| HUST 6204 | 8 | 7,6 mm | ≈33,5 mm | 3,093 / 4,907 / 2,091 / 0,387 | bài báo HUST, Bảng 1 (*) |
| HUST 6205 | 9 | 7,8 mm | ≈38,5 mm | 3,588 / 5,412 / 2,367 / 0,399 | (*) |
| HUST 6206 | 9 | 9,0 mm | ≈46 mm | 3,620 / 5,380 / 2,458 / 0,402 | (*) |
| HUST 6207 | 9 | 11,0 mm | ≈53,5 mm | 3,575 / 5,425 / 2,329 / 0,397 | (*) |
| HUST 6208 | 9 | 12,0 mm | ≈60 mm | 3,600 / 5,400 / 2,400 / 0,400 | (*) |

(*) Bài báo HUST (Thuan & Hong 2023) chỉ cho đường kính trong, đường kính ngoài, đường kính bi và số bi, **không** cho đường kính vòng chia D. Vì vậy D được lấy xấp xỉ bằng (trong + ngoài)/2, là cách xấp xỉ thường dùng cho vòng bi cầu rãnh sâu. Điểm này sẽ ghi vào báo cáo.

Góc tiếp xúc α lấy bằng 0 cho mọi bộ. Dòng dữ liệu nào chưa có hình học thì code **dừng**, không tự điền giá trị đoán. Giàn 608 chưa có hình học, phải bổ sung trước khi chấm.

## File thay đổi (11 file, tất cả trong `code\`)

| File | Thay đổi |
|---|---|
| hinh_hoc_vong_bi.py (**mới**) | bảng hình học, công thức BPFO/BPFI/BSF/FTF, ánh xạ dòng dữ liệu sang hình học |
| dac_trung_torch.py | thêm `FaultOrderFeatures` (14 đặc trưng, chạy GPU), `PhysFeaturesV7` (53+14) và bản numpy đối chiếu; 53 đặc trưng cũ không đổi |
| models.py | `build_model(..., fault=True)` có nhánh đặc trưng 67 |
| engine.py | `rpm_table(fault=True)` trả bảng [N,5] = rpm + 4 bậc lỗi, dừng nếu thiếu hình học; `scale_rpm` chỉ nhân hệ số co giãn vào cột rpm |
| train.py | `--recipe v7` (= v6 + đặc trưng lỗi), hậu tố `_v7`, bắt buộc `--hybrid on` |
| evaluate.py | tự chọn bảng rpm đúng loại mô hình |
| score_hust.py | đọc `selection_v7.json` trước; từ chối nếu có run `_v7` mà chưa khóa; chấm được v6 và v7 trong cùng một lệnh |
| summarize.py | thêm `--v7` → `selection_v7.json` (cần `selection_v6.json`); bảng phụ: tỉ lệ inner→outer, recall ball ở −10 dB |
| chi_so_cong_bang.py | tự thêm nhóm v7 nếu đã có |
| selftest_model.py | thêm 29 kiểm tra v7 |
| kaggle_run.ipynb | chỉ sửa chú thích EXTRA cho v7 |

Thư mục `pipeline1\` **không đổi**. Bản code trước v7 được sao lưu ở `aip491_v4/backup_truoc_v7/`.

## Các phiên

| Phiên | Ở đâu | Việc |
|---|---|---|
| L0_CAPNHAT_V7 | máy bạn | Bước 1: chép 11 file đè lên `code\` (`hinh_hoc_vong_bi.py` là file mới). Bước 2: chạy `set AIP491_PIPELINE=...\pipeline1` rồi `python selftest_model.py`, kết quả phải là **SELFTEST MODEL PASS (152 kiem tra)**. Bước 3: tạo phiên bản mới cho dataset code trên **cả 2** tài khoản Kaggle. |
| K14_V7_R18 | Kaggle tài khoản 1 | `PHIEN = "K14_V7_R18"`, `BACKBONE = "resnet18"`, `ROUNDS = [0,1,2,3,4]`, `EXTRA = "--hybrid on --recipe v7 --seed 2026"` (khoảng 2,5 giờ) |
| K14_V7_EFF | Kaggle tài khoản 2 | `PHIEN = "K14_V7_EFF"`, `BACKBONE = "efficientnet_b0"`, cùng EXTRA (khoảng 4 giờ) |
| K14_V7_CNX | Kaggle tài khoản 1 (sau R18) | `PHIEN = "K14_V7_CNX"`, `BACKBONE = "convnext_tiny"`, cùng EXTRA (khoảng 5 giờ) |
| L6_CHON_V7 | máy bạn | Giải nén 3 zip **thẳng vào `code\result\`**, sao cho có dạng `result\<tên run>\config.json`. Chạy `python summarize.py --runs result --v7 --preview` rồi gửi bảng cho mình đối chiếu. Sau đó chạy lại **không** có `--preview` để khóa. |
| L3_HUST | máy bạn | Chấm HUST một lần duy nhất, bằng một lệnh, cho bộ dùng tiếp trong `selection_v7.json` cùng các nhóm đối chứng. Mình sẽ gửi lệnh chính xác sau khi khóa v7. |

**Kiểm tra trước khi chạy:**

- Dòng đầu log phải có `..._bal0_hyb1_v7_r0` và dòng `--recipe v7: tu dat --balance off`.
- Log có in `nll_ema` như v6.
- Nếu Kaggle báo `invalid choice: 'v7'` hoặc `No module named 'hinh_hoc_vong_bi'`, tài khoản đó chưa cập nhật dataset code.

**Quy tắc nhận (đã đăng ký trước):**

- Nếu trung bình Chỉ số 1 của 3 model v7 ≥ trung bình 3 nhóm v6 đã khóa + 0,01 (0,5586 + 0,01 = **0,5686**), nhận v7 cho cả 3 model.
- Nếu không đạt, giữ v6 và báo cáo là kết quả âm.
- Chỉ chạy một lần. Chỉ số phụ (inner→outer, ball ở −10 dB, quy tắc checkpoint cũ) chỉ dùng để báo cáo.

**Giới hạn đã biết:** cửa sổ 0,17 s cho độ phân giải phổ thật khoảng 5,9 Hz. Với PU ở 900 vòng/phút, BPFO chỉ khoảng 46 Hz, nên phép đo còn thô. Zero-padding chỉ làm mịn đường phổ, không tăng độ phân giải thật.
