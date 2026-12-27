# Hướng dẫn chấm HUST một lần (17/12/2026)

Kế hoạch chấm HUST: tài liệu nội bộ của nhóm (chốt 17/12/2026).

Hệ cuối = **v8 (CWT-CNN, mô hình chính) + P3 (nhánh vật lý bổ trợ)**. HUST được chấm **đúng một lần** theo giao thức 2 (nhiễu chỉ lấy từ Noise15). Kết quả HUST chỉ để báo cáo: không có ngưỡng nhận/loại, không dùng để chọn hay đổi bất cứ thứ gì.

Không train lại. Không sửa `score_hust.py`, `p3_pilot.py`, `p3_dac_trung.py`, `best.pt`, `selection_v6/v8.json`.

## L0_CAPNHAT_HUST: chép file mới

| File | Chép vào |
|---|---|
| `p3_hust.py` (mới), `summarize.py`, `selftest_model.py` | `code\` (ghi đè) |

Mỗi cửa sổ cmd mới:

```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
set STORE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
python selftest_model.py
```

Phải ra `SELFTEST MODEL PASS (... kiem tra)`. Nên chạy selftest trên máy có GPU, vì lần chấm HUST (H2) cũng chạy trên GPU này.

Kiểm tra trước khi đi tiếp: trong `code\result` có đủ:
- 15 thư mục v8 (`*_bal0_hyb1_v8_r0..r4`) và 15 thư mục v6 (`*_bal0_hyb1_v6_r0..r4`), mỗi thư mục có `best.pt`;
- 5 thư mục `resnet18_cbam1_pre1_bal0_hyb1_v9_full_r0..r4` (đối chứng);
- `selection_v6.json`, `selection_v8.json`, `bien_the_v9b.json`;
- `result\p3_pilot\` còn nguyên (`P3_KHOA.json`, `pre_registration_p3.json`, `p3_ban_ghi_test.csv.gz`, thư mục `cache\`).

## L16_V9B_DUNG: khóa việc dừng v9b (vài giây)

```
python summarize.py --runs result --v9 --dung-som
```

- In bảng v9b như lần preview, rồi dòng "DUNG SOM v9b ... can ... >= 0.62x ... khong the dat" và `=> GIU v8`.
- Ghi `result\selection_v9.json` một lần (adopt_v9b = false, bộ dùng tiếp = 3 nhóm v8). Không ghi lại được.
- Code tự từ chối nếu mốc vẫn còn đạt được, hoặc nếu EfficientNet/ConvNeXt v9b đã có lần chạy nào.

## H1: P3 trên HUST + chốt trước (CPU, khoảng 5–15 phút)

```
python p3_hust.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json --chuan-bi
```

- 5 dòng `vong r (...): tai lap P3 giao thuc 1 100.00%`. Mỗi dòng phải ≥ 99,90%, nếu không code tự dừng (HUST chưa bị đụng tới).
- In số bản ghi HUST test và nền A (normal sạch 6204/6205).
- Ghi `result\p3_hust\p3_hust_logp.csv.gz` và `pre_registration_p3_hust.json`. **Không tính chỉ số nào.**
- Cuối cùng in **lệnh H2 đầy đủ** (danh sách 7 nhóm). Copy nguyên dòng lệnh đó.
- H1 chạy lại được nếu có lỗi, cho tới khi H2 chạy.

## H2: chấm HUST (GPU, MỘT lệnh duy nhất)

Lệnh do H1 in ra, có dạng:

```
python score_hust.py --store %STORE% --runs result --groups resnet18_cbam1_pre1_bal0_hyb1_v8,efficientnet_b0_cbam1_pre1_bal0_hyb1_v8,convnext_tiny_cbam1_pre1_bal0_hyb1_v8,resnet18_cbam1_pre1_bal0_hyb1_v6,efficientnet_b0_cbam1_pre1_bal0_hyb1_v6,convnext_tiny_cbam1_pre1_bal0_hyb1_v6,resnet18_cbam1_pre1_bal0_hyb1_v9_full --test-noise noise15 --noise-split noise_v8\noise_split.json --i-confirm-final-hust
```

- Ghi `result\HUST_DA_CHAM.lock` ngay khi bắt đầu. Sau đó **không chấm lại được**.
- Trước khi chạy: cắm sạc, tắt chế độ ngủ, đóng chương trình nặng. Nếu bị dừng giữa chừng thì **không xóa lock**, giữ lại log để kiểm tra.
- Mỗi nhóm in macro-F1 cửa sổ theo SNR và ghi `result\hust\<nhom>\preds_hust_p2.csv.gz`.

## H3: kết quả (CPU, vài giây, chạy 1 lần)

```
python p3_hust.py --runs result --cham
```

- Ghi `result\p3_hust\p3_hust_ket_qua.md` / `.csv`, `p3_hust_ci.csv` và `P3_HUST_DA_CHAM.lock`.
- Số chính: accuracy bản ghi của v8 + P3 (nền A), TB sạch/10/5/0 dB, từng mô hình và TB 3.

Lưu lại để đối chiếu: log của L16, H1, H2, H3 (hoặc `p3_hust_ket_qua.md`).

## Chống rò rỉ (đã có trong code + selftest)

- P3 trên HUST được tính và chốt (SHA256) **trước** khi `score_hust.py` mở HUST; H3 từ chối nếu file đã đổi hoặc chốt trước không có trước lock.
- Nền A chỉ dùng bản ghi normal sạch của 6204/6205 (hust_adapt), assert không trùng vòng bi test 6206–6208. Không dùng nhãn lỗi nào của HUST.
- CNN và P3 thấy đúng cùng cửa sổ nhiễu Noise15 (kiểu `p2`, seed 42).
- HUST, H3 đều chỉ chạy 1 lần (2 file lock).

## Hướng B (phân tích phụ, sau HUST): ghép 3 CNN v8 + P3

Chép `ghep_ensemble.py` (mới) và `selftest_model.py` vào `code\`. CPU, vài phút:

```
python ghep_ensemble.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json
```

- Quy tắc chốt trước (ghi `result\ensemble_v8\ensemble_quy_tac.json`): trung bình đều 3 CNN (log_softmax theo bản ghi) + log p P3, 1:1. Không dò trọng số.
- 5 dòng `tai lap P3 giao thuc 1 100.00%` như H1. Dùng lại cache đặc trưng của `result\p3_p2_v8` nếu có.
- Kiểm tra nhanh: cột "CNN + P3" từng mô hình ở phần trong miền phải trùng `result\p3_p2_v8\p3_p2_ket_qua.md` (R18 .774, EFF .772, CNX .789); phần HUST phải trùng số H3 (.760 / .737 / .694).
- Phần HUST chỉ đọc file đã lưu, ghi rõ "sau khi chấm"; không thay số chính .730.
- Ghi `result\ensemble_v8\ensemble_ket_qua.md`, `ensemble_ci.csv`.
