# Hướng dẫn thí nghiệm A + B: giảm phiếu P3 khi nhiễu mạnh

**Đã chạy 23/12: dừng ở `--chon`** (báo nhầm 22,9%, cho phép 10%), không chạy `--cham`. Kết quả: `docs/BAO_CAO_KET_QUA.md` mục 12.

Thí nghiệm bổ sung. Hệ cuối vẫn là v8 + P3 ghép 1:1, dù kết quả ở đây thế nào.

| Phương án | Trọng số của P3 | Vai trò |
|---|---|---|
| B | w = 1 − (1 − w_thấp) × q, q = xác suất nhiễu mạnh (−5/−10 dB) đoán từ 57 đặc trưng P3 | Chính |
| A | w cố định (tương đương nhiệt độ T = 1/w) | Báo cáo |
| A + B | chọn cả w lúc nhiễu nhẹ và w_thấp | Báo cáo |
| Trần | như B nhưng biết trước mức nhiễu | Báo cáo |

Mỗi vòng chọn w trên fold val của mình. Không gộp val của 5 vòng, vì fold val của vòng r là fold test của vòng r + 1.

## Chạy

Chép `gop_theo_nhieu.py` và `selftest_model.py` vào `code\`, rồi trong `code\`:

```bat
set AIP491_PIPELINE=<thư mục pipeline1>
set STORE=<store_v41>
set NS=noise_v8\noise_split.json
python gop_theo_nhieu.py --chuan-bi --mot-run --store %STORE% --noise-split %NS%
python gop_theo_nhieu.py --chuan-bi --store %STORE% --noise-split %NS%
python gop_theo_nhieu.py --chon --store %STORE% --noise-split %NS%
python gop_theo_nhieu.py --cham --store %STORE% --noise-split %NS%
```

1. `--chuan-bi` ghi luật ra `ab_quy_tac.json`, chạy 15 CNN trên val (GPU) và tính đặc trưng P3. Chạy lại thì bỏ qua phần đã xong. `--mot-run` chỉ chạy một CNN để đo thời gian.
2. `--chon` học bộ đoán nhiễu, chọn w, ghi `ab_da_chot.json`. Dừng tại đây nếu AUC < .85 hoặc báo nhầm > 10% (trung bình 5 vòng, trên val).
3. `--cham` chỉ chạy được một lần: kiểm tra w = 1 ra đúng hệ 1:1, rồi chấm test trong miền và tính lại HUST từ file đã lưu.

Luật cho phương án B: đạt nếu −10 dB ≥ .621; ghi nhận nếu ≥ .598; cả hai đều cần sạch đến 0 dB ≥ .773 và −5 dB ≥ .718.

Kết quả nằm trong `result\ab_phieu_p3`: `ab_ket_qua.md`, `ab_ket_qua.csv`, `ab_ci.csv`.
