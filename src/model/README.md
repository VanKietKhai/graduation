# AIP491 v4.1 – phần mô hình và huấn luyện

Dùng nguyên thư mục `../pipeline/` của phần dữ liệu (không sửa). Đặt `model/` cạnh `pipeline/`:

```
aip491_v4/
  pipeline/   (cwt_core.py, dataset.py, noise.py, ...)
  model/      (thư mục này)
```

| File | Việc |
|---|---|
| `cbam.py` | Khối CBAM (kênh + không gian) có cổng γ khởi tạo 0 |
| `models.py` | `build_model(backbone, cbam, pretrained)`: resnet18 / efficientnet_b0 / convnext_tiny / resnet50, CBAM ở 2 tầng sâu nhất, head 4 lớp, chuẩn hóa ImageNet nằm trong model |
| `engine.py` | Phần dùng chung: tìm thư mục pipeline, dự đoán, macro-F1 |
| `train.py` | Huấn luyện 1 mô hình × 1 vòng, rồi tự chấm fold test (6 mức SNR, nhiễu môi trường) |
| `evaluate.py` | Chấm lại fold test từ `best.pt` (khi cần) |
| `summarize.py` | Gộp 15 lần chạy, áp dụng quy tắc chọn mục 4.5, khóa `selection.json` |
| `score_hust.py` | Chấm HUST đúng 1 lần (cần `selection.json` + cờ `--i-confirm-final-hust`) |
| `chi_so_phu.py` | Chỉ số phụ để báo cáo: trung bình đều 4 bộ, vote10 (không dùng để chọn mô hình) |
| `selftest_model.py` | 64 kiểm tra trên CPU với kho giả lập |
| `known_split.py` | Chia cấp 1 (vòng bi đã biết, bản ghi mới): `train.py --protocol known` |
| `baseline_dac_trung.py` | Mô hình đơn giản trên đặc trưng (MLP + kNN) để kiểm tra pipeline CNN |
| `kaggle_run.ipynb` | Notebook Kaggle: sửa 1 ô tham số rồi Run All |

## Chạy kiểm tra trên máy (Windows)

```
pip install numpy scipy pandas pywavelets matplotlib torch torchvision
cd C:\...\aip491_v4\model
python selftest_model.py
```

## Trên Kaggle

1. Tạo dataset riêng tư **aip491-store**: tải lên cả thư mục `store_v41` (windows.f32, manifest.csv, noise_bank.npz, store_info.json).
2. Tạo dataset riêng tư **aip491-code**: tải lên 2 thư mục `pipeline/` và `model/`.
3. Mở `kaggle_run.ipynb` trên Kaggle, thêm 2 dataset trên, bật GPU và Internet.
4. Sửa ô tham số (`BACKBONE`, `ROUNDS`, `EXTRA`), bấm Save & Run All. Cuối cùng tải file `ket_qua_<BACKBONE>.zip` về máy.

Chạy thử (đo tốc độ): `BACKBONE="resnet18"`, `ROUNDS=[0]`, `EXTRA="--epochs 2 --samples 4000"`.

## Kết quả mỗi lần chạy (`runs/<backbone>_cbam1_pre1_bal1_r<vòng>/`)

`config.json` (tham số, SHA256 manifest và code, số vòng bi mỗi lớp) · `history.csv` (từng epoch) · `best.pt` ·
`last.pt` (để chạy tiếp, không cần tải về) · `preds_test.csv.gz` (xác suất từng cửa sổ × SNR) · `metrics_test.json`.

Sau khi đủ 15 lần chạy: gom các thư mục run vào một thư mục `runs/` trên máy, chạy `python summarize.py --runs runs`.

## Mốc đối chứng "train đơn bộ CWRU" (kế hoạch 6.2)

`python train.py --store <kho> --backbone <mô hình thắng> --round -1 --train-sets cwru`
(trên Kaggle: `ROUNDS = [-1]`, `EXTRA = "--train-sets cwru"`). Train toàn bộ CWRU, không có val nên giữ epoch cuối
(25 epoch, không dừng sớm); "test" là MFPT + PU + Ottawa (kiểm tra chéo bộ). Thư mục: `<nhóm>_dscwru_rall`.
Điểm so sánh chính là HUST: thêm `<nhóm>_dscwru` vào `--groups` của `score_hust.py` trong cùng một lần chấm.
