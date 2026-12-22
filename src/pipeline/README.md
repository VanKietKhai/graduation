# AIP491 – kho dữ liệu 1D và CWT dùng chung

| File | Việc |
|---|---|
| `cwt_core.py` | Resample 12 kHz, cắt cửa sổ 2048/1024, trộn nhiễu theo từng cửa sổ, z-score, co giãn tốc độ, **CWT dùng chung** (`MorletCWT`, PyTorch, trùng `pywt.cwt`), ánh xạ ảnh log + p1–p99 + jet + 224×224. `make_tf` cho ablation biểu diễn (mexh, cmor, STFT, cửa sổ thô) |
| `noise.py` | Nhiễu trắng, nhiễu màu f^β và nhiễu thật theo vai trò (train/val/test), seed cố định theo cửa sổ cho val/test/HUST, `noise_bank.npz` |
| `chia_nhieu.py` | Chia file nhiễu thật theo vai trò (từ v8): Noise15 chỉ cho test, NOISEX-92 + Nonspeech chia train/val, loại bản trùng; ghi `noise_split.json` một lần |
| `build_store.py` | Đọc dữ liệu thô 1 lần → `windows.f32` + `manifest.csv` + `noise_bank.npz` + `store_info.json` |
| `selftest.py` | 102 kiểm tra trên dữ liệu giả lập |
| `dataset.py` | Đọc kho, chia vòng, gọt PU, bộ lấy mẫu cân bằng, Dataset train/val/test |
| `preview_batch.py` | Xem thử ảnh CWT và thống kê lô train của 1 vòng |

## Chạy trên Windows

```
pip install numpy scipy pandas pywavelets matplotlib torch
cd C:\...\aip491_v4\pipeline
python selftest.py
python build_store.py --folds-csv ..\data_split\split_out\files_folds.csv --audit-csv ..\data_audit\ket_qua_20261201\audit_files.csv --out store_v41
```

Đường dẫn dữ liệu mặc định lấy từ `data_audit/audit_data.py`; thư mục nhiễu mặc định
`C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master` (đổi bằng `--noise-root`).
`build_store.py` dừng ngay nếu `files_folds.csv` khác bản đã khóa (SHA256 `1c363ae5…`) hoặc file gốc đã đổi so với lúc kiểm kê.

Dung lượng ước tính: khoảng 125 nghìn cửa sổ × 2048 × 4 byte ≈ 1 GB.

## Quy ước

- `windows.f32` lưu cửa sổ **thô** (chưa nhiễu, chưa z-score). Nhiễu, tăng cường, z-score và CWT làm lúc đọc.
- Giao thức 1 (v4.1–v7): val nhiễu trắng, test trong miền và HUST nhiễu môi trường (130 file).
- Giao thức 2 (từ v8, hệ cuối): train/val dùng nhiễu màu + nhiễu thật NOISEX-92/Nonspeech theo `noise_split.json`; test và HUST chỉ dùng Noise15 (chưa từng nạp khi train/val). Kết quả ghi vào file `_p2`; không so số giữa hai giao thức.
- Mọi lần chấm dùng `noise.eval_window(...)` với seed theo `uid` → chạy lại luôn ra cùng một kết quả, không cần lưu ảnh.
- `role`: `cv` (fold 0–4) · `hust_adapt` (6204, 6205) · `hust_test` (6206–6208).

## Bước 4: `dataset.py` (bộ lấy mẫu và Dataset)

```
python dataset.py --store store_v41      # in thống kê 5 vòng, không train
```

Dùng trong vòng train (thread mô hình):

```python
from dataset import Store, round_split, pu_cap_mask, BalancedSampler, TrainSet, EvalSet
from cwt_core import MorletCWT, windows_to_images
st = Store("store_v41"); sp = round_split(st.m, r)            # r = 0..4
tr = sp["train"][pu_cap_mask(st.m)[sp["train"]]]               # gọt PU chỉ cho train
sampler = BalancedSampler(st.m, tr, n_samples=20000)           # ball ~15%
train_ds = TrainSet(st)                                        # ví dụ cấu hình v4.1: nhiễu trắng 6 mức SNR + co giãn ±10%
val_ds  = EvalSet(st, sp["val"], snr, "white")                 # dừng sớm
test_ds = EvalSet(st, sp["test"], snr, "env")                  # giao thức 1; v8 dùng Noise15 qua train.py --noise-split
hust_ds = EvalSet(st, sp["hust_test"], snr, "env")             # chỉ chấm 1 lần
cwt = MorletCWT(device="cuda")
imgs = windows_to_images(x.to("cuda"), cwt, already_normalized=True)   # [B,3,224,224] trong [0,1]
```

Mỗi epoch gọi `sampler.set_epoch(e)` và `train_ds.set_epoch(e)`.
