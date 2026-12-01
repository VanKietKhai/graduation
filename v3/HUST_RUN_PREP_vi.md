# Chuẩn bị chạy thử thích nghi trên HUST (adapt_rig.py --hust)

Làm lần lượt 6 mục. Mỗi mục có 2 nhánh: **đã có thì tìm ở đâu**, **chưa có thì tạo thế nào**. Cuối cùng chạy lệnh kiểm tra `--check`. Lệnh này không chạy model, chỉ in OK/FAIL cho từng điều kiện.

## 1. Code mới nhất

- **Cần có:** thư mục v3 có `adapt_rig.py` hỗ trợ `--hust --check`.
- **Kiểm tra:** mở `adapt_rig.py` bằng Notepad, tìm chữ `hust_preflight`. Thấy là đúng bản.
- **Chưa có:** tải `code/v3_en_20261130.zip` trong project, giải nén ra thư mục mới (ví dụ `C:\FPT\AIP491\v3_20261130`). Chép `rig_608.json` và `official_results.json` từ thư mục cũ sang.

## 2. Môi trường Python có CUDA

- **Đã có:** chính là môi trường bạn đã chạy 3 selftest. Kiểm tra:
  ```
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  ```
  Phải in `True`.
- **Chưa có / in False:** cài torch bản CUDA theo lệnh ở https://pytorch.org/get-started/locally/ (chọn Windows, Pip, CUDA 12.x), rồi `pip install torchvision scipy PyWavelets matplotlib Pillow`.

## 3. 15 model J2 (thư mục `models_j2`)

- **Đã có:** web demo đã nạp được 15 model, nên trên máy chắc chắn có. Cách tìm:
  - Mở `demo_config.json` cạnh `web_demo.py` cũ, xem dòng `"models"`. Đó là đường dẫn.
  - Hoặc tìm bằng cmd: `dir /s /b C:\FPT\best.pt` rồi lấy thư mục cha chung của 15 file.
- **Chưa có:** tải 15 thư mục run J2 từ Kaggle (Output của từng version), để chung vào một thư mục `models_j2`. Danh sách đúng 15 run nằm ở `DEMO_GUIDE_vi.md` mục 2. **Không** chép 2 run hỏng ghi trong đó.

## 4. Dữ liệu HUST

- **Đã có:** `C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset` (99 file .mat). Script tự bỏ các file IO/IB/OB, còn 57 file / 19 khối.
- **Chưa có:** tải từ Mendeley: https://data.mendeley.com/datasets/cbv7jyx4p9/3, giải nén. Trỏ `--hust-dir` vào thư mục chứa trực tiếp các file .mat.

## 5. Thư mục nhiễu (bể 130 file)

- **Đã có:** `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master` (có 3 thư mục con NOISEX-92, Noise15, Nonspeech). Phải đúng thư mục đã dùng để tạo kho ảnh test, vì nhiễu chọn theo seed.
- **Chưa có:** tải lại repo Noises (cùng nguồn lúc tạo store), giải nén ra cùng đường dẫn.

## 6. Ổ cứng và thư mục kết quả

- Cần khoảng **7 GB trống** cho bộ nhớ đệm ảnh.
- `--out` là một **thư mục mới**, ví dụ `C:\AIP491\adapt_hust_01`. Script từ chối ghi vào thư mục đã có kết quả.

## Kiểm tra tất cả trong một lệnh

Trong cmd, ở thư mục v3 mới:
```
python adapt_rig.py --hust --check --models <thư mục models_j2> --hust-dir "C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset" --noise "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master" --out C:\AIP491\adapt_hust_01
```

Kết quả mong đợi:
- GPU có tên RTX 3050 Ti;
- `models: 15 J2 runs`;
- `noise pool: 130 files`;
- `HUST: 57 files, 19 blocks`;
- 4 dòng `split ... 4/4 classes`;
- `windows: 38400`;
- dòng cuối `READY`.

Nếu có dòng **FAIL**, dòng `->` ngay dưới chỉ cách sửa. Nếu FAIL ở dòng `split`, nghĩa là cách chia theo cỡ không đủ 4 lớp: gửi tôi toàn bộ phần in ra, kể cả bảng `620x: ...`.

## Khi đã READY

Chạy lại đúng lệnh trên nhưng **bỏ `--check`**. Muốn nhanh thì thêm `--backbones efficientnet_b0`. Chạy xong gửi tôi file `adapt_hust_results.md` trong thư mục `--out`.
