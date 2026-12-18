# Demo chẩn đoán lỗi vòng bi (CWT-CNN v8 + P3)

Giao diện web chạy trên máy cá nhân (Gradio, chỉ mở ở `127.0.0.1`). Dùng đúng bộ mô hình đã khoá: 3 CNN v8 (ResNet18, EfficientNet-B0, ConvNeXt-Tiny) × 5 vòng, gộp với nhánh P3. Không huấn luyện lại gì.

## Các tệp

| Tệp | Vai trò |
|---|---|
| `xuat_mo_hinh_demo.py` | Chạy **một lần** trên máy Windows có store và kết quả. Đóng gói mô hình đã khoá vào `demo_models/`, rồi tự kiểm tra kết quả có khớp không. |
| `suy_luan.py` | Lõi suy luận: tạo nhiễu, ảnh CWT, CNN, P3, gộp. Chỉ đọc `demo_models/`, không cần store. |
| `app.py` | Giao diện Gradio. |
| `selftest_demo.py` | Kiểm thử trên kho giả lập (CPU, khoảng 15 phút). |
| `requirements_demo.txt` | Thư viện cho môi trường riêng của demo. |
| `chay_demo.bat` / `chay_demo.sh` | Mở demo trên Windows / Mac. |

Demo cần thêm hai thư mục code `../model` và `../pipeline`, nằm sẵn trong repo. Nếu để chỗ khác thì đặt biến `AIP491_MODEL` và `AIP491_PIPELINE`.

## Bước 1. Đóng gói mô hình (máy Windows, môi trường đang dùng để chấm)

```bat
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
set STORE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
python demo\xuat_mo_hinh_demo.py --store %STORE% --runs result --p3 result\p3_pilot --p3-p2 result\p3_p2_v8 --noise-split noise_v8\noise_split.json --out demo\demo_models
```

Lệnh này làm 5 việc:

1. Kiểm tra SHA256 của 15 tệp `best.pt` với `selection_v8.json`.
2. Kiểm tra khoá P3 và huấn luyện lại P3 từ cache của pilot. Kết quả phải tái lập ít nhất 99,9%.
3. Chép kho nhiễu Noise15.
4. Chọn các mẫu có sẵn: mỗi vòng lấy 1 bản ghi cho mỗi cặp (bộ dữ liệu, lớp), và mỗi vòng bi HUST lấy 2 bản ghi. Mẫu được chọn theo mã băm, không theo kết quả.
5. Chạy lại toàn bộ mẫu ở mức sạch và 0 dB, rồi so với kết quả đã khoá.

Dòng cuối của lệnh phải in **`DAT`**. Tiêu chí đạt:

| Phần so sánh | Tỉ lệ quyết định trùng tối thiểu |
|---|---|
| P3 | 99,9% |
| CNN | 99% |
| Gộp CNN + P3 | 99% |

CNN chỉ cần 99% vì lúc chấm CNN chạy trên GPU với float16, còn demo chạy float32, nên xác suất có thể lệch rất nhỏ.

Gói mô hình nặng khoảng 0,9 GB và **không đưa lên GitHub** (đã có trong `.gitignore`).

## Bước 2. Tạo môi trường riêng cho demo

Môi trường này giống nhau cho Windows, MacBook chip Apple và MacBook chip Intel. Gradio sẽ nâng pandas lên bản 3, nên không cài vào môi trường Anaconda đang dùng.

```bash
conda create -n aip491_demo python=3.11 -y
conda activate aip491_demo
pip install -r requirements_demo.txt
```

PyTorch được ghim ở 2.2.2 vì đây là bản cuối PyTorch còn hỗ trợ Mac chip Intel. Bộ thư viện này (torch 2.2.2, NumPy 1.26, Python 3.11) đã được thử: nó đọc đúng gói mô hình và cho kết quả khớp 100%.

## Bước 3. Mở demo

- Windows: bấm đúp `chay_demo.bat`.
- Mac: chạy `./chay_demo.sh` trong Terminal.

Trình duyệt sẽ tự mở `http://127.0.0.1:7860`. Một số tuỳ chọn:

- `--thiet-bi auto`: dùng GPU (CUDA) hoặc MPS trên Mac chip Apple nếu có. Mặc định là CPU để số liệu ổn định.
- `--goi <thư mục>`: chỉ đến gói mô hình nằm ở chỗ khác.
- `--cong 7861`: đổi cổng.

### Chép sang MacBook

1. Chép cả repo, gồm `src/demo`, `src/model`, `src/pipeline`.
2. Chép thêm thư mục `demo_models/` vào `src/demo/`.
3. Kiểm tra nhanh trên Mac, mất vài phút:

```bash
python3 suy_luan.py --kiem-tra --gioi-han 10
```

Trên Mac, mỗi tỉ lệ trùng nên đạt ít nhất 99%.

## Cách dùng

- **Mẫu có sẵn:** đây là bản ghi trong phần kiểm tra của từng vòng. Demo chỉ dùng mô hình của đúng vòng đó, nên mô hình chưa từng thấy vòng bi này. Kết quả hiện kèm đáp án thật. Mẫu HUST (máy khác) dùng trung bình 5 vòng, với mốc khoẻ là các bản ghi 6204/6205 khoẻ.
- **Tải tệp lên:** nhận tín hiệu đo từ giàn thử khác (`.npz .npy .mat .csv .txt .wav`, tối đa 50 MB, dài ít nhất 2 giây). Cần nhập tần số lấy mẫu, tốc độ quay và loại vòng bi.
  - Không có thông số vòng bi thì demo chỉ chạy CNN.
  - Có thể tải thêm tín hiệu khoẻ của cùng máy, ít nhất khoảng 10 giây, để P3 có mốc khoẻ riêng.
  - Tệp tải lên không có nhãn, nên demo không tính đúng hay sai.
- **Thanh nhiễu:** chọn từ sạch đến −10 dB, với nguồn Noise15 (giống lúc chấm) hoặc nhiễu trắng. Seed cố định là 42, nên chạy lại luôn ra cùng kết quả.

## Giới hạn cần nói khi bảo vệ

Các con số dưới đây là độ chính xác theo bản ghi khoảng 2 giây, tính từ mức sạch đến 0 dB:

| Tình huống | CNN + P3 | Chỉ CNN |
|---|---|---|
| Vòng bi chưa gặp (4 bộ dữ liệu) | khoảng 78% | khoảng 72% |
| Máy khác (HUST) | 73% (khoảng tin cậy 95%: 60–85%) | 48% |

- Ở −5 và −10 dB độ chính xác giảm rõ.
- Tệp tải lên từ máy lạ được coi là ngoài miền dữ liệu, nên chỉ để minh hoạ, không phải kết luận chắc chắn.
