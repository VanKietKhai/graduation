# Demo chẩn đoán lỗi vòng bi (CWT-CNN v8 + P3)

Giao diện web chạy trên máy cá nhân (Gradio, chỉ mở ở `127.0.0.1`). Dùng đúng bộ mô hình đã khoá: 3 CNN v8 (ResNet18, EfficientNet-B0, ConvNeXt-Tiny) × 5 vòng, gộp với nhánh P3. Không huấn luyện lại gì.

## Các tệp

| Tệp | Vai trò |
|---|---|
| `xuat_mo_hinh_demo.py` | Chạy **một lần** trên máy Windows có store và kết quả. Đóng gói mô hình đã khoá vào `demo_models/`, rồi tự kiểm tra kết quả có khớp không. |
| `suy_luan.py` | Lõi suy luận: tạo nhiễu, ảnh CWT, CNN, P3, gộp. Chỉ đọc `demo_models/`, không cần store. |
| `app.py` | Mở giao diện (đọc tham số dòng lệnh, nạp gói, gọi `giao_dien/`). |
| `giao_dien/bo_cuc.py` | Bố cục: header, thanh bên điều khiển, lưới thẻ kết quả; nối sự kiện. |
| `giao_dien/xu_ly.py` | Xử lý nút bấm: kiểm tra đầu vào, gọi `suy_luan`, gom kết quả. Không phụ thuộc Gradio nên selftest gọi trực tiếp. |
| `giao_dien/the_html.py` | Thẻ kết luận, KPI, thanh xác suất, dải 22 cửa sổ, thẻ lỗi / trống. |
| `giao_dien/bieu_do.py` | Biểu đồ Plotly: dạng sóng, ảnh CWT, Grad-CAM, phổ bao. |
| `giao_dien/chu_de.py`, `style.css` | Chủ đề tối / sáng và chuyển động. Thanh đầu trang và nút Chẩn đoán dạng kính mờ (Liquid Glass); hiệu ứng lấy từ transitions.dev: skeleton rồi hiện kết quả, số độ tin lật, thanh xác suất chạy, tab trượt, vùng kéo thả tệp, ô nhập sai lắc đỏ, nút quay rồi hiện dấu tick. Tắt hết khi máy bật "giảm chuyển động"; tắt kính khi bật "giảm trong suốt". |
| `giai_thich.py` | Grad-CAM cho nhánh ảnh CWT (chỉ để giải thích, không dùng trong quyết định). |
| `selftest_demo.py` | Kiểm thử trên kho giả lập (CPU, khoảng 15 phút). `--giu-goi <thư mục>` giữ lại gói giả lập để mở thử giao diện. |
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

Nếu đã tạo môi trường `aip491_demo` từ trước, chỉ cần cài thêm Plotly cho giao diện mới:

```bash
conda activate aip491_demo
pip install "plotly>=5.20"
```

Trên máy Windows có thư mục pipeline cũ, lưu biến trỏ tới bản đúng một lần (nếu không, demo báo `cannot import name 'eval_window_v8'`):

```bat
conda env config vars set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
conda deactivate
conda activate aip491_demo
```

PyTorch được ghim ở 2.2.2 vì đây là bản cuối PyTorch còn hỗ trợ Mac chip Intel. Bộ thư viện này (torch 2.2.2, NumPy 1.26, Python 3.11) đã được thử: nó đọc đúng gói mô hình và cho kết quả khớp 100%.

## Bước 3. Mở demo

- Windows: bấm đúp `chay_demo.bat`, hoặc trong Anaconda Prompt: `conda activate aip491_demo`, `cd` vào thư mục demo, gõ `python app.py`.
- Mac: chạy `./chay_demo.sh` trong Terminal.

Trình duyệt sẽ tự mở `http://127.0.0.1:7860`. Một số tuỳ chọn:

- `--thiet-bi auto`: dùng GPU (CUDA) hoặc MPS trên Mac chip Apple nếu có. Mặc định là CPU để số liệu ổn định.
- `--goi <thư mục>`: chỉ đến gói mô hình nằm ở chỗ khác.
- `--cong 7861`: đổi cổng.
- `--khong-mo-trinh-duyet`: không tự mở trình duyệt.
- `--chi-tiet`: hiện thêm hai mục cuối trang, "Hệ này đúng đến đâu" (bảng độ chính xác) và "Nguồn gốc kết quả (truy vết)". Mặc định ẩn để giao diện gọn khi trình bày.
- `--gian <thư mục>`: thư mục bản thu của giàn 608. Tab **Giàn 608** đọc trực tiếp ESP32 qua USB hoặc mở bản thu trong thư mục này ([hướng dẫn](../gian_608/README.md)).
- `--thich-nghi <thư mục>`: kết quả của `src/gian_608/thich_nghi.py`.

Giao diện mở ở chế độ tối. Nút **Sáng / tối** ở góc phải đổi chế độ; mở `http://127.0.0.1:7860/?__theme=light` để bắt đầu ở chế độ sáng (máy chiếu thường rõ hơn với nền sáng).

### Chép sang MacBook

1. Chép cả repo, gồm `src/demo`, `src/model`, `src/pipeline`.
2. Chép thêm thư mục `demo_models/` vào `src/demo/`.
3. Kiểm tra nhanh trên Mac, mất vài phút:

```bash
python3 suy_luan.py --kiem-tra --gioi-han 10
```

Trên Mac, mỗi tỉ lệ trùng nên đạt ít nhất 99%.

## Giao diện

- **Thanh bên trái:** (1) dữ liệu đầu vào, gồm tab Mẫu có sẵn (lọc theo bộ dữ liệu, lớp, nút Mẫu ngẫu nhiên) và tab Tải tệp lên; (2) chọn mô hình CNN; (3) nhiễu và ô bật / tắt *Giảm phiếu P3 khi nhiễu rất nặng*; (4) bật / tắt Grad-CAM; nút **Chẩn đoán** luôn ở cuối thanh.
- **Hàng trên:** thẻ kết luận (lớp, độ tin cậy), đáp án thật, số cửa sổ đồng thuận, nguồn quyết định, thời gian xử lý.
- **Xác suất 4 lớp:** thanh của CNN, P3 và kết quả gộp (thanh đậm là kết luận).
- **Kết quả theo cửa sổ trượt:** 22 ô, mỗi ô là dự đoán CNN của một cửa sổ; số cửa sổ cùng kết luận nằm ở thẻ *Đồng thuận cửa sổ*. Tệp dài có thêm dòng thời gian các bản ghi.
- **Dạng sóng, ảnh CWT, Grad-CAM, phổ bao:** kéo thanh *Cửa sổ đang xem* để xem cửa sổ khác (chỉ vẽ lại, không chẩn đoán lại).

Số cửa sổ đồng thuận chỉ để xem độ ổn định. Kết luận dùng xác suất CNN đã hiệu chỉnh τ = 0,5, lấy tổng log-xác suất 22 cửa sổ rồi gộp 1:1 với P3. Lệnh `suy_luan.py --kiem-tra` chạy với τ = 0 để so với kết quả đã khoá trước khi có τ. Grad-CAM lấy ở lớp cuối của `features` (lưới 7×7 trên ảnh 224×224) và chỉ giải thích nhánh ảnh CWT, không giải thích 53 đặc trưng vật lý hay P3.

Đang chạy thì các thẻ chuyển sang khung nhấp nháy và nút bị khoá. Lỗi đầu vào (thiếu tần số lấy mẫu, thiếu tốc độ quay, tệp quá ngắn, tệp hỏng) hiện thẻ đỏ kèm cách sửa. Máy bật chế độ *giảm chuyển động* thì mọi hiệu ứng tắt.

## Cách dùng

- **Mẫu có sẵn:** đây là bản ghi trong phần kiểm tra của từng vòng. Demo chỉ dùng mô hình của đúng vòng đó, nên mô hình chưa từng thấy vòng bi này. Kết quả hiện kèm đáp án thật. Mẫu HUST (máy khác) dùng trung bình 5 vòng, với mốc khoẻ là các bản ghi 6204/6205 khoẻ.
- **Tải tệp lên:** nhận tín hiệu đo từ giàn thử khác (`.npz .npy .mat .csv .txt .wav`, tối đa 50 MB, dài ít nhất 2 giây). Cần nhập tần số lấy mẫu, tốc độ quay và loại vòng bi.
  - Không có thông số vòng bi thì demo chỉ chạy CNN.
  - Có thể tải thêm tín hiệu khoẻ của cùng máy, ít nhất khoảng 10 giây, để P3 có mốc khoẻ riêng.
  - Tệp tải lên không có nhãn, nên demo không tính đúng hay sai.
- **Thanh nhiễu:** chọn từ sạch đến −10 dB, với nguồn Noise15 (giống lúc chấm) hoặc nhiễu trắng. Seed cố định là 42, nên chạy lại luôn ra cùng kết quả.

## Giới hạn cần nói khi bảo vệ

Các con số dưới đây là độ chính xác theo bản ghi khoảng 2 giây, tính từ mức sạch đến 0 dB:

| Tình huống | CNN (τ = 0,5) + P3 | Chỉ CNN, chưa hiệu chỉnh |
|---|---|---|
| Vòng bi chưa gặp (4 bộ dữ liệu) | khoảng 78% | khoảng 72% |
| Máy khác (HUST) | 83% (khoảng tin cậy 95%: 68–96%; không có τ: 73%) | 48% |

τ được chọn trên HUST 6204/6205; tỷ lệ lớp của từng mô hình nằm trong `demo_models/ty_le_lop.json`. Gói cũ chưa có tệp này thì chạy `python demo/xuat_mo_hinh_demo.py --chi-ty-le-lop --runs result --out demo/demo_models`.

- Ở −5 và −10 dB độ chính xác giảm rõ.
- Tệp tải lên từ máy lạ được coi là ngoài miền dữ liệu, nên chỉ để minh hoạ, không phải kết luận chắc chắn.
- Các số trong bảng là của hệ gộp 1:1, chưa có bước giảm phiếu P3.

## Giảm phiếu P3 khi nhiễu rất nặng

Khi bộ dò báo nhiễu gần −10 dB, P3 không được tính phiếu và kết luận dựa vào CNN. Mẫu HUST và tệp tải lên dùng 5 vòng, nên phiếu P3 là trung bình 5 vòng. Trên fold test trong miền (trung bình 3 CNN):

| Mức nhiễu | Gộp 1:1 | Có giảm phiếu |
|---|---|---|
| Sạch đến 0 dB | 78,1% | 78,6% |
| −5 dB | 71,6% | 73,3% |
| −10 dB | 56,6% | 58,2% |

- Luật được khoá trước khi đo, chọn trên fold val và HUST 6204/6205. Chưa đo trên HUST 6206–6208.
- Bộ dò chỉ nhận ra 34% bản ghi −10 dB trên fold test, nên mức tăng còn nhỏ.
- Tệp tải lên chỉ được giảm phiếu khi có kèm tín hiệu khoẻ của cùng máy.
- Bộ dò nằm ở `demo_models/bo_do_nhieu.npz`. Nếu xuất lại gói demo thì chạy `python tn_giam_p3.py --xuat`; không có tệp này thì demo gộp 1:1 như cũ.
