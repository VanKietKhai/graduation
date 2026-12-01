# Hướng dẫn chạy web demo (Streamlit, trên laptop)

Bản tiếng Anh: `DEMO_GUIDE.md`. Trong app có nút chuyển VI / EN ở thanh bên.

## 1. Cài đặt (một lần)
```
pip install streamlit
```
Các thư viện còn lại (torch, torchvision, timm, scipy, PyWavelets, matplotlib, Pillow) đã có từ lúc train v3.

## 2. Chuẩn bị model
Tải 15 thư mục run J2 từ Kaggle (mỗi thư mục có `best.pt`) và để chung vào `code\v3\models_j2\`:

| Backbone | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| efficientnet_b0 | 20261120_173535 | 20261121_052412 | 20261121_052702 | 20261121_052415 | 20261121_053344 |
| resnet18 | 20261121_214103 | 20261121_195338 | 20261121_214055 | 20261121_214051 | 20261121_214101 |
| convnext_tiny | 20261122_060303 | 20261122_060310 | 20261122_060333 | 20261122_064103 | 20261122_063706 |

Tên đầy đủ: `<backbone>_cbam-none_hybrid_J2f3_cv<fold>_<thời gian>`.
**Không** chép 2 run hỏng `_J2f3_cv1_20261120_173555` và `_cv2_20261120_182529`. Nếu lỡ chép, app báo "trùng fold" và dừng.

Khi nạp, app kiểm tra từng checkpoint: hybrid, cbam none, concat, 58 đặc trưng, run_tag J2f3, cv_folds_v3_j0.csv, ảnh jet. Thiếu fold, trùng fold hoặc sai công thức thì dừng và in lý do.

## 3. Chạy
```
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\src1\code\v3
streamlit run web_demo.py
```
Trình duyệt mở http://localhost:8501. Mở mục **Đường dẫn** ở thanh bên, kiểm tra các thư mục (điền thêm HUST), rồi bấm **Lưu đường dẫn**. Lần sau app tự đọc lại `demo_config.json`.

## 4. Ba trang
- **Từ file**
  - Tab "File bộ dữ liệu": chỉ liệt kê file của vòng bi CHƯA từng train J2. Đó là HUST và 13 vòng bi test cũ. Ottawa và 55 vòng bi CV bị khóa tự động theo `train_val_groups` trong checkpoint.
  - Có 2 cách chọn file:
    - "Bốc ngẫu nhiên mỗi lớp 1 file": theo seed. Nên chốt seed trước buổi bảo vệ để không ai nghĩ là chọn file đẹp.
    - "Chọn tay 1 file": tự chọn.
  - Có thể đè nhiễu môi trường (bể nhiễu test, seed 42). Tín hiệu đi qua đúng `load_and_mix` của kho test, nên trùng từng mẫu với lúc chấm.
  - Kết quả gồm 6 ô: tín hiệu (nghe được), ảnh CWT, xác suất từng model, dự đoán theo thời gian, phổ đường bao, bảng bằng chứng. Tải được result.json và result.png.
  - Tab "File giàn 608 (WAV + JSON)": đang khóa tới khi có `rig_608.json` (xem mục 5).
- **Trực tiếp**: đang khóa, chờ định dạng gói serial của ESP32.
- **Kết quả tổng hợp**: đọc số chính thức từ `official_results.json`, không tính lại.

### Chế độ OOF (thêm 24/11/2026)
Ô "Loại vòng bi" có 2 lựa chọn:
- **Vòng bi lạ:** HUST và 13 vòng bi test cũ. Không run nào train những vòng bi này. App chẩn đoán bằng cả 15 model.
- **OOF:** 55 vòng bi CV và Ottawa. Mỗi vòng bi thuộc đúng 1 fold theo `cv_map` trong checkpoint. App chỉ dùng **3 model của fold đó** (mỗi backbone 1 model), vì 3 model này chưa train vòng bi đó.
  - Đây đúng là cách tính CV OOF (~.80), nên kết quả khớp với số trong báo cáo.
  - Fold đó được dùng để chọn epoch (early stopping), nên số hơi lạc quan. Độ lạc quan này đã nằm sẵn trong con số .797.
  - Muốn chẩn đoán Ottawa thì điền thêm đường dẫn Ottawa trong mục Đường dẫn.

Mỗi kết quả đều ghi rõ chế độ: ô thông tin trên giao diện và trường `mode` / `oof_fold` trong JSON.
**Không trộn 2 loại khi báo tỉ lệ đúng.** OOF trả lời câu hỏi "vòng bi mới nhưng cùng giàn". Vòng bi lạ trả lời câu hỏi "giàn hoặc vòng bi khác hẳn".

## 5. Mở khóa giàn 608
Tạo `code\v3\rig_608.json` với số liệu THẬT, đếm/đo trên vòng bi hoặc lấy từ datasheet, không dùng số giả định trong tài liệu giàn:
```json
{"n_balls": <số bi>, "ball_d_mm": <d>, "pitch_d_mm": <D>, "verified": true, "source": "<đo tay / datasheet hãng ...>"}
```
Mỗi bản ghi giàn cần 2 file:
- WAV piezo.
- JSON có `fs` và `rpm` (thêm `label`, `load`, `gain` nếu có). fs phải ≥ 12 kHz.

App cảnh báo khi fs trong header WAV khác JSON, khi WAV nhiều kênh, và khi nghi bão hòa ADC.

## 6. Luật kết luận (đặt trước, không chỉnh theo kết quả)
- Xác suất: gộp 3 backbone × 5 fold. Đoạn 10 cửa sổ (~0,94 s) lấy trung bình softmax, như cách chấm chính thức.
- Độ tin cậy < 0,5 → "không chắc chắn".
- So với phổ đường bao 1000–5400 Hz, xét 3 bậc ±3%, ngưỡng 6 dB so với nền P90 trong ±10 Hz:
  - Model nói lành mà phổ có đỉnh → "không chắc chắn".
  - Đỉnh mạnh nhất trùng lỗi model nói → giữ kết quả, ghi "phổ bao không mâu thuẫn (đỉnh mạnh nhất ở …)". Đây không phải xác nhận: ngày 27/11 HUST B604 (ball) bị đoán inner mà đỉnh mạnh nhất cũng ở inner (đổi chữ 27/11, luật không đổi).
  - Đỉnh mạnh nhất là lỗi khác → "không chắc chắn".
  - Không có đỉnh → giữ kết quả của model, ghi "phổ bao không có đỉnh rõ; kết luận dựa vào model".
- **Thêm ngày 24/11/2026, sau khi xem 4 file seed 42:** bậc nào của tần số lỗi nằm trong ±3% của một hài trục k×fr thì không tính làm bằng chứng, vì đỉnh đó không phân biệt được với lệch trục.
  - Lỗi bị bỏ cả 3 bậc được ghi là "trùng hài trục". Khi đó, nếu phổ bao không có đỉnh nào khác, app giữ kết luận của model và ghi "không có bằng chứng phổ bao … kết luận dựa vào model" (đổi chữ 25/11, luật không đổi).
  - PU (6203) bị bỏ cả 3 lỗi, vì BPFO ≈ 3,05 fr, 2BSF ≈ 3,99 fr, BPFI ≈ 4,95 fr. Trên PU, phổ bao không xác nhận được gì.
  - CWRU (6205): outer bỏ bậc 2–3, inner bỏ bậc 2–3, ball bỏ bậc 3.
  - Luật này không đổi dự đoán của model, chỉ bỏ những lần "xác nhận" vô căn cứ.

## 7. Thời gian chạy
Trên CPU mỗi đoạn mất vài giây, vì phải chạy 15 model. Ô "Số đoạn tối đa" mặc định là 6 (~5,6 s tín hiệu); đặt 0 để chạy cả file. Nên chạy thử đúng các file sẽ trình diễn trước buổi bảo vệ.

## 8. Kiểm tra nhanh
```
python demo_core.py --selftest
```
Lệnh tạo 15 model giả và dữ liệu giả rồi kiểm tra:
- Khóa công thức J2.
- Khóa vòng bi đã train.
- Tín hiệu demo trùng kho test.
- Khóa hình học 608.
- Chạy trọn một lần chẩn đoán.


## 9. Giao diện v2 và trang giới thiệu trên Vercel (thêm 24/11/2026)

### 9.1 Streamlit giao diện mới
- Cài thêm: `pip install streamlit plotly` (bản đã thử: streamlit 1.67). Nên cài trong môi trường riêng (`python -m venv .venv_demo`) để không nâng thư viện dùng chung của tensorflow/transformers.
- Chạy như cũ: `streamlit run web_demo.py`. Màu giao diện nằm trong `.streamlit/config.toml`, nên phải chạy lệnh từ thư mục `v3`.
- Logic chẩn đoán nằm trong `demo_core.py`, phần hình vẽ trong `demo_view.py`, mọi chữ trên giao diện (VI và EN) trong `texts.py`.
- Thanh bên có nút chọn ngôn ngữ (mặc định Tiếng Việt).
- Nút "Chế độ trình chiếu" ở thanh bên tắt mọi hiệu ứng, phòng khi máy yếu.
- Kết quả được giữ lại khi bấm tải file hoặc đổi tab. Bấm "Xóa kết quả" để chạy lại từ đầu.

### 9.2 Xuất kết quả chạy sẵn cho trang Vercel
1. Mở `web_export_plan.json` và **chốt** các lần chạy: loại `kind` (`unseen` hoặc `oof`), seed, SNR, số đoạn. Chốt xong thì không sửa theo kết quả.
2. Chạy `python export_web_results.py`. Script dùng chính `demo_config.json` mà web demo đã lưu.
3. Kết quả nằm ở `web_vercel/public/data/`, gồm `index.json`, file JSON của từng file và ảnh CWT. Script xuất **hết** kết quả, kể cả file sai.

### 9.3 Build và đưa lên Vercel
Cần Node.js 18.18 trở lên.
```
cd web_vercel
npm install
npm run build          # tạo thư mục out/ (trang tĩnh)
npx serve out          # xem thử ở http://localhost:3000
```
Đưa lên Vercel bằng một trong hai cách:
- **Cách A, dùng CLI:** `npm i -g vercel`, rồi chạy `vercel` (bản xem trước) hoặc `vercel --prod` (bản chính thức) trong thư mục `web_vercel`.
- **Cách B, dùng GitHub:** đẩy thư mục `web_vercel` (có cả `public/data`) lên GitHub, rồi vào vercel.com, chọn New Project và import repo. Vercel tự nhận Next.js.

Lưu ý:
- Trang Vercel là công khai. Trên trang chỉ có số đã chấm, đoạn tín hiệu rút gọn và ảnh CWT, không có model hay dữ liệu gốc.
- Nếu `index.json` có `"sample": true` (xuất với `--sample`), hoặc chưa có dữ liệu, trang sẽ hiện băng vàng "DỮ LIỆU MẪU". Đừng chia sẻ link khi băng này còn hiện.
- Trang có nút chuyển VI / EN ở đầu trang.
- Link trang nguồn của CWRU, PU và MFPT ghi từ trí nhớ; bạn kiểm tra lại trước khi chia sẻ.
