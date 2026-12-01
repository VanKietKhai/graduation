# Giàn thử vòng bi 608 (phần cứng + thu dữ liệu realtime)

Giàn thử nhỏ tạo dữ liệu rung (piezo), âm thanh (mic) và tốc độ (IR) cho đề tài
*Bearing Fault Diagnosis Using CWT and Transfer Learning* (GFA26AI23).

## Cấu trúc

| Thư mục / file | Nội dung |
|---|---|
| `firmware/giam_sat_vong_bi/` | Firmware chính ESP32: piezo 20 kHz, mic 16 kHz, rpm 4 lần/s, gửi gói nhị phân 2.000.000 baud. Đèn D2 báo tốc độ. |
| `firmware/kiem_tra_va_do_fs/` | Sketch kiểm tra cảm biến và đo fs thật, in chữ ở Serial Monitor 9600. |
| `firmware/kiem_tra_cam_bien/` | Sketch kiểm tra nhanh bản cũ (analogRead, 115200). |
| `python/web_giam_sat.py` + `.html` | Web localhost xem sóng realtime, nút cắt 10 giây, tự ghi toàn bộ lượt chạy và tự xuất khi IR dừng. Xuất WAV + ảnh CWT vào thư mục bạn chọn. |
| `python/demo_realtime.py` | Demo cho thầy: số rpm lớn, gợi ý vặn núm, sóng 100 ms, scalogram CWT realtime, dự đoán của model. |
| `python/ghi_tu_dong.py` | Xem sóng realtime, tự ghi khi motor quay, tự dừng khi IR hết xung, xuất WAV + JSON. |
| `python/wav_sang_anh.py` | Chuyển WAV sang ảnh scalogram CWT 224×224, cùng pipeline với lúc train. |
| `python/mo_hinh.py` | Nạp model CV (ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny hoặc nguyên nn.Module). |
| `python/do_fs.py` | Đo fs phía máy tính theo bộ đếm seq. |
| `python/giam_sat.py`, `python/chan_doan_file.py` | Công cụ bản trước. |
| `chay_web.command`, `chay_demo.command`, `chay_ghi.command` | Bấm đúp trên macOS để chạy demo / ghi. |
| `docs/` | Sơ đồ đi dây, ảnh xem trước demo, thông số linh kiện. |

## Đi dây (ESP32 DevKit V1 30 chân, CH340)

- **Piezo → MCP6002**, khuếch đại không đảo, nguồn 3,3 V:
  - Mức giữa 1,65 V tạo bằng 2 × 100 kΩ, có 10 µF lọc.
  - Điện trở 1 MΩ nối từ mức giữa vào chân 3.
  - Độ lợi = 1 + R_biến trở(100 kΩ) / 1 kΩ, với Rg = 1 kΩ nối tiếp 10 µF xuống GND.
  - Đầu ra đi qua 1 kΩ (thêm tụ 10 nF tùy chọn) vào **GPIO34**.
- **INMP441**: SCK → GPIO14, WS → GPIO15, SD → GPIO32, L/R → GND, VDD → 3,3 V.
- **IR khe chữ U (LM393)**: OUT → **GPIO27**, 1 xung/vòng.
- Nguồn motor (adapter 12 V + mạch PWM) **tách riêng** khỏi ESP32.

## Nạp firmware

1. Cài Arduino IDE 2.x và gói *esp32 by Espressif Systems* 3.x.
2. Chọn board **ESP32 Dev Module** và cổng `/dev/cu.usbserial-10`.
3. Đặt **Upload Speed 115200**. Ở tốc độ 921600, chip CH340 hay báo lỗi `exit status 2`.
4. Mở `giam_sat_vong_bi.ino` rồi bấm Upload.

## Đèn D2 trên board (firmware chính)

| Đèn | Ý nghĩa |
|---|---|
| Sáng liên tục | Đúng tốc độ 1.730–1.797 rpm |
| Nháy chậm | Thấp quá, vặn tăng |
| Nháy nhanh | Cao quá, vặn giảm |
| Tắt | Trục đứng yên |

## Chạy trên Mac

- Bấm đúp `chay_demo.command`. Nếu muốn có dự đoán, đặt `model.pth` cùng thư mục. Danh sách lớp mặc định là `normal,ball,inner,outer`.
- Bấm đúp `chay_ghi.command` để ghi dữ liệu. Kết quả nằm trong `du_lieu/` (WAV, JSON, ảnh tổng quan) và `du_lieu/anh_cwt/`.
- Phím trong demo: **R** bật/tắt ghi (đang ghi mà trục dừng thì tự lưu), **Q** thoát.

## Web giám sát (web_giam_sat.py)

Bấm đúp `chay_web.command`. Trình duyệt tự mở http://127.0.0.1:8608.

- **Cắt 10 giây:** bấm *Bắt đầu cắt 10 giây* khi motor đang quay. Hết 10 s tự dừng và xuất file. Sóng realtime vẫn chạy tiếp.
- **Ghi toàn bộ:** tự bắt đầu khi trục quay (≥ 100 rpm trong 1 s). Khi tắt motor và IR không còn xung trong 0,5 s thì tự dừng và xuất toàn bộ, bỏ 1,5 s cuối lúc trục đang giảm tốc.
- **Thư mục xuất:** nút *Chọn thư mục…* mở hộp chọn của macOS, hoặc gõ đường dẫn rồi bấm *Lưu đường dẫn*. Chọn nhãn lớp và mã vòng bi trước khi ghi.
- **Mỗi lần xuất** tạo thư mục `nhãn_mãvòngbi_{cat10s|toanbo}_thờigian_rpm/` gồm:
  - `piezo.wav`, `mic.wav`
  - `thong_tin.json`
  - `tong_quan.png`
  - `anh_cwt/w0000.png …`: ảnh 224×224 để train
  - `anh_cwt/loi/`: cửa sổ có mẫu lỗi, không dùng để train
- Ảnh xuất ra giống từng pixel với `wav_sang_anh.py`.
- Thử giao diện khi không có ESP32: `python3 web_giam_sat.py --gia-lap`.

## Gói dữ liệu serial

`'B' 'R' 'G' | loại (1 piezo, 2 mic, 3 rpm) | n uint16 | seq uint32 | n × int16`, little-endian, 256 mẫu/gói.
Piezo mã hóa theo (raw − 2048) × 16.

## Kết quả đo (29/11/2026)

- fs piezo = **20.000,0 Hz**, fs mic = **15.999,7 Hz**. Đo trong 646 s bằng esp_timer, 0 lần tràn bộ đệm.
- Vòng bi 608: 7 bi, d ≈ 3,969 mm, D ≈ 15 mm, fr = rpm/60.
  - BPFO = 2,574·fr
  - BPFI = 4,426·fr
  - 2BSF = 3,514·fr

## Vấn đề còn tồn tại

- Piezo thỉnh thoảng tụt về 0 V, nghi do tiếp xúc lỏng trên breadboard (cầu nối rail hàng 1, linh kiện hàng 22). Các cửa sổ lỗi được `wav_sang_anh.py` tự tách vào `loi/`.
- CWT viết bằng numpy theo thuật toán `pywt.cwt(..., 'morl')`, chưa so khớp từng số với PyWavelets. Cần đối chiếu với code CWT v3 của nhóm trước khi dùng ảnh để train.
- Model hybrid J2 (CWT + 58 đặc trưng vật lý) cần nối `trinh_dien_core.py` của nhóm vào `mo_hinh.py`.
