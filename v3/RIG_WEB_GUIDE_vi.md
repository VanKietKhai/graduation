# Dùng giàn 608 trong web demo (ghép với thư mục giàn của nhóm)

Web demo (`streamlit run web_demo.py`) nay nhận dữ liệu giàn theo 3 cách. Cả 3 cách chỉ đưa **piezo.wav** vào 15 model J2 qua đúng đường `source_from_rig` như trước. Ảnh `anh_cwt/` và `model.pth` của nhóm giàn **không** được dùng, vì CWT của nhóm (morl, scale 1..64) khác CWT lúc train J2.

Cài thêm một lần trên Asus: `pip install pyserial` (chỉ cần cho trang Trực tiếp).

## 1. Tab "File giàn 608": mở thẳng thư mục xuất của web giàn

- Trang **Từ file**, chọn tab giàn, chọn **Thư mục xuất của web giàn**.
- Dán đường dẫn thư mục chứa các thư mục `<nhãn>_<vòng bi>_cat10s|toanbo_<thời gian>_<rpm>rpm/`, hoặc dán một thư mục xuất. Muốn khỏi dán lại thì lưu vào ô "Thư mục xuất của web giàn" ở mục Đường dẫn.
- Chọn bản thu. Dòng dưới hiện fs, rpm (min/max), nhãn và vòng bi đọc từ `thong_tin.json`. Bấm **Chẩn đoán file giàn**.
- Vẫn tải được file như cũ (WAV + JSON). JSON có thể là JSON v3 (`fs`, `rpm`, `label`) hoặc `thong_tin.json` của web giàn.

Web hiện cảnh báo, **không chặn**, khi:
- rpm ngoài dải 1730–1797 (±1%);
- rpm trôi quá 1% (từ `rpm_min`/`rpm_max`);
- có gói mất (số đếm của web giàn tính từ lúc kết nối, không riêng cho bản thu);
- nhãn là `thu` hoặc để trống (chẩn đoán không có nhãn thật);
- có mẫu piezo lỗi: dưới 0,05 V, trên 3,05 V, hoặc không chia hết cho 16. Đây là cùng luật với web giàn, nghi dây lỏng trên breadboard. Giao thức chấm đã khóa ngày 26/11, nên các mẫu này **vẫn được giữ** khi chấm. Sửa dây rồi thu lại.

Chế độ "model đã thích nghi" lấy mã vòng bi từ `ma_vong_bi` trong `thong_tin.json`.

## 2. Thu chính thức: `import_rig_exports.py`

`score_rig.py` và `adapt_rig.py` cần tên chuẩn `<lớp>_b<id>_lap<n>_<rpm>rpm_piezo.wav` + JSON. Thư mục xuất không biết số lần lắp (lap) và buổi thu, nên cần một bảng nhỏ:

1. `python import_rig_exports.py --src D:\xuat_gian --dst C:\AIP491\du_lieu_608`
   Lần đầu, script tạo `D:\xuat_gian\lap_map.csv`, mỗi bản xuất một dòng.
2. Mở bằng Excel và điền các cột:
   - `lap`: 1 hoặc 2.
   - `session`: để trống là buổi chính; `nhieu` là buổi nhiễu; `kiem_tra` là file kt.
   - `name`: chỉ dùng cho `kiem_tra`, ví dụ `kt3_b01_gain11`.
   - `gain`: tùy chọn.
   - `include`: đặt 0 cho lượt chạy thử.
   - `nhan`: chỉ được điền khi web giàn để trống nhãn; không đổi được nhãn đã có.
3. Chạy lại cùng lệnh. Đây là chạy thử: script in kế hoạch, cảnh báo và lỗi, chưa chép gì.
4. Hết lỗi thì thêm `--apply`. Script chép nguyên byte WAV (piezo và mic, kèm sha256 trong JSON) vào `du_lieu_608/`, `nhieu/` hoặc `kiem_tra/`. Script không bao giờ ghi đè, và ghi thêm vào `import_log.csv`.
5. Điền `so_ghi.csv` như giao thức. Web giàn chỉ lưu rpm trung vị/min/max, không có các mốc 0/30/60/90 s. Sau đó chạy `check_recordings.py` (cho `kiem_tra/`) và `score_rig.py` **một lần**.

## 3. Trang "Trực tiếp" (Windows, Asus)

1. **Tắt web/script của nhóm giàn trước.** Mỗi cổng COM chỉ một chương trình mở được.
2. Cắm ESP32 (driver CH340). Trang **Trực tiếp**, chọn cổng COM (lệnh `python rig_live.py --ports` cũng liệt kê được), bấm **Kết nối**.
3. Trang hiện:
   - số rpm, màu xanh khi đúng dải;
   - sóng piezo (V) và mic 0,25 s;
   - rpm 60 s gần nhất;
   - số gói và số gói mất.
   Trang tự cập nhật mỗi giây.
4. Vặn motor vào dải. Khi đã quay liên tục ít nhất 10 s, bấm **Chẩn đoán 10 s gần nhất**. Có thể chọn nhãn thật để hiện đúng/sai.
5. Kết quả hiện như tab File, kèm nút tải đoạn 10 s (WAV + JSON chuẩn v3) để lưu lại.
6. Chưa có ESP32 thì chọn **Giả lập** để tập thao tác. Tín hiệu giả lập không nói gì về độ chính xác của model.

Trang này chỉ để trình diễn. Kết quả chính thức trên giàn vẫn là `score_rig.py` chạy trên các file đã thu.

## Kiểm tra code

```
python rig_live.py --selftest
python import_rig_exports.py --selftest
python check_recordings.py --selftest
```
