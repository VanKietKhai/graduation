# Hướng dẫn chạy adapt_rig.py (phần mở rộng: thích nghi với giàn 608)

**Kết quả chính thức trên giàn vẫn là zero-shot của `score_rig.py`.** Script này là phần mở rộng, báo cáo riêng. Nó trả lời một câu hỏi: nếu cho model "làm quen" với vài vòng bi của giàn, model có đoán tốt hơn trên **các vòng bi khác** của cùng giàn không.

## Điều kiện trước khi chạy

1. Đã thu đủ dữ liệu theo giao thức: 8 vòng bi b01–b08, mỗi lớp 2 vòng bi. Số thứ tự phải **xen kẽ** để mỗi nửa có đủ 4 lớp, ví dụ b01/b02 normal, b03/b04 outer, b05/b06 inner, b07/b08 ball. Nếu không đủ, script sẽ dừng và báo.
2. Đã chạy `score_rig.py` **một lần** và có thư mục kết quả (chứa `rig_608_results.json` và `rig_608_segments.csv`). Không có thư mục này thì script từ chối chạy.
3. Dùng đúng thư mục ghi âm và đúng 15 model J2 như lúc chấm zero-shot. Script kiểm tra sha256 của từng file WAV và từng model.

## Lệnh chạy (Windows cmd, trong thư mục v3)

```
python adapt_rig.py --models <thư mục models_j2> --rig rig_608.json --data C:\AIP491\du_lieu_608 --zero-shot <thư mục kết quả score_rig> --out <thư mục MỚI>
```

Kiểm tra code trước bằng dữ liệu giả: `python adapt_rig.py --selftest` (khoảng 10–15 phút trên CPU).

## Script làm gì

- **Chia theo vòng bi, 2 chiều, chốt sẵn:** chiều A mồi trên b01/b03/b05/b07 rồi chấm b02/b04/b06/b08; chiều B ngược lại. Hai lần lắp và hai tốc độ của cùng một vòng bi luôn nằm cùng một bên. Ghép A và B thì mỗi vòng bi được chấm đúng một lần.
- **4 mức so sánh** trên cùng 15 model, cùng đoạn 10 cửa sổ như `score_rig.py`:
  - **M0** zero-shot. Script tính lại và so với file của `score_rig.py`. Lệch quá 0,001 thì dừng ngay, trước khi thích nghi.
  - **M1-1file:** AdaBN từ **1 file piezo của 1 vòng bi lành** ở nửa mồi (file đầu tiên theo tên, ví dụ `normal_b01_lap1_...`), không dùng nhãn, α = 0,5. ConvNeXt dùng LayerNorm nên giữ nguyên như M0.
  - **M1:** AdaBN trên toàn bộ nửa mồi, chuẩn hoá lại 58 đặc trưng vật lý trên nửa mồi, không dùng nhãn.
  - **M2:** M1 cộng train lại riêng lớp cuối (head[1]) bằng nhãn nửa mồi. Công thức cố định: CE cân bằng lớp, AdamW lr 1e-3, wd 1e-4, 20 epoch, batch 128, seed 42, không early stop.
- **"Có ích"** khi macro-F1 (model) tăng ít nhất 0,05 so với M0 ở **cả hai** chiều.
- File trong `nhieu/` không bao giờ dùng để mồi, chỉ được chấm ở chiều có vòng bi đó trong nửa chấm.
- Mọi siêu tham số là hằng số trong code, không có tham số dòng lệnh để chỉnh. Không chấm HUST.

## Kết quả

Trong `--out`: `adapt_rig_results.md` (bảng đọc được), `.json`, `adapt_rig_segments.csv` (từng đoạn) và `cache/` (ảnh CWT dạng uint8, khoảng 5 GB cho 32 file 1,5 phút). Đọc **bảng theo từng vòng bi** trước các con số trung bình, vì mỗi lớp chỉ có 2 vòng bi. Script chỉ chạy một lần vào một `--out`; muốn chạy lại vì lỗi kỹ thuật thì dùng thư mục mới và ghi lý do.

Thời gian ước tính: mỗi model chạy xuôi khoảng 6 lượt qua toàn bộ cửa sổ. Trên GPU (RTX 3050 Ti hoặc Kaggle T4) nên mất khoảng 30–90 phút; trên CPU sẽ rất lâu.

## Dùng model đã thích nghi trong demo (tùy chọn)

- `adapt_rig.py` **chỉ lưu** `adapted_model.pt` vào `--out` khi có ít nhất một mức "có ích" ở cả hai chiều. Nếu nhiều mức cùng có ích, quy tắc đã chốt trước là chọn mức có mức tăng ở chiều kém hơn là lớn nhất; nếu bằng nhau thì chọn mức đơn giản hơn. Không mức nào có ích thì không lưu gì, và demo vẫn chạy zero-shot.
- Model được lưu là bản của **chiều A** (đã mồi trên b01/b03/b05/b07). Vì vậy trong demo nó **chỉ được chẩn đoán b02/b04/b06/b08**. Chọn file của vòng bi khác thì trang demo báo lỗi và không chạy.
- Cách dùng: chép `adapted_model.pt` vào cạnh `web_demo.py` (hoặc điền đường dẫn ở mục "Model đã thích nghi" trong thanh bên). Trong tab "File giàn 608", bật công tắc **"Dùng model đã thích nghi với giàn (mở rộng)"**. Kết quả sẽ hiện kèm khung vàng ghi rõ đây là model đã thích nghi, không phải kết quả chính thức.
- Model này chỉ dùng cho bản thu giàn 608. File HUST, CWRU... luôn chạy bằng J2 gốc.

## Chạy thử trên HUST (trước khi có dữ liệu giàn)

**Đây là thí nghiệm phụ, có nhãn, làm SAU khi HUST đã chấm chính thức.** Số chính thức J2 trên HUST vẫn là 0,550 (EffNet-B0), không bị thay. Mục đích là xem công thức thích nghi (M1-1file, M1, M2) hoạt động thế nào trên một giàn lạ đã biết, trước khi có dữ liệu giàn 608.

- **Chia theo cỡ vòng bi** (chữ số trong tên file, ví dụ `I500` là 6205). Chiều A: mồi trên 6204/6206/6208, chấm 6205/6207. Chiều B: ngược lại. Mọi mức tải (0/2/4) và mọi mức nhiễu của một vòng bi luôn nằm cùng một bên. Mỗi nửa phải đủ 4 lớp, nếu thiếu thì script dừng.
- **Dữ liệu giống hệt lúc chấm chính thức:** cùng 19 khối HUST, 6 mức nhiễu (sạch, +10, +5, 0, −5, −10 dB), cùng bể 130 file nhiễu và seed 42. Chấm theo đoạn 10 cửa sổ như `train.py`.
- **M0 phải tái tạo đúng số chính thức:** EffNet-B0 0,550 (và từng fold .535/.547/.555/.535/.531), ConvNeXt 0,545, ResNet18 0,526, sai lệch tối đa 0,003. Nếu lệch, script dừng trước khi thích nghi. Lý do thường gặp là sai thư mục HUST, sai thư mục nhiễu hoặc sai bộ model.
- File M1-1file là file lành **sạch** đầu tiên theo tên ở nửa mồi (ví dụ `N400` ở chiều A).
- Không lưu model thích nghi nào cho demo ở chế độ này.

Lệnh (Windows cmd, trong thư mục v3):

```
python adapt_rig.py --hust --models <thư mục models_j2> --hust-dir "C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset" --noise "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master" --out <thư mục MỚI>
```

Muốn nhanh hơn thì thêm `--backbones efficientnet_b0` để chỉ chạy model chính. Thời gian: khoảng 38.400 cửa sổ. Phần tạo ảnh CWT chạy trên CPU, có thể mất 30–60 phút; phần model trên GPU khoảng 1–2 giờ nếu chạy cả 3 backbone. Bộ nhớ đệm khoảng 6 GB.

Kết quả: `adapt_hust_results.md` / `.json` và `adapt_hust_segments.csv`, có thêm bảng macro-F1 theo từng mức SNR.
