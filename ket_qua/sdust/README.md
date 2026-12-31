# SDUST: chấm hệ đã khóa trên máy chưa từng dùng (31/12/2026)

Luật khóa trước khi chấm: [`quy_tac_sdust.json`](../../src/model/quy_tac_sdust.json) (commit 5faaeed; commit 0570762 chỉ sửa một phép so SHA, luật giữ nguyên). Chấm một lần, 18:50–19:24 (giờ Việt Nam). SHA của luật và của bảng bản ghi nằm trong `SDUST_DA_CHAM.lock`.

Accuracy bản ghi, trung bình sạch/10/5/0 dB và 3 CNN, 450 bản ghi mỗi mức nhiễu, 10 vòng bi. Khoảng tin cậy (KTC) 95% theo vòng bi.

| Hệ | Đúng | KTC 95% | Recall bình thường / ngoài / trong / bi |
|---|---|---|---|
| CNN riêng | .414 | [.399, .426] | .472 / .420 / .801 / .000 |
| P3 riêng | .833 | [.775, .891] | .833 / 1.000 / .744 / .754 |
| **CNN + P3 (số chính)** | **.733** | [.684, .799] | .783 / 1.000 / .961 / .221 |
| CNN + P3, τ = 0,5 | .813 | [.765, .877] | .846 / 1.000 / .870 / .557 |
| Luật vật lý, không học | .791 | [.739, .843] | .028 / 1.000 / .924 / .704 |
| Luôn đoán một lớp | .300 | | |

## Kết luận theo luật đã khóa

- **H1 đạt:** CNN + P3 hơn CNN riêng .319 [.264, .380].
- **H2 đạt:** τ = 0,5 tăng recall lỗi bi .336 và tăng độ chính xác .080. τ được chọn trên HUST 6204/6205, không chọn trên SDUST.

## Phần bất lợi, phải báo kèm

- **Hệ ghép kém P3 riêng .100**, KTC [−.131, −.065]. CNN không nhận ra bản ghi lỗi bi nào và kéo P3 xuống ở lớp này. Có τ, hệ ghép vẫn không hơn P3.
- Luật vật lý không học (.791) cũng cao hơn hệ ghép không τ.
- Kết quả phụ thuộc hình học vòng bi. Tài liệu SDUST ghi 9 bi, tín hiệu cho thấy 10 bi. Số chính dùng thông số đo từ tín hiệu, đo bằng các file có nhãn lỗi trước khi chạy mô hình. Dùng thông số trong tài liệu thì hệ ghép chỉ đạt .535.
- Không có mốc khỏe của chính máy, hệ ghép còn .691 và recall bình thường còn .215.
- Chỉ có 10 vòng bi, 1 vòng khỏe. Vòng khỏe này vừa làm mốc (tải 0) vừa được chấm (tải 20/40/60), nên recall bình thường của P3 lạc quan. KTC không đo được dao động giữa các vòng bi khỏe.
- Không chấm mức 3000 vòng/phút vì phổ bao của P3 chỉ đến 1000 Hz.

Dữ liệu: [JRWang-SDUST/SDUST-Dataset](https://github.com/JRWang-SDUST/SDUST-Dataset). Repo này không kèm tín hiệu.

| File | Nội dung |
|---|---|
| `sdust_ket_qua.md`, `.csv` | Bảng đầy đủ theo nhiễu, tốc độ, mô hình, biến thể |
| `sdust_ci.csv` | Khoảng tin cậy |
| `sdust_ban_ghi.csv.gz` | Lớp đoán của từng bản ghi |
| `SDUST_DA_CHAM.lock` | Khóa: đã chấm, không chấm lại |
