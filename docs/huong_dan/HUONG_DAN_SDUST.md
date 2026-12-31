# Chấm hệ cuối trên máy mới SDUST (một lần)

Luật khóa: [`src/model/quy_tac_sdust.json`](../../src/model/quy_tac_sdust.json), đưa lên GitHub **trước** khi chấm. Trạng thái: đã chấm một lần ngày 31/12/2026, không chấm lại. Kết quả: [ket_qua/sdust](../../ket_qua/sdust/README.md).

## Dữ liệu

- Nguồn: `github.com/JRWang-SDUST/SDUST-Dataset` (Đại học KH&CN Sơn Đông). Bài cần trích dẫn: Wang và cộng sự, Knowledge-Based Systems 284 (2024) 111285. Chưa dùng ở bất kỳ bước train hay chọn mô hình nào.
- 10 vòng bi ghi mã 6205: 1 khỏe, 3 lỗi vòng trong, 3 vòng ngoài, 3 lỗi bi. 25,6 kHz, mỗi file 41 giây.
- Dùng cảm biến trên thân ổ đỡ, trục thẳng đứng (kênh `zcjshang:+Z`), đưa về 12 kHz như kho chính.
- Chấm: 5 tốc độ (1000, 1500, 1800, 2000, 2500 v/ph) × 3 tải (20, 40, 60) × 10 vòng bi × 3 bản ghi = 450 bản ghi mỗi mức nhiễu.
- Nền khỏe của P3: vòng bi khỏe ở tải 0. Tải 0 không dùng để chấm cho lớp nào.
- Bỏ 3000 v/ph: P3 đã khóa chỉ giữ phổ bao đến 1000 Hz nên không tính được ở tốc độ này. Bỏ file thay đổi tốc độ và file 1797 v/ph (không có trong bảng chế độ đo của tài liệu).

## Tài liệu gốc ghi sai số bi

| Bậc so với tốc độ trục | Đo từ tín hiệu (trung vị 72 file mỗi loại) | Tính với 9 bi, 7,938 mm (tài liệu) | Tính với 10 bi, d/D = 0,178 |
|---|---|---|---|
| Vòng ngoài (BPFO) | 4,110 | 3,572 | 4,110 |
| Vòng trong (BPFI) | 5,878 | 5,428 | 5,890 |
| Vòng cách (FTF) | 0,410 | 0,397 | 0,411 |

BPFO + BPFI luôn bằng số bi, đo được 9,99. Kết quả chính dùng thông số đo từ tín hiệu, bản theo tài liệu được báo cáo kèm. Phép đo này dùng nhãn lỗi và làm trước khi chạy mô hình, cần nêu rõ trong báo cáo. CNN không dùng thông số này.

## Giả thuyết đăng ký trước

- **H1:** CNN + P3 cao hơn CNN riêng, khoảng tin cậy 95% của hiệu nằm trên 0.
- **H2:** τ = 0,5 tăng tỉ lệ nhận đúng lỗi bi của hệ ghép, độ chính xác giảm không quá 1 điểm.

Kết quả được công bố nguyên văn kể cả khi thấp. Không đổi mô hình, τ, tỉ lệ ghép hay hai số chính .778 và .730 sau khi thấy kết quả.

## Cách chạy

Tạo kho (bỏ qua nếu dùng gói đã đóng sẵn): `python src/pipeline/tao_kho_sdust.py --goc SDUST-Dataset --out store_sdust`

```
set AIP491_PIPELINE=<thư mục pipeline>
python cham_sdust.py --kiem --store <store_v41> --kho <store_sdust> --runs <result> --p3 <result>\p3_pilot --noise-split <noise_split.json>
```

`--kiem` kiểm tra SHA256 của code, dữ liệu, 15 trọng số, P3 và đo tốc độ, không in điểm. Khi thấy `KIEM TRA DAT` thì chạy lại, đổi `--kiem` thành `--cham`. Nếu máy tắt giữa chừng, chạy lại đúng lệnh `--cham`; phần đã xong được giữ. Chấm xong thì script từ chối chấm lần hai.

## Giới hạn

- Chỉ 10 vòng bi, trong đó 1 vòng khỏe, nên khoảng tin cậy thô.
- Vòng khỏe vừa làm nền cho P3 (tải 0) vừa được chấm (tải 20, 40, 60), nên tỉ lệ nhận đúng lớp bình thường của P3 lạc quan.
- CWRU trong tập train cũng ghi mã 6205, nên đây là máy mới nhưng cỡ vòng bi gần với dữ liệu đã học.
