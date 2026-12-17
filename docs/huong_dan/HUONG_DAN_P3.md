# Hướng dẫn chạy pilot P3 (nhánh bổ sung cho CWT-CNN v6)

P3 KHÔNG thay CWT-CNN. Nó đọc lại kết quả v6 đã có (preds_test.csv.gz), tính đặc trưng phổ bao theo bậc lỗi trên CPU,
rồi gộp 1:1 với v6 theo bản ghi (22 cửa sổ ≈ 2 giây). Không train lại CNN, không sửa file nào trong thư mục run.

## Bước L0_CAPNHAT_P3 – chép file
Chép 3 file vào `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\` (cùng chỗ với chi_so_ban_ghi.py):
- `p3_dac_trung.py` (MỚI)
- `p3_pilot.py` (MỚI)
- `selftest_model.py` (SỬA: thêm 13 kiểm tra P3)

Kiểm tra (khoảng 4–6 phút, CPU):
```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
python selftest_model.py
```
Phải thấy `SELFTEST MODEL PASS (180 kiem tra)`.

## Bước L9_P3_PILOT – chạy pilot (CPU, ước tính 30–90 phút tùy máy)
```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
python p3_pilot.py --store <thu muc store_v41> --runs result --out result\p3_pilot
```
- `--runs result`: thư mục có 15 run v6 (`*_bal0_hyb1_v6_r0..r4`), như lúc chạy chi_so_ban_ghi.py.
- Bước đầu tiên script tự kiểm tra v6 riêng phải ra đúng .718 / .712 / .708. Sai thì dừng (thường do trỏ sai thư mục).
- Đặc trưng được lưu trong `result\p3_pilot\cache\`; nếu máy tắt giữa chừng, chạy lại cùng lệnh sẽ tiếp tục nhanh.
- Không đổi tham số sau khi đã có `pre_registration_p3.json` (script sẽ từ chối). Muốn thử khác = pilot mới, `--out` khác, và phải ghi rõ trong báo cáo.

## Kết quả cần gửi lại
- `result\p3_pilot\p3_ket_qua.md` (dán nội dung là đủ)
- `result\p3_pilot\pre_registration_p3.json`

Quy tắc đã chốt: Δ = (gộp − v6), trung bình 3 mô hình. Nếu Δ ≥ +0,03 và tăng ở ≥ 10/15 cặp (mô hình, vòng) thì ĐI TIẾP. Nếu 0 < Δ < 0,03 thì GHI NHẬN. Nếu Δ ≤ 0 thì DỪNG.

## Khác kế hoạch (một điểm, đã ghi trong file kết quả)
Bản ghi train của P3 dùng cửa sổ SAU khi giới hạn PU (`pu_cap_mask`, giống val), để vừa sức CPU. v6 (balance off) dùng toàn bộ cửa sổ train.
Vì mỗi bộ dữ liệu được tính trọng số bằng nhau, ảnh hưởng là nhỏ. Test KHÔNG giới hạn: dùng đúng mọi bản ghi mà v6 đã chấm.

## Bước L10_P3_KHOA_CI – khóa kết quả P3 và tính khoảng tin cậy (CPU, khoảng 1 phút)
Chép thêm `p3_khoa_ci.py` (MỚI) và `selftest_model.py` (SỬA, giờ là 180 kiểm tra) vào `code\`.
```
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
python p3_khoa_ci.py --p3 result\p3_pilot --runs result --store "C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41"
```
- Lần đầu: ghi `result\p3_pilot\P3_KHOA.json` (SHA256 của 5 file kết quả, 15 file preds v6, 2 file code P3).
- Các lần sau: chỉ kiểm tra lại. Có file nào bị sửa thì script dừng. File khóa không bao giờ bị ghi đè.
- Bootstrap: lấy mẫu lại theo vòng bi, trong từng (vòng, bộ dữ liệu), 2000 lần, seed 2026. Ghép cặp: cùng một tập vòng bi dùng cho v6, P3, gộp và cho cả 3 mô hình.
- Kết quả: `result\p3_pilot\p3_ci.md` (dán nội dung cho Claude).
