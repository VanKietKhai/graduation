# Báo cáo kiểm kê dữ liệu AIP491

Tạo lúc 2026-12-01 22:39. Cửa sổ 2048 mẫu, trượt 1024, sau khi đưa về 12 kHz.

## Thư mục đã đọc

- **cwru**: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data\Source_CWRU`
- **mfpt**: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data\raw_mfpt`
- **pu**: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data\raw_pu`
- **ottawa**: `C:\Users\Admin\Downloads\Ottawa\University of Ottawa Rolling-element Dataset – Vibration and Acoustic Faults under Constant Load and Speed conditions (UORED-VAFCLS)`
- **hust**: `C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset`

## Tổng quan theo bộ dữ liệu

| Bộ | File tìm thấy | File dùng | File loại | Vòng bi | Cửa sổ | Giờ ghi | Fs gặp (Hz) |
|---|---|---|---|---|---|---|---|
| cwru | 161 | 64 | 97 | 16 | 7,460 | 0.18 | 12,000, 48,000 |
| mfpt | 24 | 20 | 4 | 20 | 890 | 0.02 | 48,828, 97,656 |
| pu | 2560 | 2319 | 241 | 29 | 104,767 | 2.58 | 64,000 |
| ottawa | 60 | 50 | 10 | 20 | 5,800 | 0.14 | 42,000 |
| hust | 99 | 57 | 42 | 19 | 6,400 | 0.15 | 51,200 |

## Theo bộ dữ liệu x lớp (chỉ file được dùng)

| dataset | label | files | bearings | windows | hours | share_of_windows_% |
|---|---|---|---|---|---|---|
| cwru | ball | 16 | 4 | 1878 | 0.045 | 1.5 |
| cwru | inner | 16 | 4 | 1877 | 0.045 | 1.5 |
| cwru | normal | 4 | 1 | 409 | 0.01 | 0.33 |
| cwru | outer | 28 | 7 | 3296 | 0.079 | 2.63 |
| mfpt | normal | 3 | 3 | 207 | 0.005 | 0.17 |
| mfpt | outer | 10 | 10 | 445 | 0.011 | 0.36 |
| mfpt | inner | 7 | 7 | 238 | 0.006 | 0.19 |
| pu | normal | 480 | 6 | 21688 | 0.535 | 17.31 |
| pu | outer | 959 | 12 | 43303 | 1.069 | 34.55 |
| pu | inner | 880 | 11 | 39776 | 0.981 | 31.74 |
| ottawa | normal | 20 | 20 | 2320 | 0.056 | 1.85 |
| ottawa | inner | 10 | 5 | 1160 | 0.028 | 0.93 |
| ottawa | outer | 10 | 5 | 1160 | 0.028 | 0.93 |
| ottawa | ball | 10 | 5 | 1160 | 0.028 | 0.93 |
| hust | ball | 12 | 4 | 1180 | 0.028 | 0.94 |
| hust | inner | 15 | 5 | 1740 | 0.042 | 1.39 |
| hust | normal | 15 | 5 | 1740 | 0.042 | 1.39 |
| hust | outer | 15 | 5 | 1740 | 0.042 | 1.39 |

## Số vòng bi mỗi lớp (điểm mấu chốt cho chia fold)

| Bộ | normal | outer | inner | ball |
|---|---|---|---|---|
| cwru | 1 | 7 | 4 | 4 |
| mfpt | 3 | 10 | 7 | 0 |
| pu | 6 | 12 | 11 | 0 |
| ottawa | 20 | 5 | 5 | 5 |
| hust | 5 | 5 | 5 | 4 |

Danh sách vòng bi ball:

- cwru: B_14, B_21, B_28, B_7
- ottawa: 11, 12, 13, 14, 15
- hust: 6205_B5, 6206_B6, 6207_B7, 6208_B8

## File bị loại

| Bộ | Lý do | Số file |
|---|---|---|
| cwru | bản DE48 (thí nghiệm trùng với DE12) | 52 |
| cwru | kênh FE (chỉ dùng drive-end) | 45 |
| hust | lỗi kép (IO/IB/OB) | 42 |
| mfpt | ngoài thư mục 1-4 (bộ phân tích/không gán nhãn) | 4 |
| ottawa | lớp cage (C) không thuộc 4 lớp | 10 |
| pu | file lỗi đã biết | 1 |
| pu | vòng bi lỗi kép (KB) | 240 |

## PU: chi tiết vòng bi

Tìm thấy 29 vòng bi dùng được: K001 (normal, 80 file), K002 (normal, 80 file), K003 (normal, 80 file), K004 (normal, 80 file), K005 (normal, 80 file), K006 (normal, 80 file), KA01 (outer, 80 file), KA03 (outer, 80 file), KA04 (outer, 80 file), KA05 (outer, 80 file), KA06 (outer, 80 file), KA07 (outer, 80 file), KA08 (outer, 79 file), KA09 (outer, 80 file), KA15 (outer, 80 file), KA16 (outer, 80 file), KA22 (outer, 80 file), KA30 (outer, 80 file), KI01 (inner, 80 file), KI03 (inner, 80 file), KI04 (inner, 80 file), KI05 (inner, 80 file), KI07 (inner, 80 file), KI08 (inner, 80 file), KI14 (inner, 80 file), KI16 (inner, 80 file), KI17 (inner, 80 file), KI18 (inner, 80 file), KI21 (inner, 80 file)

Tài liệu cũ ghi CV chỉ có 24 vòng bi PU: phần chênh lệch là các vòng bi từng nằm trong tập test cũ hoặc bị loại lúc chia fold; cần đối chiếu với file fold cũ trước khi chốt.

## Ottawa: tốc độ ghi từng file

| File | Lớp | Vòng bi | Trạng thái | rpm |
|---|---|---|---|---|
| B_11_1.mat | ball | 11 | 1 | 1709 |
| B_11_2.mat | ball | 11 | 2 | 1709 |
| B_12_1.mat | ball | 12 | 1 | 1720 |
| B_12_2.mat | ball | 12 | 2 | 1720 |
| B_13_1.mat | ball | 13 | 1 | 1725 |
| B_13_2.mat | ball | 13 | 2 | 1725 |
| B_14_1.mat | ball | 14 | 1 | 1736 |
| B_14_2.mat | ball | 14 | 2 | 1736 |
| B_15_1.mat | ball | 15 | 1 | 1720 |
| B_15_2.mat | ball | 15 | 2 | 1722 |
| H_10_0.mat | normal | 10 | 0 | 1796 |
| H_11_0.mat | normal | 11 | 0 | 1709 |
| H_12_0.mat | normal | 12 | 0 | 1720 |
| H_13_0.mat | normal | 13 | 0 | 1725 |
| H_14_0.mat | normal | 14 | 0 | 1736 |
| H_15_0.mat | normal | 15 | 0 | 1720 |
| H_16_0.mat | normal | 16 | 0 | 1780 |
| H_17_0.mat | normal | 17 | 0 | 1800 |
| H_18_0.mat | normal | 18 | 0 | 1780 |
| H_19_0.mat | normal | 19 | 0 | 1785 |
| H_1_0.mat | normal | 1 | 0 | 1819 |
| H_20_0.mat | normal | 20 | 0 | 1778 |
| H_2_0.mat | normal | 2 | 0 | 1800 |
| H_3_0.mat | normal | 3 | 0 | 1790 |
| H_4_0.mat | normal | 4 | 0 | 1789 |
| H_5_0.mat | normal | 5 | 0 | 1799 |
| H_6_0.mat | normal | 6 | 0 | 1818 |
| H_7_0.mat | normal | 7 | 0 | 1880 |
| H_8_0.mat | normal | 8 | 0 | 1948 |
| H_9_0.mat | normal | 9 | 0 | 1800 |
| I_1_1.mat | inner | 1 | 1 | 1819 |
| I_1_2.mat | inner | 1 | 2 | 1819 |
| I_2_1.mat | inner | 2 | 1 | 1800 |
| I_2_2.mat | inner | 2 | 2 | 1790 |
| I_3_1.mat | inner | 3 | 1 | 1790 |
| I_3_2.mat | inner | 3 | 2 | 1790 |
| I_4_1.mat | inner | 4 | 1 | 1789 |
| I_4_2.mat | inner | 4 | 2 | 1792 |
| I_5_1.mat | inner | 5 | 1 | 1799 |
| I_5_2.mat | inner | 5 | 2 | 1795 |
| O_10_1.mat | outer | 10 | 1 | 1796 |
| O_10_2.mat | outer | 10 | 2 | 1796 |
| O_6_1.mat | outer | 6 | 1 | 1818 |
| O_6_2.mat | outer | 6 | 2 | 1818 |
| O_7_1.mat | outer | 7 | 1 | 1880 |
| O_7_2.mat | outer | 7 | 2 | 2190 |
| O_8_1.mat | outer | 8 | 1 | 1948 |
| O_8_2.mat | outer | 8 | 2 | 1945 |
| O_9_1.mat | outer | 9 | 1 | 1800 |
| O_9_2.mat | outer | 9 | 2 | 1800 |

## Cảnh báo (9)

- [TRÙNG FILE] mfpt/MFPT Fault Data Sets\4 - Seven Inner Race Fault Conditions\InnerRaceFault_vload_7.mat, mfpt/MFPT Fault Data Sets\5 - Analyses\InnerRaceFault_vload_7.mat
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\1_Healthy\H_7_0.mat: tốc độ ghi 1880 rpm, lệch +7.4% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\1_Healthy\H_8_0.mat: tốc độ ghi 1948 rpm, lệch +11.3% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\3_Outer_Race_Faults\O_7_1.mat: tốc độ ghi 1880 rpm, lệch +7.4% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\3_Outer_Race_Faults\O_7_2.mat: tốc độ ghi 2190 rpm, lệch +25.1% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\3_Outer_Race_Faults\O_8_1.mat: tốc độ ghi 1948 rpm, lệch +11.3% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [TỐC ĐỘ] ottawa/3_MatLab_Raw_Data_Files (.mat)\3_Outer_Race_Faults\O_8_2.mat: tốc độ ghi 1945 rpm, lệch +11.1% so với 1750 rpm (lần trước đã bỏ O_7_2 vì lý do này)
- [NHIỀU NHÃN/1 VÒNG BI] ottawa: 1, 10, 11, 12, 13, 14, 15, 2, 3, 4, 5, 6, 7, 8, 9 -> khi chia fold phải giữ các file của cùng vòng bi ở chung một fold
- [1 VÒNG BI] cwru/normal: cả lớp chỉ đến từ 1 vòng bi (Normal)
