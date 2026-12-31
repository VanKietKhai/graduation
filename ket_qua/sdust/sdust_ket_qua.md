# SDUST (máy chưa từng dùng), chấm một lần

**CNN + P3 đúng 73,3% bản ghi** (CNN riêng 41,4%, P3 riêng 83,3%, luôn đoán một lớp 30,0%). Trung bình 3 CNN, 4 mức nhiễu sạch/10/5/0 dB, 10 vòng bi, 450 bản ghi mỗi mức nhiễu. Hình học chính: do.

- H1 (ghép tốt hơn CNN, khoảng tin cậy của hiệu không chứa 0): **ĐẠT**, hiệu 31,9 điểm [26,4; 38,0].
- H2 (τ = 0,5 tăng recall bi, độ chính xác giảm không quá 1 điểm): **ĐẠT**, recall bi 33,6 điểm, độ chính xác 8,0 điểm.

| Hệ | Đúng (%) | Cân bằng lớp (%) | Macro-F1 (%) | Bình thường | Vòng ngoài | Vòng trong | Bi |
|---|---|---|---|---|---|---|---|
| CNN riêng | 41,4 | 42,3 | 32,6 | 47,2 | 42,0 | 80,1 | 0,0 |
| P3 riêng | 83,3 | 83,3 | 80,9 | 83,3 | 100,0 | 74,4 | 75,4 |
| CNN + P3 (chính) | 73,3 | 74,1 | 68,6 | 78,3 | 100,0 | 96,1 | 22,1 |
| CNN, τ = 0,5 | 41,1 | 44,5 | 35,6 | 61,5 | 31,8 | 76,3 | 8,4 |
| CNN + P3, τ = 0,5 | 81,3 | 81,8 | 78,8 | 84,6 | 100,0 | 87,0 | 55,7 |
| CNN + P3, không dùng nền khỏe của máy | 69,1 | 61,2 | 56,9 | 21,5 | 100,0 | 99,9 | 23,3 |
| P3, không dùng nền khỏe của máy | 80,6 | 68,6 | 67,3 | 8,9 | 100,0 | 100,0 | 65,6 |
| CNN + P3, hình học phụ | 53,5 | 59,9 | 51,4 | 91,9 | 61,5 | 70,2 | 16,0 |
| P3, hình học phụ | 60,4 | 64,7 | 57,9 | 86,1 | 80,7 | 18,7 | 73,3 |
| Luật vật lý, không học | 79,1 | 66,4 | 64,2 | 2,8 | 100,0 | 92,4 | 70,4 |

## Đúng (%) theo mức nhiễu

| Hệ | clean | 10 | 5 | 0 | -5 | -10 |
|---|---|---|---|---|---|---|
| CNN riêng | 38,3 | 40,1 | 41,9 | 45,1 | 51,9 | 55,0 |
| P3 riêng | 83,1 | 83,3 | 84,7 | 82,0 | 70,4 | 52,4 |
| CNN + P3 (chính) | 71,8 | 73,3 | 74,6 | 73,5 | 67,6 | 49,4 |
| CNN, τ = 0,5 | 38,1 | 41,0 | 41,3 | 44,1 | 48,1 | 51,6 |
| CNN + P3, τ = 0,5 | 79,6 | 81,5 | 82,5 | 81,5 | 77,8 | 55,7 |
| CNN + P3, không dùng nền khỏe của máy | 72,2 | 70,2 | 68,7 | 65,3 | 66,5 | 58,3 |
| P3, không dùng nền khỏe của máy | 81,6 | 81,3 | 80,9 | 78,4 | 72,7 | 54,9 |
| CNN + P3, hình học phụ | 50,5 | 50,0 | 53,9 | 59,6 | 57,2 | 50,4 |
| P3, hình học phụ | 59,6 | 60,2 | 62,2 | 59,8 | 48,9 | 39,1 |
| Luật vật lý, không học | 79,8 | 79,3 | 79,6 | 77,8 | 69,3 | 51,8 |

## Đúng (%) theo tốc độ (v/ph)

| Hệ | 1000 | 1500 | 1800 | 2000 | 2500 |
|---|---|---|---|---|---|
| CNN riêng | 49,0 | 48,3 | 44,9 | 43,1 | 21,4 |
| P3 riêng | 61,7 | 86,1 | 91,7 | 96,4 | 80,6 |
| CNN + P3 (chính) | 62,4 | 70,5 | 76,9 | 69,6 | 87,1 |
| CNN, τ = 0,5 | 42,2 | 47,2 | 49,2 | 42,7 | 24,2 |
| CNN + P3, τ = 0,5 | 64,1 | 86,0 | 90,4 | 80,4 | 85,6 |
| CNN + P3, không dùng nền khỏe của máy | 61,6 | 66,9 | 70,6 | 63,3 | 83,1 |
| P3, không dùng nền khỏe của máy | 62,5 | 77,2 | 84,4 | 87,8 | 90,8 |
| CNN + P3, hình học phụ | 28,6 | 59,2 | 56,8 | 56,2 | 66,8 |
| P3, hình học phụ | 18,9 | 63,6 | 66,4 | 78,6 | 74,7 |
| Luật vật lý, không học | 56,1 | 81,7 | 86,7 | 82,8 | 88,3 |

## Đúng (%) theo mô hình

| Hệ | resnet18 | efficientnet_b0 | convnext_tiny |
|---|---|---|---|
| CNN riêng | 38,5 | 32,4 | 53,2 |
| CNN + P3 (chính) | 74,9 | 73,1 | 71,8 |
| CNN, τ = 0,5 | 35,5 | 34,3 | 53,5 |
| CNN + P3, τ = 0,5 | 82,2 | 83,3 | 78,3 |
| CNN + P3, không dùng nền khỏe của máy | 70,3 | 68,9 | 68,1 |
| CNN + P3, hình học phụ | 58,7 | 38,0 | 63,8 |

## Khoảng tin cậy 95% (bootstrap theo vòng bi, phân tầng theo lớp, B = 2000, seed 2026)

| Chỉ số | Ước lượng | 95% |
|---|---|---|
| CNN riêng | 41,4 | [39,9; 42,6] |
| P3 riêng | 83,3 | [77,5; 89,1] |
| CNN + P3 | 73,3 | [68,4; 79,9] |
| CNN + P3, τ | 81,3 | [76,5; 87,7] |
| Luật vật lý | 79,1 | [73,9; 84,3] |
| (CNN + P3) trừ CNN | 31,9 | [26,4; 38,0] |
| (CNN + P3) trừ P3 | -10,0 | [-13,1; -6,5] |

Khoảng tin cậy rất thô: chỉ có 10 vòng bi, trong đó 1 vòng khỏe. Vòng khỏe đó vừa làm nền cho P3 (tải 0), vừa được chấm (tải 20/40/60), nên recall bình thường của P3 là lạc quan. CWRU trong tập train cũng ghi mã 6205.
