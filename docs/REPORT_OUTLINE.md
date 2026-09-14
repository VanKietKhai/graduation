# Khung báo cáo tốt nghiệp

| Phần | Nội dung chính | Owner viết chính | Minh chứng cần chèn |
|---|---|---|---|
| Tóm tắt | Bài toán, cách tiếp cận CWT + Transfer Learning, kết quả chính | Khải | 1 bảng kết quả final |
| Chương 1 - Giới thiệu | Bối cảnh bảo trì dự đoán, vấn đề, mục tiêu, phạm vi, đóng góp | Khải | Sơ đồ pipeline tổng quan |
| Chương 2 - Cơ sở lý thuyết & related work | Vibration diagnosis, CWT, CNN/TL, literature gap | Khải | Literature matrix, minh họa CWT |
| Chương 3 - Dữ liệu & phương pháp | CWRU, labels, split theo file, preprocessing, CWT, models | Trọng + Hiệp | Data card, split diagram, model diagrams |
| Chương 4 - Thí nghiệm & kết quả | Protocol, baselines, ablation wavelet, model comparison, robustness | Khải + Hiệp | Metrics table, CM, curves, scalograms |
| Chương 5 - Thảo luận | Error analysis, limitations, threats to validity | Khải + Trọng | Lỗi theo nhãn/RPM, risk analysis |
| Chương 6 - Kết luận | Kết quả, đóng góp, hướng phát triển | Cả nhóm; Khải tổng hợp | Checklist objective achieved |
| Phụ lục | Config, command tái lập, data manifest, link source/demo | Hiệp + Khải | Reproducibility guide |

## Quy tắc số liệu

Mọi số liệu trong báo cáo phải trỏ đến một experiment ID, config và artifact. Không chép số liệu từ notebook thủ công.
