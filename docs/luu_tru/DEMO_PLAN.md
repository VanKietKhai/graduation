> **Đã thay bằng kế hoạch demo 18/12/2026** (v8 + P3, Gradio, Windows + MacBook): bản đang dùng ở [src/demo/README.md](../../src/demo/README.md). Nội dung bên dưới là kế hoạch tuần 1, giữ lại để tham khảo.

# Kế hoạch demo cuối kỳ

## Mục tiêu demo

Minh chứng một pipeline hoàn chỉnh từ file rung CWRU đến dự đoán loại lỗi; không chỉ trình chiếu notebook huấn luyện.

## User flow

1. Người dùng chọn một file NPZ hoặc sample đã được đóng gói.
2. Hệ thống kiểm tra signal/kênh DE và hiển thị metadata (RPM, source file).
3. Hệ thống áp dụng cùng preprocessing và CWT config đã khóa ở thí nghiệm final.
4. Hiển thị scalogram, nhãn dự đoán, confidence và cảnh báo khi input ngoài phạm vi hỗ trợ.
5. Hiển thị model/version/experiment ID để truy vết kết quả.

## Tiêu chí nghiệm thu

- Demo chạy bằng một lệnh hoặc giao diện cố định, không phụ thuộc cell notebook hoặc path máy cá nhân.
- Có ít nhất một mẫu Normal, IR, OR, B; prediction hiển thị rõ cùng scalogram.
- Có xử lý lỗi cho file NPZ sai định dạng hoặc thiếu kênh DE.
- Người xem có thể tìm lại config/checkpoint đã dùng để demo.

## Mốc thực hiện

- Tuần 9: demo giữa kỳ raw data -> baseline prediction.
- Tuần 12: prototype inference với final candidate.
- Tuần 13: hoàn thiện UI/API, smoke test end-to-end.
- Tuần 14-15: rehearsal và quay demo dự phòng.
