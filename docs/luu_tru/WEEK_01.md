# Tuần 1 - Khởi tạo tái lập được

## Mục tiêu tuần

Thiết lập cách làm việc chung trước khi xử lý dữ liệu hay huấn luyện model. Đầu ra phải giúp cả nhóm tái lập được môi trường, biết rõ ai làm gì và có tiêu chí nghiệm thu cụ thể.

## Tiến độ khởi tạo

| Hạng mục | Owner | Trạng thái | Evidence |
|---|---|---|---|
| Cấu trúc repo và `.gitignore` | Hiệp | Đã tạo khung | `README.md`, `.gitignore` |
| Dependencies và cấu hình seed | Hiệp | Đã tạo bản đầu | `requirements.txt`, `configs/base.yaml` |
| Backlog + Definition of Done | Khải | Đã tạo | `docs/BACKLOG.md` |
| Khung report và kế hoạch demo | Khải | Đã tạo | `docs/REPORT_OUTLINE.md`, `docs/DEMO_PLAN.md` |
| Literature matrix 8-12 bài | Khải | Đang chờ bổ sung nguồn đã đọc | `docs/LITERATURE_MATRIX.md` |
| Data audit và data dictionary | Trọng | Chưa bắt đầu | Thực hiện tuần 1-2 |

## Việc cần chốt trong buổi họp đầu tuần

1. Mọi người xác nhận dùng `DE` là primary sensor cho experiment chính.
2. Xác nhận đối tượng phân loại chính là 4 lớp, chưa gộp severity vào experiment chính.
3. Chọn Git hosting và tạo remote; branch `khari` hiện chỉ tồn tại local vì repo chưa có commit/remote hợp lệ.
4. Mỗi ticket phải ghi owner, acceptance criteria và evidence (PR, file artifact hoặc screenshot/chart).

## Definition of Done cho ticket tuần 1

- Có file/code được review chéo và chạy được theo hướng dẫn.
- Không chứa kết quả thủ công không thể tái tạo.
- Nếu liên quan experiment: có config, seed và lệnh tái chạy.
- Cập nhật backlog và nêu rõ dependency/rủi ro nếu chưa hoàn tất.
