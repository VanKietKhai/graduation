# Product Backlog

## Quy ước trạng thái

- `TODO`: chưa bắt đầu
- `IN PROGRESS`: đang thực hiện
- `BLOCKED`: có dependency cần nhóm/giảng viên quyết định
- `DONE`: đạt acceptance criteria và có evidence

## Sprint 1 - Tuần 1

| ID | Hạng mục | Owner | Trạng thái | Acceptance criteria |
|---|---|---|---|---|
| W1-01 | Khung repository và environment | Hiệp | IN PROGRESS | README, requirements, config seed; chạy import smoke test |
| W1-02 | Data dictionary CWRU NPZ | Trọng | TODO | Bảng RPM, file count, keys, signal length, labels/sensors |
| W1-03 | Backlog và Definition of Done | Khải | DONE | Ticket có owner, criteria, evidence và risk |
| W1-04 | Report outline | Khải | DONE | Mỗi chương có owner, hình/bảng dự kiến |
| W1-05 | Demo plan | Khải | DONE | User flow, input/output, tiêu chí demo |
| W1-06 | Literature matrix | Khải | IN PROGRESS | 8-12 nguồn; gap, đóng góp, relevance cho CWT/TL |
| W1-07 | Quy ước Git và review | Cả nhóm | TODO | Chốt remote, protected main, PR review policy |

## Sprint 2 - Tuần 2 (để chuẩn bị)

| ID | Hạng mục | Owner | Trạng thái | Acceptance criteria |
|---|---|---|---|---|
| W2-01 | Parser file name -> metadata | Trọng | TODO | Unit test cho Normal/IR/OR/B, RPM, sensor/kích thước lỗi |
| W2-02 | File-level split | Trọng | TODO | 70/15/15, seed cố định, không giao source file giữa split |
| W2-03 | Split verification + data card | Khải | TODO | Bảng class/RPM/sensor; assertion chống leakage |
| W2-04 | Dataset/dataloader contract | Hiệp | TODO | Đọc manifest và trả về tensor/label đúng |
