# AIP491 v4.2 – Hướng dẫn chạy theo PHIÊN (chấm nhiễu trắng + mô hình hybrid)

Kế hoạch: https://claude.ai/artifact/XdeWmKW6XLocSpgzEZ8c7Q (đã duyệt 09/12/2026).
Mỗi phiên có **một tên riêng**. Tên phiên xuất hiện ở 3 nơi: đầu log, file `phien.json` trong mỗi thư mục kết quả, và tên file zip `ket_qua_<PHIEN>.zip`.
Khi gửi kết quả cho Claude, chỉ cần ghi tên phiên, ví dụ: "xong K1_HYB_R18".

Đường dẫn trên máy bạn (như hiện tại):
- Code: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\` (các file .py nằm thẳng trong `code\`)
- Pipeline: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\` (có `store_v41\`)
- Kết quả: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\result\`

---

## 1. Bảng phiên (làm theo thứ tự)

| Phiên | Ở đâu | Việc | Kết quả mong đợi | Thời gian |
|---|---|---|---|---|
| **L0_CAPNHAT** | Máy bạn | Chép file mới, chạy 2 selftest | `SELFTEST PASS (36 kiem tra)` và `SELFTEST MODEL PASS (86 kiem tra)` | ~15 phút |
| **K0_CODE** | Kaggle | Dataset code → New Version với file mới | Dataset có `dac_trung_torch.py` | 5 phút |
| **K0_THU_HYB** | Kaggle | Chạy thử hybrid 2 epoch trên GPU | 1 thư mục `resnet18_..._hyb1_r0_thu`, không lỗi | ~15 phút |
| **L1_TRANG** | Máy bạn | `cham_nhieu_trang.bat` (chấm 15 mô hình v4.1 với nhiễu trắng) | `result\chi_so_phu_white.md` | 4–7 giờ (để qua đêm) |
| **K1_HYB_R18** | Kaggle tài khoản 1 | Hybrid ResNet18, 5 vòng | `ket_qua_K1_HYB_R18.zip` | ~3 giờ |
| **K2_HYB_EFF** | Kaggle tài khoản 2 | Hybrid EfficientNet-B0, 5 vòng | `ket_qua_K2_HYB_EFF.zip` | ~3 giờ |
| **K3_HYB_CNX** | Kaggle (tài khoản nào rảnh trước) | Hybrid ConvNeXt-Tiny, 5 vòng | `ket_qua_K3_HYB_CNX.zip` | ~4–5 giờ |
| **L2_CHON_V42** | Máy bạn | Giải nén 3 zip vào `result\`, chạy `summarize.py --v42` | `result\selection_v42.json` | 10 phút |
| K4… (sau L2) | Kaggle | Cấp 1 + đối chứng B1–B4 trên **mô hình cuối** | Claude sẽ gửi bảng phiên K4–K8 sau khi có `selection_v42.json` | |
| L3_HUST (cuối cùng) | Máy bạn | Chấm HUST đúng 1 lần | `result\hust\...` | |

L1_TRANG (máy bạn) và K1–K3 (Kaggle) **chạy song song được**.
Tạm dừng các lượt ConvNeXt cấp 1 và B1–B3 (v4.1) cho đến khi có `selection_v42.json`. B4 đã chạy xong, vẫn giữ nguyên.

---

## 2. L0_CAPNHAT – chép file mới và kiểm tra

1. **Sao lưu** thư mục `code\` hiện tại (ví dụ copy thành `code_v41_backup\`). Thư mục `result\` giữ nguyên, không xóa gì.
2. Chép các file mới (giải nén `v42_file_thay_doi.zip`):

   | File trong zip | Chép vào |
   |---|---|
   | `model\*.py`, `model\cham_nhieu_trang.bat`, `model\kaggle_run.ipynb` | `code\` (ghi đè file cùng tên) |
   | `pipeline\dataset.py` | `pipeline\` (ghi đè) |

   Không để file `dataset.py` nào nằm trong `code\` (nếu có thì xóa bản trong `code\`).
3. Kiểm tra:
   ```
   cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline
   python selftest.py
   cd ..\code
   python selftest_model.py
   ```
   Phải in `SELFTEST PASS (36 kiem tra)` và `SELFTEST MODEL PASS (86 kiem tra)`. Nếu có dòng `[LOI]`, chụp lại và gửi Claude, chưa chạy tiếp.

---

## 3. Kaggle – K0_CODE, K0_THU_HYB, K1–K3

**K0_CODE:** vào dataset code trên Kaggle → **New Version** → tải lên thư mục `model\` (toàn bộ file .py + notebook) và `pipeline\` (chỉ file .py). Làm cho **cả 2 tài khoản** nếu mỗi tài khoản có dataset code riêng.

Mở notebook `kaggle_run.ipynb` **mới** (chép lại cả 5 ô, không trộn ô cũ), Add Input dataset kho + code, GPU T4, Internet On.
Chỉ sửa **ô tham số** theo đúng một dòng dưới đây, rồi **Save Version → Save & Run All**:

| PHIEN | BACKBONE | ROUNDS | EXTRA |
|---|---|---|---|
| `K0_THU_HYB` | `"resnet18"` | `[0]` | `"--hybrid on --epochs 2 --samples 4000"` |
| `K1_HYB_R18` | `"resnet18"` | `[0, 1, 2, 3, 4]` | `"--hybrid on"` |
| `K2_HYB_EFF` | `"efficientnet_b0"` | `[0, 1, 2, 3, 4]` | `"--hybrid on"` |
| `K3_HYB_CNX` | `"convnext_tiny"` | `[0, 1, 2, 3, 4]` | `"--hybrid on"` |

Ví dụ ô tham số cho K1:
```python
PHIEN    = "K1_HYB_R18"
BACKBONE = "resnet18"
ROUNDS   = [0, 1, 2, 3, 4]
EXTRA    = "--hybrid on"
SESSION_H = 11.5
```

Log đúng phải có các dòng:
- `===== PHIEN K1_HYB_R18 | resnet18 | EXTRA '--hybrid on' | se chay: ['resnet18_cbam1_pre1_bal1_hyb1_r0', ...]`
- `chuan hoa dac trung tu 1,280 mau train: ...` (đầu mỗi vòng)
- cuối mỗi vòng: `do lon trong so lop cuoi theo nhanh: {'anh': ..., 'dac_trung': ...}`

**K0_THU_HYB** chỉ để kiểm tra code chạy được trên GPU (tên kết quả có đuôi `_thu`, không tính vào kết quả). Chạy xong không lỗi thì mới chạy K1–K3. Gửi Claude vài dòng cuối log của K0_THU_HYB.

Phiên bị ngắt giữa chừng: chạy lại **cùng PHIEN, cùng tham số**; vòng đã xong tự bỏ qua.
Tải về: tab Output → `ket_qua_<PHIEN>.zip`.

---

## 4. L1_TRANG – chấm nhiễu trắng trên máy (bảng phụ "điều kiện giống v3")

```
cd C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
cham_nhieu_trang.bat
```
- Chấm lần lượt 15 thư mục `result\<mô hình>_cbam1_pre1_bal1_r0..r4` với nhiễu trắng, 6 mức SNR. **Không train lại.**
- Ghi file riêng `preds_test_white.csv.gz`, `metrics_test_white.json`; **không** ghi đè file chính thức.
- Mỗi lần chạy in dòng `doi chieu muc clean voi file chinh thuc: 100.00% du doan trung -> OK`. Nếu thấy `CANH BAO: KHAC`, dừng lại và báo Claude.
- Bị ngắt (tắt máy…): chạy lại lệnh, lần chạy đã xong tự bỏ qua. Nhật ký ở `result\L1_TRANG_log.txt`.
- Xong thì gửi Claude: `result\chi_so_phu_white.md` (và `.json`).

---

## 5. L2_CHON_V42 – chốt v4.2 (chỉ khi đủ 15 lần chạy hybrid)

1. Giải nén `ket_qua_K1_HYB_R18.zip`, `ket_qua_K2_HYB_EFF.zip`, `ket_qua_K3_HYB_CNX.zip` vào `code\result\` (mỗi lần chạy là 1 thư mục con `*_hyb1_r*`).
2. Xem trước (không khóa):
   ```
   python summarize.py --runs result --v42 --preview
   ```
   Gửi Claude bảng in ra.
3. Khóa (chỉ **1 lần**, sau khi Claude kiểm tra bảng preview):
   ```
   python summarize.py --runs result --v42
   ```
   Ghi `result\selection_v42.json` + `result\summary_v42.md`. `selection.json` của v4.1 **không** bị đụng tới.

Quy tắc đã ghi trước (kế hoạch v4.2):
1. Hybrid "giúp" một backbone nếu Chỉ số 1 tăng ≥ 0.01 so với bản chỉ CWT.
2. Thắng v4.2 = quy tắc 4.5 trên 3 mô hình hybrid.
3. Mô hình cuối (HUST, giàn 608) = thắng v4.2 nếu hơn ConvNeXt v4.1 (0.3954) ít nhất 0.01, nếu không giữ ConvNeXt v4.1.

---

## 6. Lỗi thường gặp (mới ở v4.2)

| Thông báo | Cách xử lý |
|---|---|
| `mo hinh hybrid can ca cua so 1D x va rpm` | Đang dùng file `engine.py` / `evaluate.py` cũ: chép lại đủ file của v4.2 |
| `TypeError ... return_scale` | `pipeline\dataset.py` còn bản cũ: chép bản mới vào `pipeline\` (và dataset code trên Kaggle) |
| `co lan chay hybrid (v4.2) nhung chua co selection_v42.json` | Đúng thiết kế: chạy bước L2_CHON_V42 trước khi chấm HUST |
| `selection_v42.json da ton tai` | Đúng thiết kế: v4.2 đã chốt, không chọn lại |
| `CANH BAO: KHAC` khi chấm nhiễu trắng | Sai mô hình hoặc sai kho dữ liệu: dừng, báo Claude |
| Kaggle `NameError: PHIEN` | Chép lại cả 5 ô của notebook mới |
