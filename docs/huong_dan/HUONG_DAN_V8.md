# Hướng dẫn chạy v8 (15/12/2026)

v8 = v6 giữ nguyên, chỉ đổi **nhiễu khi train và val**. Bật bằng `--recipe v8`. Kế hoạch: https://claude.ai/artifact/SfQNVWtMXACV8fwSPLNbhZ

## v8 khác v6 ở đâu

**1. Kho nhiễu được chia cứng theo bộ.** Bản chia được chốt một lần trong `noise_split.json`, có SHA256:

- **Test:** toàn bộ Noise15. Không bao giờ được mở trong lúc train hay val.
- **Val:** khoảng 15% file của NOISEX-92 và 15% file của Nonspeech, chọn cố định theo hash với seed 2026.
- **Train:** phần còn lại của NOISEX-92 và Nonspeech.
- **Loại bỏ:** các file trùng nội dung, loại tự động (xem phần "File bị loại").

**2. Nhiễu cho mỗi cửa sổ train** (đổi mỗi epoch):

- 50% là nhiễu thật lấy từ kho train. Chọn bộ trước (mỗi bộ 1/2), rồi chọn file, rồi chọn đoạn, và bỏ đoạn im lặng.
- 50% là nhiễu màu: trắng 15%, hồng 15%, nâu 15%, xanh 10%, tím 5%, phổ ngẫu nhiên 3 bướu 40%.
- Mức SNR giữ như v6.

**3. Val và test:**

- Val dùng nửa nhiễu thật từ kho val và nửa nhiễu màu, cố định theo uid (seed 2026).
- Test dùng **giao thức 2**: chỉ nhiễu Noise15, seed 42, 6 mức SNR.
- Lần chạy v8 **không ghi** `metrics_test.json`, vì giao thức 1 có nhiễu NOISEX/Nonspeech mà v8 đã thấy khi train. Thay vào đó nó ghi `metrics_test_p2.json` và `preds_test_p2.csv.gz`.
- Có thêm bảng phụ `preds_test_p2v.csv.gz`: cùng fold test nhưng chấm bằng nhiễu kho val, để đo khoảng hở giữa các miền nhiễu. Bảng này chỉ để báo cáo.

**Quy tắc mới thay quy tắc ngày 08/12/2026:** nhiễu thật được dùng khi train và val, nhưng chỉ lấy từ NOISEX-92 và Nonspeech. Noise15 chỉ dành cho test (fold test và HUST).

**Những gì không đổi:**

- Không có `--recipe v8` thì code chạy y như cũ (v4.2 đến v7). Selftest đã kiểm tra rằng cửa sổ v5/v6 tạo ra giống từng byte so với code trước v8.
- Không đụng tới `store_v41`, các `selection_*.json`, `best.pt`, `P3_KHOA.json`, `p3_pilot.py` và `p3_dac_trung.py`.

## File bị loại khỏi train và val

Khi kiểm tra trên bản công khai của kho Noises (cùng 130 file với máy bạn), mình thấy hai trường hợp trùng.

**Noise15 trùng với NOISEX-92:**

- `n101.raw` thực chất là NOISEX `white.wav`, và `n102.raw` là NOISEX `babble.wav`.
- Hai file này lưu ở 16 kHz, nên tên file và SHA không bắt được.
- `chia_nhieu.py` phát hiện chúng bằng tương quan chuẩn hóa hai bước, có dò cả tần số lấy mẫu.
- Hai file NOISEX này bị **loại khỏi cả train lẫn val**, nên Noise15 vẫn hoàn toàn chưa thấy.

**Nonspeech trùng chính nó:** `n7` = `n9` và `n56` = `n58`, trùng từng byte. Mỗi cặp giữ 1 bản (tên nhỏ hơn) và loại bản còn lại, để val không chứa bản sao của train.

Kết quả dự kiến: **train 94, val 17, test 15, loại 4**. Nếu máy bạn ra khác, xem bước L7.

## File thay đổi (14 file)

| File | Đặt ở | Thay đổi |
|---|---|---|
| chia_nhieu.py (**mới**) | `pipeline1\` | `--liet-ke` (chỉ đọc), `--chia` (chốt 1 lần), `--kiem-tra`; dò file trùng; tạo kho .npy train/val |
| noise.py | `pipeline1\` | `colored_noise_v8`, `mix_checked` (kiểm tra SNR thực tế), lớp `NoisePool` (memmap, khóa vai trò train/val/test, kiểm tra SHA từng file), `add_noise_v8`, `eval_window_v8`. Các hàm v5 giữ nguyên. |
| dataset.py | `pipeline1\` | `TrainSet(recipe="v8", pool=...)`, `EvalSet(..., pool=...)`, từ chối kho sai vai trò |
| selftest.py | `pipeline1\` | thêm `t_v8` (chia nhiễu, phổ đúng β, kho rời nhau, v5 không đổi) → **79 kiểm tra** |
| engine.py | `code\` | `MultiSNRSet` nhận `pool` |
| train.py | `code\` | thêm `--recipe v8`, `--noise-split`, `--p-env`, `--p2v`. Kho test chỉ được mở sau khi train xong. Ghi SHA bản chia vào `config.json`. |
| evaluate.py | `code\` | `--noise noise15` (giao thức 2, file `_p2`) và `--noise valpool` (file `_p2v`); không ghi đè |
| score_hust.py | `code\` | `--test-noise noise15 --noise-split ...`; đọc `selection_v8.json`; khóa chấm 1 lần như cũ |
| summarize.py | `code\` | `--v8-bien-the` (chọn A1/A2/A3 theo VAL), `--v8` (quyết định, ghi `selection_v8.json`) |
| chi_so_ban_ghi.py | `code\` | `--noise noise15` → `chi_so_ban_ghi_p2.md/.csv` |
| p3_giao_thuc2.py (**mới**) | `code\` | P3 đã khóa chấm theo giao thức 2 rồi gộp với CNN. Chỉ để báo cáo. |
| selftest_model.py | `code\` | thêm `t_v8` → **212 kiểm tra** |
| kaggle_run.ipynb | `code\` | tự tìm `noise_split.json`; với v8 thì nhận `metrics_test_p2.json` (nếu không sửa, zip v8 sẽ rỗng) |
| HUONG_DAN_V8.md (**mới**) | | file này |

Bản code trước v8 được sao lưu ở `aip491_v4/backup_truoc_v8/`.

## Các bước

Mọi lệnh trên máy bạn đều chạy trong cửa sổ cmd, từ thư mục `code\`, sau 3 dòng sau:

```
cd /d C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code
set AIP491_PIPELINE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline1
set STORE=C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\pipeline\store_v41
```

### L0_CAPNHAT_V8 (máy bạn, khoảng 10 phút)

1. Chép 4 file pipeline vào `pipeline1\`. Chép 9 file còn lại (8 file .py và `kaggle_run.ipynb`) vào `code\`.
2. Chạy hai selftest:
   - `python %AIP491_PIPELINE%\selftest.py` → phải ra **SELFTEST PASS (79 kiem tra)**
   - `python selftest_model.py` → phải ra **SELFTEST MODEL PASS (212 kiem tra)**

### L7_LIET_KE_NHIEU (máy bạn, chỉ đọc, khoảng 2–5 phút CPU)

```
python %AIP491_PIPELINE%\chia_nhieu.py --store %STORE% --out noise_v8 --liet-ke
```

Lệnh ghi `noise_v8\noise_liet_ke.md`, `noise_liet_ke.csv` và `noise_trung.csv`. Mở file .md và kiểm tra 3 điểm:

1. Bộ test có đúng **15 file Noise15** (`n101.raw` … `n115.raw`).
2. Danh sách loại có đúng 4 file:
   - NOISEX `white.wav` và `babble.wav` (trùng Noise15);
   - Nonspeech `n9` và `n58` (bản sao của `n7` và `n56`).
3. Số file là train 94, val 17.

Nếu **cả 3 điểm đều khớp**, làm tiếp L8 luôn. Nếu có điểm khác, **dừng lại** và gửi mình `noise_liet_ke.md`.

### L8_CHOT_NHIEU (máy bạn, 1 lần)

```
python %AIP491_PIPELINE%\chia_nhieu.py --store %STORE% --out noise_v8 --chia
python %AIP491_PIPELINE%\chia_nhieu.py --store %STORE% --out noise_v8 --kiem-tra
```

- Lệnh thứ nhất ghi `noise_v8\noise_split.json`. Lệnh thứ hai phải in `KHOP`.
- **Không sửa file này.** SHA bị lệch thì mọi script sẽ dừng.
- Chép `noise_split.json` vào **dataset code trên Kaggle** (đặt cạnh `train.py`), cùng 13 file đã đổi, rồi tạo phiên bản mới cho dataset trên **cả 2 tài khoản**.
- Không cần tải kho nhiễu lên Kaggle: `train.py` tự tạo kho train/val từ `noise_bank.npz` trong store, kiểm tra SHA từng file, và lưu vào `runs\_noise_v8\`.

### L9_A0_P2 (máy bạn, GPU, khoảng 2–3 giờ)

A0 là mốc so sánh: 15 lần chạy v6 đã khóa, chấm lại theo giao thức 2, **không train lại**.

Trước tiên kiểm tra danh sách. Lệnh sau phải in đúng 15 dòng, gồm 3 nhóm `..._bal0_hyb1_v6` × 5 vòng:

```
dir /b /ad result\*_hyb1_v6_r?
```

Sau đó chạy:

```
for /d %R in (result\*_hyb1_v6_r?) do python evaluate.py --store %STORE% --run %R --noise noise15 --noise-split noise_v8\noise_split.json
for /d %R in (result\*_hyb1_v6_r?) do python evaluate.py --store %STORE% --run %R --noise valpool --noise-split noise_v8\noise_split.json
python chi_so_ban_ghi.py --runs result --noise noise15
python p3_giao_thuc2.py --store %STORE% --runs result --p3 result\p3_pilot --noise-split noise_v8\noise_split.json --out result\p3_p2
```

- Nếu bị ngắt giữa chừng, chạy lại vòng lặp. Lần chạy đã xong sẽ báo "da co" và được bỏ qua, không bị ghi đè.
- Mỗi lần chấm in dòng "doi chieu muc clean voi file chinh thuc: 100.00% … OK". Mức clean không có nhiễu nên phải trùng giao thức 1.
- `p3_giao_thuc2.py` kiểm tra khóa P3, rồi kiểm tra P3 fit lại cho ra đúng dự đoán đã khóa (≥ 99,9%) trước khi chấm. Nếu lệch, nó dừng.
- Gửi mình 2 file: `result\chi_so_ban_ghi_p2.md` và `result\p3_p2\p3_p2_ket_qua.md`.

### K15_V8: ba biến thể trên ResNet18 (Kaggle, khoảng 3 giờ mỗi phiên)

| Phiên | Tài khoản | BACKBONE | EXTRA |
|---|---|---|---|
| K15_V8_A2_R18 | 1 | resnet18 | `--hybrid on --recipe v8 --noise-split noise_split.json --seed 2026` |
| K15_V8_A1_R18 | 2 | resnet18 | như trên, thêm ` --p-env 0` (chỉ nhiễu màu mở rộng) |
| K15_V8_A3_R18 | 1 (sau A2) | resnet18 | như trên, thêm ` --p-env 1` (chỉ nhiễu thật) |

Ba phiên đều dùng `ROUNDS = [0,1,2,3,4]`.

**Kiểm tra log trước khi để chạy tiếp:**

- Dòng "chia nhieu v8:" ở ô 2 phải trỏ tới `noise_split.json`.
- Dòng đầu phải có tên `..._bal0_hyb1_v8_r0`, `..._v8_env0_r0` hoặc `..._v8_env100_r0`.
- Phải có dòng `v8: ban chia nhieu <16 ký tự SHA>... | p_env 0.5 | train 94 file, val 17 file, test (Noise15) 15 file chi dung khi cham`. Với A1 là `p_env 0.0`, với A3 là `p_env 1.0`.
- Lúc chấm phải có dòng `giao thuc 2: nhieu test tu 15 file Noise15`.

**Lỗi hay gặp:**

- `invalid choice: 'v8'`: dataset code trên tài khoản đó chưa cập nhật.
- `v8: dataset code thieu noise_split.json`: chưa chép file chia nhiễu lên.

### L10_BIEN_THE_V8 (máy bạn, vài giây)

Giải nén 3 zip **thẳng vào `code\result\`**, sao cho có dạng `result\<tên run>\config.json`. Sau đó:

```
python summarize.py --runs result --v8-bien-the --preview
python summarize.py --runs result --v8-bien-the
```

Lệnh thứ hai ghi `result\bien_the_v8.json` (chỉ 1 lần). Quy tắc chọn:

- Lấy macro-F1 **val** (EMA) tại epoch được chọn, trung bình 5 vòng.
- Chênh lệch dưới 0,005 coi là hòa. Khi hòa, ưu tiên A2 > A1 > A3.
- Bước này không đọc file test. Log Kaggle có in số test, nhưng quy tắc chọn là máy móc theo val nên số đó không ảnh hưởng.

Dòng cuối sẽ in `--p-env` cần dùng cho 2 mô hình còn lại.

### K16_V8: biến thể thắng trên EfficientNet-B0 và ConvNeXt-Tiny

| Phiên | Tài khoản | BACKBONE | Thời gian |
|---|---|---|---|
| K16_V8_EFF | 2 | efficientnet_b0 | khoảng 4,5 giờ |
| K16_V8_CNX | 1 | convnext_tiny | khoảng 5,5 giờ |

EXTRA giống phiên thắng ở K15: A2 không thêm gì, A1 thêm `--p-env 0`, A3 thêm `--p-env 1`.

### L11_CHON_V8 (máy bạn)

Giải nén 2 zip vào `code\result\`, rồi chạy:

```
python summarize.py --runs result --v8 --preview
```

Gửi mình bảng in ra để đối chiếu. Sau đó chạy lại **không** có `--preview` để khóa `result\selection_v8.json`.

Lưu ý: nếu bạn có chép các lần chạy v7 vào `result\`, phải khóa v7 trước (`summarize.py --runs result --v7`). Nếu không có v7 trong `result\`, mốc so sánh lấy từ `selection_v6.json`.

### L3_HUST (sau khi khóa v8)

Chấm HUST một lần duy nhất, bằng một lệnh, với `--test-noise noise15`, cho bộ cuối cùng cùng các nhóm đối chứng. Mình sẽ gửi lệnh chính xác sau khi `selection_v8.json` được khóa.

## Quy tắc nhận v8 (đã đăng ký trước, chạy 1 lần)

v8 được nhận cho cả 3 mô hình nếu đạt **cả hai** điều kiện:

- Chỉ số 1 trung bình 3 mô hình theo giao thức 2 (Noise15) **≥ A0 + 0,01**;
- accuracy bản ghi đều bộ (sạch/10/5/0 dB, giao thức 2) **không thấp hơn A0 quá 0,005**.

Nếu không đạt, giữ v6 và báo cáo v8 là kết quả âm.

Các chỉ số sau chỉ để báo cáo, không dùng để quyết định:

- tỉ lệ đoán sụp về normal ở −5 và −10 dB;
- khoảng hở p2v − p2;
- epoch tốt nhất và train acc tại epoch đó;
- quy tắc checkpoint cũ;
- P3 gộp.

## Khác với bản kế hoạch

1. Tên cờ của `evaluate.py` là `--noise noise15` (kế hoạch ghi `--test-noise`). `score_hust.py` dùng `--test-noise noise15`.
2. Kho .npy train/val do `train.py` tự tạo từ store, thay vì do `chia_nhieu.py`. Vì vậy không phải tải thêm file lớn lên Kaggle. SHA từng file vẫn được đối chiếu với bản chia.
3. P3 theo giao thức 2 nằm trong file mới `p3_giao_thuc2.py`, không sửa `p3_pilot.py`, vì file đó đã bị khóa SHA trong `P3_KHOA.json`.
4. Có thêm bước tự loại file trùng: 2 file NOISEX trùng Noise15 và 2 bản sao trong Nonspeech.

## Giới hạn đã biết (ghi vào báo cáo)

- **Tần số lấy mẫu sai.** `n101` và `n102` của Noise15 thực ra lưu ở 16 kHz nhưng kho (từ v3) đọc là 20 kHz. Âm sắc vì vậy bị nâng 1,25 lần, ở cả giao thức 1 lẫn 2. Mình giữ nguyên vì kho đã khóa SHA, và ghi rõ điểm này.
- **Noise15 ngắn.** Phần lớn file Noise15 chỉ dài 0,7–7,5 s, nên nhiễu test lặp lại nhiều đoạn giống nhau.
- **Chia theo hash.** Hash đưa NOISEX `factory1` và `leopard` vào val. Train vẫn có `factory2` và các nhiễu máy khác. Mình không đổi vì bản chia đã chốt theo seed trước khi xem kết quả.
- **Không so lẫn hai giao thức.** Số giao thức 2 không so trực tiếp với số giao thức 1 đã khóa (v6 .5586, v6+P3 .778).
- **Giới hạn của nhiễu.** Nhiễu mới chủ yếu nhắm vào 0 đến −10 dB. Khoảng hở do vòng bi mới (cấp 1 so với cấp 2) dự kiến gần như không đổi.
