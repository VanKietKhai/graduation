# Kiểm thử

Thư mục này gom mọi kiểm thử của dự án về một chỗ để chạy bằng `pytest`. Các bộ selftest cũ vẫn nằm cạnh code (không di chuyển, không sửa); `tests/` chỉ bọc chúng lại và thêm một bộ kiểm tra nhanh.

| Bộ | File | Số kiểm tra | Thời gian (CPU) | Cần gì |
|---|---|---|---|---|
| Nhanh | `tests/test_nhanh.py` | 25 | < 1 phút | numpy, pandas, scipy, PyWavelets; torch cho 2 kiểm tra ảnh |
| Giàn 608 | `tests/test_gian_608.py` | 20 | 2–3 phút | torch, torchvision, matplotlib, pandas; bản thu và trọng số giả lập |
| Giàn 608 trực tiếp | `tests/test_truc_tiep.py` | 15 | < 1 phút | numpy, scipy, pyserial; ESP32 giả qua cổng ảo (chỉ Linux, máy khác tự bỏ qua bài này) |
| Pipeline | `src/pipeline/selftest.py` (bọc trong `test_selftests.py`, nhãn `cham`) | 99 | ~1 phút | torch, matplotlib |
| Mô hình | `src/model/selftest_model.py` (nhãn `cham`) | ~270 | 30–50 phút | torch, torchvision |
| Demo | `src/demo/selftest_demo.py` (nhãn `cham`) | ~37 | ~15 phút | môi trường `aip491_demo` (gradio, plotly) |

Bộ nhanh kiểm những điểm hội đồng hay hỏi, trên `src/pipeline/files_folds.csv` thật và tín hiệu giả lập (không cần store hay kho nhiễu):

- chia theo vòng bi: 69 vòng bi, mỗi vòng bi ở đúng 1 fold, mỗi vòng bi nằm ở fold test đúng 1 lần qua 5 vòng, `round_split` bắt được rò rỉ;
- không có 2 file cùng SHA256; val vòng 1 chỉ có 1 vòng bi ball;
- nhãn CWRU: `OR` và `OR@3/@6/@12` đều là outer, bản DE48 bị loại;
- trộn nhiễu đúng SNR (dB), z-score từng cửa sổ, `MorletCWT` khớp `pywt.cwt`, ảnh 3×224×224 trong [0, 1];
- bản chia nhiễu: Noise15 chỉ ở test, bản sao bị loại, `sha256` trong file là băm nội dung chuẩn hóa (khác SHA của byte file) và `load_split` từ chối file bị sửa;
- macro-F1 và accuracy bản ghi (22 cửa sổ, cộng log-xác suất, đều bộ) trên ví dụ tính tay.

## Lệnh chạy (Windows, trong thư mục gốc repo)

```bat
pip install pytest
pytest tests -m "not cham"        &REM nhanh, < 1 phút
pytest tests -m cham -k pipeline  &REM selftest pipeline
pytest tests                      &REM tất cả (bộ demo tự bỏ qua nếu môi trường không có gradio)
```

`pytest` không kéo theo scikit-learn hay pyarrow, nên an toàn với môi trường Anaconda hiện tại.

## CI

`.github/workflows/tests.yml` chạy bộ nhanh và selftest pipeline trên GitHub Actions (CPU, Python 3.11, torch CPU, numpy < 2) mỗi lần push lên `aip491-code-v9`. Bộ mô hình và demo quá lâu cho CI nên vẫn chạy trên máy.
