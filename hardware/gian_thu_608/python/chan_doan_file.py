"""
Chẩn đoán vòng bi từ file sóng (.zip từ trang "Giàn thử vòng bi 608", hoặc .wav).

Quy trình: đọc sóng -> (tuỳ chọn) đổi tần số lấy mẫu -> cắt cửa sổ -> CWT ra ảnh
-> đưa vào mô hình ResNet đã train -> kết quả từng cửa sổ và kết quả chung.

Cài thư viện (một lần):
    pip install numpy scipy pywavelets pillow matplotlib torch torchvision

Ví dụ:
    # Chỉ xem tín hiệu và ảnh CWT, chưa cần mô hình
    python chan_doan_file.py sim_outer_1800rpm_noise0_10s.zip

    # Chạy với mô hình của bạn
    python chan_doan_file.py sim_outer_1800rpm_noise0_10s.zip --model resnet18_cwru.pth \
        --classes normal,ball,inner,outer

QUAN TRỌNG: các tham số trong mục CẤU HÌNH phải giống hệt lúc bạn train
(tần số lấy mẫu, độ dài cửa sổ, wavelet, dải scale, bảng màu, cách chuẩn hoá ảnh).
Lệch một tham số là mô hình sẽ đoán sai dù tín hiệu đúng.
"""
import argparse
import io
import json
import os
import sys
import wave
import zipfile

import numpy as np

# ---------------- CẤU HÌNH: chỉnh cho khớp với lúc train ----------------
MODEL_FS = 12000          # Tần số lấy mẫu dữ liệu train (CWRU 12 kHz). None = giữ nguyên
WINDOW = 2048             # Số mẫu mỗi cửa sổ
HOP = 1024                # Bước trượt giữa 2 cửa sổ
WAVELET = "morl"          # Wavelet dùng khi train
SCALES = np.arange(1, 65) # Dải scale CWT dùng khi train
COLORMAP = "jet"          # Bảng màu khi lưu ảnh scalogram
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# --------------------------------------------------------------------------


def read_input(path):
    """Trả về (tín hiệu float32, tần số lấy mẫu, metadata dict)."""
    meta = {}
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            wav_name = next(n for n in z.namelist() if n.lower().endswith(".wav"))
            wav_bytes = z.read(wav_name)
            js = [n for n in z.namelist() if n.lower().endswith(".json")]
            if js:
                meta = json.loads(z.read(js[0]).decode("utf-8"))
        f = io.BytesIO(wav_bytes)
    else:
        f = open(path, "rb")
        side = os.path.splitext(path)[0] + ".json"
        if os.path.exists(side):
            with open(side, encoding="utf-8") as fh:
                meta = json.load(fh)
    with wave.open(f) as w:
        fs = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        sys.exit("Chỉ hỗ trợ WAV 16-bit.")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    x *= float(meta.get("wav_scale", 1.0))
    return x, fs, meta


def resample(x, fs, target):
    if not target or target == fs:
        return x, fs
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(fs), int(target))
    return resample_poly(x, int(target) // g, int(fs) // g).astype(np.float32), target


def windows(x):
    for start in range(0, len(x) - WINDOW + 1, HOP):
        yield start, x[start:start + WINDOW]


def scalogram_rgb(seg):
    """Cửa sổ 1D -> ảnh RGB 224x224 (uint8), giống cách lưu ảnh khi train."""
    import pywt
    from matplotlib import colormaps
    from PIL import Image
    seg = (seg - seg.mean()) / (seg.std() + 1e-8)
    coef, _ = pywt.cwt(seg, SCALES, WAVELET)
    a = np.abs(coef)
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    rgb = (colormaps[COLORMAP](a)[..., :3] * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))


def load_model(path, n_classes):
    import torch
    import torchvision
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        model = obj
    else:
        state = obj.get("state_dict", obj.get("model_state_dict", obj)) if isinstance(obj, dict) else obj
        model = torchvision.models.resnet18(num_classes=n_classes)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            sys.exit(
                "File trọng số không khớp ResNet18 gốc (có thể là bản ResNet18 + CBAM).\n"
                "Hãy import lớp mô hình của bạn và lưu cả mô hình bằng torch.save(model, 'file.pth'),\n"
                "hoặc sửa hàm load_model() để tạo đúng kiến trúc."
            )
    model.eval()
    return model


def to_tensor(img):
    import torch
    t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


def main():
    ap = argparse.ArgumentParser(description="Chẩn đoán vòng bi từ file sóng")
    ap.add_argument("input", help="File .zip (từ trang demo) hoặc .wav")
    ap.add_argument("--model", help="File mô hình .pth. Bỏ trống để chỉ xem tín hiệu và ảnh CWT")
    ap.add_argument("--classes", default="normal,ball,inner,outer",
                    help="Tên lớp theo ĐÚNG thứ tự lúc train, cách nhau bởi dấu phẩy")
    ap.add_argument("--save-images", type=int, default=3, help="Lưu N ảnh CWT đầu tiên để kiểm tra")
    args = ap.parse_args()

    x, fs, meta = read_input(args.input)
    print(f"Đọc {args.input}: {len(x)} mẫu, {fs} Hz, {len(x)/fs:.1f} giây")
    if meta:
        print(f"Nhãn trong file: {meta.get('label')} | {meta.get('rpm')} rpm | nhiễu {meta.get('noise_percent')}%"
              + (" | TÍN HIỆU MÔ PHỎNG" if meta.get("simulated") else ""))
    x, fs = resample(x, fs, MODEL_FS)
    if MODEL_FS:
        print(f"Đổi tần số lấy mẫu về {fs} Hz cho khớp dữ liệu train")

    wins = list(windows(x))
    if not wins:
        sys.exit("Tín hiệu ngắn hơn một cửa sổ.")
    print(f"Cắt được {len(wins)} cửa sổ, mỗi cửa sổ {WINDOW} mẫu ({WINDOW/fs*1000:.0f} ms)")

    out_dir = os.path.splitext(os.path.basename(args.input))[0] + "_cwt"
    if args.save_images:
        from PIL import Image
        os.makedirs(out_dir, exist_ok=True)
        for i, (_, seg) in enumerate(wins[:args.save_images]):
            Image.fromarray(scalogram_rgb(seg)).save(os.path.join(out_dir, f"cua_so_{i:03d}.png"))
        print(f"Đã lưu {min(args.save_images, len(wins))} ảnh CWT vào thư mục {out_dir}/")

    if not args.model:
        print("Chưa có --model nên dừng ở đây. Thêm --model file.pth để chẩn đoán.")
        return

    import torch
    classes = [c.strip() for c in args.classes.split(",")]
    model = load_model(args.model, len(classes))
    probs = []
    with torch.no_grad():
        for i in range(0, len(wins), 32):
            batch = torch.stack([to_tensor(scalogram_rgb(seg)) for _, seg in wins[i:i + 32]])
            probs.append(torch.softmax(model(batch), dim=1).numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(1)

    print("\nKết quả từng cửa sổ (10 cửa sổ đầu):")
    for (start, _), p, pr in list(zip(wins, pred, probs))[:10]:
        print(f"  t = {start/fs:6.2f} s  ->  {classes[p]:<10} {pr[p]*100:5.1f}%")

    votes = np.bincount(pred, minlength=len(classes))
    mean_p = probs.mean(0)
    final = int(votes.argmax())
    print("\nTỉ lệ phiếu theo lớp:")
    for c, v, mp in zip(classes, votes, mean_p):
        print(f"  {c:<10} {v:4d} cửa sổ ({v/len(pred)*100:5.1f}%)  xác suất TB {mp*100:5.1f}%")
    print(f"\nKẾT LUẬN: {classes[final]}")
    if meta.get("label"):
        ok = classes[final].lower() == str(meta["label"]).lower()
        print(f"Nhãn thật: {meta['label']}  ->  {'ĐÚNG' if ok else 'SAI'}")


if __name__ == "__main__":
    main()
