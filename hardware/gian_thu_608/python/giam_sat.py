"""
Chương trình trên máy tính cho giàn thử vòng bi 608.

Nhận dữ liệu từ ESP32 qua USB, vẽ real-time, chẩn đoán bằng CWT + ResNet18 và lưu WAV + JSON.
Dùng chung tham số CWT với chan_doan_file.py (đặt 2 file cùng thư mục), nên ảnh CWT lúc chạy
real-time giống hệt ảnh lúc tạo dữ liệu train.

Cài thư viện (một lần):
    pip install numpy scipy matplotlib pyserial pywavelets pillow torch torchvision

Ví dụ:
    # Xem cổng USB của ESP32 trên MacBook
    python giam_sat.py --list
    # Chạy real-time, chưa có mô hình
    python giam_sat.py --port /dev/cu.wchusbserial110 --label outer --bearing 3 --lap 2
    # Chạy kèm mô hình
    python giam_sat.py --port /dev/cu.wchusbserial110 --model resnet18_cwt.pth --classes normal,ball,inner,outer
    # Thu tự động 60 giây rồi dừng, không mở cửa sổ
    python giam_sat.py --port /dev/cu.wchusbserial110 --label inner --bearing 5 --lap 1 --record 60 --no-gui
    # Chưa có phần cứng: chạy bằng tín hiệu giả (cùng định dạng gói tin với ESP32)
    python giam_sat.py --fake outer --fake-rpm 1800

Phím tắt trong cửa sổ: R = bắt đầu / dừng ghi file, Q = thoát.
"""
import argparse
import json
import os
import struct
import sys
import threading
import time
import wave
from collections import deque

import numpy as np

import chan_doan_file as cd   # dùng chung cấu hình và hàm CWT

PIEZO_FS, MIC_FS = 20000, 16000
MAGIC = b"BRG"
HEAD = 10
# Vòng bi 608, giả định 7 bi (đếm lại số bi thật và sửa ở đây)
N_BALLS, BALL_D, PITCH_D = 7, 3.969, 15.0
K_BPFO = N_BALLS / 2 * (1 - BALL_D / PITCH_D)
K_BPFI = N_BALLS / 2 * (1 + BALL_D / PITCH_D)
K_2BSF = PITCH_D / BALL_D * (1 - (BALL_D / PITCH_D) ** 2)


# ---------------------------------------------------------------- nguồn dữ liệu
class SerialSource:
    def __init__(self, port, baud):
        import serial
        self.s = serial.Serial(port, baud, timeout=0.05)
        self.s.reset_input_buffer()

    def read(self):
        return self.s.read(max(1, self.s.in_waiting))

    def close(self):
        self.s.close()


class FakeSource:
    """Tạo gói tin y như ESP32 gửi, từ tín hiệu mô phỏng (giống trang Chạy thử)."""
    def __init__(self, state, rpm, noise):
        self.state, self.rpm, self.noise = state, rpm, noise
        self.t0 = time.time(); self.np = 0; self.nm = 0; self.nr = 0; self.next_rpm = 0
        self.rng = np.random.default_rng(1)
        self.k = {"normal": 0, "outer": K_BPFO, "inner": K_BPFI, "ball": K_2BSF}[state]

    def _piezo(self, n0, n):
        t = (n0 + np.arange(n)) / PIEZO_FS
        fr = self.rpm / 60
        x = 0.06 * np.sin(2 * np.pi * fr * t) + 0.02 * np.sin(4 * np.pi * fr * t + 1)
        if self.k:
            ff = self.k * fr
            ph = (t * ff) % 1.0
            d = ph / ff
            amp = np.ones_like(t)
            if self.state == "inner": amp = 0.85 * (0.35 + 0.65 * np.maximum(0, np.cos(2 * np.pi * fr * t)))
            if self.state == "ball": amp = 0.65 * (0.3 + 0.7 * np.maximum(0, np.cos(2 * np.pi * 0.368 * fr * t)))
            x += amp * np.exp(-700 * d) * np.sin(2 * np.pi * 3200 * d)
        x += self.rng.uniform(-1, 1, n) * (0.04 + self.noise * 0.85)
        return np.clip(x / 2.5 * 2048, -2048, 2047).astype(np.int16) * 16

    def read(self):
        time.sleep(0.02)
        el = time.time() - self.t0
        out = bytearray()
        while self.np + 256 <= el * PIEZO_FS:
            d = self._piezo(self.np, 256)
            out += MAGIC + struct.pack("<BHI", 1, 256, self.np) + d.tobytes(); self.np += 256
        while self.nm + 256 <= el * MIC_FS:
            d = (self.rng.normal(0, 300, 256)).astype(np.int16)
            out += MAGIC + struct.pack("<BHI", 2, 256, self.nm) + d.tobytes(); self.nm += 256
        if el >= self.next_rpm:
            out += MAGIC + struct.pack("<BHIh", 3, 1, self.nr, int(self.rpm)); self.nr += 1; self.next_rpm += 0.25
        return bytes(out)

    def close(self):
        pass


# ---------------------------------------------------------------- tách gói tin
class Receiver:
    def __init__(self, src, keep_s=4):
        self.src = src
        self.buf = bytearray()
        self.piezo = deque(maxlen=PIEZO_FS * keep_s)
        self.mic = deque(maxlen=MIC_FS * keep_s)
        self.rpm = 0
        self.rpm_hist = []
        self.lost = {1: 0, 2: 0}
        self.expect = {1: None, 2: None}
        self.rec = None
        self.lock = threading.Lock()
        self.running = True

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                data = self.src.read()
            except Exception as e:
                print("Lỗi đọc cổng USB:", e); self.running = False; break
            if data: self._feed(data)

    def _feed(self, data):
        self.buf += data
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                del self.buf[:-2]; return
            if i: del self.buf[:i]
            if len(self.buf) < HEAD: return
            typ, n, seq = struct.unpack_from("<BHI", self.buf, 3)
            if typ not in (1, 2, 3) or n > 4096:
                del self.buf[:3]; continue          # gói hỏng, tìm lại đầu gói
            end = HEAD + 2 * n
            if len(self.buf) < end: return
            vals = np.frombuffer(bytes(self.buf[HEAD:end]), dtype="<i2")
            del self.buf[:end]
            with self.lock:
                if typ == 3:
                    self.rpm = int(vals[0])
                    if self.rec is not None: self.rpm_hist.append(self.rpm)
                    continue
                exp = self.expect[typ]
                if exp is not None and seq != exp: self.lost[typ] += 1
                self.expect[typ] = seq + n
                (self.piezo if typ == 1 else self.mic).extend(vals.tolist())
                if self.rec is not None:
                    self.rec[typ].append(vals.copy())

    # ---- ghi file ----
    def start_recording(self):
        with self.lock:
            self.rec = {1: [], 2: []}; self.rpm_hist = []; self.rec_t0 = time.time()

    def stop_recording(self, meta, out_dir):
        with self.lock:
            rec, self.rec = self.rec, None
            rpms = [r for r in self.rpm_hist if r > 0]
        if rec is None: return None
        rpm = int(np.median(rpms)) if rpms else 0
        base = f"{meta['label']}_b{meta['bearing']:02d}_lap{meta['lap']}_{rpm}rpm"
        os.makedirs(out_dir, exist_ok=True)
        files = {}
        for typ, fs, name in ((1, PIEZO_FS, "piezo"), (2, MIC_FS, "mic")):
            if not rec[typ]: continue
            x = np.concatenate(rec[typ]).astype("<i2")
            p = os.path.join(out_dir, f"{base}_{name}.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs); w.writeframes(x.tobytes())
            files[name] = {"file": os.path.basename(p), "sample_rate": fs, "samples": int(len(x))}
        info = dict(meta, rpm=rpm, rpm_min=min(rpms) if rpms else 0, rpm_max=max(rpms) if rpms else 0,
                    shaft_hz=round(rpm / 60, 2), bpfo_hz=round(K_BPFO * rpm / 60, 2),
                    bpfi_hz=round(K_BPFI * rpm / 60, 2), ball_2bsf_hz=round(K_2BSF * rpm / 60, 2),
                    duration_s=round(time.time() - self.rec_t0, 2), channels=files,
                    lost_frames=dict(self.lost), wav_scale=1.0,
                    created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        return base


# ---------------------------------------------------------------- chẩn đoán
class Diagnoser:
    def __init__(self, model_path, classes, vote=5):
        self.classes = classes
        self.model = cd.load_model(model_path, len(classes)) if model_path else None
        self.hist = deque(maxlen=vote)

    def cwt_image(self, x_piezo):
        x = np.asarray(x_piezo, dtype=np.float32) / 32768.0
        x, fs = cd.resample(x, PIEZO_FS, cd.MODEL_FS)
        if len(x) < cd.WINDOW: return None
        return cd.scalogram_rgb(x[-cd.WINDOW:])

    def predict(self, img):
        if self.model is None or img is None: return None
        import torch
        with torch.no_grad():
            p = torch.softmax(self.model(cd.to_tensor(img).unsqueeze(0)), 1)[0].numpy()
        self.hist.append(p)
        m = np.mean(self.hist, 0)
        k = int(m.argmax())
        return self.classes[k], float(m[k])


def envelope_spectrum(x, fs, fmax=400):
    from scipy.signal import hilbert
    x = np.asarray(x, dtype=np.float64)
    env = np.abs(hilbert(x - x.mean()))
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    f = np.fft.rfftfreq(len(env), 1 / fs)
    k = f <= fmax
    return f[k], spec[k]


# ---------------------------------------------------------------- giao diện
def run_gui(rx, diag, args, meta):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig = plt.figure(figsize=(12, 7))
    fig.canvas.manager.set_window_title("Giàn thử vòng bi 608")
    ax_w = fig.add_subplot(3, 2, (1, 2)); ax_s = fig.add_subplot(3, 2, (3, 4))
    ax_c = fig.add_subplot(3, 2, 5); ax_t = fig.add_subplot(3, 2, 6); ax_t.axis("off")
    lw, = ax_w.plot([], [], lw=0.7, color="#1b1f22")
    ax_w.set_title("Sóng piezo · 0,1 giây (2048 mẫu)"); ax_w.set_ylim(-33000, 33000); ax_w.set_xlim(0, 0.1024)
    ls, = ax_s.plot([], [], lw=0.8, color="#1b1f22")
    ax_s.set_title("Phổ đường bao 0–400 Hz"); ax_s.set_xlim(0, 400); ax_s.set_xlabel("Hz")
    marks = {k: ax_s.axvline(0, ls="--", lw=1, color=c, label=k) for k, c in
             (("fr", "#888"), ("BPFO", "#c9481a"), ("2×BSF", "#2f6fb0"), ("BPFI", "#2e7a52"))}
    ax_s.legend(loc="upper right", fontsize=8)
    im = ax_c.imshow(np.zeros((cd.IMG_SIZE, cd.IMG_SIZE, 3), np.uint8)); ax_c.set_title("Ảnh CWT đưa vào mô hình"); ax_c.axis("off")
    txt = ax_t.text(0, 1, "", va="top", fontsize=12, family="monospace")
    fig.tight_layout()
    state = {"rec": False, "t_cwt": 0}

    def on_key(e):
        if e.key == "r":
            if not state["rec"]:
                rx.start_recording(); state["rec"] = True
            else:
                base = rx.stop_recording(meta, args.out); state["rec"] = False
                print("Đã lưu:", base)
        elif e.key == "q":
            plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        with rx.lock:
            p = np.array(rx.piezo, dtype=np.float32); rpm = rx.rpm; lost = dict(rx.lost)
        lines = [f"Tốc độ: {rpm} vòng/phút", f"Gói mất: piezo {lost[1]}, mic {lost[2]}"]
        if len(p) >= 2048:
            w = p[-2048:]; lw.set_data(np.arange(2048) / PIEZO_FS, w)
            f, s = envelope_spectrum(p[-PIEZO_FS:] if len(p) >= PIEZO_FS else p, PIEZO_FS)
            ls.set_data(f, s); ax_s.set_ylim(0, s[3:].max() * 1.1 + 1e-9)
            fr = rpm / 60
            for k, kk in (("fr", 1), ("BPFO", K_BPFO), ("2×BSF", K_2BSF), ("BPFI", K_BPFI)):
                marks[k].set_xdata([fr * kk, fr * kk])
            if time.time() - state["t_cwt"] > 0.5:
                state["t_cwt"] = time.time()
                img = diag.cwt_image(p[-int(PIEZO_FS * 0.25):])
                if img is not None:
                    im.set_data(img)
                    r = diag.predict(img)
                    state["pred"] = r
        r = state.get("pred")
        lines.append("Chẩn đoán: " + (f"{r[0]}  {r[1]*100:.0f}%" if r else "(chưa có --model)"))
        lines.append("Đang GHI…  (R để dừng)" if state["rec"] else "R = ghi file, Q = thoát")
        txt.set_text("\n".join(lines))
        return lw, ls, im, txt

    ani = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
    plt.show()
    if state["rec"]:
        print("Đã lưu:", rx.stop_recording(meta, args.out))


def main():
    ap = argparse.ArgumentParser(description="Giám sát giàn thử vòng bi 608")
    ap.add_argument("--list", action="store_true", help="liệt kê cổng USB rồi thoát")
    ap.add_argument("--port", help="cổng USB của ESP32, ví dụ /dev/cu.wchusbserial110")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--fake", choices=["normal", "outer", "inner", "ball"], help="chạy bằng tín hiệu giả, không cần phần cứng")
    ap.add_argument("--fake-rpm", type=int, default=1800)
    ap.add_argument("--fake-noise", type=float, default=0.0)
    ap.add_argument("--label", default="unknown", help="nhãn lớp khi ghi file: normal, outer, inner, ball")
    ap.add_argument("--bearing", type=int, default=0, help="mã vòng bi, ví dụ 3 cho b03")
    ap.add_argument("--lap", type=int, default=1, help="lần lắp thứ mấy")
    ap.add_argument("--load", default="", help="ghi chú mức tải, ví dụ '4 long den'")
    ap.add_argument("--gain", default="", help="ghi chú vị trí biến trở khuếch đại")
    ap.add_argument("--model", help="file mô hình .pth (tuỳ chọn)")
    ap.add_argument("--classes", default="normal,ball,inner,outer", help="tên lớp theo đúng thứ tự lúc train")
    ap.add_argument("--out", default="du_lieu_gian", help="thư mục lưu file")
    ap.add_argument("--record", type=float, help="tự ghi N giây ngay khi chạy")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    if args.list:
        from serial.tools import list_ports
        for p in list_ports.comports(): print(p.device, "-", p.description)
        return
    if not args.port and not args.fake:
        sys.exit("Cần --port (xem bằng --list) hoặc --fake.")

    src = FakeSource(args.fake, args.fake_rpm, args.fake_noise) if args.fake else SerialSource(args.port, args.baud)
    meta = {"label": args.fake or args.label, "bearing": args.bearing, "lap": args.lap, "load": args.load,
            "gain": args.gain, "source": "fake" if args.fake else "esp32", "simulated": bool(args.fake),
            "piezo_sample_rate": PIEZO_FS, "mic_sample_rate": MIC_FS,
            "bearing_model": f"608, {N_BALLS} bi"}
    rx = Receiver(src); rx.start()
    diag = Diagnoser(args.model, [c.strip() for c in args.classes.split(",")])

    if args.record:
        time.sleep(0.5); rx.start_recording()
        if args.no_gui:
            print(f"Đang ghi {args.record:g} giây…")
            time.sleep(args.record)
            print("Đã lưu:", rx.stop_recording(meta, args.out))
            rx.running = False; src.close(); return
        threading.Timer(args.record, lambda: print("Đã lưu:", rx.stop_recording(meta, args.out))).start()
    if args.no_gui:
        print("Đang chạy, Ctrl+C để dừng.")
        try:
            while rx.running:
                time.sleep(1)
                with rx.lock: print(f"rpm {rx.rpm}  piezo {len(rx.piezo)}  mất {rx.lost}")
        except KeyboardInterrupt:
            pass
    else:
        run_gui(rx, diag, args, meta)
    rx.running = False; src.close()


if __name__ == "__main__":
    main()
