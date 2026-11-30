"""
Gian thu vong bi 608 - xem song realtime va TU DONG ghi file.
 - Cho truc quay (IR bao rpm >= 100 lien tuc 1 s) -> bat dau ghi.
 - Truc dung (IR bao rpm = 0 trong 0,5 s) -> dung ghi, luu file .wav + .json + .png.
 - Phim Q: thoat (neu dang ghi thi luu truoc khi thoat).
"""
import argparse, datetime, json, os, struct, subprocess, sys, threading, time, wave
from collections import deque
import numpy as np
import serial
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

MAGIC = b"BRG"
FS_P, FS_M = 20000, 16000
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "du_lieu")
N_BALLS, D_BALL, D_PITCH = 7, 3.969, 15.0


def to_volt(x):
    return (x / 16.0 + 2048.0) * 3.3 / 4095.0


class Rx(threading.Thread):
    """Doc serial o luong rieng, xu ly toi thieu de khong mat goi."""
    def __init__(self, port, baud):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=0.02)
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.lock = threading.Lock()
        self.vp = deque(maxlen=24)   # 24 goi x 256 = ~0,3 s piezo
        self.vm = deque(maxlen=24)
        self.rec = False
        self.rp, self.rm, self.rr = [], [], []
        self.rpm, self.rpm_t = 0, 0.0
        self.lost = {1: 0, 2: 0, 3: 0}
        self.exp = {}
        self.alive = True

    def run(self):
        buf = bytearray()
        unpack = struct.unpack_from
        while self.alive:
            try:
                chunk = self.ser.read(max(1, self.ser.in_waiting) if self.ser.in_waiting else 4096)
            except Exception as e:
                print("Loi doc cong serial:", e)
                self.alive = False
                break
            if not chunk:
                continue
            buf += chunk
            pos = 0
            L = len(buf)
            items = []
            while True:
                i = buf.find(MAGIC, pos)
                if i < 0 or L - i < 10:
                    pos = i if i >= 0 else max(pos, L - 2)
                    break
                typ, n, seq = unpack("<BHI", buf, i + 3)
                if typ not in (1, 2, 3) or n > 4096:
                    pos = i + 3
                    continue
                end = i + 10 + 2 * n
                if end > L:
                    pos = i
                    break
                step = 1 if typ == 3 else n
                e = self.exp.get(typ)
                if e is not None and seq != e:
                    self.lost[typ] += 1
                self.exp[typ] = seq + step
                items.append((typ, bytes(buf[i + 10:end])))
                pos = end
            del buf[:pos]
            if not items:
                continue
            with self.lock:
                for typ, b in items:
                    d = np.frombuffer(b, dtype="<i2")
                    if typ == 1:
                        self.vp.append(d)
                        if self.rec:
                            self.rp.append(d)
                    elif typ == 2:
                        self.vm.append(d)
                        if self.rec:
                            self.rm.append(d)
                    else:
                        self.rpm, self.rpm_t = int(d[0]), time.time()
                        if self.rec:
                            self.rr.append((time.time(), int(d[0])))


def write_wav(path, fs, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(np.asarray(x, dtype="<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbserial-10")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--rpm-min", type=int, default=100)
    ap.add_argument("--max-s", type=float, default=600)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rx = Rx(a.port, a.baud)
    rx.start()

    st = {"state": "CHO", "t_run": None, "t_zero": None, "t0": None, "saved": None, "t_done": None}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5))
    fig.canvas.manager.set_window_title("Gian thu 608 - song realtime")
    tp = np.arange(FS_P // 4) / FS_P * 1000
    tm = np.arange(FS_M // 4) / FS_M * 1000
    l1, = ax1.plot([], [], lw=0.7, color="#c0392b")
    l2, = ax2.plot([], [], lw=0.7, color="#2e6fd0")
    ax1.set_xlim(0, 250); ax1.set_ylim(0, 3.3); ax1.set_ylabel("Piezo (V)")
    ax1.axhline(1.65, color="#999", lw=0.6, ls="--")
    ax2.set_xlim(0, 250); ax2.set_ylim(-8000, 8000); ax2.set_ylabel("Micro")
    ax2.set_xlabel("Thoi gian (ms) - 0,25 s gan nhat")
    title = fig.suptitle("", fontsize=13, fontweight="bold")
    info = ax1.text(0.01, 0.95, "", transform=ax1.transAxes, va="top", fontsize=10,
                    bbox=dict(fc="white", ec="#ccc"))

    def save():
        with rx.lock:
            rx.rec = False
            p = np.concatenate(rx.rp) if rx.rp else np.zeros(0, "<i2")
            m = np.concatenate(rx.rm) if rx.rm else np.zeros(0, "<i2")
            rr = list(rx.rr)
        # bo 1,5 s cuoi (doan truc dang giam toc truoc khi IR bao 0)
        p = p[: max(0, len(p) - int(1.5 * FS_P))]
        m = m[: max(0, len(m) - int(1.5 * FS_M))]
        rpms = [r for _, r in rr if r > 0]
        med = int(np.median(rpms)) if rpms else 0
        name = datetime.datetime.now().strftime("ghi_%Y%m%d_%H%M%S") + f"_{med}rpm"
        fp = os.path.join(OUT, name + "_piezo.wav")
        fm = os.path.join(OUT, name + "_mic.wav")
        write_wav(fp, FS_P, p)
        if len(m):
            write_wav(fm, FS_M, m)
        fr = med / 60.0
        k = D_BALL / D_PITCH
        meta = {
            "thoi_diem": datetime.datetime.now().isoformat(timespec="seconds"),
            "thoi_luong_s": round(len(p) / FS_P, 2),
            "fs_piezo_hz": FS_P, "fs_mic_hz": FS_M,
            "rpm_trung_vi": med,
            "rpm_min": min(rpms) if rpms else 0, "rpm_max": max(rpms) if rpms else 0,
            "BPFO_hz": round(N_BALLS / 2 * fr * (1 - k), 1),
            "BPFI_hz": round(N_BALLS / 2 * fr * (1 + k), 1),
            "2BSF_hz": round(D_PITCH / D_BALL * fr * (1 - k * k), 1),
            "goi_mat_piezo": rx.lost[1], "goi_mat_mic": rx.lost[2],
            "nhan": "chua_gan",
            "ghi_chu": "Tu dong bat dau khi IR bao truc quay, dung khi rpm = 0; da bo 1,5 s cuoi.",
        }
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        # anh tong quan
        f2, (b1, b2) = plt.subplots(2, 1, figsize=(11, 6))
        t = np.arange(len(p)) / FS_P
        b1.plot(t, to_volt(p.astype(float)), lw=0.3, color="#c0392b"); b1.set_ylabel("Piezo (V)")
        b1.set_title(f"{name}  ({meta['thoi_luong_s']} s, {med} rpm)")
        if len(p) > 2000:
            seg = p[len(p) // 2: len(p) // 2 + 2000].astype(float)
            b2.plot(np.arange(len(seg)) / FS_P * 1000, to_volt(seg), lw=0.8, color="#c0392b")
            b2.set_xlabel("ms (100 ms giua ban ghi)")
        f2.tight_layout(); f2.savefig(os.path.join(OUT, name + ".png"), dpi=120); plt.close(f2)
        print("\n=== DA LUU ===")
        for fn in (fp, fm, os.path.join(OUT, name + ".json"), os.path.join(OUT, name + ".png")):
            if os.path.exists(fn):
                print("  ", fn)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        try:
            sys.path.insert(0, HERE)
            import wav_sang_anh
            print("Dang tao anh CWT...")
            wav_sang_anh.process(fp)
        except Exception as e:
            print("Khong tao duoc anh CWT:", e)
        return name

    def update(_):
        now = time.time()
        with rx.lock:
            p = np.concatenate(list(rx.vp)).astype(float)[-FS_P // 4:] if rx.vp else np.zeros(0)
            m = np.concatenate(list(rx.vm)).astype(float)[-FS_M // 4:] if rx.vm else np.zeros(0)
            rpm, rpm_t = rx.rpm, rx.rpm_t
            nrec = sum(len(x) for x in rx.rp)
        if len(p):
            l1.set_data(tp[: len(p)], to_volt(p))
        if len(m):
            l2.set_data(tm[: len(m)], m)
        stale = (now - rpm_t) > 2.0
        s = st["state"]
        if s == "CHO":
            if rpm >= a.rpm_min and not stale:
                st["t_run"] = st["t_run"] or now
                if now - st["t_run"] >= 1.0:
                    with rx.lock:
                        rx.rp.clear(); rx.rm.clear(); rx.rr.clear(); rx.rec = True
                    st["state"], st["t0"], st["t_zero"] = "GHI", now, None
            else:
                st["t_run"] = None
        elif s == "GHI":
            if rpm == 0 or stale:
                st["t_zero"] = st["t_zero"] or now
                if now - st["t_zero"] >= 0.5:
                    st["saved"] = save(); st["state"], st["t_done"] = "XONG", now
                    subprocess.run(["open", OUT])
            else:
                st["t_zero"] = None
            if now - st["t0"] > a.max_s:
                st["saved"] = save(); st["state"], st["t_done"] = "XONG", now
        elif s == "XONG" and now - st["t_done"] > 6 and not st.get("closing"):
            st["closing"] = True
            anim.event_source.stop()
            tm_close = fig.canvas.new_timer(interval=200)
            tm_close.single_shot = True
            tm_close.add_callback(plt.close, fig)
            tm_close.start()
            st["tm"] = tm_close
        if len(p):
            v = to_volt(p)
            vtxt = f"Piezo TB {v.mean():.2f} V  min {v.min():.2f}  max {v.max():.2f}"
        else:
            vtxt = "Chua co du lieu piezo"
        info.set_text(f"{vtxt}\nrpm = {rpm}   goi mat piezo/mic = {rx.lost[1]}/{rx.lost[2]}")
        if s == "CHO":
            title.set_text("CHO: bat motor de bat dau ghi"); title.set_color("#555")
        elif s == "GHI":
            title.set_text(f"DANG GHI  {nrec / FS_P:5.1f} s  |  tat motor de dung va luu file"); title.set_color("#c0392b")
        else:
            title.set_text(f"DA LUU: {st['saved']}  (cua so tu dong dong)"); title.set_color("#2e7a52")
        return l1, l2, title, info

    def on_key(e):
        if e.key in ("q", "Q"):
            if st["state"] == "GHI":
                st["saved"] = save()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    anim = FuncAnimation(fig, update, interval=150, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    rx.alive = False
    print("Ket thuc.")


if __name__ == "__main__":
    main()
