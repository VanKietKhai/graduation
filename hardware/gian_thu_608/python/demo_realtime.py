"""
DEMO REALTIME - gian thu vong bi 608
 - So rpm lon co mau de van num PWM: XANH = dung 1.730-1.797 rpm, CAM = gan, DO = xa.
 - Song piezo realtime, anh scalogram CWT realtime (224x224, giong luc train), ket qua mo hinh.
 - Phim R: bat/tat ghi file (.wav + anh CWT).  Dang ghi ma truc dung -> tu luu.  Phim Q: thoat.
Chay:  python3 demo_realtime.py [--model duong_dan.pth] [--lop normal,ball,inner,outer]
"""
import argparse, datetime, json, os, sys, time, wave
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import colormaps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ghi_tu_dong import Rx, write_wav, to_volt, FS_P, FS_M, OUT, N_BALLS, D_BALL, D_PITCH  # noqa
import mo_hinh

RPM_LO, RPM_HI = 1730, 1797
MODEL_FS, WINDOW, IMG = 12000, 2048, 224
SCALES = np.arange(1, 65)
NEED = int(np.ceil(WINDOW * FS_P / MODEL_FS)) + 8   # mau 20 kHz can cho 1 cua so

# ---------- CWT: dung pywt neu co (giong luc train), khong thi ban numpy tuong duong ----------
try:
    import pywt
    def cwt_abs(seg):
        c, _ = pywt.cwt(seg, SCALES, "morl")
        return np.abs(c)
    CWT_SRC = "pywt"
except Exception:
    _x = np.linspace(-8, 8, 2 ** 10); _st = _x[1] - _x[0]
    _ip = np.cumsum(np.exp(-_x ** 2 / 2) * np.cos(5 * _x)) * _st
    _K = []
    for a in SCALES:
        j = (np.arange(a * (_x[-1] - _x[0]) + 1) / (a * _st)).astype(int)
        _K.append((a, _ip[j[j < len(_ip)]][::-1]))
    NFFT = 1 << int(np.ceil(np.log2(WINDOW + max(len(k) for _, k in _K) + 1)))
    _KF = [(a, len(k), np.fft.rfft(k, NFFT)) for a, k in _K]
    def cwt_abs(seg):
        S = np.fft.rfft(seg, NFFT)
        out = np.empty((len(SCALES), len(seg)))
        for r, (a, lk, kf) in enumerate(_KF):
            conv = np.fft.irfft(S * kf, NFFT)[: len(seg) + lk - 1]
            c = -np.sqrt(a) * np.diff(conv)
            d = (len(c) - len(seg)) / 2.0
            out[r] = np.abs(c[int(np.floor(d)): len(c) - int(np.ceil(d))])
        return out
    CWT_SRC = "numpy (tuong duong pywt morl)"

try:
    from scipy.signal import resample_poly
    def to12k(x):
        return resample_poly(x, 3, 5)
except Exception:
    def to12k(x):
        n = int(round(len(x) * 3 / 5)); X = np.fft.rfft(x); Y = np.zeros(n // 2 + 1, complex)
        k = min(len(Y), len(X)); Y[:k] = X[:k]
        return np.fft.irfft(Y, n) * (n / len(x))


def scalogram(seg12):
    s = (seg12 - seg12.mean()) / (seg12.std() + 1e-8)
    a = cwt_abs(s)
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    rgb = (colormaps["jet"](a)[..., :3] * 255).astype(np.uint8)
    from PIL import Image
    return np.asarray(Image.fromarray(rgb).resize((IMG, IMG), Image.BILINEAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbserial-10")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--model", default="")
    ap.add_argument("--lop", default="normal,ball,inner,outer")
    a = ap.parse_args()
    lop = a.lop.split(",")
    model_ok, model_msg = False, "Chua nap mo hinh (chay voi --model duong_dan.pth)"
    if a.model:
        try:
            mo_hinh.nap(a.model, lop); model_ok, model_msg = True, os.path.basename(a.model)
        except Exception as e:
            model_msg = f"Loi nap mo hinh: {e}"
            print(model_msg)
    print("CWT:", CWT_SRC)
    os.makedirs(OUT, exist_ok=True)
    rx = Rx(a.port, a.baud); rx.vp = deque(maxlen=40); rx.vm = deque(maxlen=24); rx.start()

    rpm_hist = deque(maxlen=8)
    probs = deque(maxlen=10)
    st = {"rec": False, "t_zero": None, "msg": "", "t0": 0}

    fig = plt.figure(figsize=(14, 8.5))
    fig.canvas.manager.set_window_title("DEMO - Gian thu vong bi 608")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1.6], width_ratios=[1, 1.3])
    ax_r = fig.add_subplot(gs[0, 0]); ax_r.axis("off")
    ax_g = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[0:2, 1])
    ax_s = fig.add_subplot(gs[2, 0])
    ax_p = fig.add_subplot(gs[2, 1])
    t_rpm = ax_r.text(0.5, 0.62, "----", ha="center", va="center", fontsize=64, fontweight="bold")
    t_hint = ax_r.text(0.5, 0.12, "", ha="center", va="center", fontsize=16, fontweight="bold")
    ax_r.text(0.5, 0.98, f"TOC DO TRUC (rpm) - muc tieu {RPM_LO}-{RPM_HI}", ha="center", va="top", fontsize=12)
    ax_g.set_xlim(0, 3000); ax_g.set_ylim(0, 1); ax_g.set_yticks([])
    ax_g.axvspan(RPM_LO, RPM_HI, color="#2e9a55", alpha=0.35)
    ax_g.axvspan(RPM_LO - 150, RPM_LO, color="#e0a800", alpha=0.25); ax_g.axvspan(RPM_HI, RPM_HI + 150, color="#e0a800", alpha=0.25)
    bar = ax_g.barh([0.5], [0], height=0.5, color="#333")[0]
    ax_g.set_xlabel("rpm (vung xanh = dung toc do)", fontsize=9)
    tw = np.arange(2000) / FS_P * 1000
    lw, = ax_w.plot(tw, np.full(2000, np.nan), lw=0.7, color="#c0392b")
    ax_w.set_xlim(0, 100); ax_w.set_ylim(0, 3.3); ax_w.set_ylabel("Piezo (V)"); ax_w.set_xlabel("ms (100 ms gan nhat)")
    ax_w.axhline(1.65, color="#999", ls="--", lw=0.6)
    t_info = ax_w.text(0.01, 0.97, "", transform=ax_w.transAxes, va="top", fontsize=10, bbox=dict(fc="white", ec="#ccc"))
    im = ax_s.imshow(np.zeros((IMG, IMG, 3), np.uint8)); ax_s.axis("off")
    ax_s.set_title("Scalogram CWT realtime (224x224, dau vao mo hinh)", fontsize=11)
    bars = ax_p.barh(lop, [0] * len(lop), color="#2e6fd0"); ax_p.set_xlim(0, 1); ax_p.invert_yaxis()
    ax_p.set_title("Ket qua mo hinh (trung binh 10 cua so)", fontsize=11)
    t_pred = ax_p.text(0.5, -0.18, model_msg, transform=ax_p.transAxes, ha="center", fontsize=12, fontweight="bold")
    t_rec = fig.text(0.5, 0.985, "", ha="center", va="top", fontsize=13, fontweight="bold", color="#c0392b")

    def save():
        with rx.lock:
            rx.rec = False
            p = np.concatenate(rx.rp) if rx.rp else np.zeros(0, "<i2")
            m = np.concatenate(rx.rm) if rx.rm else np.zeros(0, "<i2")
            rr = [r for _, r in rx.rr if r > 0]
        med = int(np.median(rr)) if rr else 0
        name = datetime.datetime.now().strftime("demo_%Y%m%d_%H%M%S") + f"_{med}rpm"
        fp = os.path.join(OUT, name + "_piezo.wav"); write_wav(fp, FS_P, p)
        if len(m): write_wav(os.path.join(OUT, name + "_mic.wav"), FS_M, m)
        meta = {"thoi_luong_s": round(len(p) / FS_P, 2), "rpm_trung_vi": med,
                "rpm_min": min(rr) if rr else 0, "rpm_max": max(rr) if rr else 0,
                "goi_mat_piezo": rx.lost[1], "goi_mat_mic": rx.lost[2], "nhan": "chua_gan"}
        json.dump(meta, open(os.path.join(OUT, name + ".json"), "w"), ensure_ascii=False, indent=2)
        try:
            import wav_sang_anh; wav_sang_anh.process(fp)
        except Exception as e:
            print("Khong tao duoc anh CWT:", e)
        print("Da luu", fp)
        return name

    last_cwt = [0.0]

    def update(_):
        now = time.time()
        with rx.lock:
            p = np.concatenate(list(rx.vp)).astype(float) if rx.vp else np.zeros(0)
            rpm, rpm_t = rx.rpm, rx.rpm_t
            nrec = sum(len(x) for x in rx.rp)
        if now - rpm_t < 2: rpm_hist.append(rpm)
        r = int(np.median(rpm_hist)) if rpm_hist else 0
        if now - rpm_t >= 2: r = 0
        # so rpm + goi y van num
        if r == 0:
            col, hint = "#777", "Truc dang dung"
        elif RPM_LO <= r <= RPM_HI:
            col, hint = "#2e9a55", "DUNG TOC DO - giu nguyen num"
        elif r < RPM_LO:
            col, hint = ("#e0a800" if r >= RPM_LO - 150 else "#c0392b"), f"VAN TANG them ~{RPM_LO + 30 - r} rpm"
        else:
            col, hint = ("#e0a800" if r <= RPM_HI + 150 else "#c0392b"), f"VAN GIAM bot ~{r - RPM_HI + 30} rpm"
        t_rpm.set_text(f"{r}"); t_rpm.set_color(col); t_hint.set_text(hint); t_hint.set_color(col)
        bar.set_width(min(r, 3000)); bar.set_color(col)
        # song
        if len(p) >= 2000:
            v = to_volt(p[-2000:]); lw.set_ydata(v)
            t_info.set_text(f"TB {v.mean():.2f} V  min {v.min():.2f}  max {v.max():.2f}\n"
                            f"goi mat piezo/mic {rx.lost[1]}/{rx.lost[2]}")
        # scalogram + mo hinh (~4 lan/giay)
        if len(p) >= NEED and now - last_cwt[0] > 0.25:
            last_cwt[0] = now
            seg12 = to12k(p[-NEED:])[-WINDOW:]
            img = scalogram(seg12); im.set_data(img)
            if model_ok:
                try:
                    pr = mo_hinh.du_doan(img, r, seg12)
                    if pr: probs.append([pr[l] for l in lop])
                except Exception as e:
                    t_pred.set_text(f"Loi du doan: {e}")
            if probs:
                avg = np.mean(probs, axis=0)
                for b, val in zip(bars, avg): b.set_width(val)
                k = int(np.argmax(avg))
                t_pred.set_text(f"Du doan: {lop[k].upper()}  ({avg[k]*100:.0f}%)")
        # ghi
        if st["rec"]:
            t_rec.set_text(f"DANG GHI {nrec / FS_P:5.1f} s  (R de dung)")
            if r == 0:
                st["t_zero"] = st["t_zero"] or now
                if now - st["t_zero"] > 0.5:
                    st["rec"] = False; nm = save(); st["msg"] = f"Da luu {nm}"
            else:
                st["t_zero"] = None
        else:
            t_rec.set_text(st["msg"] or "Phim R: bat dau ghi file | Q: thoat")
        return ()

    def on_key(e):
        if e.key in ("r", "R"):
            if not st["rec"]:
                with rx.lock:
                    rx.rp.clear(); rx.rm.clear(); rx.rr.clear(); rx.rec = True
                st["rec"], st["t_zero"], st["msg"] = True, None, ""
            else:
                st["rec"] = False; st["msg"] = "Da luu " + save()
        elif e.key in ("q", "Q"):
            if st["rec"]:
                save()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    anim = FuncAnimation(fig, update, interval=200, blit=False, cache_frame_data=False)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.07, hspace=0.62, wspace=0.12)
    plt.show()
    rx.alive = False


if __name__ == "__main__":
    main()
