"""
Chuyen file song piezo (.wav) -> anh CWT (scalogram) 224x224, dung cau hinh nhu khi train:
  ha mau ve 12 kHz, cua so 2048 mau, buoc 1024, wavelet Morlet (morl), scale 1..64, colormap jet.
Cach dung:  python3 wav_sang_anh.py [file.wav ...]   (khong truyen gi = xu ly moi *_piezo.wav trong du_lieu/)
Ket qua:   du_lieu/anh_cwt/<ten_file>/w0000.png ...  + anh tong quan <ten_file>_tong_quan.png
Cua so ma piezo bi tut ve 0 V (mach loi) duoc dua vao thu muc con loi_0V de khong lan vao du lieu train.
"""
import glob, os, sys, wave
import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.figure import Figure

MODEL_FS, WINDOW, HOP, IMG = 12000, 2048, 1024, 224
SCALES = np.arange(1, 65)
HERE = os.path.dirname(os.path.abspath(__file__))

# --- Morlet CWT giong pywt.cwt(..., 'morl', method='conv') ---
_x = np.linspace(-8, 8, 2 ** 10)
_step = _x[1] - _x[0]
_int_psi = np.cumsum(np.exp(-_x ** 2 / 2) * np.cos(5 * _x)) * _step
_KERNELS = []
for a in SCALES:
    j = (np.arange(a * (_x[-1] - _x[0]) + 1) / (a * _step)).astype(int)
    j = j[j < len(_int_psi)]
    _KERNELS.append((a, _int_psi[j][::-1]))


def cwt_morl(sig):
    out = np.empty((len(SCALES), len(sig)))
    for r, (a, k) in enumerate(_KERNELS):
        conv = np.convolve(sig, k)
        c = -np.sqrt(a) * np.diff(conv)
        d = (len(c) - len(sig)) / 2.0
        out[r] = c[int(np.floor(d)): len(c) - int(np.ceil(d))]
    return out


def resample_fft(x, fs, target):
    n_new = int(round(len(x) * target / fs))
    X = np.fft.rfft(x)
    m = n_new // 2 + 1
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, n_new) * (n_new / len(x))


def scalogram(seg):
    seg = (seg - seg.mean()) / (seg.std() + 1e-8)
    a = np.abs(cwt_morl(seg))
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    rgb = (colormaps["jet"](a)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((IMG, IMG), Image.BILINEAR)


def process(path):
    name = os.path.basename(path).replace("_piezo.wav", "").replace(".wav", "")
    w = wave.open(path)
    fs = w.getframerate()
    raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    volt = (raw / 16 + 2048) * 3.3 / 4095
    # mau loi: tut ve 0 V, cham tran 3,1 V, hoac sai dinh dang (do mat goi khi truyen)
    zero = (volt < 0.05) | (volt > 3.05) | (raw.astype(int) % 16 != 0)
    x = resample_fft(raw, fs, MODEL_FS)
    z12 = np.interp(np.arange(len(x)) * fs / MODEL_FS, np.arange(len(zero)), zero.astype(float)) > 0.5
    out = os.path.join(HERE, "du_lieu", "anh_cwt", name)
    bad_dir = os.path.join(out, "loi")
    os.makedirs(bad_dir, exist_ok=True)
    good = bad = 0
    sample = None
    s_good = None
    for i, s in enumerate(range(0, len(x) - WINDOW + 1, HOP)):
        img = scalogram(x[s:s + WINDOW])
        if z12[s:s + WINDOW].max() > 0:
            img.save(os.path.join(bad_dir, f"w{i:04d}.png")); bad += 1
        else:
            img.save(os.path.join(out, f"w{i:04d}.png")); good += 1
            if sample is None:
                sample = img; s_good = s
    # anh tong quan
    t = np.arange(len(volt)) / fs
    fig = Figure(figsize=(12, 8))
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(t, volt, lw=0.3, color="#c0392b"); ax1.set_ylabel("Piezo (V)"); ax1.set_ylim(0, 3.3)
    ax1.set_title(f"{name}: {len(volt)/fs:.1f} s, {good} anh CWT tot, {bad} anh loi")
    ax2 = fig.add_subplot(3, 1, 2)
    xs = x - x.mean()
    ax2.specgram(xs, NFFT=1024, Fs=MODEL_FS, noverlap=512, cmap="jet"); ax2.set_ylabel("Tan so (Hz)")
    ax2.set_xlabel("Thoi gian (s) - pho tan (12 kHz)")
    if sample is not None:
        ax3 = fig.add_subplot(3, 2, 5); ax3.imshow(sample); ax3.set_title("Vi du anh CWT 224x224"); ax3.axis("off")
    ax4 = fig.add_subplot(3, 2, 6)
    st = int(s_good * fs / MODEL_FS) if s_good is not None else len(volt) // 2
    seg = volt[st: st + 2000]
    ax4.plot(np.arange(len(seg)) / fs * 1000, seg, lw=0.8, color="#c0392b"); ax4.set_xlabel("ms (doan ung voi anh CWT ben trai)")
    fig.tight_layout()
    ov = os.path.join(HERE, "du_lieu", "anh_cwt", f"{name}_tong_quan.png")
    fig.savefig(ov, dpi=110)
    print(f"{name}: {good} anh tot, {bad} anh loi -> {out}")
    return good, bad


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "du_lieu", "*_piezo.wav")))
    for f in files:
        process(f)
