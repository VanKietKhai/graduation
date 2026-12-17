"""noise.py - nhieu cho ke hoach v4.1 (muc 4.2).

  Train, val : nhieu TRANG (v4.1, v4.2). v5 (--recipe v5): nhieu MAU TONG HOP 'colored' (trang/hong/nau/pho ngau nhien),
               sinh bang cong thuc, KHONG lay tu file nhieu that nao (xem colored_noise).
  Test trong mien, HUST : nhieu MOI TRUONG, kho 130 file (NOISEX-92, Noise15, Nonspeech);
                          chon bo voi xac suat 1/3, roi chon file, roi chon doan 2048 mau ngau nhien.

Val/test/HUST dung seed CO DINH theo (uid cua so, muc SNR, loai nhieu) -> chay lai bao nhieu lan cung ra
dung cung mot cua so nhieu, khong can luu anh ra dia. Train dung rng thay doi moi epoch.

build_noise_bank() doc 130 file mot lan, dua ve 12 kHz va luu noise_bank.npz (de may Kaggle khong can
thu muc nhieu goc).

v8 (--recipe v8, ke hoach nhieu da dang 2026-12-14): kho nhieu chia theo VAI TRO bang chia_nhieu.py (noise_split.json):
  test = CA BO Noise15 (giao thuc 2) | val, train = NOISEX-92 + Nonspeech chia theo file (bo file trung noi dung voi Noise15).
  NoisePool chi chua file cua DUNG 1 vai tro, kiem tra SHA tung file; colored_noise_v8 them nhieu xanh (f^+1), tim (f^+2);
  mix_checked = mix_snr + kiem tra lai SNR thuc te. colored_noise / add_noise / eval_window cua v5 giu NGUYEN.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat, wavfile

from cwt_core import FS, WIN, mix_snr, resample_to

NOISE_ROOT = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\Noises-master"
NOISE_SET_PATTERNS = {"noisex92": r"noise[\s_-]?x", "noise15": r"noise[\s_-]?15", "nonspeech": r"non[\s_-]?speech"}
NOISE_SET_EXTS = {"noisex92": (".mat", ".wav"), "noise15": (".raw", ".wav"), "nonspeech": (".wav",)}
NOISEX_FS = 19_980
NOISE15_FS = 20_000


# ---------------------------------------------------------------- doc file nhieu goc (lay tu v3)
def load_noise_file(path: str) -> tuple[np.ndarray, float]:
    """.wav: Fs trong header; .raw: int16, 20 kHz; .mat (NOISEX-92): bien fs neu co, neu khong 19 980 Hz."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".wav":
        fs, x = wavfile.read(path)
        x = x.astype(np.float64)
        return (x.mean(axis=1) if x.ndim > 1 else x), float(fs)
    if ext == ".raw":
        return np.fromfile(path, dtype="<i2").astype(np.float64), float(NOISE15_FS)
    if ext == ".mat":
        m = loadmat(path)
        fs_key = next((k for k in m if k.lower() in ("fs", "sr", "sample_rate")), None)
        fs = float(np.asarray(m[fs_key]).ravel()[0]) if fs_key else float(NOISEX_FS)
        data = [np.asarray(m[k]) for k in m if not k.startswith("__") and np.asarray(m[k]).size > 1]
        if not data:
            raise KeyError(f"{path}: khong co mang nhieu")
        return max(data, key=lambda a: a.size).astype(np.float64).ravel(), fs
    raise ValueError(f"{path}: dinh dang {ext} khong ho tro")


def _find_subdir(root: Path, pattern: str, max_depth: int = 4):
    rx = re.compile(pattern, re.IGNORECASE)
    hits = [d for d in root.rglob("*") if d.is_dir() and rx.search(d.name) and len(d.relative_to(root).parts) <= max_depth]
    return min(hits, key=lambda d: (len(d.parts), str(d))) if hits else None


def find_noise_pool(noise_root: str) -> dict[str, list[str]]:
    root = Path(noise_root)
    if not root.is_dir():
        raise SystemExit(f"khong thay thu muc nhieu: {noise_root}")
    pool = {}
    for name, pat in NOISE_SET_PATTERNS.items():
        d = _find_subdir(root, pat)
        files = sorted(str(p) for p in d.rglob("*") if p.suffix.lower() in NOISE_SET_EXTS[name]) if d else []
        print(f"  bo nhieu {name}: {d} ({len(files)} file)")
        if files:
            pool[name] = files
    if len(pool) != 3:
        raise SystemExit(f"can du 3 bo nhieu, chi tim thay {sorted(pool)}")
    return pool


def build_noise_bank(noise_root: str, out_npz: str) -> dict:
    """Doc toan bo kho nhieu, dua ve 12 kHz, luu 1 file npz: data (noi lien), offsets, lengths, set_id, names."""
    pool = find_noise_pool(noise_root)
    sets = sorted(pool)
    chunks, offsets, lengths, set_id, names = [], [], [], [], []
    off = 0
    for si, s in enumerate(sets):
        for f in pool[s]:
            x, fs = load_noise_file(f)
            y = resample_to(x, fs, FS).astype(np.float32)
            if y.size < WIN:
                print(f"  bo qua {f}: ngan hon {WIN} mau")
                continue
            chunks.append(y); offsets.append(off); lengths.append(y.size); set_id.append(si)
            names.append(str(Path(f).relative_to(noise_root)))
            off += y.size
    np.savez(out_npz, data=np.concatenate(chunks), offsets=np.array(offsets, np.int64),
             lengths=np.array(lengths, np.int64), set_id=np.array(set_id, np.int16),
             set_names=np.array(sets), names=np.array(names))
    info = {s: int(sum(1 for i in set_id if sets[i] == s)) for s in sets}
    print(f"  noise_bank: {len(names)} file {info} -> {out_npz}")
    return info


class NoiseBank:
    def __init__(self, npz: str):
        z = np.load(npz, allow_pickle=False)
        self.data, self.offsets, self.lengths = z["data"], z["offsets"], z["lengths"]
        self.set_id, self.set_names, self.names = z["set_id"], z["set_names"], z["names"]
        self.by_set = [np.where(self.set_id == i)[0] for i in range(len(self.set_names))]
        # do lech chuan tung file, de nhan ra doan "im lang" (so 0 / gan nhu hang so) trong file nhieu
        self.file_std = np.array([float(np.std(self.data[o:o + L])) for o, L in zip(self.offsets, self.lengths)])

    SILENT_REL = 1e-4      # doan co std < 1e-4 x std ca file = im lang (vd. doan dem so 0 trong file wav)
    MAX_TRIES = 100

    def segment(self, rng: np.random.Generator, n: int = WIN) -> np.ndarray:
        """Chon bo (1/3 moi bo) -> chon file -> chon doan n mau. Doan im lang thi rut lai (van theo cung rng,
        nen val/test/HUST van co dinh theo seed). Sua 07/12/2026: doan im lang lam mix_snr bao loi cong suat = 0."""
        for _ in range(self.MAX_TRIES):
            files = self.by_set[int(rng.integers(len(self.by_set)))]
            i = files[int(rng.integers(len(files)))]
            start = int(rng.integers(0, self.lengths[i] - n + 1))
            o = self.offsets[i] + start
            seg = self.data[o:o + n].astype(np.float64)
            if np.std(seg) > self.SILENT_REL * self.file_std[i]:
                return seg
        raise RuntimeError(f"rut {self.MAX_TRIES} lan deu ra doan nhieu im lang: kiem tra noise_bank.npz")


# ---------------------------------------------------------------- seed co dinh cho val/test/HUST
def fixed_rng(uid: str, snr, kind: str, base_seed: int = 42) -> np.random.Generator:
    h = hashlib.blake2b(f"{base_seed}|{kind}|{snr}|{uid}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


# ---------------------------------------------------------------- v5: nhieu mau tong hop (chot truoc, ke hoach v5 muc 1)
COLORED_TYPES = ("white", "pink", "brown", "random")
COLORED_P = (0.2, 0.2, 0.2, 0.4)
BUMPS = 3                       # pho ngau nhien: 3 "buou" trong mien log-tan so
BUMP_FC = (20.0, 5000.0)        # tam buou (Hz), rut deu theo log
BUMP_WIDTH_OCT = (0.3, 1.5)     # do rong buou (octave) = 2 do lech chuan cua Gauss theo log2(f)
BUMP_DB = (0.0, 20.0)           # do cao buou (dB)


def colored_noise(n: int, rng: np.random.Generator, kind: str | None = None) -> tuple[np.ndarray, str]:
    """Nhieu Gauss trang loc trong mien tan so (rfft -> nhan bien do -> irfft). Tra ve (nhieu, loai).
    white: pho phang | pink: PSD ~ 1/f | brown: PSD ~ 1/f^2 | random: 3 buou Gauss theo log2(f), cao 0-20 dB.
    Thanh phan DC dat = 0 (mix_snr cung bo DC). Do lon khong quan trong: mix_snr chinh theo SNR."""
    if kind is None:
        kind = COLORED_TYPES[int(rng.choice(len(COLORED_TYPES), p=COLORED_P))]
    w = rng.standard_normal(n)
    if kind == "white":
        return w, kind
    f = np.fft.rfftfreq(n, 1.0 / FS)
    f[0] = f[1]                                   # tranh chia cho 0; bin DC bi bo duoi day
    if kind == "pink":
        g = f ** -0.5
    elif kind == "brown":
        g = 1.0 / f
    elif kind == "random":
        lf = np.log2(f)
        db = np.zeros_like(f)
        for _ in range(BUMPS):
            c = rng.uniform(np.log2(BUMP_FC[0]), np.log2(BUMP_FC[1]))
            sd = rng.uniform(*BUMP_WIDTH_OCT) / 2.0
            db += rng.uniform(*BUMP_DB) * np.exp(-0.5 * ((lf - c) / sd) ** 2)
        g = 10.0 ** (db / 20.0)
    else:
        raise ValueError(f"loai nhieu mau khong hop le: {kind}")
    g[0] = 0.0
    return np.fft.irfft(np.fft.rfft(w) * g, n), kind


def add_noise(w: np.ndarray, snr, kind: str, rng: np.random.Generator, bank: NoiseBank | None = None) -> np.ndarray:
    """kind: 'white', 'env' hoac 'colored' (v5). snr = 'clean' thi tra ve nguyen cua so."""
    if snr == "clean":
        return np.asarray(w, dtype=np.float64)
    if kind == "white":
        n = rng.standard_normal(w.size)
    elif kind == "colored":
        n = colored_noise(w.size, rng)[0]
    elif kind == "env":
        if bank is None:
            raise ValueError("can NoiseBank cho nhieu moi truong")
        n = bank.segment(rng, w.size)
    else:
        raise ValueError(f"loai nhieu khong hop le: {kind}")
    return mix_snr(w, n, float(snr))


def eval_window(w: np.ndarray, uid: str, snr, kind: str, bank: NoiseBank | None = None, base_seed: int = 42) -> np.ndarray:
    """Cua so danh gia (val: kind='white', v5 'colored'; test/HUST: kind='env') voi nhieu co dinh theo seed."""
    return add_noise(w, snr, kind, fixed_rng(uid, snr, kind, base_seed), bank)


# ---------------------------------------------------------------- v8: nhieu mau f^beta + kho nhieu theo vai tro
BETA = {"white": 0.0, "pink": -1.0, "brown": -2.0, "blue": 1.0, "violet": 2.0}   # PSD ~ f^beta
V8_TYPES = ("white", "pink", "brown", "blue", "violet", "random")
V8_P = (0.15, 0.15, 0.15, 0.10, 0.05, 0.40)
P_ENV = 0.5                      # v8: ty le cua so train dung nhieu THAT (kho train); con lai nhieu mau v8
ROLES = ("train", "val", "test")
# kieu nhieu danh gia v8 -> (vai tro kho bat buoc, ty le nhieu that)
V8_EVAL = {"v8val": ("val", P_ENV),   # val cua v8: 1/2 nhieu that kho val + 1/2 nhieu mau, co dinh theo uid
           "p2": ("test", 1.0),       # giao thuc 2: test bang Noise15
           "p2v": ("val", 1.0),       # bang phu: fold test voi nhieu that kho val (do khoang ho mien nhieu)
           "v9tr": ("train", P_ENV)}  # v9a: cua so TRAIN co dinh theo uid (kho train, nhu cong thuc v8) de fit lai lop cuoi


def colored_noise_v8(n: int, rng: np.random.Generator, kind: str | None = None) -> tuple[np.ndarray, str]:
    """Nhieu mau v8: PSD ~ f^beta (trang 0, hong -1, nau -2, xanh +1, tim +2) hoac pho ngau nhien 3 buou (= v5).
    Ty le V8_P. Bien do ~ f^(beta/2). Bo DC. Do lon khong quan trong (mix chinh theo SNR)."""
    if kind is None:
        kind = V8_TYPES[int(rng.choice(len(V8_TYPES), p=V8_P))]
    if kind == "random":
        return colored_noise(n, rng, "random")[0], kind
    if kind not in BETA:
        raise ValueError(f"loai nhieu mau v8 khong hop le: {kind}")
    w = rng.standard_normal(n)
    if BETA[kind] == 0.0:
        return w - w.mean(), kind
    f = np.fft.rfftfreq(n, 1.0 / FS)
    f[0] = f[1]
    g = f ** (BETA[kind] / 2.0)
    g[0] = 0.0
    return np.fft.irfft(np.fft.rfft(w) * g, n), kind


def mix_checked(w: np.ndarray, noise: np.ndarray, snr_db: float, tol_db: float = 1e-6) -> np.ndarray:
    """= cwt_core.mix_snr (cong suat tinh tren chinh cua so, sau khi bo DC) + kiem tra lai SNR thuc te."""
    w = np.asarray(w, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if noise.shape != w.shape:
        raise ValueError(f"doan nhieu {noise.shape} khac cua so {w.shape}")
    if not (np.isfinite(w).all() and np.isfinite(noise).all()):
        raise ValueError("cua so hoac nhieu co NaN/inf")
    y = mix_snr(w, noise, float(snr_db))
    s0 = w - w.mean()
    real = 10.0 * np.log10(np.mean(s0 ** 2) / np.mean((y - w) ** 2))
    if abs(real - float(snr_db)) > tol_db:
        raise AssertionError(f"SNR thuc te {real:.6f} dB khac {snr_db} dB")
    return y


def norm_name(name: str) -> str:
    """Ten file nhieu chuan hoa (dau / thay cho \\): ten trong noise_bank.npz tao tren Windows dung \\."""
    return str(name).replace("\\", "/")


def samples_sha(x: np.ndarray) -> str:
    """SHA256 cua CHINH mau nhieu (float32, 12 kHz) - so noi dung, khong phu thuoc ten file."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


class NoisePool:
    """Kho nhieu cua DUNG MOT vai tro (train / val / test) theo noise_split.json.
    open_npy: doc file .npy kieu memmap (train, val trong train.py: cac tien trinh con dung chung, khong chep).
    from_bank: lay tu noise_bank.npz cua store (danh gia: test Noise15, bang phu kho val).
    Ca hai deu kiem tra: dung vai tro, dung tap ten file, SHA tung file khop ban chia. Rut doan: chon bo (deu)
    -> chon file (deu) -> chon doan, bo doan im lang nhu NoiseBank."""

    SILENT_REL = NoiseBank.SILENT_REL
    MAX_TRIES = NoiseBank.MAX_TRIES

    def __init__(self, role: str, names, set_of, offsets, lengths, split_sha: str, data=None, npy: str | None = None):
        if role not in ROLES:
            raise ValueError(f"vai tro khong hop le: {role}")
        self.role, self.names, self.set_of = role, list(names), list(set_of)
        self.offsets, self.lengths = np.asarray(offsets, np.int64), np.asarray(lengths, np.int64)
        self.split_sha, self.npy, self._data = split_sha, npy, data
        self.sets = [np.where(np.asarray(self.set_of) == s)[0] for s in sorted(set(self.set_of))]
        d = self.data
        if int(self.offsets[-1] + self.lengths[-1]) != len(d):
            raise ValueError(f"kho {role}: do dai du lieu {len(d)} khong khop offsets/lengths")
        self.file_std = np.array([float(np.std(d[o:o + L])) for o, L in zip(self.offsets, self.lengths)])
        if (self.lengths < WIN).any():
            raise ValueError(f"kho {role}: co file ngan hon {WIN} mau")

    @property
    def data(self):
        if self._data is None:
            self._data = np.load(self.npy, mmap_mode="r")
        return self._data

    def __getstate__(self):
        d = self.__dict__.copy()
        if self.npy is not None:
            d["_data"] = None                   # memmap: moi tien trinh con tu mo lai, khong chep du lieu
        return d

    @staticmethod
    def _check(role: str, names, shas: dict, split: dict) -> None:
        if role not in ROLES:
            raise ValueError(f"vai tro khong hop le: {role}")
        if set(names) != set(split[role]) or len(names) != len(split[role]):
            raise AssertionError(f"kho {role} khong dung tap file cua ban chia")
        for n in names:
            if shas[n] != split["sha_mau"][n]:
                raise AssertionError(f"kho {role}: noi dung file {n} khac ban chia (SHA)")
        other = {split["sha_mau"][n] for r in ROLES if r != role for n in split[r]}
        if {shas[n] for n in names} & other:
            raise AssertionError(f"kho {role}: noi dung trung voi file cua vai tro khac")

    @classmethod
    def open_npy(cls, npy: str, meta_json: str, role: str, split: dict, verify: bool = True) -> "NoisePool":
        meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
        if meta["role"] != role:
            raise AssertionError(f"{meta_json}: kho vai tro {meta['role']}, can {role}")
        if meta["split_sha256"] != split["sha256"] or meta["fs"] != FS or split["fs"] != FS:
            raise AssertionError(f"{meta_json}: khong khop ban chia hoac tan so lay mau")
        data = np.load(npy, mmap_mode="r")
        if verify:
            shas = {n: samples_sha(data[o:o + L]) for n, o, L in zip(meta["names"], meta["offsets"], meta["lengths"])}
            cls._check(role, meta["names"], shas, split)
        return cls(role, meta["names"], meta["set_of"], meta["offsets"], meta["lengths"], split["sha256"], npy=npy)

    @classmethod
    def from_bank(cls, bank: NoiseBank, split: dict, role: str) -> "NoisePool":
        names = [norm_name(n) for n in bank.names]
        want = set(split[role])
        idx = [i for i, n in enumerate(names) if n in want]
        chunks, offs, lens, nm, so, shas, o = [], [], [], [], [], {}, 0
        for i in idx:
            x = np.asarray(bank.data[bank.offsets[i]:bank.offsets[i] + bank.lengths[i]], dtype=np.float32)
            shas[names[i]] = samples_sha(x)
            chunks.append(x); offs.append(o); lens.append(x.size); nm.append(names[i])
            so.append(str(bank.set_names[bank.set_id[i]])); o += x.size
        cls._check(role, nm, shas, split)
        return cls(role, nm, so, offs, lens, split["sha256"], data=np.concatenate(chunks))

    def segment(self, rng: np.random.Generator, n: int = WIN) -> np.ndarray:
        d = self.data
        for _ in range(self.MAX_TRIES):
            fl = self.sets[int(rng.integers(len(self.sets)))]
            i = int(fl[int(rng.integers(len(fl)))])
            o = int(self.offsets[i]) + int(rng.integers(0, int(self.lengths[i]) - n + 1))
            seg = np.asarray(d[o:o + n], dtype=np.float64)
            if np.std(seg) > self.SILENT_REL * self.file_std[i]:
                return seg
        raise RuntimeError(f"kho {self.role}: rut {self.MAX_TRIES} lan deu ra doan im lang")


def add_noise_v8(w: np.ndarray, snr, rng: np.random.Generator, pool: NoisePool, p_env: float = P_ENV) -> np.ndarray:
    """v8: voi xac suat p_env lay 1 doan nhieu THAT tu pool, con lai nhieu mau v8. Tron bang mix_checked."""
    if snr == "clean":
        return np.asarray(w, dtype=np.float64)
    if rng.random() < p_env:
        n = pool.segment(rng, w.size)
    else:
        n = colored_noise_v8(w.size, rng)[0]
    return mix_checked(w, n, float(snr))


def eval_window_v8(w: np.ndarray, uid: str, snr, kind: str, pool: NoisePool, base_seed: int = 42) -> np.ndarray:
    """Cua so danh gia v8 co dinh theo (uid, SNR, kieu): v8val (val), p2 (test Noise15), p2v (test voi kho val)."""
    if kind not in V8_EVAL:
        raise ValueError(f"kieu nhieu v8 khong hop le: {kind}")
    role, p = V8_EVAL[kind]
    if pool is None or pool.role != role:
        raise AssertionError(f"nhieu {kind} can kho vai tro {role}, nhan {None if pool is None else pool.role}")
    return add_noise_v8(w, snr, fixed_rng(uid, snr, kind, base_seed), pool, p)
