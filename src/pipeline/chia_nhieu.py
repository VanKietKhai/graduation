"""chia_nhieu.py - v8 (ke hoach nhieu da dang, 2026-12-14): chia kho nhieu (noise_bank.npz, 130 file) theo VAI TRO.

  1) Liet ke - CHI DOC, chay truoc de xac nhan bo Noise15:
       python chia_nhieu.py --store <store_v41> --liet-ke --out noise_v8
     In danh sach file tung bo (do dai, ty le doan im lang, SHA noi dung), KIEM TRA TRUNG NOI DUNG giua Noise15 va
     cac bo khac (ke ca khi file duoc luu o tan so lay mau khac), va ban chia SE duoc chot. Ghi noise_v8/noise_liet_ke.csv
     + noise_v8/noise_trung.csv. Khong ghi gi vao store.
  2) Chot ban chia (1 lan):
       python chia_nhieu.py --store <store_v41> --chia --out noise_v8
     -> noise_v8/noise_split.json (co SHA256). File da co thi CHI doi chieu, khong ghi de.
  3) Kiem tra lai bat ky luc nao:
       python chia_nhieu.py --store <store_v41> --kiem-tra --out noise_v8

Quy tac chia (chot truoc, ke hoach v8):
  test  = CA BO Noise15 (giao thuc 2). Khong bao gio vao train/val.
  loai  = file cua bo khac TRUNG NOI DUNG voi 1 file Noise15 (kiem tra bang tuong quan, khong chi bang ten/SHA:
          vd Noise15 n101 = NOISEX white, n102 = NOISEX babble, luu o 16 kHz) -> khong dung o train LAN val;
          va ban sao Y HET (cung SHA mau) trong bo khac: giu 1 ban (ten nho nhat), bo ban con lai (vd Nonspeech n9 = n7).
  val   = ~15% file moi bo con lai (NOISEX-92, Nonspeech), thu tu theo hash(seed 2026 | ten file), toi thieu 1 file.
  train = phan con lai.
  Assert: 3 vai tro roi nhau ve TEN va ve SHA noi dung; moi file co dung 1 vai tro (hoac bi loai); fs = 12 kHz.

train.py (--recipe v8) goi ensure_pools(): tao noise_train.npy / noise_val.npy (memmap) tu noise_bank.npz, chi chua file
cua dung vai tro, kiem tra SHA tung file. Kho test KHONG bao gio duoc tao thanh file .npy, khong mo trong vong train/val.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from cwt_core import FS, WIN
from noise import NOISE15_FS, ROLES, NoiseBank, NoisePool, norm_name, samples_sha

TEST_SET = "noise15"
SEED = 2026
VAL_FRAC = 0.15
SPLIT_FILE = "noise_split.json"

# ---- kiem tra trung noi dung (chot truoc; hieu chinh tren ban cong khai cua kho nhieu, 2026-12-14)
DEC = 4                        # 12 kHz -> 3 kHz (noi dung trung van con o tan thap, bot troi do lech toc do)
PRE = 0.97                     # nhan manh tan cao (lam phang pho 1/f) truoc khi tuong quan
L1, K1 = 1024, 3               # buoc 1 (sang loc): doan 0,34 s, 3 doan / file
S1 = 0.5                       # buoc 1: NCC >= S1 -> dua sang buoc 2
L2, K2 = 2048, 4               # buoc 2 (xac nhan): doan 0,68 s, 4 doan
S2 = 0.75                      # TRUNG neu trung vi NCC buoc 2 >= S2 HOAC tuong quan toan file (da can lech) >= S2
# Noise15 (.raw, khong co header) duoc doc nhu 20 kHz. Neu Fs that khac, noi dung bi co gian -> thu cac Fs nay.
FS_THU = (8000, 11025, 16000, 19980, 20000, 22050, 32000, 44100, 48000)
NFFT = 1 << 15
VAR_MIN = 0.01                 # cua so (da z-score ca file) co phuong sai < 1% -> coi la im lang, khong tinh NCC


# ---------------------------------------------------------------- bang file
def bang_file(bank: NoiseBank) -> pd.DataFrame:
    rows = []
    for i, nm in enumerate(bank.names):
        x = np.asarray(bank.data[bank.offsets[i]:bank.offsets[i] + bank.lengths[i]], dtype=np.float32)
        nw = len(x) // WIN
        sd = np.std(x[:nw * WIN].reshape(nw, WIN), axis=1) if nw else np.array([])
        rows.append({"i": i, "ten": norm_name(nm), "bo": str(bank.set_names[bank.set_id[i]]), "mau_12k": int(len(x)),
                     "giay": round(len(x) / FS, 2), "ty_le_im_lang": float((sd <= NoiseBank.SILENT_REL * bank.file_std[i]).mean()) if nw else np.nan,
                     "sha_mau": samples_sha(x)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tuong quan chuan hoa (NCC)
def _prep(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """12 kHz -> 3 kHz (co gian thoi gian theo scale neu can), nhan manh tan cao, z-score."""
    fr = Fraction(scale / DEC).limit_denominator(4000)
    y = resample_poly(np.asarray(x, np.float64), fr.numerator, fr.denominator)
    y = y[1:] - PRE * y[:-1]
    return (y - y.mean()) / (y.std() + 1e-12)


def _pieces(y: np.ndarray, k: int, L: int) -> list[np.ndarray]:
    if len(y) < L:
        return []
    pos = np.linspace(0, len(y) - L, k + 2)[1:-1].astype(int)
    out = [y[p:p + L] for p in pos]
    return [p for p in out if p.std() > 1e-3]


def ncc_max(piece: np.ndarray, sig: np.ndarray) -> float:
    """max |NCC| cua doan piece truot tren sig (FFT). nan neu sig ngan hon piece."""
    L = len(piece)
    if len(sig) < L:
        return float("nan")
    p = piece - piece.mean()
    n = 1 << int(np.ceil(np.log2(len(sig) + L)))
    c = np.fft.irfft(np.fft.rfft(sig, n) * np.conj(np.fft.rfft(p, n)), n)[:len(sig) - L + 1]
    cs, cs2 = np.r_[0, np.cumsum(sig)], np.r_[0, np.cumsum(sig ** 2)]
    s1, s2 = cs[L:] - cs[:-L], cs2[L:] - cs2[:-L]
    var = s2 - s1 ** 2 / L
    ok = var > VAR_MIN * L                       # bo cua so gan im lang (mau so ~0 lam NCC phong dai)
    if not ok.any():
        return float("nan")
    return float(np.max(np.abs(c[ok]) / (np.linalg.norm(p) * np.sqrt(var[ok]))))


def global_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Can lech 2 tin hieu theo dinh tuong quan cheo, tra he so tuong quan tren doan chong nhau."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    k = int(np.argmax(np.abs(c)))
    lag = k if k < n // 2 else k - n
    x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
    m = min(len(x), len(y))
    if m < 64:
        return float("nan")
    return float(np.corrcoef(x[:m], y[:m])[0, 1])


def batch_max_ncc(pieces: np.ndarray, sigs: list[np.ndarray]) -> np.ndarray:
    """max |NCC| cua tung doan (hang, cung do dai L) tren tung tin hieu (cot). Xu ly theo khoi FFT (nhanh hon tung cap)."""
    P, L = pieces.shape
    out = np.full((P, len(sigs)), np.nan)
    pc = pieces - pieces.mean(1, keepdims=True)
    pn = np.linalg.norm(pc, axis=1)
    F = np.conj(np.fft.rfft(pc, NFFT, axis=1)).astype(np.complex64)
    B = NFFT - L + 1
    for j, s in enumerate(sigs):
        if len(s) < L:
            continue
        cs, cs2 = np.r_[0, np.cumsum(s)], np.r_[0, np.cumsum(s ** 2)]
        best = np.zeros(P)
        for st in range(0, len(s) - L + 1, B):
            seg = s[st:st + B + L - 1]
            nv = len(seg) - L + 1
            c = np.fft.irfft(np.fft.rfft(seg, NFFT).astype(np.complex64)[None, :] * F, NFFT, axis=1)[:, :nv]
            s1 = cs[st + L:st + L + nv] - cs[st:st + nv]
            s2 = cs2[st + L:st + L + nv] - cs2[st:st + nv]
            var = s2 - s1 ** 2 / L
            ok = var > VAR_MIN * L                   # bo cua so gan im lang
            if not ok.any():
                continue
            den = np.sqrt(var[ok])[None, :] * pn[:, None]
            best = np.maximum(best, np.max(np.abs(c[:, ok]) / den, axis=1))
        out[:, j] = best
    return out


def kiem_tra_trung(bank: NoiseBank, tab: pd.DataFrame, log=print) -> pd.DataFrame:
    """Moi cap (file Noise15, Fs gia dinh, file bo khac): NCC buoc 1 (2 chieu); cap >= S1 -> buoc 2 (NCC doan dai +
    tuong quan toan file). Tra bang cac cap da xet buoc 2 (+ cap cao nhat moi file Noise15 de doi chieu)."""
    t0 = time.time()
    raw = lambda i: np.asarray(bank.data[bank.offsets[i]:bank.offsets[i] + bank.lengths[i]], np.float64)
    te = tab[tab.bo == TEST_SET].i.tolist()
    ot = tab[tab.bo != TEST_SET].i.tolist()
    O = {j: _prep(raw(j)) for j in ot}
    T = {(i, f): _prep(raw(i), NOISE15_FS / f) for i in te for f in FS_THU}
    keys, pcs = [], []
    for (i, f), y in T.items():
        for p in _pieces(y, K1, L1):
            keys.append((i, f)); pcs.append(p)
    log(f"  buoc 1a: {len(pcs)} doan Noise15 x {len(ot)} file khac ...")
    A = batch_max_ncc(np.stack(pcs), [O[j] for j in ot])          # [doan, file khac]
    s1 = {}
    for r, k in enumerate(keys):
        for c, j in enumerate(ot):
            s1[(k[0], k[1], j)] = max(s1.get((k[0], k[1], j), 0.0), np.nan_to_num(A[r, c]))
    okeys, opcs = [], []
    for j in ot:
        for p in _pieces(O[j], 2, L1):
            okeys.append(j); opcs.append(p)
    tk = list(T)
    log(f"  buoc 1b: {len(opcs)} doan file khac x {len(tk)} (file Noise15, Fs gia dinh) ... ({time.time() - t0:.0f} s)")
    Bm = batch_max_ncc(np.stack(opcs), [T[k] for k in tk])         # [doan, (i, f)]
    for r, j in enumerate(okeys):
        for c, (i, f) in enumerate(tk):
            s1[(i, f, j)] = max(s1.get((i, f, j), 0.0), np.nan_to_num(Bm[r, c]))
    rows = []
    for i in te:
        best = max(((v, f, j) for (ii, f, j), v in s1.items() if ii == i), default=(0.0, None, None))
        cand = {(f, j) for (ii, f, j), v in s1.items() if ii == i and v >= S1}
        if best[1] is not None:
            cand.add((best[1], best[2]))                               # luon xac nhan cap cao nhat de bao cao
        for f, j in sorted(cand):
            y = T[(i, f)]
            n2 = [ncc_max(p, O[j]) for p in _pieces(y, K2, L2)] + [ncc_max(p, y) for p in _pieces(O[j], K2, L2)]
            n2 = [v for v in n2 if np.isfinite(v)]
            med = float(np.median(n2)) if n2 else float("nan")
            g = global_corr(y, O[j])
            rows.append({"file_noise15": tab.ten[i], "fs_gia_dinh": f, "file_khac": tab.ten[j], "bo_khac": tab.bo[j],
                         "ncc_buoc1": round(float(s1[(i, f, j)]), 3), "ncc_buoc2_trung_vi": round(med, 3),
                         "tuong_quan_toan_file": round(g, 3),
                         "trung": bool((np.isfinite(med) and med >= S2) or (np.isfinite(g) and g >= S2))})
    log(f"  xong kiem tra trung noi dung sau {time.time() - t0:.0f} s ({len(rows)} cap da xac nhan o buoc 2)")
    return pd.DataFrame(rows, columns=["file_noise15", "fs_gia_dinh", "file_khac", "bo_khac", "ncc_buoc1",
                                       "ncc_buoc2_trung_vi", "tuong_quan_toan_file", "trung"])


# ---------------------------------------------------------------- chia
def _core(sp: dict) -> dict:
    return {k: sp[k] for k in ("phien_ban", "test_set", "seed", "val_frac", "fs", "train", "val", "test", "loai",
                               "loai_ly_do", "set_of", "sha_mau", "quy_tac_trung")}


def split_sha(sp: dict) -> str:
    return hashlib.sha256(json.dumps(_core(sp), sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def chia(tab: pd.DataFrame, loai: dict[str, str], seed: int = SEED, val_frac: float = VAL_FRAC) -> dict:
    """loai: {ten file bo khac: ly do} (trung noi dung voi Noise15). Them: ban sao y het (cung SHA) trong bo khac ->
    giu 1 file (ten nho nhat), cac ban con lai bi loai (tranh 2 ban cung noi dung o 2 vai tro / nhan doi trong so)."""
    names = tab.ten.tolist()
    assert len(set(names)) == len(names), "ten file nhieu bi trung"
    sets = sorted(set(tab.bo))
    assert TEST_SET in sets, f"khong co bo {TEST_SET} trong kho: {sets}"
    loai = dict(loai)
    test_sha = set(tab.sha_mau[tab.bo == TEST_SET])
    for _, g in tab[tab.bo != TEST_SET].groupby("sha_mau"):
        fl = sorted(g.ten)
        for n in fl:
            if n in loai:
                continue
            if g.sha_mau.iloc[0] in test_sha:
                loai[n] = "cung SHA voi 1 file Noise15"
            elif n != fl[0]:
                loai[n] = f"ban sao y het (cung SHA) cua {fl[0]}"
    key = lambda n: hashlib.blake2b(f"{seed}|{n}".encode(), digest_size=8).hexdigest()
    sp = {"phien_ban": "v8", "test_set": TEST_SET, "seed": seed, "val_frac": val_frac, "fs": FS,
          "train": [], "val": [], "test": sorted(tab.ten[tab.bo == TEST_SET]), "loai": sorted(loai),
          "loai_ly_do": {k: loai[k] for k in sorted(loai)},
          "set_of": dict(zip(tab.ten, tab.bo)), "sha_mau": dict(zip(tab.ten, tab.sha_mau)),
          "quy_tac_trung": {"dec": DEC, "pre": PRE, "L1": L1, "K1": K1, "S1": S1, "L2": L2, "K2": K2, "S2": S2,
                            "fs_thu": list(FS_THU), "noise15_fs_doc": NOISE15_FS}}
    assert not set(loai) & set(sp["test"]), "file Noise15 khong the bi loai"
    for s in sets:
        if s == TEST_SET:
            continue
        fl = sorted((n for n in tab.ten[tab.bo == s] if n not in set(loai)), key=key)
        k = max(1, int(round(val_frac * len(fl))))
        assert len(fl) - k >= 1, f"bo {s} qua it file de chia"
        sp["val"] += fl[:k]
        sp["train"] += fl[k:]
    sp["train"], sp["val"] = sorted(sp["train"]), sorted(sp["val"])
    check_split(sp)
    sp["sha256"] = split_sha(sp)
    return sp


def check_split(sp: dict) -> None:
    tr, va, te, lo = (set(sp[r]) for r in ("train", "val", "test", "loai"))
    assert not (tr & va or tr & te or va & te or lo & (tr | va | te)), "mot file nhieu nam o 2 vai tro"
    assert tr | va | te | lo == set(sp["sha_mau"]), "co file nhieu bi bo sot hoac thua"
    assert all(sp["set_of"][n] == sp["test_set"] for n in te), "kho test co file ngoai Noise15"
    assert not any(sp["set_of"][n] == sp["test_set"] for n in tr | va), "file Noise15 lot vao train/val"
    h = sp["sha_mau"]
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        assert not ({h[n] for n in sp[a]} & {h[n] for n in sp[b]}), f"noi dung nhieu trung (SHA) giua {a} va {b}"
    assert sp["fs"] == FS, "ban chia khong phai 12 kHz"


def load_split(path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / SPLIT_FILE
    if not p.is_file():
        raise SystemExit(f"khong thay {p}: chay chia_nhieu.py --chia truoc")
    sp = json.loads(p.read_text(encoding="utf-8"))
    if split_sha(sp) != sp.get("sha256"):
        raise SystemExit(f"{p}: SHA256 khong khop noi dung (file da bi sua?)")
    check_split(sp)
    return sp


# ---------------------------------------------------------------- kho .npy cho train / val
def build_pool_npy(bank: NoiseBank, sp: dict, role: str, out_dir) -> tuple[Path, Path]:
    if role not in ("train", "val"):
        raise AssertionError(f"chi tao file .npy cho train/val, khong cho {role}")
    pool = NoisePool.from_bank(bank, sp, role)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npy, meta = out / f"noise_{role}.npy", out / f"noise_{role}.json"
    np.save(npy, np.asarray(pool.data, np.float32))
    meta.write_text(json.dumps({"role": role, "split_sha256": sp["sha256"], "fs": FS, "names": pool.names,
                                "set_of": pool.set_of, "offsets": pool.offsets.tolist(), "lengths": pool.lengths.tolist()},
                               ensure_ascii=False), encoding="utf-8")
    return npy, meta


def ensure_pools(bank: NoiseBank | None, sp: dict, cache_dir, roles=("train", "val"), log=print) -> dict:
    """Tra {vai tro: NoisePool memmap} cho train/val. Thieu hoac khong khop ban chia thi tao lai tu noise_bank.npz."""
    if "test" in roles:
        raise AssertionError("train.py khong duoc mo kho test")
    out = {}
    for r in roles:
        npy, meta = Path(cache_dir) / f"noise_{r}.npy", Path(cache_dir) / f"noise_{r}.json"
        ok = npy.is_file() and meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("split_sha256") == sp["sha256"]
        if not ok:
            if bank is None:
                raise SystemExit(f"can noise_bank.npz trong store de tao {npy.name}")
            log(f"  tao {npy} tu noise_bank.npz (vai tro {r})")
            build_pool_npy(bank, sp, r, cache_dir)
        out[r] = NoisePool.open_npy(str(npy), str(meta), r, sp, verify=True)
        log(f"  kho nhieu {r}: {len(out[r].names)} file, {len(out[r].data) / FS / 60:.1f} phut, SHA tung file khop ban chia")
    return out


# ---------------------------------------------------------------- kho gia lap (CHI dung cho selftest)
def kho_gia_lap(npz, seed: int = 7) -> dict:
    """noise_bank.npz gia lap cho selftest: noisex92 4 file (white.wav = CUNG noi dung voi noise15 n101 nhung n101 luu
    16 kHz va bi doc nhu 20 kHz), noise15 3 file, nonspeech 6 file (n5 = ban sao y het n4). Ten dung dau \\ nhu tren Windows."""
    rng = np.random.default_rng(seed)

    def mau(n, beta):
        f = np.fft.rfftfreq(n, 1 / FS); f[0] = f[1]
        return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * f ** (beta / 2), n)

    goc = rng.standard_normal(36000)
    files = [("noisex92", "NoiseX-92\\white.wav", goc), ("noisex92", "NoiseX-92\\f1.wav", mau(30000, -1)),
             ("noisex92", "NoiseX-92\\f2.wav", mau(33000, -2)), ("noisex92", "NoiseX-92\\f3.wav", mau(27000, 0)),
             ("noise15", "Noise15\\n101.raw", resample_poly(goc, 4, 5)), ("noise15", "Noise15\\n102.raw", mau(26000, -1)),
             ("noise15", "Noise15\\n103.raw", mau(29000, 1))]
    ns = [mau(int(rng.integers(24000, 34000)), float(rng.uniform(-2, 1))) for _ in range(5)]
    files += [("nonspeech", f"Nonspeech\\n{k + 1}.wav", x) for k, x in enumerate(ns)]
    files.append(("nonspeech", "Nonspeech\\n6.wav", ns[3].copy()))          # n6 = ban sao y het n4
    sets = sorted({f[0] for f in files})
    data = np.concatenate([x.astype(np.float32) for _, _, x in files])
    lens = np.array([len(x) for _, _, x in files], np.int64)
    np.savez(npz, data=data, offsets=np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64), lengths=lens,
             set_id=np.array([sets.index(f[0]) for f in files], np.int16), set_names=np.array(sets),
             names=np.array([f[1] for f in files]))
    return {"trung_noise15": "NoiseX-92/white.wav", "ban_sao": "Nonspeech/n6.wav"}


# ---------------------------------------------------------------- chinh
def _bao_cao(tab: pd.DataFrame, T: pd.DataFrame, sp: dict) -> str:
    out = ["# Kho nhieu: liet ke va ban chia v8", ""]
    for b, g in tab.groupby("bo"):
        out.append(f"## Bo {b}: {len(g)} file, {g.giay.sum() / 60:.1f} phut (12 kHz)")
        for _, r in g.iterrows():
            vt = next((k for k in ("train", "val", "test", "loai") if r.ten in sp[k]), "?")
            out.append(f"  {r.ten:<34} {r.giay:8.1f} s  im lang {r.ty_le_im_lang * 100:5.1f}%  sha {r.sha_mau[:12]}  -> {vt.upper()}")
        out.append("")
    out.append(f"## Kiem tra trung noi dung (Noise15 x bo khac), nguong {S2}")
    for _, r in T.sort_values(["trung", "ncc_buoc2_trung_vi"], ascending=False).iterrows():
        out.append(f"  {'TRUNG ' if r.trung else '      '}{r.file_noise15:<20} (coi la {r.fs_gia_dinh} Hz) ~ {r.file_khac:<28} "
                   f"NCC1 {r.ncc_buoc1:.2f} | NCC2 {r.ncc_buoc2_trung_vi:.2f} | toan file {r.tuong_quan_toan_file:.2f}")
    out += ["", f"## Ban chia: train {len(sp['train'])} | val {len(sp['val'])} | test {len(sp['test'])} | loai {len(sp['loai'])}",
            *[f"  LOAI {k}: {v}" for k, v in sp["loai_ly_do"].items()], f"  val: {sp['val']}", f"  SHA256 ban chia: {sp['sha256']}"]
    return "\n".join(out)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="thu muc store_v41 (chua noise_bank.npz)")
    ap.add_argument("--out", default="noise_v8")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--liet-ke", action="store_true", help="chi doc: in danh sach + kiem tra trung + ban chia du kien")
    g.add_argument("--chia", action="store_true", help="chot ban chia: ghi noise_split.json (1 lan)")
    g.add_argument("--kiem-tra", action="store_true", help="doi chieu noise_split.json da chot voi noise_bank.npz")
    a = ap.parse_args(argv)
    nb = Path(a.store) / "noise_bank.npz"
    if not nb.is_file():
        raise SystemExit(f"khong thay {nb}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bank = NoiseBank(str(nb))
    tab = bang_file(bank)
    print(f"noise_bank.npz: {len(tab)} file | " + ", ".join(f"{b} {n}" for b, n in tab.bo.value_counts().sort_index().items()))
    if a.kiem_tra:
        sp = load_split(out)
        cur = dict(zip(tab.ten, tab.sha_mau))
        bad = [n for n, h in sp["sha_mau"].items() if cur.get(n) != h]
        if bad or set(cur) != set(sp["sha_mau"]):
            raise SystemExit(f"KHONG KHOP: {len(bad)} file khac noi dung / thieu: {bad[:5]}")
        for r in ("train", "val", "test"):
            NoisePool.from_bank(bank, sp, r)
        print(f"KHOP: ban chia {sp['sha256'][:16]}... | train {len(sp['train'])} val {len(sp['val'])} "
              f"test {len(sp['test'])} loai {len(sp['loai'])}")
        return sp
    T = kiem_tra_trung(bank, tab)
    loai = {}
    for _, r in T[T.trung].iterrows():
        loai.setdefault(r.file_khac, f"trung noi dung voi {r.file_noise15} (coi la {r.fs_gia_dinh} Hz): "
                                     f"NCC2 {r.ncc_buoc2_trung_vi:.2f}, toan file {r.tuong_quan_toan_file:.2f}")
    sp = chia(tab, loai)
    md = _bao_cao(tab, T, sp)
    print(md)
    tab.drop(columns="i").to_csv(out / "noise_liet_ke.csv", index=False)
    T.to_csv(out / "noise_trung.csv", index=False)
    if a.liet_ke:
        (out / "noise_liet_ke.md").write_text(md + "\n", encoding="utf-8")
        print(f"\n(chi doc) da ghi {out / 'noise_liet_ke.md'}, noise_liet_ke.csv, noise_trung.csv. Chua chot ban chia.")
        return sp
    f = out / SPLIT_FILE
    if f.is_file():
        old = load_split(f)
        if old["sha256"] != sp["sha256"]:
            raise SystemExit(f"{f} da chot voi ban chia KHAC ({old['sha256'][:12]} vs {sp['sha256'][:12]}). Khong ghi de.")
        print(f"{f} da chot truoc do va KHOP ({sp['sha256'][:16]}...)")
        return old
    sp["thong_tin"] = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "noise_bank_sha256": hashlib.sha256(nb.read_bytes()).hexdigest(),
                       "cap_trung": T[T.trung].to_dict("records")}
    f.write_text(json.dumps(sp, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "noise_liet_ke.md").write_text(md + "\n", encoding="utf-8")
    assert load_split(f)["sha256"] == sp["sha256"]
    print(f"\nDA CHOT {f} (SHA256 {sp['sha256']})")
    return sp


if __name__ == "__main__":
    main()
