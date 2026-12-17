"""dataset.py - doc kho cua so 1D (build_store.py) cho huan luyen va danh gia, ke hoach v4.1 (muc 4.3, 4.4, 5, 6).

  Store            : mo windows.f32 + manifest.csv, kiem tra SHA256 manifest.
  round_split(r)   : vong r (0-4): test = fold r, val = fold r+1, train = 3 fold con lai (giong rounds.csv).
  pu_cap_mask()    : GOT PU (chi dung cho train): moi vong bi PU giu 5 lan do moi dieu kien (~26 nghin cua so).
  BalancedSampler  : lay mau 4 tang lop -> bo du lieu -> vong bi -> cua so; ball ~15%, 3 lop con lai chia deu.
                     v5 (mode='v5'): hang doi khong hoan lai moi vong bi + tran 2 lan/cua so/epoch, tra (dong, epoch, so lan rut).
  TrainSet         : cua so train + TANG CUONG CHO CA 4 LOP (nhieu trang o 6 muc SNR, co gian toc do +-10%).
  EvalSet          : val (nhieu trang) / test, HUST (nhieu moi truong), MOT muc SNR, nhieu co dinh theo seed.
  v8 (recipe='v8')  : TrainSet nhan NoisePool vai tro 'train' (chia_nhieu.py): 50% nhieu that + 50% nhieu mau v8.
                     EvalSet kieu 'v8val' (val), 'p2' (test Noise15), 'p2v' (test voi kho val) nhan NoisePool dung vai tro.
  v9b (store.order)  : CHUAN HOA THEO BAC QUAY (ke hoach v9). with_order(store, cfg) gan {'ref_rpm', 'band'} vao ban sao
                     store; TrainSet/EvalSet khi do: lay doan GOC 2048*f mau (f = ref_rpm*tang_cuong/rpm, lam tron 1/200),
                     tron nhieu TREN DOAN GOC, keo gian ve ref_rpm (time_stretch), [band 'cat': loc thong thap 2,47 kHz],
                     cat giua 2048 mau. rpm hieu dung cho nhanh dac trung = rpm * f. store.order = None -> y nguyen v5-v8.

Moi Dataset tra ve (cua so 1D da z-score [2048] float32, nhan, chi so dong). Anh CWT tao tren GPU theo lo:
    imgs = cwt_core.windows_to_images(x.to(device), cwt, already_normalized=True)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cwt_core import CLASSES, HOP, SNR_LEVELS, WIN, zscore
from noise import P_ENV, V8_EVAL, NoiseBank, add_noise, add_noise_v8, eval_window, eval_window_v8

K = 5
STRETCH_STEP = 0.005           # he so co gian lam tron theo buoc nay (41 muc trong 0.9-1.1)
REF_RPM_V9 = 900.0             # v9b: toc do chuan (ke hoach v9, nguoi dung chot 17/12/2026)
ORDER_DEN = 200                # v9b: he so keo gian lam tron k/200 -> resample_poly nhanh, rpm hieu dung tinh tu he so da lam tron
ORDER_PAD = 64                 # v9b: mau goc lay du them (bien cua resample), sau do cat giua 2048
LOWPASS_V9 = 2470.0            # v9b bien the 'cat' (B2): 6000 * 900 / 2190 = 2466 Hz = dai con lai cua may nhanh nhat (Ottawa)
BANDS_V9 = ("full", "cat")
LOCKED_MANIFEST_SHA = "ad38e16b84401716225e24710ad420be5547377e261ab85dbca541ab8b7f0023"


class Store:
    def __init__(self, root: str, check_sha: bool = True):
        self.root = Path(root)
        self.info = json.loads((self.root / "store_info.json").read_text(encoding="utf-8"))
        if check_sha:
            h = hashlib.sha256((self.root / "manifest.csv").read_bytes()).hexdigest()
            if h != self.info["manifest_sha256"]:
                raise SystemExit("manifest.csv khong khop store_info.json (da bi sua?)")
            if h != LOCKED_MANIFEST_SHA:
                print(f"[canh bao] manifest {h[:12]}... khac kho da chot {LOCKED_MANIFEST_SHA[:12]}...")
        self.m = pd.read_csv(self.root / "manifest.csv")
        self._w = None
        nb = self.root / "noise_bank.npz"
        self.bank = NoiseBank(str(nb)) if nb.is_file() else None
        # cua so ke tiep trong cung file (de co doan dai hon 2048 khi co gian), -1 neu la cua so cuoi
        nxt = np.r_[self.m["row"].values[1:], -1]
        same = np.r_[(self.m["file"].values[1:] == self.m["file"].values[:-1])
                     & (self.m["dataset"].values[1:] == self.m["dataset"].values[:-1]), False]
        self.next_row = np.where(same, nxt, -1)
        prv = np.r_[-1, self.m["row"].values[:-1]]
        same_p = np.r_[False, same[:-1]]
        self.prev_row = np.where(same_p, prv, -1)
        self.order = None           # v9b: {'ref_rpm', 'band'} do with_order() gan; None = khong chuan hoa (v4.1-v8)


    @property
    def w(self):
        """Mo memmap luc can (moi worker cua DataLoader tu mo, khong bi chep 1 GB khi spawn tren Windows)."""
        if self._w is None:
            self._w = np.memmap(self.root / "windows.f32", np.float32, "r", shape=(self.info["n_windows"], WIN))
        return self._w

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_w"] = None
        return d


# ---------------------------------------------------------------- v9b: chuan hoa theo bac quay
def order_factor(rpm, ref: float = REF_RPM_V9, aug=1.0):
    """He so keo gian f = ref*aug/rpm, lam tron k/ORDER_DEN (k >= 1). f < 1: keo cham (may nhanh hon ref).
    Nhan so hoac mang; rpm phai huu han va > 0 (khong doan toc do)."""
    rpm = np.asarray(rpm, dtype=np.float64)
    if not np.all(np.isfinite(rpm) & (rpm > 0)):
        raise SystemExit("v9b: co dong khong co toc do quay (rpm NaN/0) -> khong chuan hoa theo bac duoc, dung")
    f = np.maximum(1.0, np.round(ref * np.asarray(aug, dtype=np.float64) / rpm * ORDER_DEN)) / ORDER_DEN
    return float(f) if f.ndim == 0 else f


def with_order(store, cfg: dict | None):
    """Ban sao nong cua store; cfg cua lan chay v9 (recipe 'v9') -> gan store.order, nguoc lai order = None."""
    import copy
    c = copy.copy(store)
    c.order = None
    if cfg and cfg.get("recipe") == "v9":
        band = cfg.get("bang_tan")
        if band not in BANDS_V9:
            raise SystemExit(f"v9b: bang_tan khong hop le: {band}")
        c.order = {"ref_rpm": float(cfg.get("ref_rpm", REF_RPM_V9)), "band": band}
    return c


_LP_SOS = None


def _lowpass(y: np.ndarray) -> np.ndarray:
    global _LP_SOS
    from scipy.signal import butter, sosfiltfilt
    if _LP_SOS is None:
        _LP_SOS = butter(8, LOWPASS_V9, btype="low", fs=12_000, output="sos")
    return sosfiltfilt(_LP_SOS, y)


def _raw_segment(store, i: int, need: int, start_frac: float) -> np.ndarray:
    """Doan goc `need` mau cua cua so i: need <= 2048 -> doan con trong cua so (vi tri theo start_frac);
    need > 2048 -> noi cac cua so ke tiep trong cung file (lui ve cua so truoc neu het). Co the ngan hon need."""
    w = np.asarray(store.w[i], dtype=np.float64)
    if need <= WIN:
        s0 = int(round(start_frac * (WIN - need)))
        return w[s0:s0 + need]
    seg, j = w, i
    for _ in range(4):
        j = store.next_row[j]
        if j < 0 or seg.size >= need:
            break
        seg = np.r_[seg, np.asarray(store.w[j][WIN - HOP:], dtype=np.float64)]
    k = i
    while seg.size < need:
        k = store.prev_row[k]
        if k < 0:
            break
        seg = np.r_[np.asarray(store.w[k][:HOP], dtype=np.float64), seg]
    if seg.size <= need:
        return seg
    s0 = int(round(start_frac * (seg.size - need)))
    return seg[s0:s0 + need]


def order_window(store, i: int, f: float, band: str, noise_fn, start_frac: float = 0.5) -> tuple[np.ndarray, float]:
    """Cua so v9b: doan goc -> noise_fn (tron nhieu tren doan GOC) -> keo gian he so f -> [loc 2,47 kHz] -> cat giua 2048.
    Tra (cua so [2048] chua z-score, he so f thuc dung). Doan goc thieu (cuoi file) -> giam f cho vua (rpm hieu dung theo f)."""
    from cwt_core import time_stretch
    need = int(np.ceil(WIN * f)) + ORDER_PAD
    seg = _raw_segment(store, i, need, start_frac)
    if seg.size < need:
        f = max(1, int((seg.size - ORDER_PAD) / WIN * ORDER_DEN)) / ORDER_DEN
        seg = seg[:int(np.ceil(WIN * f)) + ORDER_PAD]
    y, _ = time_stretch(noise_fn(seg), f)
    if band == "cat":
        y = _lowpass(y)
    c = (y.size - WIN) // 2
    if c < 0:
        raise AssertionError(f"v9b: doan sau keo gian chi {y.size} mau")
    return y[c:c + WIN], f


def round_split(m: pd.DataFrame, r: int) -> dict[str, np.ndarray]:
    """Vong r (0-4). Tra ve chi so dong cho train / val / test (chi role=cv) va hust_adapt / hust_test."""
    test_f, val_f = r % K, (r + 1) % K
    cv = m["role"].values == "cv"
    fold = m["fold"].values
    out = {"train": np.where(cv & (fold != test_f) & (fold != val_f))[0],
           "val": np.where(cv & (fold == val_f))[0],
           "test": np.where(cv & (fold == test_f))[0],
           "hust_adapt": np.where(m["role"].values == "hust_adapt")[0],
           "hust_test": np.where(m["role"].values == "hust_test")[0]}
    g = m["group"].values
    assert not (set(g[out["train"]]) & set(g[out["val"]])) and not (set(g[out["train"]]) & set(g[out["test"]])) \
        and not (set(g[out["val"]]) & set(g[out["test"]])), "ro ri: mot vong bi nam o 2 tap"
    return out


def pu_cap_mask(m: pd.DataFrame, runs_per_condition: int = 5, seed: int = 42) -> np.ndarray:
    """True = cua so duoc giu. PU: ten file N15_M07_F10_KA04_<lan do>.mat; moi (vong bi, dieu kien)
    giu ngau nhien `runs_per_condition` lan do (seed co dinh). Cac bo khac giu het."""
    keep = np.ones(len(m), dtype=bool)
    pu = m["dataset"].values == "pu"
    stem = m.loc[pu, "file"].str.replace(r"\.mat$", "", regex=True)
    parts = stem.str.extract(r"^(N\d{2}_M\d{2}_F\d{2})_(K[AI]?\d{2,3})_(\d+)$")
    if parts.isna().any().any():
        raise ValueError("ten file PU khong dung mau N??_M??_F??_<ma>_<lan do>")
    files = pd.DataFrame({"file": m.loc[pu, "file"].values, "cond": parts[0].values, "bearing": parts[1].values}).drop_duplicates("file")
    rng = np.random.default_rng(seed)
    kept_files = set()
    for _, g in files.sort_values("file").groupby(["bearing", "cond"]):
        fl = g["file"].values
        kept_files.update(fl if len(fl) <= runs_per_condition else rng.choice(fl, runs_per_condition, replace=False))
    keep[pu] = m.loc[pu, "file"].isin(kept_files).values
    return keep


class BalancedSampler:
    """Moi epoch rut n_samples chi so: lop (ty le target) -> bo du lieu (deu, trong cac bo co lop do)
    -> vong bi (deu) -> cua so (deu). Dung voi torch DataLoader(sampler=...).

    mode='v42' (mac dinh, giu nguyen v4.1/v4.2): cua so rut CO hoan lai, tra ve chi so dong.
    mode='v5'  (ke hoach v5 muc 3-4): moi vong bi co hang doi cua so da xao tron, rut lan luot het hang roi moi xao lai;
               moi cua so toi da `cap` lan/epoch (vong bi da rut du cap x so cua so thi 'day'). Bo du lieu / vong bi da day
               thi khong duoc chon nua -> phan vuot tu chuyen sang bo / vong bi khac CUNG LOP. Chi khi CA LOP da day moi
               vuot tran (rut tiep theo hang doi). Tra ve (dong, epoch, so thu tu lan rut) de TrainSet dat seed theo lan rut."""

    def __init__(self, m: pd.DataFrame, idx: np.ndarray, n_samples: int, ball_frac: float = 0.15, seed: int = 42,
                 mode: str = "v42", cap: int = 2):
        if mode not in ("v42", "v5"):
            raise ValueError(f"mode khong hop le: {mode}")
        self.n, self.seed, self.epoch, self.mode, self.cap = n_samples, seed, 0, mode, cap
        sub = m.iloc[idx]
        self.tree = {}
        for c in CLASSES:
            s = sub[sub["label"].values == c]
            if len(s) == 0:
                raise ValueError(f"tap train khong co lop {c}")
            self.tree[c] = {ds: [idx[np.where((sub["label"].values == c) & (sub["group"].values == gid))[0]]
                                 for gid in sorted(set(sd["group"]))]
                            for ds, sd in s.groupby("dataset")}
        other = (1.0 - ball_frac) / (len(CLASSES) - 1)
        self.p = np.array([ball_frac if c == "ball" else other for c in CLASSES])

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        if self.mode == "v5":
            yield from self._iter_v5()
            return
        rng = np.random.default_rng([self.seed, self.epoch])
        cls = rng.choice(len(CLASSES), size=self.n, p=self.p)
        for ci in cls:
            dsets = self.tree[CLASSES[ci]]
            names = sorted(dsets)
            groups = dsets[names[int(rng.integers(len(names)))]]
            rows = groups[int(rng.integers(len(groups)))]
            yield int(rows[int(rng.integers(len(rows)))])

    def _iter_v5(self):
        rng = np.random.default_rng([self.seed, self.epoch, 5])
        cls = rng.choice(len(CLASSES), size=self.n, p=self.p)     # ty le lop giu nhu v4.2
        # trang thai moi vong bi: [hang doi hien tai, so lan da rut trong epoch]
        state = {c: {ds: [[None, 0] for _ in self.tree[c][ds]] for ds in self.tree[c]} for c in CLASSES}

        def full(c, ds, g):
            return state[c][ds][g][1] >= self.cap * len(self.tree[c][ds][g])

        for k, ci in enumerate(cls):
            c = CLASSES[ci]
            names = sorted(self.tree[c])
            open_ds = [ds for ds in names if not all(full(c, ds, g) for g in range(len(self.tree[c][ds])))]
            pool = open_ds or names                                # ca lop da day: cho vuot tran
            ds = pool[int(rng.integers(len(pool)))]
            gs = [g for g in range(len(self.tree[c][ds])) if not full(c, ds, g)] if open_ds else list(range(len(self.tree[c][ds])))
            g = gs[int(rng.integers(len(gs)))]
            rows, st = self.tree[c][ds][g], state[c][ds][g]
            pos = st[1] % len(rows)
            if pos == 0:                                           # het hang doi (hoac lan dau): xao tron lai
                st[0] = rows[rng.permutation(len(rows))]
            st[1] += 1
            yield (int(st[0][pos]), int(self.epoch), int(k))


def repeat_stats(m: pd.DataFrame, sampler) -> dict:
    """Thong ke lap mau cua 1 epoch (epoch hien tai cua sampler): so lan rut moi cua so (trong so cac cua so duoc rut),
    theo lop va theo bo du lieu. Ghi vao config.json de kiem chung sampler tren du lieu that."""
    rows = np.array([r[0] if isinstance(r, tuple) else r for r in sampler], dtype=np.int64)
    uniq, cnt = np.unique(rows, return_counts=True)
    lab, ds = m["label"].values[uniq], m["dataset"].values[uniq]
    out = {"draws": int(len(rows)), "unique_windows": int(len(uniq)), "mean": float(cnt.mean()), "max": int(cnt.max()),
           "share_windows_over_2": float((cnt > 2).mean()), "per_class": {}, "per_dataset_class": {}}
    for c in CLASSES:
        k = lab == c
        if k.any():
            out["per_class"][c] = {"draws": int(cnt[k].sum()), "unique": int(k.sum()), "mean": float(cnt[k].mean()), "max": int(cnt[k].max())}
            for d in sorted(set(ds[k])):
                kk = k & (ds == d)
                out["per_dataset_class"][f"{d}/{c}"] = {"draws": int(cnt[kk].sum()), "unique": int(kk.sum()),
                                                         "mean": float(cnt[kk].mean()), "max": int(cnt[kk].max())}
    return out


class TrainSet:
    """Cua so train + tang cuong cho CA 4 LOP. Tham so mac dinh theo v4.1.
    recipe='v42': nhieu trang, seed [seed, epoch, dong] (giu nguyen v4.1/v4.2).
    recipe='v5' : nhieu mau tong hop ('colored'); nhan khoa (dong, epoch, lan rut) tu BalancedSampler(mode='v5')
                  -> seed [seed, epoch, lan rut, 5]: cung 1 cua so rut 2 lan co co gian + nhieu KHAC nhau,
                  khong phu thuoc so worker cua DataLoader.
    recipe='v8' : nhu v5 (khoa, co gian, 6 muc SNR) nhung nhieu = add_noise_v8: xac suat p_env lay doan nhieu THAT tu
                  pool (BAT BUOC vai tro 'train'), con lai nhieu mau v8 (them xanh, tim). Seed [seed, epoch, lan rut, 8]."""

    def __init__(self, store: Store, snr_levels=SNR_LEVELS, stretch: float = 0.10, p_stretch: float = 0.5,
                 seed: int = 42, return_scale: bool = False, recipe: str = "v42", pool=None, p_env: float = P_ENV):
        if recipe not in ("v42", "v5", "v8"):
            raise ValueError(f"recipe khong hop le: {recipe}")
        if recipe == "v8" and (pool is None or pool.role != "train"):
            raise AssertionError("recipe v8: TrainSet chi nhan kho nhieu vai tro 'train'")
        if recipe != "v8" and pool is not None:
            raise ValueError("kho nhieu chi dung voi recipe v8")
        if not 0.0 <= p_env <= 1.0:
            raise ValueError(f"p_env ngoai [0, 1]: {p_env}")
        self.s, self.snr, self.stretch, self.p_stretch, self.seed = store, list(snr_levels), stretch, p_stretch, seed
        self.return_scale = return_scale     # v4.2 hybrid: tra them he so co gian (rpm hieu dung = rpm * he so)
        self.recipe, self.pool, self.p_env = recipe, pool, float(p_env)
        self.noise_kind = {"v5": "colored", "v8": "v8"}.get(recipe, "white")
        self.labels = store.m["label_id"].values
        self.epoch = 0
        self.order = getattr(store, "order", None)
        if self.order is not None:
            if recipe != "v8":
                raise ValueError("v9b (store.order) chi di voi nhieu v8 (recipe 'v8')")
            self.rpm = store.m["rpm"].values.astype(np.float64)

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __len__(self) -> int:
        return len(self.s.m)

    def _segment(self, i: int, need: int) -> np.ndarray:
        """Doan lien tuc >= need mau bat dau tu cua so i (ghep voi cua so ke tiep, hoac lui ve cua so truoc)."""
        w = np.asarray(self.s.w[i], dtype=np.float64)
        if need <= WIN:
            return w
        j = self.s.next_row[i]
        if j >= 0:
            return np.r_[w, np.asarray(self.s.w[j][WIN - HOP:], dtype=np.float64)]   # cua so ke tiep bat dau sau HOP mau
        k = self.s.prev_row[i]
        if k >= 0:
            return np.r_[np.asarray(self.s.w[k][:HOP], dtype=np.float64), w]
        return w

    def __getitem__(self, key):
        from cwt_core import time_stretch
        if isinstance(key, (tuple, list)):                      # v5, v8: (dong, epoch, lan rut)
            if self.recipe not in ("v5", "v8"):
                raise ValueError("khoa (dong, epoch, lan rut) chi dung voi recipe='v5' / 'v8'")
            i, ep, k = (int(v) for v in key)
            rng = np.random.default_rng([self.seed, ep, k, 8 if self.recipe == "v8" else 5])
        else:
            i = int(key)
            if self.recipe in ("v5", "v8"):
                raise ValueError(f"recipe='{self.recipe}' can sampler tra (dong, epoch, lan rut): dung mode='v5'")
            rng = np.random.default_rng([self.seed, self.epoch, i])
        if self.order is not None:
            return self._order_item(i, rng)
        x = np.asarray(self.s.w[i], dtype=np.float64)
        used = 1.0
        if self.stretch > 0 and rng.random() < self.p_stretch:
            sc = float(rng.uniform(1 - self.stretch, 1 + self.stretch))
            sc = round(sc / STRETCH_STEP) * STRETCH_STEP   # lam tron buoc 0.005: resample_poly dung bo loc ngan, nhanh ~17 lan (06/12/2026)
            seg = self._segment(i, int(np.ceil(WIN * sc)) + 64)
            y, _ = time_stretch(seg, sc)
            if y.size >= WIN:
                off = int(rng.integers(0, y.size - WIN + 1))
                x = y[off:off + WIN]
                used = sc
        snr = self.snr[int(rng.integers(len(self.snr)))]
        if self.recipe == "v8":
            x = add_noise_v8(x, snr, rng, self.pool, self.p_env)
        else:
            x = add_noise(x, snr, self.noise_kind, rng)
        if self.return_scale:
            return zscore(x).astype(np.float32), int(self.labels[i]), int(i), np.float32(used)
        return zscore(x).astype(np.float32), int(self.labels[i]), int(i)


    def _order_item(self, i: int, rng: np.random.Generator):
        """v9b: tang cuong +-10% nhan VAO he so keo gian (1 lan resample); nhieu tron tren doan goc truoc khi keo.
        He so tra ve (return_scale) = f / f_danh_gia, vi engine.rpm_table da nhan san f_danh_gia (rpm * f = rpm hieu dung)."""
        ref, aug = self.order["ref_rpm"], 1.0
        if self.stretch > 0 and rng.random() < self.p_stretch:
            aug = float(rng.uniform(1 - self.stretch, 1 + self.stretch))
        f = order_factor(self.rpm[i], ref, aug)
        start = float(rng.random())
        snr = self.snr[int(rng.integers(len(self.snr)))]
        x, f = order_window(self.s, i, f, self.order["band"], lambda seg: add_noise_v8(seg, snr, rng, self.pool, self.p_env), start)
        used = f / order_factor(self.rpm[i], ref)
        if self.return_scale:
            return zscore(x).astype(np.float32), int(self.labels[i]), int(i), np.float32(used)
        return zscore(x).astype(np.float32), int(self.labels[i]), int(i)


class EvalSet:
    """Danh gia o MOT muc SNR. kind='white' cho val (v5: 'colored'), kind='env' cho test trong mien va HUST.
    v8: kind 'v8val' / 'p2v' (pool vai tro 'val'), 'p2' (pool vai tro 'test' = Noise15)."""

    def __init__(self, store: Store, idx: np.ndarray, snr, kind: str, base_seed: int = 42, pool=None):
        if kind == "env" and store.bank is None and snr != "clean":
            raise SystemExit("can noise_bank.npz cho nhieu moi truong")
        if kind in V8_EVAL:
            if pool is None or pool.role != V8_EVAL[kind][0]:
                raise AssertionError(f"nhieu {kind} can kho vai tro {V8_EVAL[kind][0]}")
        elif pool is not None:
            raise ValueError(f"kho nhieu khong dung voi kieu {kind}")
        self.s, self.idx, self.snr, self.kind, self.seed, self.pool = store, np.asarray(idx), snr, kind, base_seed, pool
        self.uid = store.m["uid"].values
        self.labels = store.m["label_id"].values
        self.order = getattr(store, "order", None)
        if self.order is not None:                     # v9b: he so keo gian co dinh theo dong (khong tang cuong)
            self.f = order_factor(store.m["rpm"].values[self.idx], self.order["ref_rpm"]) if len(self.idx) else np.array([])

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        i = int(self.idx[k])
        if self.order is not None:
            if self.pool is not None:
                fn = lambda seg: eval_window_v8(seg, self.uid[i], self.snr, self.kind, self.pool, self.seed)
            else:
                fn = lambda seg: eval_window(seg, self.uid[i], self.snr, self.kind, self.s.bank, self.seed)
            x, f = order_window(self.s, i, float(self.f[k]), self.order["band"], fn)
            if abs(f - float(self.f[k])) > 1e-12:
                raise AssertionError(f"v9b: cua so danh gia {self.uid[i]} khong du doan goc")
            return zscore(x).astype(np.float32), int(self.labels[i]), i
        w = np.asarray(self.s.w[i], dtype=np.float64)
        if self.pool is not None:
            x = eval_window_v8(w, self.uid[i], self.snr, self.kind, self.pool, self.seed)
        else:
            x = eval_window(w, self.uid[i], self.snr, self.kind, self.s.bank, self.seed)
        return zscore(x).astype(np.float32), int(self.labels[i]), i


def describe(m: pd.DataFrame, idx: np.ndarray, name: str) -> str:
    s = m.iloc[idx]
    w = s.groupby("label").size().reindex(CLASSES, fill_value=0)
    g = s.groupby("label")["group"].nunique().reindex(CLASSES, fill_value=0)
    return f"{name}: {len(s):,} cua so | " + " ".join(f"{c} {w[c]:,} ({g[c]} vb)" for c in CLASSES)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="In thong ke tung vong (khong train)")
    ap.add_argument("--store", default="store_v41")
    a = ap.parse_args()
    st = Store(a.store)
    keep = pu_cap_mask(st.m)
    for r in range(K):
        sp = round_split(st.m, r)
        tr = sp["train"][keep[sp["train"]]]
        print(f"\nVong {r + 1}: test F{r + 1}, val F{(r + 1) % K + 1}")
        print("  " + describe(st.m, sp["train"], "train (truoc got PU)"))
        print("  " + describe(st.m, tr, "train (sau got PU)  "))
        print("  " + describe(st.m, sp["val"], "val"))
        print("  " + describe(st.m, sp["test"], "test"))
    print("\n  " + describe(st.m, round_split(st.m, 0)["hust_adapt"], "HUST moi"))
    print("  " + describe(st.m, round_split(st.m, 0)["hust_test"], "HUST test"))
    print(f"\nPU sau got: {int((keep & (st.m['dataset'].values == 'pu')).sum()):,} cua so (truoc: {int((st.m['dataset'].values == 'pu').sum()):,})")
