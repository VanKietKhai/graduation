"""
audit_data.py - Kiểm kê toàn bộ dữ liệu gốc của đồ án AIP491 (CWRU, MFPT, PU, Ottawa, HUST).

CHỈ ĐỌC: script không sửa, không ghi đè, không xóa bất kỳ file dữ liệu gốc nào.
Mọi kết quả được ghi vào thư mục --out (mặc định: ./audit_out).

Chạy trên Windows (mặc định dùng đúng đường dẫn trên máy của bạn):
    python audit_data.py
Hoặc chỉ định đường dẫn:
    python audit_data.py --cwru "D:\\...\\Source_CWRU" --hust "D:\\...\\HUST bearing dataset"
Bỏ qua một bộ:  --skip pu ottawa

Kết quả:
    audit_files.csv    mỗi file gốc một dòng (nhãn, mã vòng bi, Fs, độ dài, số cửa sổ, tốc độ, thống kê, SHA256)
    audit_summary.csv  tổng hợp theo bộ dữ liệu x lớp (số file, số vòng bi, số cửa sổ, thời lượng)
    audit_report.md    bảng tổng hợp + danh sách cảnh báo cần xem

Luật đọc file và gán nhãn lấy lại từ code v3 đã kiểm chứng (prepare_data.py, external_datasets.json).
Cần: numpy, scipy, pandas.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io

# ----------------------------------------------------------------------------------------------
# Thông số cố định của đồ án
TARGET_FS = 12_000
WINDOW = 2048
HOP = 1024
CLASSES = ("normal", "outer", "inner", "ball")

# Đường dẫn mặc định trên máy Windows của bạn
RAW_ROOT = r"C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\raw_data"
DEFAULT_PATHS = {
    "cwru": RAW_ROOT + r"\Source_CWRU",
    "mfpt": RAW_ROOT + r"\raw_mfpt",
    "pu": RAW_ROOT + r"\raw_pu",
    "ottawa": r"C:\Users\Admin\Downloads\Ottawa\University of Ottawa Rolling-element Dataset – Vibration and "
              r"Acoustic Faults under Constant Load and Speed conditions (UORED-VAFCLS)",
    "hust": r"C:\Users\Admin\Downloads\HUST\HUST\HUST bearing dataset",
}

# Tần số lấy mẫu hợp lệ của từng bộ (theo tài liệu gốc); giá trị khác sẽ bị cảnh báo
EXPECTED_FS = {
    "cwru": {12_000, 48_000},
    "mfpt": {97_656, 48_828},
    "pu": {64_000},
    "ottawa": {42_000},
    "hust": {51_200},
}

# CWRU
CWRU_FS = 12_000
CWRU_NORMAL_FS = 48_000      # '<rpm>_Normal.npz' của bản NumPy CWRU là 48 kHz (đã kiểm 30/10/2026)

# PU: 29 vòng bi dùng được (bỏ lỗi kép KB23/KB24/KB27). K0xx normal, KAxx outer, KIxx inner.
PU_FS = 64_000
PU_BEARINGS = {
    **{f"K00{i}": "normal" for i in range(1, 7)},
    **{c: "outer" for c in ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
                            "KA04", "KA15", "KA16", "KA22", "KA30")},
    **{c: "inner" for c in ("KI01", "KI03", "KI05", "KI07", "KI08",
                            "KI04", "KI14", "KI16", "KI17", "KI18", "KI21")},
}
PU_EXCLUDED_BEARINGS = {"KB23", "KB24", "KB27"}
PU_BAD_FILES = {"N15_M01_F10_KA08_2.mat"}
PU_REAL_DAMAGE = {"KA04", "KA15", "KA16", "KA22", "KA30", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}

# Ottawa UORED-VAFCLS (Sehri et al., Data in Brief 49, 2023): mảng N x 5, cột 0 = rung, cột 2 = tốc độ (rpm)
OTTAWA = {"fs": 42_000, "signal_col": 0, "speed_col": 2, "nominal_rpm": 1750,
          "regex": re.compile(r"^(?P<label>[HIOBC])_(?P<bearing>\d+)_(?P<state>\d)$"),
          "label_map": {"H": "normal", "I": "inner", "O": "outer", "B": "ball"}}

# HUST (Thuan & Hong, BMC Res Notes 16:138, 2023): biến 'data' = rung, biến 'fs' = tần số TRỤC (Hz), 51,2 kHz
HUST = {"fs": 51_200, "signal_key": "data", "shaft_key": "fs",
        "regex": re.compile(r"^(?P<bearing>(?P<label>N|I|O|B|IO|IB|OB)(?P<model>[4-8]))0(?P<load>[024])$"),
        "label_map": {"N": "normal", "I": "inner", "O": "outer", "B": "ball"}}

SPEED_WARN_PCT = 5.0   # Ottawa: tốc độ ghi lệch quá 5% so với danh định thì cảnh báo


# ----------------------------------------------------------------------------------------------
# Hàm tiện ích
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def loadmat(path: Path) -> dict:
    try:
        return scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:    # .mat v7.3 (HDF5)
        raise RuntimeError("file .mat v7.3 (HDF5): scipy không đọc được, cần h5py")


def n_windows(n_samples: int, fs: float) -> int:
    """Số cửa sổ 2048/1024 sau khi resample về 12 kHz (tính từ độ dài, không cần resample thật)."""
    n12 = int(np.floor(n_samples * TARGET_FS / fs))
    return 0 if n12 < WINDOW else 1 + (n12 - WINDOW) // HOP


def signal_stats(x: np.ndarray) -> dict:
    finite = np.isfinite(x)
    n_bad = int((~finite).sum())
    xf = x[finite]
    if xf.size == 0:
        return {"n_nan_inf": n_bad}
    lo, hi = float(xf.min()), float(xf.max())
    # tỉ lệ mẫu dính đúng giá trị min/max: cao bất thường = có thể bị bão hòa (cắt đỉnh)
    clip = float(((xf == lo) | (xf == hi)).mean()) if hi > lo else 1.0
    return {"n_nan_inf": n_bad, "mean": float(xf.mean()), "std": float(xf.std()), "min": lo, "max": hi,
            "rms": float(np.sqrt(np.mean(xf ** 2))), "clip_frac": clip}


# ----------------------------------------------------------------------------------------------
# Đọc từng bộ. Mỗi hàm trả về dict thông tin của 1 file; khóa "drop_reason" khác rỗng = file bị loại.
def info_cwru(p: Path) -> dict:
    r = {"label": None, "bearing_id": None, "rpm": None, "load": None, "channel": "DE", "drop_reason": ""}
    stem = p.stem
    chan = re.search(r"(DE|FE|BA)(12|48)?$", stem, re.IGNORECASE)
    if p.suffix.lower() == ".npz":
        tokens = [t.lower() for t in re.split(r"[_\s]+", stem)]
        if chan and chan.group(1).upper() != "DE":
            r["drop_reason"] = f"kênh {chan.group(1).upper()} (chỉ dùng drive-end)"
        elif chan and chan.group(2) == "48":
            r["drop_reason"] = "bản DE48 (thí nghiệm trùng với DE12)"
        elif "normal" in tokens:
            r["label"] = "normal"
        else:
            for t in tokens:
                lab = {"b": "ball", "ir": "inner"}.get(t) or ("outer" if re.fullmatch(r"or(@\d+)?", t) else None)
                if lab:
                    r["label"] = lab
                    break
    else:
        s = "/".join(p.parts[-3:]).lower()
        for pat, lab in ((r"normal|baseline", "normal"), (r"ball|(^|[^a-z])b0\d\d", "ball"),
                         (r"inner|(^|[^a-z])ir0\d\d", "inner"), (r"outer|(^|[^a-z])or0\d\d", "outer")):
            if re.search(pat, s):
                r["label"] = lab
                break
    if r["label"] is None and not r["drop_reason"]:
        r["drop_reason"] = "không nhận ra nhãn từ tên file"
    record_id = re.sub(r"_(DE|FE|BA)(12|48)?$", "", stem, flags=re.IGNORECASE)
    m = re.match(r"^(\d{4})_(.+)$", record_id)
    if m:
        r["rpm"] = int(m.group(1))
        r["load"] = {1797: "0 HP", 1772: "1 HP", 1750: "2 HP", 1730: "3 HP"}.get(int(m.group(1)))
        # cùng 1 vòng bi được đo ở cả 4 mức tải -> mã vòng bi bỏ phần rpm
        r["bearing_id"] = m.group(2)
    else:
        r["bearing_id"] = record_id
    return r


def load_cwru(p: Path) -> tuple[np.ndarray, float, str]:
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        data_keys = [k for k in arrays if arrays[k].size > 1]
        de = [k for k in data_keys if "de" in k.lower()]
        pick = de[0] if de else (data_keys[0] if len(data_keys) == 1 else None)
        if pick is None:
            raise KeyError(f"không tìm thấy kênh DE, các khóa: {list(arrays)}")
        fs_key = next((k for k in arrays if k.lower() in ("fs", "sr", "sample_rate")), None)
        if fs_key:
            fs, src = float(arrays[fs_key].ravel()[0]), "trong file"
        else:
            m = re.search(r"(?:DE|FE|BA)(12|48)(?![0-9])", p.stem, re.IGNORECASE)
            if m:
                fs, src = int(m.group(1)) * 1000, "tên file"
            elif re.search(r"(^|_)normal($|_)", p.stem, re.I):
                fs, src = CWRU_NORMAL_FS, "luật: Normal = 48 kHz"
            else:
                fs, src = CWRU_FS, "mặc định 12 kHz"
        return np.asarray(arrays[pick], dtype=np.float64).ravel(), fs, src
    m = loadmat(p)
    keys = [k for k in m if re.fullmatch(r"X\d+_DE_time", k)]
    if not keys:
        raise KeyError("không có biến *_DE_time")
    return np.asarray(m[keys[0]], dtype=np.float64).ravel(), CWRU_FS, "mặc định 12 kHz"


def info_mfpt(p: Path) -> dict:
    r = {"label": None, "bearing_id": p.stem, "rpm": None, "load": None, "channel": "gs", "drop_reason": ""}
    if not any(re.match(r"^[1-4]\s*-", part) for part in p.parts[-3:-1]):
        r["drop_reason"] = "ngoài thư mục 1-4 (bộ phân tích/không gán nhãn)"
        return r
    s = p.stem.lower()
    r["label"] = "normal" if "baseline" in s else "outer" if "outerrace" in s else "inner" if "innerrace" in s else None
    if r["label"] is None:
        r["drop_reason"] = "không nhận ra nhãn từ tên file"
    return r


def load_mfpt(p: Path, r: dict) -> tuple[np.ndarray, float, str]:
    b = loadmat(p)["bearing"]
    for field, key in (("load", "load"), ("rate", "rpm")):
        if hasattr(b, field):
            try:
                v = float(np.asarray(getattr(b, field)).ravel()[0])
                r[key] = v * 60 if field == "rate" else v     # 'rate' = tần số trục (Hz)
            except (TypeError, ValueError, IndexError):
                pass
    return np.asarray(b.gs, dtype=np.float64).ravel(), float(np.asarray(b.sr).ravel()[0]), "trong file"


def info_pu(p: Path) -> dict:
    r = {"label": None, "bearing_id": None, "rpm": None, "load": None, "channel": "vibration_1", "drop_reason": ""}
    m = re.search(r"^N(\d{2})_M(\d{2})_F(\d{2})_(K[AIB]?\d{2,3})_(\d+)$", p.stem)
    code = None
    if m:
        r["rpm"] = int(m.group(1)) * 100
        r["load"] = f"M{int(m.group(2)) / 10:.1f}Nm F{int(m.group(3)) * 100}N"
        code = m.group(4)
    else:
        m2 = re.search(r"_(K[AIB]?\d{2,3})_\d+$", p.stem)
        code = m2.group(1) if m2 else None
    r["bearing_id"] = code
    if p.name in PU_BAD_FILES:
        r["drop_reason"] = "file lỗi đã biết"
    elif code is None:
        r["drop_reason"] = "tên file không đúng mẫu PU"
    elif code in PU_EXCLUDED_BEARINGS:
        r["drop_reason"] = "vòng bi lỗi kép (KB)"
    elif code not in PU_BEARINGS:
        r["drop_reason"] = "mã vòng bi không có trong danh sách 29 vòng bi"
    else:
        r["label"] = PU_BEARINGS[code]
        r["damage"] = "thật" if code in PU_REAL_DAMAGE else ("nhân tạo" if r["label"] != "normal" else "")
    return r


def load_pu(p: Path) -> tuple[np.ndarray, float, str]:
    m = loadmat(p)
    key = next((k for k in m if not k.startswith("__")), None)
    if key is None:
        raise KeyError("file PU rỗng")
    for ch in np.atleast_1d(m[key].Y):
        if str(ch.Name).strip().lower() == "vibration_1":
            return np.asarray(ch.Data, dtype=np.float64).ravel(), PU_FS, "tài liệu PU"
    raise KeyError("không có kênh vibration_1")


def _largest_array(m: dict) -> np.ndarray:
    arrs = [np.asarray(v) for k, v in m.items() if not k.startswith("__") and np.asarray(v).dtype.kind in "fiu"]
    if not arrs:
        raise KeyError("không có mảng số trong file")
    return max(arrs, key=lambda a: a.size).astype(np.float64)


def info_ottawa(p: Path) -> dict:
    r = {"label": None, "bearing_id": None, "rpm": None, "load": None, "channel": "cột 0", "drop_reason": ""}
    m = OTTAWA["regex"].search(p.stem)
    if not m:
        r["drop_reason"] = "tên file không đúng mẫu <lớp>_<vòng bi>_<trạng thái>"
        return r
    r["bearing_id"] = m.group("bearing")
    r["state"] = m.group("state")
    r["label"] = OTTAWA["label_map"].get(m.group("label"))
    if r["label"] is None:
        r["drop_reason"] = "lớp cage (C) không thuộc 4 lớp"
    return r


def load_ottawa(p: Path, r: dict) -> tuple[np.ndarray, float, str]:
    a = _largest_array(loadmat(p))
    if a.ndim != 2:
        raise ValueError(f"cần mảng 2D, nhận {a.shape}")
    if a.shape[0] < a.shape[1]:
        a = a.T
    r["array_shape"] = f"{a.shape[0]}x{a.shape[1]}"
    sp = a[:, OTTAWA["speed_col"]]
    sp = sp[np.isfinite(sp) & (sp > 0)]
    if sp.size:
        r["rpm"] = float(sp.mean())
    return np.ascontiguousarray(a[:, OTTAWA["signal_col"]]), OTTAWA["fs"], "tài liệu Ottawa"


def info_hust(p: Path) -> dict:
    r = {"label": None, "bearing_id": None, "rpm": None, "load": None, "channel": "data", "drop_reason": ""}
    m = HUST["regex"].search(p.stem)
    if not m:
        r["drop_reason"] = "tên file không đúng mẫu HUST"
        return r
    r["bearing_id"] = f"620{m.group('model')}_{m.group('bearing')}"
    r["load"] = f"{int(m.group('load')) * 100} W"
    r["label"] = HUST["label_map"].get(m.group("label"))
    if r["label"] is None:
        r["drop_reason"] = "lỗi kép (IO/IB/OB)"
    return r


def load_hust(p: Path, r: dict) -> tuple[np.ndarray, float, str]:
    m = loadmat(p)
    if HUST["signal_key"] not in m:
        raise KeyError(f"không có biến '{HUST['signal_key']}'")
    if HUST["shaft_key"] in m:
        try:
            r["rpm"] = float(np.nanmean(np.asarray(m[HUST["shaft_key"]], dtype=np.float64))) * 60
        except (TypeError, ValueError):
            pass
    return np.asarray(m[HUST["signal_key"]], dtype=np.float64).ravel(), HUST["fs"], "tài liệu HUST"


DATASETS = {
    # tên: (đuôi file, hàm gán nhãn, hàm đọc tín hiệu, hàm đọc có cập nhật thông tin?)
    "cwru": ((".npz", ".mat"), info_cwru, lambda p, r: load_cwru(p)),
    "mfpt": ((".mat",), info_mfpt, load_mfpt),
    "pu": ((".mat",), info_pu, lambda p, r: load_pu(p)),
    "ottawa": ((".mat",), info_ottawa, load_ottawa),
    "hust": ((".mat",), info_hust, load_hust),
}


# ----------------------------------------------------------------------------------------------
def audit_dataset(ds: str, root: Path, read_dropped: bool) -> list[dict]:
    exts, info_fn, load_fn = DATASETS[ds]
    files = sorted(q for q in root.rglob("*") if q.is_file() and q.suffix.lower() in exts)
    print(f"[{ds.upper()}] {len(files)} file trong {root}", flush=True)
    rows, t0 = [], time.time()
    for i, p in enumerate(files, 1):
        r = {"dataset": ds, "file": p.name, "rel_path": str(p.relative_to(root)), "size_mb": p.stat().st_size / 1e6}
        r.update(info_fn(p))
        r["kept"] = not r["drop_reason"]
        if r["kept"] or read_dropped:
            try:
                x, fs, fs_src = load_fn(p, r)
                r.update({"fs": fs, "fs_source": fs_src, "n_samples": int(x.size),
                          "duration_s": x.size / fs, "n_windows_12k": n_windows(x.size, fs)})
                r.update(signal_stats(x))
            except Exception as e:     # ghi lỗi lại, không dừng cả lần chạy
                r["read_error"] = f"{type(e).__name__}: {e}"
                r["kept"] = False
                r["drop_reason"] = r["drop_reason"] or "không đọc được file"
        r["sha256"] = sha256_file(p)
        rows.append(r)
        if i % 200 == 0 or i == len(files):
            print(f"   {i}/{len(files)} file ({time.time() - t0:.0f} s)", flush=True)
    return rows


def build_warnings(df: pd.DataFrame) -> list[str]:
    w = []
    kept = df[df["kept"]]
    # 1. lỗi đọc file
    err = df[df["read_error"].notna()] if "read_error" in df else df.iloc[0:0]
    for _, r in err.iterrows():
        w.append(f"[ĐỌC LỖI] {r.dataset}/{r.rel_path}: {r.read_error}")
    # 2. Fs lạ
    for _, r in kept.iterrows():
        if pd.notna(r.get("fs")) and int(round(r.fs)) not in EXPECTED_FS[r.dataset]:
            w.append(f"[FS LẠ] {r.dataset}/{r.rel_path}: Fs = {r.fs:g} Hz (mong đợi {sorted(EXPECTED_FS[r.dataset])})")
    # 3. file quá ngắn, NaN, tín hiệu phẳng, nghi bão hòa
    for _, r in kept.iterrows():
        if r.get("n_windows_12k", 1) == 0:
            w.append(f"[QUÁ NGẮN] {r.dataset}/{r.rel_path}: không đủ 1 cửa sổ 2048 mẫu ở 12 kHz")
        if r.get("n_nan_inf", 0) > 0:
            w.append(f"[NaN/Inf] {r.dataset}/{r.rel_path}: {int(r.n_nan_inf)} mẫu không hợp lệ")
        if r.get("std", 1) == 0:
            w.append(f"[PHẲNG] {r.dataset}/{r.rel_path}: tín hiệu không đổi (std = 0)")
        if r.get("clip_frac", 0) > 0.001:
            w.append(f"[NGHI BÃO HÒA] {r.dataset}/{r.rel_path}: {100 * r.clip_frac:.2f}% mẫu dính đúng min/max")
    # 4. file trùng nội dung (cùng SHA256)
    for h, g in df.groupby("sha256"):
        if len(g) > 1:
            w.append("[TRÙNG FILE] " + ", ".join(f"{a}/{b}" for a, b in zip(g.dataset, g.rel_path)))
    # 5. Ottawa: tốc độ ghi lệch danh định
    for _, r in kept[kept.dataset == "ottawa"].iterrows():
        if pd.notna(r.get("rpm")):
            off = 100 * (r.rpm - OTTAWA["nominal_rpm"]) / OTTAWA["nominal_rpm"]
            if abs(off) > SPEED_WARN_PCT:
                w.append(f"[TỐC ĐỘ] ottawa/{r.rel_path}: tốc độ ghi {r.rpm:.0f} rpm, lệch {off:+.1f}% so với "
                         f"{OTTAWA['nominal_rpm']} rpm (lần trước đã bỏ O_7_2 vì lý do này)")
    # 6. cùng một vòng bi có nhiều nhãn (Ottawa: vòng bi đo lúc lành và lúc lỗi -> phải nằm chung 1 fold)
    for ds, g in kept.groupby("dataset"):
        multi = g.groupby("bearing_id")["label"].nunique()
        multi = multi[multi > 1]
        if len(multi):
            w.append(f"[NHIỀU NHÃN/1 VÒNG BI] {ds}: {', '.join(map(str, multi.index))} -> khi chia fold phải giữ "
                     f"các file của cùng vòng bi ở chung một fold")
    # 7. lớp chỉ có 1 vòng bi
    for (ds, lab), g in kept.groupby(["dataset", "label"]):
        if g["bearing_id"].nunique() == 1:
            w.append(f"[1 VÒNG BI] {ds}/{lab}: cả lớp chỉ đến từ 1 vòng bi ({g.bearing_id.iloc[0]})")
    return w


def md_table(t: pd.DataFrame) -> str:
    """Bảng markdown đơn giản (không cần thư viện tabulate)."""
    head = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns)
    return head + "".join("\n| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False))


def write_report(df: pd.DataFrame, summ: pd.DataFrame, warnings: list[str], out: Path, roots: dict) -> None:
    kept = df[df["kept"]]
    L = ["# Báo cáo kiểm kê dữ liệu AIP491", "",
         f"Tạo lúc {time.strftime('%Y-%m-%d %H:%M')}. Cửa sổ {WINDOW} mẫu, trượt {HOP}, sau khi đưa về "
         f"{TARGET_FS // 1000} kHz.", "", "## Thư mục đã đọc", ""]
    L += [f"- **{ds}**: `{p}`" for ds, p in roots.items()]
    L += ["", "## Tổng quan theo bộ dữ liệu", "",
          "| Bộ | File tìm thấy | File dùng | File loại | Vòng bi | Cửa sổ | Giờ ghi | Fs gặp (Hz) |",
          "|---|---|---|---|---|---|---|---|"]
    for ds, g in df.groupby("dataset", sort=False):
        k = g[g.kept]
        fs_seen = ", ".join(f"{int(f):,}" for f in sorted(k["fs"].dropna().unique())) if "fs" in k else ""
        L.append(f"| {ds} | {len(g)} | {len(k)} | {len(g) - len(k)} | {k.bearing_id.nunique()} | "
                 f"{int(k.get('n_windows_12k', pd.Series([0])).sum()):,} | "
                 f"{k.get('duration_s', pd.Series([0])).sum() / 3600:.2f} | {fs_seen} |")
    L += ["", "## Theo bộ dữ liệu x lớp (chỉ file được dùng)", "", md_table(summ), ""]

    L += ["## Số vòng bi mỗi lớp (điểm mấu chốt cho chia fold)", "",
          "| Bộ | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for ds, g in kept.groupby("dataset", sort=False):
        L.append(f"| {ds} | " + " | ".join(str(g[g.label == c].bearing_id.nunique()) for c in CLASSES) + " |")
    L += ["", "Danh sách vòng bi ball:", ""]
    for ds, g in kept[kept.label == "ball"].groupby("dataset", sort=False):
        L.append(f"- {ds}: {', '.join(sorted(map(str, g.bearing_id.unique())))}")

    drop = df[~df.kept]
    L += ["", "## File bị loại", ""]
    if len(drop):
        L += ["| Bộ | Lý do | Số file |", "|---|---|---|"]
        for (ds, why), g in drop.groupby(["dataset", "drop_reason"]):
            L.append(f"| {ds} | {why} | {len(g)} |")
    else:
        L.append("Không có.")

    if (kept.dataset == "pu").any():
        pu = kept[kept.dataset == "pu"]
        L += ["", "## PU: chi tiết vòng bi", "",
              f"Tìm thấy {pu.bearing_id.nunique()} vòng bi dùng được: "
              + ", ".join(f"{b} ({pu[pu.bearing_id == b].label.iloc[0]}, {len(pu[pu.bearing_id == b])} file)"
                          for b in sorted(pu.bearing_id.unique())), "",
              "Tài liệu cũ ghi CV chỉ có 24 vòng bi PU: phần chênh lệch là các vòng bi từng nằm trong tập test cũ "
              "hoặc bị loại lúc chia fold; cần đối chiếu với file fold cũ trước khi chốt."]
    if (kept.dataset == "ottawa").any():
        ot = kept[kept.dataset == "ottawa"]
        L += ["", "## Ottawa: tốc độ ghi từng file", "", "| File | Lớp | Vòng bi | Trạng thái | rpm |", "|---|---|---|---|---|"]
        for _, r in ot.sort_values("file").iterrows():
            L.append(f"| {r.file} | {r.label} | {r.bearing_id} | {r.get('state', '')} | "
                     f"{'' if pd.isna(r.get('rpm')) else f'{r.rpm:.0f}'} |")

    L += ["", f"## Cảnh báo ({len(warnings)})", ""]
    L += [f"- {x}" for x in warnings] if warnings else ["Không có cảnh báo."]
    (out / "audit_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm kê dữ liệu gốc AIP491 (chỉ đọc).")
    for ds in DATASETS:
        ap.add_argument(f"--{ds}", default=DEFAULT_PATHS[ds], help=f"thư mục {ds.upper()}")
    ap.add_argument("--out", default="audit_out", help="thư mục ghi kết quả (mặc định ./audit_out)")
    ap.add_argument("--skip", nargs="*", default=[], choices=list(DATASETS), help="bỏ qua các bộ này")
    ap.add_argument("--read-dropped", action="store_true", help="vẫn đọc tín hiệu của file bị loại (chậm hơn)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, roots = [], {}
    for ds in DATASETS:
        if ds in a.skip:
            continue
        root = Path(str(getattr(a, ds)).strip().strip('"').strip("'").rstrip("\\/"))
        if not root.is_dir():
            print(f"[{ds.upper()}] KHÔNG TÌM THẤY thư mục: {root} -> bỏ qua (dùng --{ds} để chỉ đường dẫn)")
            continue
        roots[ds] = str(root)
        rows += audit_dataset(ds, root, a.read_dropped)
    if not rows:
        print("Không đọc được file nào. Kiểm tra lại đường dẫn.")
        return 1

    df = pd.DataFrame(rows)
    df.to_csv(out / "audit_files.csv", index=False, encoding="utf-8-sig")
    kept = df[df["kept"]]
    summ = (kept.groupby(["dataset", "label"], sort=False)
            .agg(files=("file", "size"), bearings=("bearing_id", "nunique"),
                 windows=("n_windows_12k", "sum"), hours=("duration_s", lambda s: round(s.sum() / 3600, 3)))
            .reset_index())
    summ["windows"] = summ["windows"].astype(int)
    summ["share_of_windows_%"] = (100 * summ["windows"] / summ["windows"].sum()).round(2)
    summ.to_csv(out / "audit_summary.csv", index=False, encoding="utf-8-sig")
    warnings = build_warnings(df)
    write_report(df, summ, warnings, out, roots)

    print("\n" + summ.to_string(index=False))
    print(f"\n{len(warnings)} cảnh báo. Kết quả nằm trong: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
