"""test_nhanh.py - kiem tra nhanh (< 2 phut CPU) cho nhung diem hoi dong hay hoi. Khong can store hay kho nhieu that:
chi dung files_folds.csv (da khoa SHA256 trong repo) va tin hieu gia lap.

  pytest tests -m "not cham"
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import PIPELINE, ROOT

FOLDS = PIPELINE / "files_folds.csv"


@pytest.fixture(scope="module")
def folds() -> pd.DataFrame:
    return pd.read_csv(FOLDS)


# ---------------------------------------------------------------- chia du lieu, chong ro ri
def test_files_folds_69_vong_bi_moi_vong_bi_1_fold(folds):
    assert folds["group"].nunique() == 69
    assert (folds.groupby("group")["fold"].nunique() == 1).all(), "mot vong bi nam o 2 fold"
    assert set(folds["fold"]) == {0, 1, 2, 3, 4}


def test_khong_trung_file_sha(folds):
    assert not folds["sha256"].duplicated().any(), "2 file cung noi dung (SHA256)"


def test_round_split_khong_ro_ri_va_moi_vong_bi_test_dung_1_lan(folds):
    from dataset import K, round_split
    m = folds.assign(role="cv")
    seen = []
    for r in range(K):
        sp = round_split(m, r)
        g = {k: set(m["group"].values[sp[k]]) for k in ("train", "val", "test")}
        assert not (g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"])
        assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(m)
        assert set(m["fold"].values[sp["test"]]) == {r} and set(m["fold"].values[sp["val"]]) == {(r + 1) % K}
        seen += sorted(g["test"])
    assert len(seen) == 69 and len(set(seen)) == 69, "moi vong bi phai nam o fold test dung 1 lan"


def test_round_split_assert_bat_ro_ri(folds):
    from dataset import round_split
    m = folds.assign(role="cv").copy()
    i = m.index[m["fold"] == 0][0]
    j = m.index[(m["fold"] == 2) & (m["group"] != m.at[i, "group"])][0]
    m.at[j, "group"] = m.at[i, "group"]            # cung vong bi o fold test va train
    with pytest.raises(AssertionError):
        round_split(m, 0)


def test_round1_val_chi_co_1_vong_bi_ball(folds):
    """Su that duoc dung trong bao cao (val vong 1 kem dai dien)."""
    from dataset import round_split
    sp = round_split(folds.assign(role="cv"), 1)
    v = folds.iloc[sp["val"]]
    assert v.loc[v.label == "ball", "group"].nunique() == 1


# ---------------------------------------------------------------- nhan CWRU
@pytest.mark.parametrize("ten,nhan", [("1730_OR@6_14_DE12.npz", "outer"), ("1797_OR@3_21_DE12.npz", "outer"),
                                      ("1750_OR_7_DE12.npz", "outer"), ("1730_IR_7_DE12.npz", "inner"),
                                      ("1730_B_7_DE12.npz", "ball"), ("1797_Normal_DE12.npz", "normal")])
def test_nhan_cwru_or_va_or_at_deu_la_outer(ten, nhan):
    import sys
    sys.path.insert(0, str(ROOT / "src" / "data_audit"))
    from audit_data import info_cwru
    assert info_cwru(Path(ten))["label"] == nhan


def test_cwru_de48_bi_loai():
    import sys
    sys.path.insert(0, str(ROOT / "src" / "data_audit"))
    from audit_data import info_cwru
    r = info_cwru(Path("1730_IR_21_DE48.npz"))
    assert r["label"] is None and "DE48" in r["drop_reason"]


# ---------------------------------------------------------------- nhieu va tien xu ly
@pytest.mark.parametrize("snr", [10, 5, 0, -5, -10])
def test_tron_nhieu_dung_snr(snr):
    import cwt_core as C
    rng = np.random.default_rng(1)
    w, n = rng.standard_normal(C.WIN), rng.standard_normal(C.WIN)
    y = C.mix_snr(w, n, snr)
    s0, e = w - w.mean(), (y - w) - (y - w).mean()
    assert abs(10 * np.log10(np.mean(s0 ** 2) / np.mean(e ** 2)) - snr) < 1e-9


def test_zscore_tung_cua_so():
    import cwt_core as C
    z = C.zscore(np.random.default_rng(2).standard_normal(C.WIN) * 7 + 3)
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-6


def test_morlet_cwt_trung_pywt():
    torch = pytest.importorskip("torch")
    import inspect

    import pywt

    import cwt_core as C
    X = np.random.default_rng(3).standard_normal((2, C.WIN))
    if "precision" in inspect.signature(pywt.cwt).parameters:
        prec = C.CWT_PRECISION
        ref = np.stack([pywt.cwt(x, C.cwt_scales(), "morl", method="fft", precision=prec)[0] for x in X])
    else:
        prec = 10
        ref = np.stack([pywt.cwt(x, C.cwt_scales(), "morl", method="fft")[0] for x in X])
    got = C.MorletCWT(dtype=torch.float64, precision=prec)(X).numpy()
    assert np.abs(got - ref).max() / np.abs(ref).max() < 1e-9


def test_anh_224_trong_0_1():
    pytest.importorskip("torch")
    import cwt_core as C
    X = np.random.default_rng(4).standard_normal((2, C.WIN)).astype(np.float32)
    img = C.windows_to_images(X, C.MorletCWT())
    assert tuple(img.shape) == (2, 3, 224, 224) and float(img.min()) >= 0 and float(img.max()) <= 1


# ---------------------------------------------------------------- ban chia nhieu (giao thuc 2)
def _ban_chia_gia():
    import chia_nhieu as CN
    tab = pd.DataFrame({"ten": [f"noise15/n{i}.raw" for i in range(3)] + [f"noisex92/x{i}.wav" for i in range(6)]
                        + [f"nonspeech/s{i}.wav" for i in range(6)],
                        "bo": ["noise15"] * 3 + ["noisex92"] * 6 + ["nonspeech"] * 6})
    tab["sha_mau"] = [hashlib.sha256(t.encode()).hexdigest() for t in tab.ten]
    tab.loc[tab.ten == "nonspeech/s5.wav", "sha_mau"] = tab.loc[tab.ten == "nonspeech/s4.wav", "sha_mau"].values
    return CN, CN.chia(tab, {"noisex92/x0.wav": "trung noi dung Noise15 (gia lap)"})


def test_noise15_chi_o_test_va_loai_ban_sao():
    CN, sp = _ban_chia_gia()
    assert sorted(sp["test"]) == [f"noise15/n{i}.raw" for i in range(3)]
    assert not any(sp["set_of"][n] == "noise15" for n in sp["train"] + sp["val"])
    assert "noisex92/x0.wav" in sp["loai"] and "nonspeech/s5.wav" in sp["loai"]


def test_sha_ban_chia_la_bam_noi_dung_chuan_hoa(tmp_path):
    """sha256 trong file = bam phan noi dung chuan hoa (khac SHA cua byte file); load_split tu choi file bi sua."""
    CN, sp = _ban_chia_gia()
    p = tmp_path / "noise_split.json"
    p.write_text(json.dumps(sp, indent=2), encoding="utf-8")
    assert CN.load_split(p)["sha256"] == sp["sha256"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() != sp["sha256"]
    bad = dict(sp, train=sp["train"] + ["noise15/n0.raw"])
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit):
        CN.load_split(p)


# ---------------------------------------------------------------- chi so
def test_macro_f1_tinh_tay():
    import engine
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 1, 1, 1, 2, 0, 3, 2])
    f1 = [2 * 1 / (2 * 1 + 1 + 1), 2 * 2 / (2 * 2 + 1 + 0), 2 * 1 / (2 * 1 + 1 + 1), 2 * 1 / (2 * 1 + 0 + 1)]
    assert abs(engine.macro_f1(y, p) - np.mean(f1)) < 1e-12
    assert engine.recalls(y, p) == [0.5, 1.0, 0.5, 0.5]


def test_ban_ghi_22_cua_so_cong_log_xac_suat_va_deu_bo():
    import chi_so_ban_ghi as BG
    rows = []
    for ds, lab, good in (("pu", 1, 22), ("cwru", 0, 0)):
        for k in range(22):
            p = [0.05] * 4
            p[lab if k < good else (lab + 1) % 4] = 0.85
            rows.append({"uid": f"{ds}/f.mat/{k}", "snr": "clean", "dataset": ds, "label_id": lab,
                         **dict(zip(BG.PC, p))})
    d = pd.DataFrame(rows)
    d["pred"] = d[BG.PC].values.argmax(1)
    r = BG.records(d)
    assert len(r) == 2
    T, _ = BG.run_tables(d)
    row = T.set_index("snr").loc["clean"]
    assert row.acc_deu == 0.5 and row.acc_gop == 0.5 and row.n_ban_ghi == 2


def test_ban_ghi_thieu_cua_so_bi_bo():
    import chi_so_ban_ghi as BG
    d = pd.DataFrame({"uid": [f"pu/f.mat/{k}" for k in range(21)], "snr": "0", "dataset": "pu", "label_id": 2,
                      **{c: 0.25 for c in BG.PC}})
    d["pred"] = 2
    assert len(BG.records(d)) == 0
