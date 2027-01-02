"""Khoa cung HUST 6206-6208 (role hust_test) trong Buoc 1-3. KHONG co tuy chon mo khoa trong code nay.

Bon lop chan:
  1. StoreKhoa.w  : doc tin hieu cua bat ky dong hust_test nao -> LoiKhoaHust.
  2. StoreKhoa.m  : nhan cua dong hust_test bi xoa (label_id = -1).
  3. chia_vong()  : khong tra ve phan hust_test; kiem moi chi so dua vao.
  4. import score_hust / tn_cham_cuoi / p3_hust va mo file ket qua HUST cu -> LoiKhoaHust.
Buoc 4 (cham 1 lan) se la mot file rieng, chi viet sau khi nguoi dung duyet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BO_KHOA = ("6206", "6207", "6208")
MODULE_CAM = {"score_hust", "tn_cham_cuoi", "p3_hust"}
FILE_CAM = ("preds_hust", "metrics_hust", "p3_hust", "du_doan_hust", "ket_qua_hust")


class LoiKhoaHust(RuntimeError):
    pass


class _ChanImport:
    def find_spec(self, ten, path=None, target=None):
        if ten.split(".")[0] in MODULE_CAM:
            raise LoiKhoaHust(f"khoa HUST: khong duoc import {ten} trong Buoc 1-3")
        return None


if not any(isinstance(f, _ChanImport) for f in sys.meta_path):
    if MODULE_CAM & set(sys.modules):
        raise LoiKhoaHust("module cham HUST da duoc nap truoc khoa")
    sys.meta_path.insert(0, _ChanImport())


def kiem_file(p) -> Path:
    """Goi truoc khi doc file ket qua / cache: tu choi file co diem hoac du doan HUST 6206-6208."""
    if any(k in Path(p).name.lower() for k in FILE_CAM):
        raise LoiKhoaHust(f"khoa HUST: khong duoc doc {Path(p).name}")
    return Path(p)


class _MangKhoa:
    """Boc windows.f32: dong thuoc hust_test thi bao loi, ke ca doc theo lat cat hay mang chi so."""

    def __init__(self, w, cam):
        self._w, self._cam, self.shape, self.dtype = w, cam, w.shape, w.dtype

    def __len__(self):
        return len(self._cam)

    def __getitem__(self, i):
        dong = i[0] if isinstance(i, tuple) else i
        if np.any(self._cam[dong]):
            raise LoiKhoaHust("khoa HUST: co dong thuoc 6206-6208")
        return self._w[i]

    def __array__(self, *a, **k):
        raise LoiKhoaHust("khoa HUST: khong duoc doc ca kho mot luc")


def mo_store(root: str):
    from dataset import Store

    class_ = _lop_store(Store)
    return class_(root)


_LOP = None


def _lop_store(Store):
    global _LOP
    if _LOP is None:
        class StoreKhoa(Store):
            def __init__(self, root):
                super().__init__(root)
                m = self.m
                cam = (m["role"].values == "hust_test") | (
                    (m["dataset"].values == "hust") & m["group"].astype(str).str.contains("|".join(BO_KHOA)).values)
                self.cam = np.asarray(cam, bool)
                m.loc[self.cam, "label_id"] = -1
                m.loc[self.cam, "label"] = "KHOA"

            @property
            def w(self):
                return _MangKhoa(Store.w.fget(self), self.cam)

            def __reduce__(self):                               # spawn tren Windows: lop tao luc chay nen can ham dung lai
                return _dung_lai, (self.__getstate__(),)
        _LOP = StoreKhoa
    return _LOP


def _dung_lai(d):
    import chung_v10                                            # noqa: F401  (sys.path trong tien trinh con)
    from dataset import Store
    o = object.__new__(_lop_store(Store))
    o.__dict__.update(d)
    return o


def kiem_dong(st, idx, vai: str | None = None) -> np.ndarray:
    idx = np.asarray(idx)
    if st.cam[idx].any():
        raise LoiKhoaHust("khoa HUST: chi so chua dong 6206-6208")
    if vai is not None and len(idx) and set(st.m["role"].values[idx]) != {vai}:
        raise AssertionError(f"can role {vai}, nhan {set(st.m['role'].values[idx])}")
    return idx


def chia_vong(st, r: int) -> dict[str, np.ndarray]:
    """train / val / test (role cv, theo vong bi, y nhu v8) + dev = HUST 6204/6205. Khong co khoa 'hust_test'."""
    from dataset import round_split
    sp = round_split(st.m, r)
    o = {k: kiem_dong(st, sp[k], "cv") for k in ("train", "val", "test")}
    o["dev"] = kiem_dong(st, sp["hust_adapt"], "hust_adapt")
    g = {k: set(st.m["group"].values[v]) for k, v in o.items()}
    assert all(("6204" in x) or ("6205" in x) for x in g["dev"])
    ten = list(g)
    assert all(not g[a] & g[b] for i, a in enumerate(ten) for b in ten[i + 1:]), "ro ri: 1 vong bi nam o 2 tap"
    return o
