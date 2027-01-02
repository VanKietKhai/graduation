"""Buoc 1a: can lai ty trong cac bo du lieu trong moi epoch (v8 de tu nhien, PU chiem 87,5-88,9 %).

  tran : PU dung bang pu_max (mac dinh 0,45), phan con lai chia theo so cua so that cua CWRU / MFPT / Ottawa.
  can  : moi bo theo can bac hai so cua so; neu PU van vuot pu_max thi ep ve pu_max.
Khong hoan lai: het mot bo moi xao lai. Tra (dong, epoch, lan rut) nhu sampler v8 (TrainSet dat seed theo lan rut).
"""
from __future__ import annotations

import numpy as np

KIEU = ("tran", "can")


class CanBo:
    def __init__(self, m, idx, n: int, seed: int, kieu: str = "tran", pu_max: float = 0.45):
        if kieu not in KIEU:
            raise ValueError(kieu)
        if not 0 < pu_max < 1:
            raise ValueError("pu_max phai trong (0, 1)")
        idx = np.asarray(idx)
        ds = m["dataset"].values[idx]
        self.rows = {d: idx[ds == d] for d in sorted(set(ds))}
        if len(self.rows) < 2:
            raise SystemExit("can bo: tap train phai co it nhat 2 bo du lieu")
        w = {d: float(len(v)) ** (0.5 if kieu == "can" else 1.0) for d, v in self.rows.items()}
        t = sum(w.values())
        self.p = {d: v / t for d, v in w.items()}
        if self.p.get("pu", 0) > pu_max:
            con = 1 - self.p["pu"]
            self.p = {d: pu_max if d == "pu" else v * (1 - pu_max) / con for d, v in self.p.items()}
        self.n, self.seed, self.epoch = int(n), int(seed), 0
        self.dem = {d: int(np.floor(v * self.n)) for d, v in self.p.items()}         # lam tron xuong: PU khong bao gio vuot tran
        lon = max((d for d in self.dem if d != "pu"), key=lambda d: self.p[d])
        self.dem[lon] += self.n - sum(self.dem.values())

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch, 10])
        r = np.concatenate([np.concatenate([v[rng.permutation(len(v))] for _ in range(-(-self.dem[d] // len(v)))])[:self.dem[d]]
                            for d, v in self.rows.items() if self.dem[d]])
        r = r[rng.permutation(len(r))]
        return iter([(int(x), int(self.epoch), k) for k, x in enumerate(r)])


def ty_le(m, sampler, cot: str, so_epoch: int = 3) -> dict:
    """Ty le theo cot (dataset hoac label_id) dem tren cac lan rut that cua sampler."""
    v, cu, dem = m[cot].values, sampler.epoch, {}
    for e in range(so_epoch):
        sampler.set_epoch(e)
        for x, c in zip(*np.unique(v[[k[0] for k in sampler]], return_counts=True)):
            dem[x] = dem.get(x, 0) + int(c)
    sampler.set_epoch(cu)
    t = sum(dem.values())
    return {(int(k) if cot == "label_id" else str(k)): c / t for k, c in sorted(dem.items())}


def ty_le_lop(m, sampler) -> np.ndarray:
    d = ty_le(m, sampler, "label_id")
    if set(d) != {0, 1, 2, 3}:
        raise SystemExit(f"loss bu lop: tap train thieu lop, chi co {sorted(d)}")
    return np.array([d[c] for c in range(4)])
