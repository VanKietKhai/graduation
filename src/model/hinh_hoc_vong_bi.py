"""hinh_hoc_vong_bi.py - v7: hinh hoc vong bi va tan so loi (don vi BAC truc = boi so tan so quay).

  BPFO = n/2 (1 - d/D cos a)      BPFI = n/2 (1 + d/D cos a)
  BSF  = D/(2d) (1 - (d/D cos a)^2)   FTF = 1/2 (1 - d/D cos a)
n = so bi, d = duong kinh bi, D = duong kinh vong chia (pitch), a = goc tiep xuc.

Hinh hoc la thong so cua MAY (biet truoc khi trien khai), khong dung nhan -> khong ro ri.
Dong du lieu khong co hinh hoc -> tan so loi = NaN; engine.rpm_table(fault=True) TU CHOI chay neu dong can dung bi NaN
(khong tu dien gia tri doan).
"""
from __future__ import annotations

import math

import numpy as np

# ten -> (n, d, D, alpha_do, nguon). d va D cung don vi (chi ty so d/D co y nghia).
GEOMETRY = {
    "cwru_6205": (9, 0.3126, 1.537, 0.0, "CWRU, dau dan dong SKF 6205-2RS JEM (inch)"),
    "mfpt": (8, 0.235, 1.245, 0.0, "MFPT, vong bi NICE (inch)"),
    "pu_6203": (8, 6.75, 28.55, 0.0, "Paderborn 6203 (mm)"),
    "ottawa_6203": (8, 6.77, 28.50, 0.0, "Ottawa NSK 6203ZZ / FAFNIR 203KD, Sehri et al. 2023 Bang 2 (mm); goc khong ghi -> 0"),
    # HUST: bai bao (Thuan & Hong 2023, Bang 1) chi cho duong kinh trong/ngoai, d bi, so bi; KHONG cho D.
    # D lay xap xi = (trong + ngoai)/2 (xap xi chuan cho vong bi cau ranh sau). Ghi ro trong bao cao.
    "hust_6204": (8, 7.6, (20 + 47) / 2, 0.0, "HUST 6204, D xap xi (20+47)/2 (mm)"),
    "hust_6205": (9, 7.8, (25 + 52) / 2, 0.0, "HUST 6205, D xap xi (25+52)/2 (mm)"),
    "hust_6206": (9, 9.0, (30 + 62) / 2, 0.0, "HUST 6206, D xap xi (30+62)/2 (mm)"),
    "hust_6207": (9, 11.0, (35 + 72) / 2, 0.0, "HUST 6207, D xap xi (35+72)/2 (mm)"),
    "hust_6208": (9, 12.0, (40 + 80) / 2, 0.0, "HUST 6208, D xap xi (40+80)/2 (mm)"),
}

ORDER_NAMES = ("bpfo", "bpfi", "bsf", "ftf")


def fault_orders(n: int, d: float, D: float, alpha_deg: float = 0.0) -> tuple[float, float, float, float]:
    r = d / D * math.cos(math.radians(alpha_deg))
    return (n / 2 * (1 - r), n / 2 * (1 + r), D / (2 * d) * (1 - r * r), 0.5 * (1 - r))


def geometry_key(dataset: str, group: str) -> str | None:
    """Dong du lieu -> khoa trong GEOMETRY (None neu chua co hinh hoc)."""
    ds = str(dataset).lower()
    if ds == "cwru":
        return "cwru_6205"            # store chi dung file DE12 + Normal kenh DE (vong bi dau dan dong 6205)
    if ds in ("mfpt",):
        return "mfpt"
    if ds == "pu":
        return "pu_6203"
    if ds == "ottawa":
        return "ottawa_6203"
    if ds == "hust":
        g = str(group).split(":", 1)[-1][:4]          # group "hust:6205_B5" -> "6205"
        k = f"hust_{g}"
        return k if k in GEOMETRY else None
    return None


def orders_for_rows(dataset, group) -> np.ndarray:
    """[N,4] tan so loi (bac) cho tung dong; NaN neu chua co hinh hoc."""
    cache: dict = {}
    out = np.full((len(dataset), 4), np.nan, dtype=np.float32)
    for i, (ds, g) in enumerate(zip(dataset, group)):
        k = geometry_key(ds, g)
        if k is None:
            continue
        if k not in cache:
            n, d, D, a, _ = GEOMETRY[k]
            cache[k] = fault_orders(n, d, D, a)
        out[i] = cache[k]
    return out


def table_text() -> str:
    lines = ["| khoa | n | d | D | a | BPFO | BPFI | BSF | FTF | nguon |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, (n, d, D, a, src) in GEOMETRY.items():
        o = fault_orders(n, d, D, a)
        lines.append(f"| {k} | {n} | {d:g} | {D:g} | {a:g} | " + " | ".join(f"{v:.3f}" for v in o) + f" | {src} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table_text())
