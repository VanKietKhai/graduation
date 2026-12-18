"""app.py - mo giao dien demo chan doan loi vong bi (CWT-CNN v8 + P3), chi tren may nay (127.0.0.1).

  python app.py                                   # mo http://127.0.0.1:7860, che do toi
  python app.py --goi <demo_models> --thiet-bi auto --cong 7861
  http://127.0.0.1:7860/?__theme=light            # bat dau o che do sang (nut "Sáng / tối" o goc phai de doi)

Giao dien nam trong giao_dien/ (bo_cuc, xu_ly, the_html, bieu_do, chu_de, style.css); loi suy luan van la suy_luan.py
(khong doi), Grad-CAM o giai_thich.py (chi de giai thich, khong dung trong quyet dinh).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # khong gui thong ke su dung ra ngoai

import suy_luan as SL                                   # noqa: E402
from giao_dien.bo_cuc import build, mo                  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goi", default=str(HERE / "demo_models"))
    ap.add_argument("--thiet-bi", default="cpu", help="cpu (mac dinh) | auto (cuda -> mps -> cpu)")
    ap.add_argument("--cong", type=int, default=7860)
    ap.add_argument("--khong-mo-trinh-duyet", action="store_true")
    a = ap.parse_args(argv)
    print("Dang kiem tra goi mo hinh (SHA256)...", flush=True)
    goi = SL.GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    print(f"Goi demo OK: {len(goi.mau)} mau, thiet bi {goi.dev}. Mo trinh duyet tai http://127.0.0.1:{a.cong}", flush=True)
    mo(build(goi), a.cong, not a.khong_mo_trinh_duyet)


if __name__ == "__main__":
    main()
