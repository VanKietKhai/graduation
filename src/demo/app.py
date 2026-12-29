"""Mo giao dien demo chan doan loi vong bi (CWT-CNN v8 + P3) tren may nay (127.0.0.1).

  python app.py                                   # http://127.0.0.1:7860, che do toi
  python app.py --goi <demo_models> --thiet-bi auto --cong 7861
  http://127.0.0.1:7860/?__theme=light            # mo o che do sang

Giao dien nam trong giao_dien/, suy luan o suy_luan.py, Grad-CAM o giai_thich.py.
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
from giao_dien.bo_cuc import build, build_song, mo                  # noqa: E402
from giao_dien.xu_ly import Gian                        # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goi", default=str(HERE / "demo_models"))
    ap.add_argument("--thiet-bi", default="cpu", help="cpu (mac dinh) | auto (cuda -> mps -> cpu)")
    ap.add_argument("--cong", type=int, default=7860)
    ap.add_argument("--khong-mo-trinh-duyet", action="store_true")
    ap.add_argument("--chi-tiet", action="store_true", help="hien them bang do chinh xac va phan truy vet o cuoi trang")
    ap.add_argument("--gian", default=str(Path.home() / "Documents" / "GianThu608" / "du_lieu_web"),
                    help="thu muc chua cac ban thu cua gian 608 (doc va luu)")
    ap.add_argument("--thich-nghi", default="", help="thu muc do src/gian_608/thich_nghi.py ghi (mac dinh src/gian_608/thich_nghi_608)")
    a = ap.parse_args(argv)
    if not (Path(a.goi) / SL.MANIFEST).is_file():
        print(f"Khong thay {Path(a.goi) / SL.MANIFEST}: chi mo man hinh song cua gian 608, chua chan doan duoc. "
              f"Trinh duyet tai http://127.0.0.1:{a.cong}", flush=True)
        gian = Gian(None, a.gian, a.thich_nghi)
        try:
            mo(build_song(gian), a.cong, not a.khong_mo_trinh_duyet, gian=gian)
        finally:
            gian.tt.ngat()
        return
    print("Dang kiem tra goi mo hinh (SHA256)...", flush=True)
    goi = SL.GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    print(f"Goi demo OK: {len(goi.mau)} mau, thiet bi {goi.dev}. Mo trinh duyet tai http://127.0.0.1:{a.cong}", flush=True)
    gian = Gian(goi, a.gian, a.thich_nghi)
    try:
        mo(build(goi, a.chi_tiet, gian), a.cong, not a.khong_mo_trinh_duyet, gian=gian)
    finally:
        gian.tt.ngat()


if __name__ == "__main__":
    main()
