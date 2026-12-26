"""Cham tren ban thu gian 608 co nhan: mo hinh goc va cac ban da thich nghi, TREN CUNG mot tap test.

  python danh_gia.py --ban-thu <thu muc test...> [--thich-nghi thich_nghi_608] [--mo-hinh resnet18,...]

Tap test tu dong loai: moi ban thu da dung cho moc khoe / AdaBN / fine-tune, va moi vong bi da dung de fine-tune.
Ghi ket_qua_gian.md + ket_qua_gian.csv vao --out (mac dinh: thu muc thich nghi).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ban_thu as BT                                     # noqa: E402
import suy_luan as SL                                    # noqa: E402
import thich_nghi as TN                                  # noqa: E402
from cwt_core import CLASSES                             # noqa: E402

HE = ("cnn", "p3", "gop")


def tap_test(ds: list, meta: dict, log=print) -> list:
    da_dung = {b["sha"] for k in ("nen", "adabn", "finetune") for b in meta.get(k, {}).get("ban_thu", [])}
    vb_ft = {b["vong_bi"] for b in meta.get("finetune", {}).get("ban_thu", [])}
    out = []
    for b in ds:
        if b.nhan is None:
            log(f"  bo {b.ten}: chua gan nhan")
        elif b.sha in da_dung:
            log(f"  bo {b.ten}: ban thu nay da dung de thich nghi")
        elif b.ma_vb in vb_ft:
            log(f"  bo {b.ten}: vong bi {b.ma_vb} da dung de fine-tune")
        else:
            out.append(b)
    return out


def cham(goi, ds: list, thu_muc, bbs: list[str]) -> list[dict]:
    """Moi dong: 1 ban ghi x 1 mo hinh x 1 kieu thich nghi x 1 he (cnn / p3 / gop)."""
    o, dong = SL.orders_vong_bi(BT.VONG_BI_608), []
    for kieu in TN.KIEU:
        g = TN.GoiGian(goi, thu_muc, kieu)
        for bb in bbs:
            if not g.co(bb):
                continue
            for b in ds:
                kq = SL.chan_doan_tai_len(g, b.ban_ghi, b.uid, b.rpm, bb, "clean", "trang", o, F_nen=g.F_nen)
                for j, k in enumerate(kq):
                    for he in HE:
                        dong.append({"kieu": kieu, "mo_hinh": bb, "he": he, "ban_thu": b.ten, "vong_bi": b.ma_vb, "ban_ghi": j,
                                     "nhan": b.nhan, "doan": int(np.argmax(k[he]))})
    return dong


def bang(dong: list[dict]) -> str:
    import pandas as pd
    d = pd.DataFrame(dong)
    d["dung"] = d.nhan == d.doan
    co = [c for c in range(4) if (d.nhan == c).any()]
    L = ["| Mô hình | Thích nghi | Hệ | Accuracy bản ghi | " + " | ".join(f"Recall {CLASSES[c]}" for c in co) + " |",
         "|---|---|---|---|" + "---|" * len(co)]
    for (bb, kieu, he), g in d.groupby(["mo_hinh", "kieu", "he"], sort=False):
        L.append(f"| {SL.TEN_MO_HINH[bb]} | {kieu} | {he} | {g.dung.mean():.3f} | "
                 + " | ".join(f"{g[g.nhan == c].dung.mean():.3f}" for c in co) + " |")
    return "\n".join(L)


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ban-thu", nargs="+", required=True)
    ap.add_argument("--thich-nghi", default=TN.MAC_DINH)
    ap.add_argument("--goi", default=str(Path(__file__).resolve().parent.parent / "demo" / "demo_models"))
    ap.add_argument("--mo-hinh", default="resnet18,efficientnet_b0,convnext_tiny")
    ap.add_argument("--thiet-bi", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    meta = TN.doc_meta(a.thich_nghi)
    ds = tap_test(BT.doc_nhieu(a.ban_thu), meta)
    if not ds:
        raise SystemExit("khong con ban thu nao de cham: can ban thu co nhan, tu vong bi chua dung de fine-tune")
    goi = SL.GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    dong = cham(goi, ds, a.thich_nghi, TN._bbs(a.mo_hinh, goi))
    lop = {b.nhan for b in ds}
    vb_mo = {b["vong_bi"] for k in ("nen", "adabn") for b in meta.get(k, {}).get("ban_thu", [])}
    trung = sorted({b.ma_vb for b in ds} & vb_mo)
    s = [f"# Kết quả trên giàn 608\n\nTest: {sum(len(b.ban_ghi) for b in ds)} bản ghi, {len({b.ma_vb for b in ds})} vòng bi, "
         f"{len(lop)}/4 lớp. Mốc khoẻ P3: {'của giàn' if 'nen' in meta else 'gộp từ dữ liệu huấn luyện'}.\n", bang(dong), ""]
    if len(lop) < 4:
        s.append(f"**Chưa đủ 4 lớp** (thiếu {', '.join(c for i, c in enumerate(CLASSES) if i not in lop)}): "
                 "accuracy ở đây không nói lên khả năng phân biệt 4 loại lỗi.\n")
    if trung:
        s.append(f"Vòng bi {', '.join(trung)} có bản thu khác đã dùng cho mốc khoẻ hoặc AdaBN, nên không phải vòng bi hoàn toàn mới.\n")
    out = Path(a.out or a.thich_nghi)
    out.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(s)
    (out / "ket_qua_gian.md").write_text(txt, encoding="utf-8")
    import pandas as pd
    pd.DataFrame(dong).to_csv(out / "ket_qua_gian.csv", index=False)
    print(txt)
    return txt


if __name__ == "__main__":
    main()
