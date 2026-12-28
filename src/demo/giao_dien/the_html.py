"""Cac khoi HTML cua giao dien: header, the ket luan, xac suat, dai 22 cua so, trang thai trong / loi.

Moi chuoi lay tu du lieu (ten file, ten kenh, thong bao loi) deu qua html.escape. Khong co thuoc tinh on... va khong co <script>.
"""
from __future__ import annotations

import html

import numpy as np

import suy_luan as SL

LOP_CSS = ("normal", "outer", "inner", "ball")          # lop CSS -> mau theo lop (style.css)
TEN_NGAN = ("Bình thường", "Vòng ngoài", "Vòng trong", "Bi")
TEN_DS = {"cwru": "CWRU", "mfpt": "MFPT", "pu": "Paderborn", "ottawa": "Ottawa", "hust": "HUST"}
DO_TIN_CAY = {  # accuracy ban ghi (~2 s), TB deu bo, sach..0 dB, CNN (tau = 0,5) + P3; nguon: result_tn/tau_trong_mien.csv, result_tn/ket_qua_hust.csv
    "resnet18": (0.775, 0.832), "efficientnet_b0": (0.780, 0.834), "convnext_tiny": (0.789, 0.815)}
THOI_GIAN_UOC = {"resnet18": "khoảng 5–10 giây", "efficientnet_b0": "khoảng 10–15 giây",
                 "convnext_tiny": "khoảng 15–30 giây"}

e = html.escape


def cau_phieu(kq: dict) -> str:
    """Phieu P3 trong ket qua gop: 1:1 hoac da giam."""
    w = float(kq.get("phieu_p3", 1.0))
    return "gộp 1:1 theo log-xác suất" if w >= 1 else f"nhiễu rất nặng: phiếu P3 giảm còn {w * 100:.0f}%"


def _pt(v: float) -> str:
    return f"{v * 100:.0f}%"


# ---------------------------------------------------------------- header
def header(goi: SL.GoiDemo) -> str:
    n_mien = int((goi.mau.nguon != "hust").sum())
    n_hust = int((goi.mau.nguon == "hust").sum())
    thiet_bi = {"cpu": "CPU", "cuda": "GPU (CUDA)", "mps": "GPU Apple (MPS)"}.get(goi.dev.type, goi.dev.type)
    return (
        '<header class="hd">'
        '<div class="hd-ten">'
        '<svg class="hd-logo" viewBox="0 0 40 40" aria-hidden="true">'
        '<circle cx="20" cy="20" r="17" class="vong"/><circle cx="20" cy="20" r="8" class="vong"/>'
        + "".join(f'<circle cx="{20 + 12.5 * np.cos(a):.2f}" cy="{20 + 12.5 * np.sin(a):.2f}" r="3" class="bi"/>'
                  for a in np.linspace(0, 2 * np.pi, 9)[:-1]) +
        '</svg>'
        '<div><h1>Chẩn đoán lỗi vòng bi</h1>'
        '<p>Tín hiệu rung → ảnh CWT → CNN v8, gộp với nhánh vật lý P3 (phổ bao tại tần số lỗi)</p></div>'
        '</div>'
        '<div class="hd-trang-thai" role="status">'
        f'<span class="pill"><i class="cham ok"></i>Gói mô hình đã kiểm SHA256</span>'
        f'<span class="pill">{n_mien} mẫu trong miền · {n_hust} mẫu HUST</span>'
        f'<span class="pill">{e(thiet_bi)}</span>'
        '<span class="pill dang-chay-pill"><i class="cham chay"></i>Đang chẩn đoán…</span>'
        '</div></header>')


# ---------------------------------------------------------------- trang thai
def trong(tieu_de: str = "Chưa có kết quả", noi_dung: str = "") -> str:
    noi_dung = noi_dung or ("Chọn một mẫu có sẵn hoặc tải tệp tín hiệu lên ở thanh bên trái, "
                            "rồi bấm <b>Chẩn đoán</b>. Kết luận, xác suất và phần giải thích sẽ hiện ở đây.")
    return (f'<div class="tq tq-trong"><div class="tq-icon" aria-hidden="true">'
            '<svg viewBox="0 0 64 24"><path d="M0 12 H14 L18 4 L22 20 L26 8 L30 16 L34 12 H64"/></svg></div>'
            f'<div><div class="tq-tieu">{e(tieu_de)}</div><p>{noi_dung}</p></div></div>')


def loi(thong_bao: str, cach_sua: str = "") -> str:
    return (f'<div class="tq tq-loi" role="alert"><div class="tq-icon" aria-hidden="true">!</div>'
            f'<div><div class="tq-tieu">Chưa chẩn đoán được</div><p>{e(thong_bao)}</p>'
            + (f'<p class="cach-sua">{e(cach_sua)}</p>' if cach_sua else "") + '</div></div>')


def the_trong_nho(chu: str) -> str:
    return f'<div class="o-trong">{e(chu)}</div>'


# ---------------------------------------------------------------- tong quan (the ket luan + KPI)
def tong_quan(kq: dict, *, dap_an: int | None, canh_bao: list[str], phu_de: str, giay: float, thiet_bi: str,
              bb: str) -> str:
    k = int(kq["lop"])
    p = float(kq["cuoi"][k])
    pcs = np.asarray(kq["p_cua_so"])
    dong_y = int((pcs.argmax(1) == k).sum())
    nguon = "CNN + P3" if kq["gop"] is not None else "Chỉ CNN"
    nguon_phu = "CNN hiệu chỉnh τ = 0,5, " + cau_phieu(kq) if kq["gop"] is not None else "thiếu thông số vòng bi nên P3 không chạy"
    s = [f'<div class="tq lop-{LOP_CSS[k]}">',
         '<div class="kl">',
         '<div class="kl-nhan">Kết luận cho bản ghi</div>',
         f'<div class="kl-lop">{e(SL.TEN_LOP[k])}</div>',
         f'<div class="kl-tin"><span class="so t-digit-group" data-so="{p * 100:.1f}">{p * 100:.1f}</span><span class="dv">%</span>'
         f'<span class="kl-tin-chu">độ tin cậy</span></div>',
         f'<div class="t-progress" role="progressbar" aria-label="Độ tin cậy" aria-valuemin="0" aria-valuemax="100" '
         f'aria-valuenow="{p * 100:.0f}"><i style="--v:{p:.4f}"></i></div>',
         f'<p class="kl-phu">{e(phu_de)}</p>' if phu_de else "",
         '</div><div class="kpi">']
    if dap_an is not None:
        ok = int(dap_an) == k
        s.append(f'<div class="o {"dung" if ok else "sai"}"><span>Đáp án thật</span>'
                 f'<b>{e(TEN_NGAN[int(dap_an)])}</b><em>{"Đoán đúng" if ok else "Đoán sai"}</em></div>')
    else:
        s.append('<div class="o"><span>Đáp án thật</span><b>Không có nhãn</b><em>tệp tải lên</em></div>')
    s.append(f'<div class="o"><span>Đồng thuận cửa sổ</span><b>{dong_y}/{len(pcs)}</b>'
             f'<em>cửa sổ CNN cùng kết luận</em></div>')
    s.append(f'<div class="o"><span>Nguồn quyết định</span><b>{nguon}</b><em>{e(nguon_phu)}</em></div>')
    s.append(f'<div class="o"><span>Thời gian xử lý</span><b>{giay:.1f} s</b>'
             f'<em>{e(SL.TEN_MO_HINH[bb])} · {e(thiet_bi)}</em></div>')
    s.append('</div></div>')
    for c in canh_bao:
        s.append(f'<div class="canh-bao" role="note">{e(c)}</div>')
    return "".join(s)


# ---------------------------------------------------------------- xac suat 4 lop (thanh ngang, co hieu ung)
def xac_suat(kq: dict) -> str:
    nhom = [("CNN", kq["cnn"])]
    if kq["gop"] is not None:
        nhom += [("P3", kq["p3"]), ("Gộp", kq["gop"])]
    k = int(kq["lop"])
    hang = []
    for i in range(4):
        cot = "".join(
            f'<div class="xs-cot{" chinh" if ten == nhom[-1][0] else ""}"><span class="xs-ten">{ten}</span>'
            f'<span class="t-progress" aria-hidden="true"><i style="--v:{float(p[i]):.4f}"></i></span>'
            f'<span class="xs-so">{_pt(float(p[i]))}</span></div>' for ten, p in nhom)
        hang.append(f'<div class="xs-hang lop-{LOP_CSS[i]}{" thang" if i == k else ""}">'
                    f'<div class="xs-lop"><i class="mau"></i>{TEN_NGAN[i]}</div><div class="xs-cac-cot">{cot}</div></div>')
    chu = ("Thanh đậm là kết quả gộp, dùng làm kết luận." if kq["gop"] is not None
           else "Chỉ có CNN vì thiếu thông số vòng bi.")
    return f'<div class="xs">{"".join(hang)}<p class="ghi-chu">{chu}</p></div>'


# ---------------------------------------------------------------- dai 22 cua so (+ dong thoi gian ban ghi)
def dai_cua_so(kq: dict, chon: int, ban_ghi: list[dict] | None = None) -> str:
    pcs = np.asarray(kq["p_cua_so"])
    k = int(kq["lop"])
    o = []
    for j, p in enumerate(pcs):
        c = int(p.argmax())
        t0 = j * SL.HOP / SL.FS * 1000
        o.append(f'<span class="cs lop-{LOP_CSS[c]}{" chon" if j == chon else ""}" style="--i:{j};--a:{0.35 + 0.65 * float(p[c]):.2f}"'
                 f' title="Cửa sổ {j + 1} ({t0:.0f}–{t0 + SL.WIN / SL.FS * 1000:.0f} ms): {TEN_NGAN[c]} {_pt(float(p[c]))}">'
                 f'<b>{j + 1}</b></span>')
    dem = np.bincount(pcs.argmax(1), minlength=4)
    da_so = int(dem.argmax())
    ghi = (f'Bỏ phiếu đa số: <b>{TEN_NGAN[da_so]}</b> ({int(dem[da_so])}/{len(pcs)} cửa sổ). '
           + ("Trùng với kết luận." if da_so == k else "Khác kết luận: kết luận dùng tổng log-xác suất 22 cửa sổ gộp với P3, "
                                                        "đúng quy tắc đã khoá khi chấm."))
    s = [f'<div class="dai"><div class="dai-o">{"".join(o)}</div>',
         '<div class="dai-truc"><span>0 s</span><span>≈1,96 s</span></div>',
         f'<p class="ghi-chu">Mỗi ô là dự đoán CNN của một cửa sổ 2048 mẫu (170 ms, trượt 85 ms); ô càng đậm, độ tin càng cao. {ghi}</p>']
    if ban_ghi and len(ban_ghi) > 1:
        dem_bg = np.bincount([int(b["lop"]) for b in ban_ghi], minlength=4)
        s.append('<div class="tl"><div class="tl-tieu">Dòng thời gian các bản ghi của tệp</div><div class="tl-o">')
        for j, b in enumerate(ban_ghi):
            c = int(b["lop"])
            s.append(f'<span class="bg lop-{LOP_CSS[c]}" style="--i:{j}" title="Bản ghi {j + 1}: {TEN_NGAN[c]} '
                     f'{_pt(float(b["cuoi"][c]))}"><b>{j * 1.96:.0f}–{(j + 1) * 1.96:.0f} s</b>{TEN_NGAN[c]}</span>')
        d = int(dem_bg.argmax())
        s.append(f'</div><p class="ghi-chu">Đa số theo bản ghi: <b>{TEN_NGAN[d]}</b> ({int(dem_bg[d])}/{len(ban_ghi)}). '
                 'Kết luận ở trên là trung bình xác suất các bản ghi.</p></div>')
    s.append('</div>')
    return "".join(s)


# ---------------------------------------------------------------- do tin cay + truy vet
def bang_tin_cay(bb: str) -> str:
    rows = "\n".join(f"| {SL.TEN_MO_HINH[k]}{' (đang chọn)' if k == bb else ''} | {a * 100:.1f}% | {h * 100:.1f}% |"
                     for k, (a, h) in DO_TIN_CAY.items())
    return ("Độ chính xác theo bản ghi khoảng 2 giây, từ sạch đến 0 dB, khi gộp CNN (đã hiệu chỉnh τ = 0,5) với P3 theo tỷ lệ 1:1, "
            "tức là hệ chưa có bước giảm phiếu P3.\n\n"
            "| Mô hình | Vòng bi chưa gặp (4 bộ dữ liệu) | Máy khác (HUST) |\n|---|---|---|\n" + rows +
            "\n\nChỉ dùng CNN, chưa hiệu chỉnh: 72,0% trên vòng bi chưa gặp và 48,3% trên HUST. Khoảng tin cậy 95% của HUST là 68–96%. "
            "Ở −5 và −10 dB độ chính xác giảm rõ: HUST còn 69,2% và 62,0%. "
            "Bước giảm phiếu P3 đưa vòng bi chưa gặp từ 71,6% lên 73,3% ở −5 dB và từ 56,6% lên 58,2% ở −10 dB; chưa đo trên HUST 6206–6208. Tệp tải lên từ máy lạ là ngoài miền dữ liệu, chỉ để minh hoạ.")


def truy_vet(goi: SL.GoiDemo, bb: str, kq: dict, snr_txt: str, nguon: str, them: str = "") -> str:
    vong = ", ".join(str(v + 1) for v in kq["vong"])
    sha = {r: goi.mf["cnn"][bb]["best_pt_sha256"][str(r)][:12] for r in kq["vong"]}
    lines = [f"- **Mô hình CNN:** {SL.TEN_MO_HINH[bb]} v8, nhóm `{goi.groups[bb]}`, vòng {vong}"
             + (" (trung bình xác suất 5 vòng)" if len(kq["vong"]) > 1 else ""),
             "- **SHA256 best.pt:** " + ", ".join(f"v{r + 1} `{h}`" for r, h in sha.items()),
             ("- **P3:** biến thể " + ", ".join(f"v{r + 1} {goi.mf['nguon']['p3_bien_the'][str(r)]}" for r in kq["vong"])
              + f"; mốc khoẻ: {kq['nen']}") if kq["gop"] is not None else "- **P3:** không chạy",
             ("- **Phiếu P3:** " + cau_phieu(kq) + (" (gói demo không có bộ dò nhiễu)" if goi.bo_do is None else "")) if kq["gop"] is not None else "- **Phiếu P3:** không dùng",
             f"- **Hiệu chỉnh CNN:** τ = {SL.TAU:g} theo tỷ lệ lớp lúc huấn luyện, chọn trên HUST 6204/6205 (không dùng 6206–6208)",
             f"- **Nhiễu:** {snr_txt}, nguồn {'Noise15 (giống lúc chấm, giao thức 2)' if nguon == 'noise15' else 'trắng'}, seed 42",
             f"- **Bản ghi:** 22 cửa sổ × 2048 mẫu, 12 kHz (khoảng 1,96 s), tốc độ quay {kq['rpm']:.0f} vòng/phút",
             f"- **Gói demo:** tạo lúc {goi.mf['tao_luc']}, khớp SHA256 {len(goi.mf['sha256'])} tệp",
             "- **Grad-CAM:** lớp cuối của `features` (sau CBAM), chỉ giải thích nhánh ảnh CWT; không dùng trong quyết định"]
    return "\n".join(lines) + ("\n" + them if them else "")
