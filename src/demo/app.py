"""app.py - giao dien demo (Gradio) chan doan loi vong bi bang CWT-CNN v8 + P3.

  python app.py                         # mo http://127.0.0.1:7860 (chi may nay truy cap duoc)
  python app.py --goi <demo_models> --thiet-bi auto --cong 7861

Hai cach dua du lieu vao:
  - Mau co san: ban ghi trong fold TEST (CWRU/MFPT/PU/Ottawa) hoac HUST, kem dap an that va ket qua da khoa.
  - Tai file: tin hieu do tu gian thu khac (.npz .npy .mat .csv .txt .wav), nhap tan so lay mau, toc do quay, loai vong bi.
Thanh nhieu: tron nhieu Noise15 (giong luc cham, giao thuc 2) hoac nhieu trang, co dinh theo seed 42.
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import suy_luan as SL                                   # noqa: E402

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # khong gui thong ke su dung ra ngoai
import gradio as gr                                     # noqa: E402
import matplotlib                                       # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402

# ---------------------------------------------------------------- nhan dien (mau theo lop = diem nhan duy nhat)
INK, STEEL, LINE, BG = "#14324A", "#5B7083", "#D5DDE1", "#EEF2F3"
MAU_LOP = ("#2F7D5B", "#C2571A", "#7A3FA0", "#A87A00")          # binh thuong, vong ngoai, vong trong, bi
TEN_DS = {"cwru": "CWRU", "mfpt": "MFPT", "pu": "Paderborn", "ottawa": "Ottawa", "hust": "HUST"}
DO_TIN_CAY = {  # accuracy ban ghi (~2 s), TB deu bo, sach..0 dB; nguon: docs/BAO_CAO_KET_QUA.md muc 9 va 11
    "resnet18": (0.774, 0.760), "efficientnet_b0": (0.772, 0.737), "convnext_tiny": (0.789, 0.694)}
VONG_BI = {"Không rõ (chỉ dùng CNN)": None, "Tự nhập thông số": "tu_nhap",
           "6205 (CWRU, đầu dẫn động)": "cwru_6205", "MFPT (NICE)": "mfpt", "6203 (Paderborn)": "pu_6203",
           "6203 (Ottawa)": "ottawa_6203", "6204 (HUST)": "hust_6204", "6205 (HUST)": "hust_6205",
           "6206 (HUST)": "hust_6206", "6207 (HUST)": "hust_6207", "6208 (HUST)": "hust_6208"}

CSS = f"""
body, gradio-app, .gradio-container {{ background: {BG} !important; }}
.gradio-container {{ max-width: 1240px !important; }}
#tieu-de h1 {{ font-size: 1.9rem; font-weight: 700; color: {INK}; margin: 0 0 .2rem; letter-spacing: -.01em; }}
#tieu-de p {{ color: {STEEL}; margin: 0; max-width: 70ch; }}
.ket-luan {{ border-left: 10px solid var(--mau); background: #fff; padding: 1.1rem 1.3rem; border-radius: 4px; }}
.ket-luan .lop {{ font-size: 2.1rem; font-weight: 700; color: var(--mau); line-height: 1.15; }}
.ket-luan .phu {{ color: {INK}; margin-top: .35rem; font-size: 1rem; }}
.ket-luan .dap-an {{ margin-top: .6rem; font-size: .95rem; color: {STEEL}; }}
.ket-luan .dung {{ color: #2F7D5B; font-weight: 600; }}
.ket-luan .sai {{ color: #B03A2E; font-weight: 600; }}
.canh-bao {{ background: #FFF6E5; border: 1px solid #E8C98A; color: #6B4E00; padding: .6rem .8rem; border-radius: 4px; margin-top: .6rem; font-size: .92rem; }}
.trong {{ background: #fff; border: 1px dashed {LINE}; color: {STEEL}; padding: 1.4rem; border-radius: 4px; }}
.tin-cay table {{ font-size: .9rem; }}
"""


def chu_de():
    return gr.themes.Base(primary_hue=gr.themes.colors.slate, neutral_hue=gr.themes.colors.slate,
                          font=[gr.themes.GoogleFont("Be Vietnam Pro"), "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"])


def _cfg_plot(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
    ax.tick_params(colors=STEEL, labelsize=9)
    ax.grid(axis="x", color=LINE, lw=.6)
    ax.set_axisbelow(True)


def hinh_xac_suat(kq: dict):
    """3 nhom thanh ngang: CNN, P3, gop (neu co) cho 4 lop."""
    hang = [("CNN", kq["cnn"])] + ([("P3", kq["p3"]), ("Gộp CNN + P3", kq["gop"])] if kq["gop"] is not None else [])
    fig, axs = plt.subplots(1, len(hang), figsize=(3.3 * len(hang), 2.5), sharey=True, dpi=110)
    axs = np.atleast_1d(axs)
    for ax, (ten, p) in zip(axs, hang):
        y = np.arange(4)[::-1]
        ax.barh(y, p, color=[c if i == int(np.argmax(p)) else c + "55" for i, c in enumerate(MAU_LOP)], height=.62)
        for yi, v in zip(y, p):
            ax.text(min(v + .02, .86), yi, f"{v * 100:.0f}%", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.set_yticks(y, SL.TEN_LOP, fontsize=9)
        ax.set_title(ten, fontsize=10, color=INK, loc="left", fontweight="bold" if ten.startswith("Gộp") else "normal")
        _cfg_plot(ax)
        ax.set_xticks([0, .5, 1], ["0", "50%", "100%"])
    fig.suptitle("Xác suất 4 lớp của bản ghi", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    return fig


def hinh_pho_bao(kq: dict):
    f, S, dai, vach = SL.pho_bao(kq["cua_so"], kq["rpm"], kq["orders"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=110)
    ax.plot(f, S / (S.max() + 1e-30), color=INK, lw=.9)
    mau = {"BPFO": MAU_LOP[1], "BPFI": MAU_LOP[2], "2×BSF": MAU_LOP[3], "Tần": STEEL}
    for ten, hz in vach.items():
        c = next(v for k, v in mau.items() if ten.startswith(k))
        for h in (1, 2, 3) if not ten.startswith("Tần") else (1,):
            if h * hz < f[-1]:
                ax.axvline(h * hz, color=c, lw=1.1 if h == 1 else .7, ls="-" if h == 1 else ":", label=ten if h == 1 else None)
    ax.set_xlim(0, min(f[-1], 650))
    ax.set_xlabel("Tần số bao (Hz)", fontsize=9, color=STEEL)
    ax.set_ylabel("Biên độ (chuẩn hoá)", fontsize=9, color=STEEL)
    ax.set_title(f"Phổ bao, dải {dai[0]:.0f}–{dai[1]:.0f} Hz (dải có độ nhọn lớn nhất)", fontsize=10, color=INK, loc="left")
    _cfg_plot(ax)
    ax.grid(axis="both", color=LINE, lw=.5)
    if vach:
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def the_ket_luan(kq: dict, dap_an: int | None = None, canh_bao: list[str] | None = None, tieu_de: str = "") -> str:
    k = kq["lop"]
    p = kq["cuoi"][k]
    nguon = "CNN + P3" if kq["gop"] is not None else "chỉ CNN (thiếu thông số vòng bi nên không chạy P3)"
    s = (f'<div class="ket-luan" style="--mau:{MAU_LOP[k]}">'
         f'<div class="lop">{html.escape(SL.TEN_LOP[k])}</div>'
         f'<div class="phu">Độ tin {p * 100:.0f}% theo {nguon}. {html.escape(tieu_de)}</div>')
    if dap_an is not None:
        ok = dap_an == k
        s += (f'<div class="dap-an">Đáp án thật: {html.escape(SL.TEN_LOP[dap_an])}. '
              f'<span class="{"dung" if ok else "sai"}">{"Mô hình đoán đúng." if ok else "Mô hình đoán sai."}</span></div>')
    s += "</div>"
    for c in canh_bao or []:
        s += f'<div class="canh-bao">{html.escape(c)}</div>'
    return s


def truy_vet(goi: SL.GoiDemo, bb: str, kq: dict, snr_txt: str, nguon: str, them: str = "") -> str:
    vong = ", ".join(str(v + 1) for v in kq["vong"])
    sha = {r: goi.mf["cnn"][bb]["best_pt_sha256"][str(r)][:12] for r in kq["vong"]}
    lines = [f"- **Mô hình CNN:** {SL.TEN_MO_HINH[bb]} v8, nhóm `{goi.groups[bb]}`, vòng {vong}"
             + (" (trung bình xác suất 5 vòng)" if len(kq["vong"]) > 1 else ""),
             "- **SHA256 best.pt:** " + ", ".join(f"v{r + 1} `{h}`" for r, h in sha.items()),
             f"- **P3:** biến thể " + ", ".join(f"v{r + 1} {goi.mf['nguon']['p3_bien_the'][str(r)]}" for r in kq["vong"])
             + f"; mốc khoẻ: {kq['nen']}" if kq["gop"] is not None else "- **P3:** không chạy",
             f"- **Nhiễu:** {snr_txt}, nguồn {'Noise15 (giống lúc chấm, giao thức 2)' if nguon == 'noise15' else 'trắng'}, seed 42",
             f"- **Bản ghi:** 22 cửa sổ × 2048 mẫu, 12 kHz (khoảng 1,96 s), tốc độ quay {kq['rpm']:.0f} vòng/phút",
             f"- **Gói demo:** tạo lúc {goi.mf['tao_luc']}, khớp SHA256 {len(goi.mf['sha256'])} tệp"]
    return "\n".join(lines) + ("\n" + them if them else "")


def bang_tin_cay(bb: str) -> str:
    rows = "\n".join(f"| {SL.TEN_MO_HINH[k]}{' (đang chọn)' if k == bb else ''} | {a * 100:.1f}% | {h * 100:.1f}% |"
                     for k, (a, h) in DO_TIN_CAY.items())
    return ("Độ chính xác theo bản ghi khoảng 2 giây, từ sạch đến 0 dB, khi gộp CNN với P3.\n\n"
            "| Mô hình | Vòng bi chưa gặp (4 bộ dữ liệu) | Máy khác (HUST) |\n|---|---|---|\n" + rows +
            "\n\nChỉ dùng CNN: 72,0% trên vòng bi chưa gặp và 48,3% trên HUST. Khoảng tin cậy 95% của HUST là 60–85%. "
            "Ở −5 và −10 dB độ chính xác giảm rõ.")


def nhan_mau(goi: SL.GoiDemo) -> list[tuple[str, int]]:
    out = []
    for _, r in goi.mau.iterrows():
        f = Path(str(r["file"])).stem
        if r["nguon"] == "hust":
            ten = f"HUST (máy khác) – {SL.TEN_LOP[int(r['label_id'])]} – {r['group'].split(':')[-1]}, đoạn {int(r['j']) + 1}"
        else:
            ten = (f"Vòng {int(r['vong']) + 1} – {TEN_DS.get(r['dataset'], r['dataset'])} – {SL.TEN_LOP[int(r['label_id'])]}"
                   f" – {f}, đoạn {int(r['j']) + 1}")
        out.append((ten, int(r["rid"])))
    return out


def snr_cua(sach: bool, db: float):
    return "clean" if sach else int(db)


def snr_chu(snr) -> str:
    return "tín hiệu sạch" if snr == "clean" else f"SNR {int(snr)} dB"


def build(goi: SL.GoiDemo) -> gr.Blocks:
    ten_bb = [(SL.TEN_MO_HINH[b], b) for b in SL.BACKBONES if b in goi.groups]

    def chay_mau(bb, rid, sach, db, nguon, progress=gr.Progress()):
        if rid is None:
            raise gr.Error("Chọn một mẫu trong danh sách trước.")
        progress(0.1, desc="Đang tạo ảnh CWT và chạy mô hình")
        snr = snr_cua(sach, db)
        kq = SL.chan_doan_mau(goi, int(rid), bb, snr, nguon)
        row = goi.mau.iloc[int(rid)]
        cb = []
        if row["nguon"] == "hust":
            cb.append("HUST là máy khác hoàn toàn, mô hình chưa từng thấy. Mỗi mô hình dùng trung bình 5 vòng.")
        if nguon == "trang":
            cb.append("Nhiễu trắng không phải điều kiện đã chấm chính thức (Noise15), nên không có kết quả khoá để so.")
        tieu = f"Vòng bi này nằm trong phần kiểm tra của vòng {int(row['vong']) + 1}: mô hình vòng đó chưa từng thấy nó." \
            if row["nguon"] != "hust" else ""
        progress(0.8, desc="Đang vẽ hình")
        return (the_ket_luan(kq, int(row["label_id"]), cb, tieu), hinh_xac_suat(kq), SL.anh_cwt(kq["cua_so"][0]),
                hinh_pho_bao(kq), truy_vet(goi, bb, kq, snr_chu(snr), nguon), gr.update(visible=False))

    def doc_file(f):
        if f is None:
            return gr.update(choices=[], value=None), gr.update()
        try:
            x, fs, kenh = SL.doc_file_tin_hieu(f)
        except Exception as e:          # loi doc file -> bao ro, khong lam sap giao dien
            raise gr.Error(f"Không đọc được tệp: {e}")
        return gr.update(choices=kenh, value=kenh[0]), (gr.update(value=fs) if fs else gr.update())

    def chay_file(bb, f, kenh, fs, rpm, vb, n, d, D, goc, khoe, toi_da, sach, db, nguon, progress=gr.Progress()):
        if f is None:
            raise gr.Error("Tải lên một tệp tín hiệu trước.")
        if not fs or fs <= 0:
            raise gr.Error("Nhập tần số lấy mẫu (Hz) của tệp.")
        if not rpm or rpm <= 0:
            raise gr.Error("Nhập tốc độ quay (vòng/phút). Mô hình cần nó để tính tần số lỗi.")
        try:
            x, _, _ = SL.doc_file_tin_hieu(f, kenh)
            ten = Path(f).stem
            bg, uid = SL.thanh_ban_ghi(x, fs, ten, int(toi_da))
        except ValueError as e:
            raise gr.Error(str(e))
        key = VONG_BI.get(vb)
        orders = SL.orders_vong_bi(n=n, d=d, D=D, goc=goc) if key == "tu_nhap" else SL.orders_vong_bi(key)
        cb = []
        if key == "tu_nhap" and orders is None:
            cb.append("Thông số vòng bi chưa hợp lệ (cần số bi ≥ 3 và đường kính vòng chia lớn hơn đường kính bi), nên chỉ chạy CNN.")
        elif orders is None:
            cb.append("Không có thông số vòng bi nên chỉ chạy CNN, không có phần P3.")
        bk = None
        if orders is not None and khoe:
            parts = []
            for i, hf in enumerate(khoe):
                try:
                    xh, fh, _ = SL.doc_file_tin_hieu(hf)
                    parts.append(SL.thanh_ban_ghi(xh, fh or fs, f"khoe{i}", 50)[0])
                except ValueError as e:
                    cb.append(f"Bỏ qua tệp khoẻ {Path(hf).name}: {e}")
            bk = np.concatenate(parts) if parts else None
            if bk is not None and len(bk) < SL.MIN_NEN:
                cb.append(f"Dữ liệu khoẻ chỉ đủ {len(bk)} bản ghi (cần ít nhất {SL.MIN_NEN}, khoảng 10 giây), nên P3 dùng mốc gộp.")
        if orders is not None and (bk is None or len(bk) < SL.MIN_NEN):
            cb.append("P3 đang dùng mốc khoẻ gộp từ dữ liệu huấn luyện. Tải thêm tín hiệu khoẻ của chính máy này sẽ đáng tin hơn.")
        cb.append("Tệp tải lên không có nhãn, nên không tính được đúng hay sai. Mỗi mô hình dùng trung bình 5 vòng.")
        progress(0.1, desc=f"Đang chẩn đoán {len(bg)} bản ghi")
        snr = snr_cua(sach, db)
        kqs = SL.chan_doan_tai_len(goi, bg, uid, float(rpm), bb, snr, nguon, orders, bk)
        tb = np.mean([k["cuoi"] for k in kqs], 0)
        tong = dict(kqs[0], cuoi=tb, lop=int(np.argmax(tb)))
        import pandas as pd
        bang = pd.DataFrame({"Bản ghi": [f"{j + 1} ({j * 1.96:.0f}–{(j + 1) * 1.96:.0f} s)" for j in range(len(kqs))],
                             "Kết luận": [SL.TEN_LOP[k["lop"]] for k in kqs],
                             "Độ tin": [f"{k['cuoi'][k['lop']] * 100:.0f}%" for k in kqs]})
        tieu = f"Trung bình {len(kqs)} bản ghi của tệp {Path(f).name}; hình bên dưới là bản ghi đầu tiên."
        return (the_ket_luan(tong, None, cb, tieu), hinh_xac_suat(kqs[0]), SL.anh_cwt(kqs[0]["cua_so"][0]),
                hinh_pho_bao(kqs[0]), truy_vet(goi, bb, kqs[0], snr_chu(snr), nguon), gr.update(value=bang, visible=True))

    with gr.Blocks(title="Chẩn đoán lỗi vòng bi") as demo:
        with gr.Column(elem_id="tieu-de"):
            gr.HTML("<h1>Chẩn đoán lỗi vòng bi từ tín hiệu rung</h1>"
                    "<p>Ảnh CWT qua mạng CNN, gộp với nhánh vật lý P3 dựa trên phổ bao ở tần số lỗi. "
                    "Mỗi lần chẩn đoán dùng một bản ghi khoảng 2 giây.</p>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                bb = gr.Radio(ten_bb, value=ten_bb[0][1], label="Mô hình CNN")
                with gr.Group():
                    sach = gr.Checkbox(value=True, label="Tín hiệu sạch (không thêm nhiễu)")
                    db = gr.Slider(-10, 10, value=0, step=5, label="Mức nhiễu thêm vào (SNR, dB): càng thấp càng nhiễu",
                                   interactive=False)
                    nguon = gr.Radio([("Noise15 (giống lúc chấm)", "noise15"), ("Nhiễu trắng", "trang")], value="noise15",
                                     label="Nguồn nhiễu", interactive=False)
                with gr.Tabs():
                    with gr.Tab("Mẫu có sẵn"):
                        mau = gr.Dropdown(nhan_mau(goi), label="Bản ghi", value=None,
                                          info="Lấy từ phần kiểm tra, mô hình chưa từng thấy vòng bi này.")
                        nut_mau = gr.Button("Chẩn đoán mẫu", variant="primary")
                    with gr.Tab("Tải tệp lên"):
                        tep = gr.File(label="Tệp tín hiệu (.npz .npy .mat .csv .txt .wav, tối đa 50 MB)",
                                      file_types=[".npz", ".npy", ".mat", ".csv", ".txt", ".wav"], type="filepath")
                        kenh = gr.Dropdown([], label="Kênh / biến tín hiệu")
                        with gr.Row():
                            fs = gr.Number(label="Tần số lấy mẫu (Hz)", value=None, minimum=1)
                            rpm = gr.Number(label="Tốc độ quay (vòng/phút)", value=None, minimum=1)
                        vb = gr.Dropdown(list(VONG_BI), value="Không rõ (chỉ dùng CNN)", label="Loại vòng bi (để tính tần số lỗi)")
                        with gr.Row(visible=False) as hang_tu_nhap:
                            n_bi = gr.Number(label="Số bi", value=None, precision=0)
                            d_bi = gr.Number(label="Đường kính bi", value=None)
                            D_bi = gr.Number(label="Đường kính vòng chia", value=None)
                            goc = gr.Number(label="Góc tiếp xúc (độ)", value=0)
                        khoe = gr.File(label="Tín hiệu khoẻ của cùng máy (không bắt buộc, nên có ít nhất 10 giây)",
                                       file_count="multiple", type="filepath",
                                       file_types=[".npz", ".npy", ".mat", ".csv", ".txt", ".wav"])
                        toi_da = gr.Slider(1, 10, value=5, step=1, label="Số bản ghi tối đa cần chẩn đoán (mỗi bản ghi 1,96 s)")
                        nut_tep = gr.Button("Chẩn đoán tệp", variant="primary")
                with gr.Accordion("Mô hình đáng tin đến đâu", open=False, elem_classes="tin-cay"):
                    tin_cay = gr.Markdown(bang_tin_cay(ten_bb[0][1]))
            with gr.Column(scale=7, min_width=420):
                ket_luan = gr.HTML('<div class="trong">Chọn một mẫu có sẵn hoặc tải tệp lên, rồi bấm Chẩn đoán. '
                                   'Kết luận sẽ hiện ở đây.</div>')
                bang = gr.Dataframe(visible=False, label="Từng bản ghi của tệp", interactive=False)
                xs = gr.Plot(label="Xác suất 4 lớp", show_label=False)
                with gr.Row():
                    cwt = gr.Image(label="Ảnh CWT mà CNN nhìn thấy (cửa sổ đầu)", height=260, show_label=True, interactive=False)
                    pho = gr.Plot(label="Phổ bao và tần số lỗi lý thuyết (P3 dựa vào đây)", show_label=False)
                with gr.Accordion("Nguồn gốc kết quả", open=False):
                    nguon_kq = gr.Markdown("Chưa có kết quả.")
        ra = [ket_luan, xs, cwt, pho, nguon_kq, bang]
        sach.change(lambda s: (gr.update(interactive=not s), gr.update(interactive=not s)), sach, [db, nguon])
        bb.change(bang_tin_cay, bb, tin_cay)
        vb.change(lambda v: gr.update(visible=VONG_BI.get(v) == "tu_nhap"), vb, hang_tu_nhap)
        tep.change(doc_file, tep, [kenh, fs])
        nut_mau.click(chay_mau, [bb, mau, sach, db, nguon], ra)
        nut_tep.click(chay_file, [bb, tep, kenh, fs, rpm, vb, n_bi, d_bi, D_bi, goc, khoe, toi_da, sach, db, nguon], ra)
    return demo


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goi", default=str(HERE / "demo_models"))
    ap.add_argument("--thiet-bi", default="cpu", help="cpu (mac dinh) | auto (cuda -> mps -> cpu)")
    ap.add_argument("--cong", type=int, default=7860)
    a = ap.parse_args(argv)
    print("Dang kiem tra goi mo hinh (SHA256)...", flush=True)
    goi = SL.GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    print(f"Goi demo OK: {len(goi.mau)} mau, thiet bi {goi.dev}. Mo trinh duyet tai http://127.0.0.1:{a.cong}", flush=True)
    demo = build(goi)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=a.cong, share=False, inbrowser=True, show_error=True,
                max_file_size="50mb", theme=chu_de(), css=CSS)


if __name__ == "__main__":
    main()
