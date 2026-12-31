"""Bo cuc giao dien: header, thanh ben dieu khien, luoi the ket qua; noi su kien voi xu_ly.py.

Luong bam "Chẩn đoán": JS them lop body.dang-chay (skeleton tren moi the, khoa nut) -> chay mo hinh ->
JS go lop, them body.co-kq (cac the hien ra, 22 o cua so lan luot hien). Loi dau vao -> the loi do + thong bao goc.
"""
from __future__ import annotations

import random

import gradio as gr

import suy_luan as SL
from giao_dien import bieu_do as BD
from giao_dien import chu_de as CD
from giao_dien import the_html as H
from giao_dien import xu_ly as X

DUOI_TEP = [".npz", ".npy", ".mat", ".csv", ".txt", ".wav"]


def _muc(so: int, ten: str):
    return gr.HTML(f'<div class="muc-tieu"><b>{so}</b>{ten}</div>')


def _tieu_the(ten: str, phu: str = ""):
    return gr.HTML(f'<div class="tieu-the"><h3>{ten}</h3>' + (f"<p>{phu}</p>" if phu else "") + "</div>")


def _cong(gian: X.Gian) -> list[tuple[str, str]]:
    return [*gian.TT.cac_cong(), ("Giả lập (không cần ESP32)", gian.TT.GIA_LAP)]


def _o_ket_noi(gian: X.Gian) -> tuple:
    cong = gr.Dropdown(_cong(gian), value=_cong(gian)[0][1], label="Cổng USB của ESP32")
    with gr.Row():
        nut_noi = gr.Button("Kết nối", size="sm", min_width=90)
        nut_ngat = gr.Button("Ngắt", size="sm", min_width=70)
        nut_cong = gr.Button("Tìm lại cổng", size="sm", min_width=100)
    return cong, nut_noi, nut_ngat, nut_cong


def _o_luu() -> tuple:
    """Nhan chi ghi kem ban thu; chan doan tu phan loai, khong can chon."""
    with gr.Row():
        tt_nhan = gr.Dropdown([("Không rõ", ""), *zip(H.TEN_NGAN, SL.CLASSES)], value="", label="Nhãn bản thu (nếu biết)", min_width=120)
        tt_ma = gr.Textbox("b01", label="Mã vòng bi", min_width=90)
    tu_ghi = gr.Checkbox(False, label="Tự ghi và lưu cả lượt chạy")
    nut_luu = gr.Button("Lưu 10 giây gần nhất", size="sm")
    return tt_nhan, tt_ma, tu_ghi, nut_luu


def _noi_truc_tiep(gian: X.Gian, cong, nut_noi, nut_ngat, nut_cong, tt_nhan, tt_ma, tu_ghi, nut_luu, gian_goc) -> None:
    """Su kien ket noi / ngat / ghi / luu, dung chung cho demo day du va ban chi xem song."""
    def tim_cong():
        ds = _cong(gian)
        return gr.update(choices=ds, value=ds[0][1])

    nut_cong.click(tim_cong, None, cong, show_progress="hidden")

    def noi(c):
        try:
            X.ket_noi_gian(gian, c)
        except X.LoiDauVao as ex:
            gr.Warning(f"{ex} {ex.cach_sua}", title="Chưa kết nối được")

    nut_noi.click(noi, cong, None, show_progress="hidden", concurrency_id="cong")
    nut_ngat.click(gian.tt.ngat, None, None, show_progress="hidden")

    def dat_ghi(bat, t, n, m):
        gian.luu_o = {"thu_muc": str(t or "").strip(), "nhan": n, "ma": m}
        gian.tt.nhan.tu_ghi = bool(bat)
        if not bat:
            gian.tt.nhan.dung_ghi()

    for o in (tu_ghi, gian_goc, tt_nhan, tt_ma):
        o.change(dat_ghi, [tu_ghi, gian_goc, tt_nhan, tt_ma], None, show_progress="hidden")

    def luu_10s(t, n, m):
        try:
            gr.Info(f"Đã lưu {X.luu_doan(gian, t, n, m).name}", title="Bản thu")
        except X.LoiDauVao as ex:
            gr.Warning(f"{ex} {ex.cach_sua}", title="Chưa lưu được")

    nut_luu.click(luu_10s, [gian_goc, tt_nhan, tt_ma], None, show_progress="hidden")


def build_song(gian: X.Gian) -> gr.Blocks:
    """Khi may chua co demo_models: chi xem song truc tiep va luu ban thu, khong chan doan."""
    with gr.Blocks(title="Giàn 608 trực tiếp") as demo:
        with gr.Sidebar(width=372, open=True, elem_classes="sidebar"):
            _muc(1, "Kết nối giàn")
            cong, nut_noi, nut_ngat, nut_cong = _o_ket_noi(gian)
            _muc(2, "Lưu bản thu")
            tt_nhan, tt_ma, tu_ghi, nut_luu = _o_luu()
            gian_goc = gr.Textbox(gian.thu_muc, label="Thư mục bản thu", placeholder="~/Documents/GianThu608/du_lieu_web")
        with gr.Row(elem_id="hang-dau", elem_classes="kinh"):
            gr.HTML(H.header(None))
            nut_che_do = gr.Button("Sáng / tối", size="sm", elem_id="nut-che-do", scale=0)
        with gr.Column(elem_classes=["the"]):
            _tieu_the("Giàn 608 trực tiếp")
            gr.HTML(H.truc_tiep())
        gr.HTML(H.the_trong_nho("Máy này chưa có gói mô hình demo_models nên chưa chẩn đoán được. "
                                "Bản thu lưu ở đây chẩn đoán lại được khi có mô hình."))
        _noi_truc_tiep(gian, cong, nut_noi, nut_ngat, nut_cong, tt_nhan, tt_ma, tu_ghi, nut_luu, gian_goc)
        nut_che_do.click(None, None, None, js=CD.JS_DOI_CHE_DO)
    return demo


def build(goi: SL.GoiDemo, chi_tiet: bool = False, gian: X.Gian | None = None) -> gr.Blocks:
    """chi_tiet=True (app.py --chi-tiet): hien them bang do chinh xac va phan truy vet o cuoi trang."""
    gian = gian or X.Gian(goi)
    ten_bb = [(SL.TEN_MO_HINH[b], b) for b in SL.BACKBONES if b in goi.groups]
    mac_dinh_bb = ten_bb[0][1]

    with gr.Blocks(title="Chẩn đoán lỗi vòng bi") as demo:
        xem = gr.State(None)
        tab = gr.State("mau")

        # ------------------------------------------------------------ thanh ben
        with gr.Sidebar(width=372, open=True, elem_classes="sidebar"):
            _muc(1, "Dữ liệu đầu vào")
            with gr.Tabs():
                with gr.Tab("Mẫu có sẵn", id="mau") as tab_mau:
                    with gr.Row():
                        loc_nguon = gr.Dropdown(list(X.NGUON_LOC), value="Tất cả", label="Bộ dữ liệu", min_width=120)
                        loc_lop = gr.Dropdown(["Tất cả", *H.TEN_NGAN], value="Tất cả", label="Lớp", min_width=110)
                    ds0 = X.loc_mau(goi)
                    mau = gr.Dropdown(ds0, value=ds0[0][1] if ds0 else None, label="Bản ghi (≈2 s)", elem_id="o-mau")
                    ghi_608 = gr.HTML(H.the_trong_nho("Bản thu của giàn nằm ở tab Giàn 608."), visible=False)
                    nut_nn = gr.Button("Mẫu ngẫu nhiên", size="sm", elem_id="nut-ngau-nhien")
                with gr.Tab("Tải tệp lên", id="tep") as tab_tep:
                    tep = gr.File(label="Tệp tín hiệu rung (.npz .npy .mat .csv .txt .wav, ≤ 50 MB)",
                                  file_types=DUOI_TEP, type="filepath", height=110, elem_id="o-tep")
                    kenh = gr.Dropdown([], label="Kênh / biến tín hiệu")
                    with gr.Row():
                        fs = gr.Number(label="Tần số lấy mẫu (Hz)", value=None, min_width=100, elem_id="o-fs")
                        rpm = gr.Number(label="Tốc độ quay (vòng/phút)", value=None, min_width=100, elem_id="o-rpm")
                    vb = gr.Dropdown(list(X.VONG_BI), value="Không rõ (chỉ dùng CNN)", label="Loại vòng bi")
                    with gr.Row(visible=False) as hang_tu_nhap:
                        n_bi = gr.Number(label="Số bi", value=None, precision=0, min_width=70)
                        d_bi = gr.Number(label="Đ.kính bi", value=None, min_width=70)
                        D_bi = gr.Number(label="Đ.kính vòng chia", value=None, min_width=70)
                        goc = gr.Number(label="Góc tiếp xúc (°)", value=0, min_width=70)
                    khoe = gr.File(label="Tín hiệu khoẻ của cùng máy (không bắt buộc, ≥ 10 s)", file_count="multiple",
                                   type="filepath", file_types=DUOI_TEP, height=90)
                    toi_da = gr.Slider(1, 10, value=5, step=1, label="Số bản ghi tối đa (mỗi bản ghi 1,96 s)")

                with gr.Tab("Giàn 608", id="gian") as tab_gian:
                    gian_nguon = gr.Radio([("Trực tiếp", "truc_tiep"), ("Bản thu đã lưu", "ban_thu")], value="truc_tiep",
                                          label="Nguồn", show_label=False)
                    with gr.Column() as o_tt:
                        cong, nut_noi, nut_ngat, nut_cong = _o_ket_noi(gian)
                        tu_cd = gr.Checkbox(False, label="Tự chẩn đoán liên tục")
                        tt_nhan, tt_ma, tu_ghi, nut_luu = _o_luu()
                    with gr.Column(visible=False) as o_bt:
                        ds_g = gian.danh_sach()
                        gian_bt = gr.Dropdown(ds_g, value=ds_g[0][1] if ds_g else None, label="Bản thu (mới nhất ở trên)")
                        nut_moi = gr.Button("Làm mới", size="sm")
                    gian_goc = gr.Textbox(gian.thu_muc, label="Thư mục bản thu", placeholder="~/Documents/GianThu608/du_lieu_web")
                    gian_kieu = gr.Radio([(t, k) for k, t in X.KIEU_GIAN.items()], value="goc", label="Mô hình thích nghi với giàn",
                                         info="AdaBN và Fine-tune có sau khi chạy src/gian_608/thich_nghi.py.")
                    gian_td = gr.Slider(1, 10, value=5, step=1, label="Số bản ghi tối đa (mỗi bản ghi 1,96 s)")

            _muc(2, "Mô hình CNN")
            bb = gr.Radio(ten_bb, value=mac_dinh_bb, label="Mô hình", show_label=False)

            _muc(3, "Nhiễu môi trường")
            sach = gr.Checkbox(value=True, label="Tín hiệu sạch")
            db = gr.Slider(-10, 10, value=0, step=5, label="SNR (dB)", interactive=False)
            nguon = gr.Radio([("Noise15", "noise15"), ("Nhiễu trắng", "trang")], value="noise15",
                             label="Nguồn nhiễu", interactive=False)

            giam_p3 = gr.Checkbox(value=goi.bo_do is not None, interactive=goi.bo_do is not None,
                                  label="Giảm phiếu P3 khi nhiễu rất nặng")

            _muc(4, "Grad-CAM")
            dung_cam = gr.Checkbox(value=True, label="Hiện Grad-CAM")

            nut = gr.Button("Chẩn đoán", variant="primary", elem_id="nut-chan-doan")

        # ------------------------------------------------------------ vung chinh
        with gr.Row(elem_id="hang-dau", elem_classes="kinh"):
            gr.HTML(H.header(goi))
            nut_che_do = gr.Button("Sáng / tối", size="sm", elem_id="nut-che-do", scale=0)

        with gr.Column(elem_classes=["the", "the-kq"]):
            tong_quan = gr.HTML(H.trong())

        with gr.Column(visible=False, elem_classes=["the"]) as the_tt:
            _tieu_the("Giàn 608 trực tiếp")
            gr.HTML(H.truc_tiep())
        hen_gio = gr.Timer(4.0, active=False)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320, elem_classes=["the", "the-kq"]):
                _tieu_the("Xác suất 4 lớp")
                xac_suat = gr.HTML(H.the_trong_nho("Chưa có kết quả."))
            with gr.Column(scale=7, min_width=320, elem_classes=["the", "the-kq"]):
                _tieu_the("Kết quả theo cửa sổ trượt")
                dai = gr.HTML(H.the_trong_nho("Chưa có kết quả."))
                bang = gr.Dataframe(headers=["Bản ghi", "Thời gian (s)", "Kết luận", "Độ tin"], visible=False,
                                    interactive=False, label="Từng bản ghi của tệp")

        with gr.Column(elem_classes=["the", "the-kq"]):
            _tieu_the("Tín hiệu rung theo thời gian")
            song = gr.Plot(BD.trong(cao=260), show_label=False)
            cua_so = gr.Slider(1, SL.REC, value=1, step=1, label="Cửa sổ đang xem",
                               interactive=False)

        with gr.Row(equal_height=False):
            with gr.Column(min_width=300, elem_classes=["the", "the-kq"]):
                _tieu_the("Ảnh CWT (scalogram)", "Morlet, 128 thang, 50–5400 Hz")
                cwt = gr.Plot(BD.trong(cao=330), show_label=False)
            with gr.Column(min_width=300, elem_classes=["the", "the-kq"]):
                _tieu_the("Grad-CAM", "Nhánh ảnh CWT")
                cam = gr.Plot(BD.trong(cao=330), show_label=False)
                chu_cam = gr.HTML("")

        with gr.Column(elem_classes=["the", "the-kq"]):
            _tieu_the("Phổ bao (envelope spectrum)", "Nét liền: tần số lỗi · nét chấm: hài 2 và 3")
            pho = gr.Plot(BD.trong(cao=300), show_label=False)

        with gr.Row(visible=chi_tiet):
            with gr.Accordion("Hệ này đúng đến đâu", open=False):
                tin_cay = gr.Markdown(H.bang_tin_cay(mac_dinh_bb))
            with gr.Accordion("Nguồn gốc kết quả (truy vết)", open=False):
                truy_vet = gr.Markdown("Chưa có kết quả.")

        # ------------------------------------------------------------ su kien
        ra = [tong_quan, xac_suat, dai, song, cwt, cam, chu_cam, pho, truy_vet, bang, cua_so, xem]

        def _ket_qua(r: dict, x: dict):
            b = r.get("bang")
            return (r["tong_quan"], r["xac_suat"], r["dai"], r["song"], r["cwt"], r["cam"],
                    f'<p class="ghi-chu">{H.e(r["chu_cam"])}</p>', r["pho"], r["truy_vet"],
                    gr.update(value=b, visible=True) if b else gr.update(value=None, visible=False),
                    gr.update(value=r["cua_so"], interactive=True), x)

        def _loi(ex: X.LoiDauVao):
            gr.Warning(str(ex))
            o = H.the_trong_nho("Chưa có kết quả.")
            return (H.loi(str(ex), ex.cach_sua), o, o, BD.trong(cao=260), BD.trong(cao=330), BD.trong(cao=330),
                    "", BD.trong(cao=300), "Chưa có kết quả.", gr.update(visible=False),
                    gr.update(interactive=False), None)

        def chay(tab_dang, bb_, rid, f, kenh_, fs_, rpm_, vb_, n_, d_, D_, goc_, khoe_, toi_da_, sach_, db_, nguon_,
                 cam_, giam_, g_bt, g_kieu, g_td, g_nguon, t_nhan, t_ma, progress=gr.Progress()):
            progress(0.05, desc="Đang tạo ảnh CWT và chạy mô hình")
            try:
                if tab_dang == "tep":
                    r, x = X.chay_tep(goi, bb_, f, kenh_, fs_, rpm_, vb_, n_, d_, D_, goc_, khoe_, toi_da_, sach_, db_,
                                      nguon_, cam_, giam_)
                elif tab_dang == "gian" and g_nguon == "truc_tiep":
                    r, x = X.chay_truc_tiep(gian, bb_, t_nhan, t_ma, g_kieu, g_td, sach_, db_, nguon_, cam_, giam_)
                elif tab_dang == "gian":
                    r, x = X.chay_gian(gian, bb_, g_bt, g_kieu, g_td, sach_, db_, nguon_, cam_, giam_)
                else:
                    r, x = X.chay_mau(goi, bb_, rid, sach_, db_, nguon_, cam_, giam_)
            except X.LoiDauVao as ex:
                return _loi(ex)
            return _ket_qua(r, x)

        vao = [tab, bb, mau, tep, kenh, fs, rpm, vb, n_bi, d_bi, D_bi, goc, khoe, toi_da, sach, db, nguon, dung_cam, giam_p3,
               gian_bt, gian_kieu, gian_td, gian_nguon, tt_nhan, tt_ma]
        (nut.click(None, None, None, js=CD.JS_BAT_DAU)
            .then(chay, vao, ra, show_progress="hidden", concurrency_limit=1, concurrency_id="mo_hinh")
            .then(None, None, None, js=CD.JS_KET_THUC))

        def doi_cua_so(j, x, c):
            if not x:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            v = X.ve_cua_so(X.goi_cua(goi, gian, x), x, int(j) - 1, c)
            return v["song"], v["cwt"], v["cam"], f'<p class="ghi-chu">{H.e(v["chu_cam"])}</p>', v["dai"]

        cua_so.release(doi_cua_so, [cua_so, xem, dung_cam], [song, cwt, cam, chu_cam, dai], show_progress="minimal")
        dung_cam.change(doi_cua_so, [cua_so, xem, dung_cam], [song, cwt, cam, chu_cam, dai], show_progress="minimal")

        # ---- gian 608 truc tiep
        def doi_tab(ten, g_nguon, tu):
            live = ten == "gian" and g_nguon == "truc_tiep"
            return ten, gr.update(visible=live), gr.Timer(active=live and tu)

        for t, ten in ((tab_mau, "mau"), (tab_tep, "tep"), (tab_gian, "gian")):
            t.select(lambda g, tu, ten=ten: doi_tab(ten, g, tu), [gian_nguon, tu_cd], [tab, the_tt, hen_gio], show_progress="hidden")

        def doi_nguon(g, tu):
            live = g == "truc_tiep"
            ds = [] if live else gian.danh_sach()
            return (gr.update(visible=live), gr.update(visible=not live), gr.update(visible=live), gr.Timer(active=live and tu),
                    gr.update() if live else gr.update(choices=ds, value=ds[0][1] if ds else None))

        gian_nguon.change(doi_nguon, [gian_nguon, tu_cd], [o_tt, o_bt, the_tt, hen_gio, gian_bt], show_progress="hidden")
        tu_cd.change(lambda t: gr.Timer(active=t), tu_cd, hen_gio, show_progress="hidden")

        _noi_truc_tiep(gian, cong, nut_noi, nut_ngat, nut_cong, tt_nhan, tt_ma, tu_ghi, nut_luu, gian_goc)

        def tu_chay(bb_, n_, m_, kieu_, sach_, db_, nguon_, cam_, giam_):
            """Moi 4 giay chan doan 1 ban ghi moi nhat; chua du dieu kien thi giu nguyen ket qua cu."""
            try:
                return _ket_qua(*X.chay_truc_tiep(gian, bb_, n_, m_, kieu_, 1, sach_, db_, nguon_, cam_, giam_))
            except X.LoiDauVao:
                return tuple(gr.skip() for _ in ra)

        hen_gio.tick(tu_chay, [bb, tt_nhan, tt_ma, gian_kieu, sach, db, nguon, dung_cam, giam_p3], ra, show_progress="hidden",
                     concurrency_limit=1, concurrency_id="mo_hinh", trigger_mode="once")

        def lam_moi(t):
            ds = gian.danh_sach(t)
            if not ds:
                gr.Info("Không thấy bản thu nào (piezo.wav) trong thư mục này.")
            return gr.update(choices=ds, value=ds[0][1] if ds else None)

        nut_moi.click(lam_moi, gian_goc, gian_bt, show_progress="hidden")
        gian_goc.submit(lam_moi, gian_goc, gian_bt, show_progress="hidden")
        sach.change(lambda s: (gr.update(interactive=not s), gr.update(interactive=not s)), sach, [db, nguon])
        bb.change(H.bang_tin_cay, bb, tin_cay)
        vb.change(lambda v: gr.update(visible=X.VONG_BI.get(v) == "tu_nhap"), vb, hang_tu_nhap)

        def loc(ng, lp):
            ds = X.loc_mau(goi, ng, lp)
            return gr.update(choices=ds, value=ds[0][1] if ds else None), gr.update(visible=X.NGUON_LOC.get(ng) == "gian_608")

        loc_nguon.change(loc, [loc_nguon, loc_lop], [mau, ghi_608])
        loc_lop.change(loc, [loc_nguon, loc_lop], [mau, ghi_608])

        def ngau_nhien(ng, lp):
            ds = X.loc_mau(goi, ng, lp)
            if not ds:
                gr.Info("Bộ lọc hiện không có mẫu nào.")
                return gr.update()
            return gr.update(value=random.choice(ds)[1])

        nut_nn.click(ngau_nhien, [loc_nguon, loc_lop], mau, show_progress="hidden")

        def doc_tep(f):
            try:
                k, f_s = X.doc_kenh(f)
            except X.LoiDauVao as ex:
                gr.Warning(str(ex))
                return gr.update(choices=[], value=None), gr.update()
            return gr.update(choices=k, value=k[0] if k else None), (gr.update(value=f_s) if f_s else gr.update())

        tep.change(doc_tep, tep, [kenh, fs])
        nut_che_do.click(None, None, None, js=CD.JS_DOI_CHE_DO)
    return demo


def _duong_gian(gian: X.Gian) -> list:
    """Hai dia chi chi doc cho man hinh realtime: /gian/song (JSON) va /gian/cwt.png."""
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    def song(_):
        return JSONResponse(gian.song(), headers={"Cache-Control": "no-store"})

    def cwt(_):
        b = gian.cwt_png()
        return Response(b, media_type="image/png", headers={"Cache-Control": "no-store"}) if b else Response(status_code=204)

    return [Route("/gian/song", song), Route("/gian/cwt.png", cwt)]


def mo(demo: gr.Blocks, cong: int, mo_trinh_duyet: bool = True, gian: X.Gian | None = None, chan: bool = True, **kw):
    demo.queue(default_concurrency_limit=1)
    kq = demo.launch(server_name="127.0.0.1", server_port=cong, share=False, inbrowser=mo_trinh_duyet, show_error=True,
                     max_file_size="50mb", theme=CD.chu_de(), css=CD.CSS, js=CD.JS_KHOI_DONG, footer_links=[],
                     prevent_thread_lock=True, **kw)
    if gian is not None:
        demo.app.router.routes[:0] = _duong_gian(gian)          # dat truoc cac duong dan tong quat cua Gradio
    if chan:
        demo.block_thread()
    return kq
