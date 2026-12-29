"""Ham xu ly su kien cua giao dien (khong phu thuoc Gradio de selftest goi truc tiep).

Moi ham chan doan tra ve mot dict `ra` (gia tri cho tung o hien thi) va `xem` (trang thai de doi cua so dang xem ma
khong chan doan lai). Loi do nguoi dung (thieu fs/rpm, tep sai, tep qua ngan) -> LoiDauVao: giao dien hien the loi do.
Quyet dinh van do suy_luan.py dua ra (quy tac da khoa); Grad-CAM va bo phieu da so chi de giai thich.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

import suy_luan as SL
from giao_dien import bieu_do as BD
from giao_dien import the_html as H

VONG_BI = {"Không rõ (chỉ dùng CNN)": None, "Tự nhập thông số": "tu_nhap",
           "6205 (CWRU, đầu dẫn động)": "cwru_6205", "MFPT (NICE)": "mfpt", "6203 (Paderborn)": "pu_6203",
           "6203 (Ottawa)": "ottawa_6203", "6204 (HUST)": "hust_6204", "6205 (HUST)": "hust_6205",
           "6206 (HUST)": "hust_6206", "6207 (HUST)": "hust_6207", "6208 (HUST)": "hust_6208",
           "608 (giàn thử ESP32)": "gian_608"}
NGUON_LOC = {"Tất cả": None, "CWRU": "cwru", "MFPT": "mfpt", "Paderborn": "pu", "Ottawa": "ottawa",
             "HUST (máy khác)": "hust", "Giàn vật lý 608": "gian_608"}
KIEU_GIAN = {"goc": "Gốc (v8)", "adabn": "AdaBN", "finetune": "Fine-tune"}
THIET_BI = {"cpu": "CPU", "cuda": "GPU CUDA", "mps": "GPU Apple"}


class LoiDauVao(ValueError):
    def __init__(self, thong_bao: str, cach_sua: str = ""):
        super().__init__(thong_bao)
        self.cach_sua = cach_sua


# ---------------------------------------------------------------- danh sach mau
def nhan_mau(goi: SL.GoiDemo, r) -> str:
    f = Path(str(r["file"])).stem
    lop = H.TEN_NGAN[int(r["label_id"])]
    if r["nguon"] == "hust":
        return f"HUST · {lop} · {str(r['group']).split(':')[-1]}, đoạn {int(r['j']) + 1}"
    return f"{H.TEN_DS.get(r['dataset'], r['dataset'])} · {lop} · {f}, đoạn {int(r['j']) + 1} (vòng {int(r['vong']) + 1})"


def loc_mau(goi: SL.GoiDemo, nguon: str = "Tất cả", lop: str = "Tất cả") -> list[tuple[str, int]]:
    """Danh sach (nhan, rid) theo bo loc bo du lieu / lop. 'Giàn vật lý 608' hien chua co mau -> rong."""
    m = goi.mau
    k = NGUON_LOC.get(nguon)
    if k == "gian_608":
        return []
    if k == "hust":
        m = m[m.nguon == "hust"]
    elif k:
        m = m[(m.nguon != "hust") & (m.dataset == k)]
    if lop in H.TEN_NGAN:
        m = m[m.label_id == H.TEN_NGAN.index(lop)]
    return [(nhan_mau(goi, r), int(r["rid"])) for _, r in m.iterrows()]


# ---------------------------------------------------------------- tien ich
def snr_cua(sach: bool, db) -> object:
    return "clean" if sach else int(db)


def snr_chu(snr) -> str:
    return "tín hiệu sạch" if snr == "clean" else f"SNR {int(snr)} dB"


def cua_so_mac_dinh(kq: dict) -> int:
    """Cua so CNN tin nhat cho lop ket luan (de Grad-CAM noi ve dung lop do)."""
    return int(np.asarray(kq["p_cua_so"])[:, int(kq["lop"])].argmax())


def ve_cua_so(goi: SL.GoiDemo, xem: dict, j: int, dung_cam: bool = True) -> dict:
    """Ve lai phan phu thuoc cua so j: dang song, anh CWT, Grad-CAM, dai cua so. Khong chan doan lai."""
    j = int(np.clip(int(j), 0, SL.REC - 1))
    kq = xem["kq"]
    img = SL.anh_cwt(kq["cua_so"][j])
    if dung_cam:
        from giai_thich import grad_cam, vung_tap_trung
        cam = grad_cam(goi, xem["bb"], kq["vong"], kq["cua_so"][j], kq["rpm"], int(kq["lop"]))
        hinh_cam = BD.anh_grad_cam(img, cam)
        if cam.max() <= 0:
            chu_cam = f"Cửa sổ {j + 1}, lớp {H.TEN_NGAN[int(kq['lop'])]}: Grad-CAM bằng 0."
        else:
            v = vung_tap_trung(cam)
            chu_cam = (f"Cửa sổ {j + 1}, lớp {H.TEN_NGAN[int(kq['lop'])]}: dải khoảng "
                       f"{v['tan_thap']:.0f}–{v['tan_cao']:.0f} Hz, quanh {v['thoi_gian_dinh_ms']:.0f} ms.")
    else:
        hinh_cam = BD.trong("Grad-CAM đang tắt (bật ở thanh bên)", 330)
        chu_cam = "Bật Grad-CAM ở thanh bên để xem."
    nhieu = None if xem["snr"] == "clean" else kq["cua_so"]
    return {"song": BD.dang_song(xem["tho"], nhieu, j), "cwt": BD.anh_cwt(img), "cam": hinh_cam,
            "chu_cam": chu_cam, "dai": H.dai_cua_so(kq, j, xem.get("ban_ghi"))}


def _ra(goi, bb, kq, xem, *, dap_an, canh_bao, phu_de, giay, snr, nguon, them_truy_vet="", dung_cam=True) -> dict:
    j = cua_so_mac_dinh(kq)
    v = ve_cua_so(goi, xem, j, dung_cam)
    ra = {"tong_quan": H.tong_quan(kq, dap_an=dap_an, canh_bao=canh_bao, phu_de=phu_de, giay=giay,
                                   thiet_bi=THIET_BI.get(goi.dev.type, goi.dev.type), bb=bb),
          "xac_suat": H.xac_suat(kq), "pho": BD.pho_bao(kq),
          "truy_vet": H.truy_vet(goi, bb, kq, snr_chu(snr), nguon, them_truy_vet), "cua_so": j + 1}
    ra.update(v)
    return ra


# ---------------------------------------------------------------- chan doan
def chay_mau(goi: SL.GoiDemo, bb: str, rid, sach: bool, db, nguon: str, dung_cam: bool = True,
             giam_p3: bool = True) -> tuple[dict, dict]:
    if rid is None or rid == "":
        raise LoiDauVao("Chưa chọn mẫu nào.", "Chọn một bản ghi trong danh sách, hoặc bấm “Mẫu ngẫu nhiên”.")
    t0 = time.perf_counter()
    rid = int(rid)
    snr = snr_cua(sach, db)
    kq = SL.chan_doan_mau(goi, rid, bb, snr, nguon, giam_p3=giam_p3)
    row = goi.mau.iloc[rid]
    hust = row["nguon"] == "hust"
    cb = []
    if nguon == "trang" and snr != "clean":
        cb.append("Nhiễu trắng không phải điều kiện đánh giá chính thức.")
    phu = "Mẫu từ máy khác (HUST), không dùng để huấn luyện." if hust else "Vòng bi không có trong phần huấn luyện."
    xem = {"kq": kq, "tho": goi.cua_so(rid)[0], "snr": snr, "bb": bb, "ban_ghi": None}
    giay = time.perf_counter() - t0
    return _ra(goi, bb, kq, xem, dap_an=int(row["label_id"]), canh_bao=cb, phu_de=phu, giay=giay, snr=snr,
               nguon=nguon, dung_cam=dung_cam), xem


def doc_kenh(f) -> tuple[list[str], float | None]:
    if f is None:
        return [], None
    try:
        _, fs, kenh = SL.doc_file_tin_hieu(f)
    except Exception as ex:                  # tep hong / dinh dang la -> bao ro
        raise LoiDauVao(f"Không đọc được tệp: {ex}", "Dùng tệp .npz .npy .mat .csv .txt hoặc .wav chứa tín hiệu 1D dài hơn 2048 mẫu.")
    return kenh, fs


def chay_tep(goi: SL.GoiDemo, bb: str, f, kenh, fs, rpm, vb: str, n, d, D, goc, khoe, toi_da, sach: bool, db,
             nguon: str, dung_cam: bool = True, giam_p3: bool = True) -> tuple[dict, dict]:
    if f is None:
        raise LoiDauVao("Chưa có tệp tín hiệu.", "Kéo thả hoặc chọn một tệp ở mục Tải tệp lên.")
    if not fs or fs <= 0:
        raise LoiDauVao("Thiếu tần số lấy mẫu.", "Nhập tần số lấy mẫu của tệp (Hz), ví dụ 12000 hoặc 25600.")
    if not rpm or rpm <= 0:
        raise LoiDauVao("Thiếu tốc độ quay.", "Nhập tốc độ quay của trục (vòng/phút). Mô hình cần nó để tính tần số lỗi.")
    t0 = time.perf_counter()
    try:
        x, _, _ = SL.doc_file_tin_hieu(f, kenh)
        bg, uid = SL.thanh_ban_ghi(x, float(fs), Path(f).stem, int(toi_da))
    except ValueError as ex:
        raise LoiDauVao(f"Tệp chưa dùng được: {ex}", "Cần ít nhất khoảng 2 giây tín hiệu (22 cửa sổ sau khi đưa về 12 kHz).")
    key = VONG_BI.get(vb)
    orders = SL.orders_vong_bi(n=n, d=d, D=D, goc=goc) if key == "tu_nhap" else SL.orders_vong_bi(key)
    cb = []
    if key == "tu_nhap" and orders is None:
        cb.append("Thông số vòng bi chưa hợp lệ (cần số bi ≥ 3, đường kính vòng chia lớn hơn đường kính bi): chỉ chạy CNN.")
    bk = None
    if orders is not None and khoe:
        parts = []
        for i, hf in enumerate(khoe):
            try:
                xh, fh, _ = SL.doc_file_tin_hieu(hf)
                parts.append(SL.thanh_ban_ghi(xh, fh or float(fs), f"khoe{i}", 50)[0])
            except ValueError as ex:
                cb.append(f"Bỏ qua tệp khoẻ {Path(hf).name}: {ex}")
        bk = np.concatenate(parts) if parts else None
        if bk is not None and len(bk) < SL.MIN_NEN:
            cb.append(f"Dữ liệu khoẻ chỉ đủ {len(bk)} bản ghi (cần ít nhất {SL.MIN_NEN}, khoảng 10 giây), nên P3 dùng mốc gộp.")
    if orders is not None and (bk is None or len(bk) < SL.MIN_NEN):
        cb.append("P3 dùng mốc khoẻ chung, chưa có tín hiệu khoẻ của máy này.")
    cb.append("Tệp ngoài miền dữ liệu huấn luyện: kết quả chỉ để minh hoạ.")
    snr = snr_cua(sach, db)
    kqs = SL.chan_doan_tai_len(goi, bg, uid, float(rpm), bb, snr, nguon, orders, bk, giam_p3=giam_p3)
    tb = np.mean([k["cuoi"] for k in kqs], 0)
    tong = dict(kqs[0], phieu_p3=float(np.mean([k["phieu_p3"] for k in kqs])), cuoi=tb, lop=int(np.argmax(tb)))
    phu = (f"Trung bình {len(kqs)} bản ghi của tệp {Path(f).name}. Các hình bên dưới là bản ghi đầu tiên."
           if len(kqs) > 1 else f"Một bản ghi khoảng 1,96 s của tệp {Path(f).name}.")
    xem = {"kq": dict(kqs[0], lop=tong["lop"]), "tho": bg[0], "snr": snr, "bb": bb, "ban_ghi": kqs}
    bang = [[f"{j + 1}", f"{j * 1.96:.1f}–{(j + 1) * 1.96:.1f}", SL.TEN_LOP[k["lop"]], f"{k['cuoi'][k['lop']] * 100:.0f}%"]
            for j, k in enumerate(kqs)]
    giay = time.perf_counter() - t0
    ra = _ra(goi, bb, tong, xem, dap_an=None, canh_bao=cb, phu_de=phu, giay=giay, snr=snr, nguon=nguon,
             dung_cam=dung_cam)
    ra["xac_suat"] = H.xac_suat(tong) if len(kqs) == 1 else H.xac_suat(dict(tong, cnn=np.mean([k["cnn"] for k in kqs], 0),
                                                                         p3=None if tong["p3"] is None else np.mean([k["p3"] for k in kqs], 0),
                                                                         gop=None if tong["gop"] is None else tb))
    ra["bang"] = bang
    return ra, xem


# ---------------------------------------------------------------- gian 608
class Gian:
    """Ban thu cua gian (thu muc do web giam sat xuat) + cac ban thich nghi. Ma doc / thich nghi o src/gian_608/."""

    def __init__(self, goi: SL.GoiDemo, thu_muc: str = "", thich_nghi: str = ""):
        d = str(Path(__file__).resolve().parents[2] / "gian_608")
        if d not in sys.path:
            sys.path.insert(0, d)
        import ban_thu
        import thich_nghi as tn
        import truc_tiep
        self.BT, self.TN, self.TT = ban_thu, tn, truc_tiep
        self.goi_goc, self.thu_muc, self.thich_nghi = goi, thu_muc or "", thich_nghi or tn.MAC_DINH
        self._giu: tuple = (None, None)
        self.tt = truc_tiep.KetNoi(khi_ghi_xong=self._tu_luu)
        self.luu_o = {"thu_muc": self.thu_muc, "nhan": "", "ma": ""}         # noi luu cua luot tu ghi
        self.nhat_ky: deque = deque(maxlen=4)
        self._cwt: tuple = (0.0, b"")
        self._khoa_cwt = threading.Lock()

    # -------------------------------------------------------- truc tiep
    def _luu(self, d: dict, loai: str, o: dict, gia_lap: bool) -> Path:
        try:
            out = self.TT.luu(o["thu_muc"] or self.thu_muc or ".", d, o["nhan"], o["ma"], loai, gia_lap)
        except OSError as ex:
            self.ghi_nhat_ky(f"Không lưu được: {ex}")
            raise
        self.ghi_nhat_ky(f"Đã lưu {out.name}")
        return out

    def _tu_luu(self, d: dict) -> None:
        """Goi tu luong doc cong: luu o luong khac de khong cham viec doc."""
        def chay(o=dict(self.luu_o), gl=self.tt.gia_lap):
            try:
                self._luu(d, "toanbo", o, gl)
            except OSError:
                pass
        threading.Thread(target=chay).start()

    def ghi_nhat_ky(self, s: str) -> None:
        self.nhat_ky.appendleft(f"{datetime.now():%H:%M:%S} {s}")

    def song(self) -> dict:
        return {**self.tt.anh_chup(), "nk": list(self.nhat_ky)}

    def cwt_png(self) -> bytes:
        """Anh CWT cua 0,17 s gan nhat (dung ham tao anh cua CNN); tinh lai nhieu nhat 3 lan moi giay."""
        with self._khoa_cwt:
            if time.monotonic() - self._cwt[0] < 0.33:
                return self._cwt[1]
            nhan = self.tt.nhan
            with nhan.khoa:
                x = nhan.p.cuoi(self.TT.FS_P // 4)
            if self.tt.trang_thai != "chay" or len(x) < self.TT.FS_P // 4:
                return b""
            import io

            from PIL import Image
            f = io.BytesIO()
            Image.fromarray(SL.anh_cwt(self.BT.resample_to(x, self.TT.FS_P, SL.FS)[-SL.WIN:])).save(f, "PNG")
            self._cwt = (time.monotonic(), f.getvalue())
            return self._cwt[1]

    def danh_sach(self, thu_muc: str | None = None) -> list[tuple[str, str]]:
        """(ten, duong dan), moi nhat truoc."""
        t = str(thu_muc or self.thu_muc or "").strip()
        return [(d.name, str(d)) for d in self.BT.liet_ke(Path(t).expanduser())] if t else []

    def goi(self, kieu: str):
        """Goi mo hinh cua mot kieu thich nghi; doc lai khi thich_nghi.py vua chay xong. Chi giu 1 kieu trong RAM."""
        f = Path(self.thich_nghi) / self.TN.META
        khoa = (kieu, f.stat().st_mtime_ns if f.is_file() else 0)
        if self._giu[0] != khoa:
            self._giu = (khoa, self.TN.GoiGian(self.goi_goc, self.thich_nghi, kieu))
        return self._giu[1]


def goi_cua(goi: SL.GoiDemo, gian: Gian | None, xem: dict) -> SL.GoiDemo:
    """Goi da tao ra ket qua `xem` (de Grad-CAM giai thich dung mo hinh do)."""
    return gian.goi(xem["kieu"]) if gian is not None and xem.get("kieu") else goi


def chay_gian(gian: Gian, bb: str, thu_muc, kieu: str, toi_da, sach: bool, db, nguon: str, dung_cam: bool = True,
              giam_p3: bool = True) -> tuple[dict, dict]:
    if not thu_muc:
        raise LoiDauVao("Chưa chọn bản thu của giàn.", "Nhập thư mục xuất của web giám sát, bấm “Làm mới” rồi chọn một bản thu.")
    t0 = time.perf_counter()
    try:
        b = gian.BT.doc_ban_thu(thu_muc, toi_da=int(toi_da))
    except (ValueError, OSError) as ex:
        raise LoiDauVao(f"Không đọc được bản thu: {ex}", "Chọn thư mục do web giám sát xuất, có piezo.wav và thong_tin.json.")
    if not len(b.ban_ghi):
        if b.ti_le_loi > gian.BT.MAX_LOI:
            raise LoiDauVao(f"Bản thu không có đoạn 2 giây nào sạch: {b.ti_le_loi * 100:.1f}% mẫu piezo bị hỏng.",
                            "Nạp firmware 1.000.000 baud, chạy web giám sát với --baud 1000000, kiểm tra dây piezo rồi thu lại.")
        raise LoiDauVao(f"Bản thu quá ngắn ({b.giay:.1f} s).", "Cần ít nhất khoảng 2 giây tín hiệu sạch.")
    return _chan_doan_gian(gian, bb, b, kieu, sach, db, nguon, dung_cam, giam_p3, t0)


def ket_noi_gian(gian: Gian, cong) -> None:
    if not cong:
        raise LoiDauVao("Chưa thấy cổng USB nào của giàn.", "Cắm ESP32, bấm “Tìm lại cổng”, hoặc chọn Giả lập để thử.")
    try:
        gian.tt.noi(cong)
    except ValueError as ex:
        raise LoiDauVao(*gian.TT.loi_viet(str(ex)))


def _doan_truc_tiep(gian: Gian, giay: float) -> dict:
    tt = gian.tt
    if tt.trang_thai == "mat":
        raise LoiDauVao("Mất kết nối với giàn.", "Kiểm tra cáp USB. Demo tự nối lại khi có dữ liệu.")
    if tt.trang_thai != "chay":
        raise LoiDauVao("Chưa kết nối giàn.", "Chọn cổng rồi bấm “Kết nối”.")
    d = tt.nhan.doan(giay)
    if d is None:
        raise LoiDauVao("Trục chưa quay.", "Bật motor, chờ vài giây rồi bấm lại.")
    return d


def luu_doan(gian: Gian, thu_muc: str, nhan: str, ma: str) -> Path:
    """Luu 10 s gan nhat thanh mot ban thu."""
    d = _doan_truc_tiep(gian, gian.TT.LUU_S)
    if len(d["raw"]) < gian.TT.LUU_S * gian.TT.FS_P:
        raise LoiDauVao(f"Mới có {len(d['raw']) / gian.TT.FS_P:.0f} giây trục quay liên tục.", "Chờ đủ 10 giây rồi bấm lại.")
    try:
        return gian._luu(d, "cat10s", {"thu_muc": str(thu_muc or "").strip(), "nhan": nhan, "ma": ma}, gian.tt.gia_lap)
    except OSError as ex:
        raise LoiDauVao(f"Không lưu được bản thu: {ex}", "Kiểm tra lại thư mục bản thu.")


def chay_truc_tiep(gian: Gian, bb: str, nhan: str, ma: str, kieu: str, toi_da, sach: bool, db, nguon: str,
                   dung_cam: bool = True, giam_p3: bool = True) -> tuple[dict, dict]:
    """Chan doan doan gan nhat dang nhan tu gian (du cho toi_da ban ghi)."""
    t0 = time.perf_counter()
    n = int(toi_da)
    can = n * gian.BT.HOP * SL.REC / SL.FS + 0.2
    d = _doan_truc_tiep(gian, can)
    b = gian.BT.tu_raw(d["raw"], gian.TT.FS_P, d["rpm"], f"Trực tiếp {d['luc']:%H:%M:%S}", n, nhan or "", ma or "",
                       d["rpm_min"], d["rpm_max"])
    if not len(b.ban_ghi):
        if b.ti_le_loi > gian.BT.MAX_LOI:
            raise LoiDauVao(f"Không có đoạn 2 giây nào sạch: {b.ti_le_loi * 100:.1f}% mẫu piezo bị hỏng.",
                            "Kiểm tra dây piezo và cáp USB; dùng firmware 1.000.000 baud trong src/gian_608/firmware.")
        raise LoiDauVao(f"Mới có {b.giay:.1f} giây trục quay liên tục.", "Cần khoảng 2 giây, chờ một chút rồi bấm lại.")
    if gian.tt.gia_lap:
        b.canh_bao.insert(0, "Dữ liệu giả lập, không phải giàn thật: kết quả chỉ để thử giao diện.")
    return _chan_doan_gian(gian, bb, b, kieu, sach, db, nguon, dung_cam, giam_p3, t0)


def _chan_doan_gian(gian: Gian, bb: str, b, kieu: str, sach: bool, db, nguon: str, dung_cam: bool, giam_p3: bool,
                    t0: float) -> tuple[dict, dict]:
    g = gian.goi(kieu)
    if not g.co(bb):
        raise LoiDauVao(f"Chưa có bản {KIEU_GIAN[kieu]} cho {SL.TEN_MO_HINH[bb]}.",
                        "AdaBN chỉ có ở ResNet18 và EfficientNet-B0. Chạy src/gian_608/thich_nghi.py trước, hoặc chọn “Gốc (v8)”.")
    cb = list(b.canh_bao)
    if g.F_nen is None:
        cb.append("Chưa có mốc khoẻ của giàn nên P3 dùng mốc gộp từ dữ liệu huấn luyện, dễ sai trên máy mới. Tạo mốc bằng thich_nghi.py nen.")
    da = [t for k, t in (("nen", "mốc khoẻ"), (kieu, KIEU_GIAN[kieu]))
          if b.sha in {x["sha"] for x in g.meta.get(k, {}).get("ban_thu", [])}]
    if da:
        cb.append(f"Bản thu này đã dùng để tạo {' và '.join(da)}, nên kết quả không phải là kiểm tra độc lập.")
    cb.append("Giàn 608 là máy mới, chưa có số đo độ chính xác. Mỗi mô hình dùng trung bình 5 vòng.")
    snr = snr_cua(sach, db)
    kqs = SL.chan_doan_tai_len(g, b.ban_ghi, b.uid, b.rpm, bb, snr, nguon, SL.orders_vong_bi(gian.BT.VONG_BI_608),
                               giam_p3=giam_p3, F_nen=g.F_nen)
    tb = {k: np.mean([q[k] for q in kqs], 0) for k in ("cnn", "p3", "gop", "cuoi")}
    tong = dict(kqs[0], **tb, phieu_p3=float(np.mean([q["phieu_p3"] for q in kqs])), lop=int(np.argmax(tb["cuoi"])))
    xem = {"kq": dict(kqs[0], lop=tong["lop"]), "tho": b.ban_ghi[0], "snr": snr, "bb": bb,
           "ban_ghi": kqs if len(kqs) > 1 else None, "kieu": kieu}
    ra = _ra(g, bb, tong, xem, dap_an=b.nhan, canh_bao=cb,
             phu_de=f"{b.ten}: trung bình {len(kqs)} bản ghi sạch, {b.rpm:.0f} vòng/phút, {b.ti_le_loi * 100:.2f}% mẫu hỏng.",
             giay=time.perf_counter() - t0, snr=snr, nguon=nguon, dung_cam=dung_cam,
             them_truy_vet=f"- **Thích nghi với giàn:** {KIEU_GIAN[kieu]}")
    ra["bang"] = [[f"{j + 1}", f"{s:.1f}–{s + 1.96:.1f}", SL.TEN_LOP[k["lop"]], f"{k['cuoi'][k['lop']] * 100:.0f}%"]
                  for j, (s, k) in enumerate(zip(b.bat_dau_s, kqs))]
    return ra, xem
