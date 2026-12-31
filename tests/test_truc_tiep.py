"""Kiem tra phan realtime cua gian 608: tach goi, mat goi, truc dung, luu file, doc cong that qua cong serial gia (pty)."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "gian_608"))

import ban_thu as BT      # noqa: E402
import doc_cong as DC     # noqa: E402
import truc_tiep as TT    # noqa: E402


class DongHo:
    t = 0.0

    def __call__(self):
        return self.t


def chay(nhan, gia, dh, giay, buoc=0.05):
    for _ in range(round(giay / buoc)):
        dh.t += buoc
        nhan.nap(gia.doc())


@pytest.fixture
def bo():
    dh, xong = DongHo(), []
    return TT.BoNhan(dh, xong.append), dh, xong


def test_tach_goi_cat_vun_va_rac():
    d = [np.arange(256, dtype=np.int16) + k for k in range(3)]
    b = b"xx" + TT.goi(1, 0, d[0]) + b"BRG\x09\x00\x00" + TT.goi(3, 0, [1760]) + b"\x01\x02B" + TT.goi(2, 256, d[2])
    rng, buf, ra, i = np.random.default_rng(1), bytearray(), [], 0
    while i < len(b):
        k = int(rng.integers(1, 40))
        buf += b[i:i + k]
        i += k
        ra += TT.tach_goi(buf)
    assert [(l, s) for l, s, _ in ra] == [(1, 0), (3, 0), (2, 256)]
    assert np.array_equal(ra[0][2], d[0]) and np.array_equal(ra[2][2], d[2]) and len(buf) <= 2


def test_vong_quay_dau():
    v = TT.Vong(10)
    v.ghi(np.arange(7)); v.ghi(np.arange(7, 15))
    assert v.cuoi(10).tolist() == list(range(5, 15)) and v.cuoi(3).tolist() == [12, 13, 14]
    v.ghi(np.arange(100, 125))
    assert v.cuoi(10).tolist() == list(range(115, 125))


def test_doan_sach_va_song(bo):
    nhan, dh, _ = bo
    assert nhan.doan(10) is None
    chay(nhan, TT.GiaLap("outer", dong_ho=dh), dh, 12)
    d = nhan.doan(10)
    assert len(d["raw"]) == 200_000 and len(d["mic"]) == 160_000 and abs(d["rpm"] - 1760) <= 5
    b = BT.tu_raw(d["raw"], TT.FS_P, d["rpm"], "x")
    assert b.ti_le_loi == 0 and len(b.ban_ghi) == 5
    s = nhan.anh_chup()
    assert len(s["p"]) == 2000 and len(s["m"]) == 1600 and len(s["mn"]) == 250 and s["hong"] == 0 and s["mat"] == 0


def test_mat_goi_giu_truc_thoi_gian_va_bi_loai(bo):
    nhan, dh, _ = bo
    chay(nhan, TT.GiaLap("outer", dong_ho=dh, bo_moi=40), dh, 6)          # mat 1 trong 40 goi
    d = nhan.doan(5)
    assert nhan.mat[TT.PIEZO] > 5 and abs(nhan.p.tong / TT.FS_P - 6) < 0.1
    b = BT.tu_raw(d["raw"], TT.FS_P, d["rpm"], "x")
    assert 0.02 < b.ti_le_loi < 0.03 and len(b.ban_ghi) == 0


def test_truc_dung_va_esp32_khoi_dong_lai(bo):
    nhan, dh, _ = bo
    g = TT.GiaLap(dong_ho=dh)
    chay(nhan, g, dh, 4)
    assert nhan.quay_s() > 3.5
    g.toc_do = 0.0
    chay(nhan, g, dh, 0.5)
    assert nhan.doan(10) is None and nhan.anh_chup()["rpm"] == 0
    g.toc_do = 1760.0
    chay(nhan, g, dh, 3)
    assert 2.5 < nhan.quay_s() < 3.2                                     # khong lay lai doan truoc luc dung
    chay(nhan, TT.GiaLap(dong_ho=dh), dh, 2)                              # seq ve 0
    assert nhan.quay_s() < 2.3
    dh.t += 2                                                             # khong con goi nao
    assert nhan.rpm() == 0 and nhan.doan(1) is None


def test_tu_ghi_ca_luot(bo, tmp_path):
    nhan, dh, xong = bo
    nhan.tu_ghi = True
    g = TT.GiaLap("inner", dong_ho=dh)
    chay(nhan, g, dh, 8)
    assert nhan.anh_chup()["ghi_s"] > 5 and not xong
    g.toc_do = 0.0
    chay(nhan, g, dh, 1.5)
    assert len(xong) == 1 and nhan.ghi is None
    f = [TT.luu(tmp_path, xong[0], "inner", "b 07", "toanbo") for _ in range(2)]
    assert f[0] != f[1] and f[0].name.startswith("inner_b_07_toanbo_")
    b = BT.doc_ban_thu(f[0])
    assert b.ma_vb == "inner:b_07" and abs(b.rpm - 1760) <= 5 and len(b.ban_ghi) >= 2 and b.ti_le_loi == 0
    assert BT.doc_ban_thu(TT.luu(tmp_path, xong[0], "inner", "b07", "cat10s", gia_lap=True)).nhan is None


# ---------------------------------------------------------------- cong serial
class CongGia:
    """Chi tra goi hop le khi dung toc do."""

    def __init__(self, dung):
        self.dung, self.baudrate = dung, 0

    def reset_input_buffer(self):
        pass

    def read(self, n):
        time.sleep(0.005)
        return TT.goi(1, 0, np.zeros(256)) if self.baudrate == self.dung else b"\x5a\x13" * 100


@pytest.mark.parametrize("baud", DC.CAC_BAUD)
def test_do_baud(baud):
    assert DC.do_baud(CongGia(baud), cho=0.2)[0] == baud
    assert DC.do_baud(CongGia(1), cho=0.05) is None


class EspGia:
    """ESP32 gia tren mot cong serial ao (pty)."""

    def __init__(self):
        import tty
        self.m, self.s = os.openpty()
        tty.setraw(self.s)
        self.cong, self.chay = os.ttyname(self.s), True
        self.th = threading.Thread(target=self._phat, daemon=True)
        self.th.start()

    def _phat(self):
        g = TT.GiaLap("ball")
        while self.chay:
            b = g.doc()
            while b and self.chay:
                b = b[os.write(self.m, b):]
            time.sleep(0.01)

    def rut_cap(self):
        self.chay = False
        import termios
        termios.tcflush(self.s, termios.TCIOFLUSH)
        self.th.join(2)
        os.close(self.m); os.close(self.s)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cong ao cua macOS khong nhan 1.000.000 baud, Windows khong co pty")
def test_cong_that_qua_tien_trinh_rieng():
    pytest.importorskip("serial")
    esp, kn = EspGia(), TT.KetNoi()
    try:
        kn.noi(esp.cong)
        assert kn.trang_thai == "chay" and kn.baud == DC.CAC_BAUD[0]
        het = time.monotonic() + 3
        while time.monotonic() < het:                                     # Python ban nhu luc chay mo hinh
            np.linalg.svd(np.random.rand(150, 150))
        assert kn.nhan.quay_s() > 2.3 and kn.nhan.mat[TT.PIEZO] == 0
        assert len(BT.tu_raw(kn.nhan.doan(3)["raw"], TT.FS_P, 1760, "x").ban_ghi) >= 1
        esp.rut_cap()
        for _ in range(40):
            if kn.trang_thai == "mat":
                break
            time.sleep(0.1)
        assert kn.trang_thai == "mat"
        tt = kn._tt
    finally:
        kn.ngat()
    assert kn.trang_thai == "tat" and tt.poll() is not None


def test_cong_sai_bao_loi():
    pytest.importorskip("serial")
    kn = TT.KetNoi()
    with pytest.raises(ValueError) as ex:
        kn.noi("/dev/khong_co_cong_nay")
    assert TT.loi_viet(str(ex.value))[0] == "Không mở được cổng." and kn.trang_thai == "tat"


# ---------------------------------------------------------------- khung ket luan
@pytest.mark.parametrize("p,cnn,muc,so", [
    ([.98, .01, .01, 0], 0, "khoe", "2"), ([.03, .9, .05, .02], 1, "hong", "97"), ([0, .1, .1, .8], 3, "hong", "100"),
    ([.4, .3, .2, .1], 0, "chua_ro", "60"), ([.3, .1, .45, .15], 2, "chua_ro", "70")])
def test_khung_ket_luan(p, cnn, muc, so):
    pytest.importorskip("torch")
    pytest.importorskip("gradio")
    sys.path.insert(0, str(ROOT / "src" / "demo"))
    from giao_dien import the_html as H
    k = int(np.argmax(p))
    kq = {"lop": k, "cuoi": np.array(p), "gop": np.array(p), "cnn": np.eye(4)[cnn], "p3": np.eye(4)[k], "p_cua_so": np.eye(4)[[k] * 22]}
    h = H.tong_quan(kq, dap_an=None, canh_bao=[], phu_de="", giay=1, thiet_bi="cpu", bb="resnet18")
    assert H.ket_luan(kq)[0] == muc and f"vd-{muc}" in h and f'data-so="{so}"' in h and H.SL.TEN_LOP[k] in h
    khac = dict(kq, cnn=np.eye(4)[(k + 1) % 4])
    assert muc == "chua_ro" or "Nên đo lại" in H.ket_luan(khac)[2]
