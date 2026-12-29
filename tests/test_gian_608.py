"""Kiem tra phan gian 608 (doc ban thu, thich nghi, cham, giao dien) tren ban thu va goi mo hinh gia lap, CPU, ~1-2 phut."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "gian_608"))

import ban_thu as BT      # noqa: E402
import danh_gia as DG     # noqa: E402
import suy_luan as SL     # noqa: E402
import thich_nghi as TN   # noqa: E402
import torch              # noqa: E402

BAC = {"normal": 0, "outer": 2.574, "inner": 4.426, "ball": 3.514}


def tao(goc: Path, nhan="normal", vb="b01", giay=10.0, rpm=1760, hong=0.0, seed=0, tut=None, **info) -> Path:
    """Thu muc ban thu giong web_giam_sat._export: piezo.wav = (raw - 2048) * 16, 20 kHz."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(giay * 20000)) / 20000
    x = 0.05 * rng.standard_normal(t.size) + 0.1 * np.sin(2 * np.pi * rpm / 60 * t)
    if BAC[nhan]:
        x += 0.5 * np.exp(-((t * BAC[nhan] * rpm / 60) % 1) * 8) * np.sin(2 * np.pi * 2900 * t)
    raw = np.clip(np.round(x / 3.3 * 4095 + 2048), 0, 4095).astype(int)
    w = ((raw - 2048) * 16).astype(np.int16)
    if hong:
        i = rng.choice(t.size, int(hong * t.size), replace=False)
        w[i] = rng.integers(-32768, 32767, i.size) | 1
    if tut:
        w[int(tut[0] * 20000):int(tut[1] * 20000)] = -2048 * 16
    d = goc / f"{nhan}_{vb}_cat10s_{seed:03d}_{rpm}rpm"
    d.mkdir(parents=True)
    wavfile.write(d / "piezo.wav", 20000, w)
    (d / "thong_tin.json").write_text(json.dumps({"nhan": nhan, "ma_vong_bi": vb, "rpm_trung_vi": rpm, "rpm_min": rpm - 5,
                                                  "rpm_max": rpm + 5, **info}), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def goi():
    """GoiDemo gia: kien truc that, trong so ngau nhien, 1 vong."""
    import p3_pilot as PP
    from models import build_model
    g = SL.GoiDemo.__new__(SL.GoiDemo)
    g.root, g.dev, g.rounds = Path("."), torch.device("cpu"), [0]
    bbs = ("resnet18", "convnext_tiny")
    g.groups = {b: f"{b}_v8" for b in bbs}
    g.mf = {"cnn": {b: {"best_pt_sha256": {"0": "a" * 64}} for b in bbs}, "sha256": {}, "tao_luc": "test",
            "nguon": {"p3_bien_the": {"0": "gia"}}}
    g._cwt = g._pool = g.bo_do = g.nen_hust = None
    g.ty_le = {(b, 0): np.array([.2, .4, .37, .03]) for b in bbs}
    torch.manual_seed(0)
    g._cnn = {(b, 0): build_model(b, True, pretrained=False, hybrid=True).eval() for b in bbs}
    for m in g._cnn.values():                           # mo hinh that co san thong ke 53 dac trung
        m.set_feature_stats(m.phys(torch.randn(64, SL.WIN).cumsum(1), torch.full((64,), 1760.0)))
    g._p3 = {0: SL.P3Mo({"bien_the": "mlp_hc", "hc": True, "mu": np.zeros(57), "sd": np.ones(57),
                         "cal": {"_gop": (np.zeros(57), np.ones(57))}}, PP.build_net("mlp").state_dict())}
    return g


# cnn() cua GoiDemo chi giu 1 backbone va doc tu dia; o day giu ca hai
@pytest.fixture(autouse=True)
def _cnn_gia(monkeypatch, goi):
    import copy
    goc = dict(goi._cnn)

    def cnn(self, bb, r):
        if (bb, r) not in self._cnn:
            self._cnn[(bb, r)] = copy.deepcopy(goc[(bb, r)])
        return self._cnn[(bb, r)]
    monkeypatch.setattr(SL.GoiDemo, "cnn", cnn)


# ---------------------------------------------------------------- doc ban thu
def test_doc_ban_thu_sach(tmp_path):
    b = BT.doc_ban_thu(tao(tmp_path))
    assert (b.nhan, b.ma_vb, b.rpm, b.ti_le_loi, b.canh_bao) == (0, "normal:b01", 1760, 0.0, [])
    assert b.ban_ghi.shape == (5, 22, 2048)                       # 10 s du 5 ban ghi = du moc khoe
    assert np.array_equal(b.ban_ghi[0, 0, BT.HOP:], b.ban_ghi[0, 1, :BT.HOP])
    assert len(set(b.uid.ravel())) == b.uid.size


def test_khop_duong_tai_len(tmp_path):
    """Ban thu sach phai cho dung cua so nhu khi tai piezo.wav len demo."""
    d = tao(tmp_path)
    x, fs, _ = SL.doc_file_tin_hieu(str(d / "piezo.wav"))
    w, _ = SL.thanh_ban_ghi(x, fs, "a", 5)
    assert np.allclose(BT.doc_ban_thu(d).ban_ghi, w)


def test_mau_hong(tmp_path):
    rac = BT.doc_ban_thu(tao(tmp_path / "a", hong=0.087))         # ban thu 2M baud ngay 24/12
    assert abs(rac.ti_le_loi - 0.087) < 0.002 and len(rac.ban_ghi) == 0 and "mẫu piezo hỏng" in rac.canh_bao[0]
    it = BT.doc_ban_thu(tao(tmp_path / "b", hong=0.0002))
    sach = BT.doc_ban_thu(tao(tmp_path / "c"))
    assert len(it.ban_ghi) == 5
    assert np.abs(it.ban_ghi - sach.ban_ghi).max() < 0.2 * np.abs(sach.ban_ghi).max() + 4000


def test_piezo_tut_ap_thi_bo_doan_do(tmp_path):
    b = BT.doc_ban_thu(tao(tmp_path, tut=(4.0, 4.5)))
    assert 3 <= len(b.ban_ghi) <= 4
    assert all(s + 1.96 <= 4.01 or s >= 4.49 for s in b.bat_dau_s)


@pytest.mark.parametrize("sua,loi", [({"rpm_trung_vi": 0}, "toc do quay"), ({}, "piezo.wav")])
def test_ban_thu_thieu_thong_tin(tmp_path, sua, loi):
    d = tao(tmp_path, **sua)
    if not sua:
        (d / "piezo.wav").unlink()
    with pytest.raises(ValueError, match=loi):
        BT.doc_ban_thu(d)


def test_qua_ngan_va_rong(tmp_path):
    assert len(BT.doc_ban_thu(tao(tmp_path / "a", giay=1.0)).ban_ghi) == 0
    d = tao(tmp_path / "b")
    wavfile.write(d / "piezo.wav", 20000, np.zeros(0, np.int16))
    assert len(BT.doc_ban_thu(d).ban_ghi) == 0


def test_toc_do_dao_dong_va_nhan_la(tmp_path):
    b = BT.doc_ban_thu(tao(tmp_path, rpm_min=1600, nhan_khac=1))
    assert "dao động" in b.canh_bao[0]
    d = tao(tmp_path / "x")
    j = json.loads((d / "thong_tin.json").read_text())
    (d / "thong_tin.json").write_text(json.dumps({**j, "nhan": "chua_gan"}))
    assert BT.doc_ban_thu(d).nhan is None


def test_bac_loi_608():
    o = SL.orders_vong_bi("gian_608")
    assert np.allclose([o[0], o[1], 2 * o[2]], [2.574, 4.426, 3.514], atol=2e-3)


def test_p3_thay_dinh_loi_vong_ngoai(tmp_path):
    b = BT.doc_ban_thu(tao(tmp_path, "outer", "o1"))
    f, S, _, _ = SL.pho_bao(b.ban_ghi[0], b.rpm, SL.orders_vong_bi("gian_608"))
    k = (f > 20) & (f < 200)
    assert abs(f[k][S[k].argmax()] - 2.574 * 1760 / 60) < 4


# ---------------------------------------------------------------- thich nghi
def bon_lop(goc, vb="1", giay=4.5):
    return [BT.doc_ban_thu(tao(goc, n, f"{n[0]}{vb}", giay, seed=i + 10 * int(vb))) for i, n in enumerate(BAC)]


def test_nen(tmp_path, goi):
    b = BT.doc_ban_thu(tao(tmp_path))
    F = TN.tao_nen([b], tmp_path / "o")
    g = TN.GoiGian(goi, tmp_path / "o")
    assert F.shape == (5, 57) and np.isfinite(F).all() and np.array_equal(g.F_nen, F)
    o = SL.orders_vong_bi("gian_608")
    a = SL.chan_doan_tai_len(g, b.ban_ghi[:1], b.uid[:1], b.rpm, "resnet18", "clean", "trang", o, F_nen=F)[0]
    c = SL.chan_doan_tai_len(g, b.ban_ghi[:1], b.uid[:1], b.rpm, "resnet18", "clean", "trang", o, b.ban_ghi)[0]
    k = SL.chan_doan_tai_len(g, b.ban_ghi[:1], b.uid[:1], b.rpm, "resnet18", "clean", "trang", o)[0]
    assert np.allclose(a["p3"], c["p3"]) and not np.allclose(a["p3"], k["p3"])
    with pytest.raises(SystemExit, match="normal"):
        TN.tao_nen([BT.doc_ban_thu(tao(tmp_path / "x", "outer", "o1"))], tmp_path / "o")
    with pytest.raises(SystemExit, match="it nhat 5"):
        TN.tao_nen([BT.doc_ban_thu(tao(tmp_path / "y", giay=5))], tmp_path / "o")


def test_adabn(tmp_path, goi):
    ds = bon_lop(tmp_path)
    m = goi.cnn("resnet18", 0)
    truoc = {k: v.clone() for k, v in m.state_dict().items()}
    TN.adabn(goi, ds, tmp_path / "o", ["resnet18"], alpha=1.0)
    assert all(torch.equal(truoc[k], v) for k, v in m.state_dict().items()) and not m.training
    g = TN.GoiGian(goi, tmp_path / "o", "adabn")
    sau = g.cnn("resnet18", 0).state_dict()
    khac = {k for k in truoc if not torch.equal(truoc[k], sau[k])}
    assert khac and all(k.endswith(("running_mean", "running_var")) for k in khac)      # khong doi trong so
    # alpha = 1: lop BN dau tien phai bang dung thong ke cua kich hoat tren ban thu
    X, rpm, _ = TN.cua_so_cua(ds)
    img = TN._lo(goi, X[:64], rpm[:64])[0]
    a = m.features[0]((img - m.mean) / m.std)
    st = TN.thong_ke_bn(goi, m, X[:64], rpm[:64])["features.1"]
    assert torch.allclose(st[0], a.mean((0, 2, 3)), atol=1e-4) and torch.allclose(st[1], a.var((0, 2, 3)), rtol=1e-2)
    assert not g.co("convnext_tiny")


def test_adabn_tu_choi(tmp_path, goi):
    b = [BT.doc_ban_thu(tao(tmp_path))]
    with pytest.raises(SystemExit, match="1 lop"):
        TN.adabn(goi, b, tmp_path / "o", ["resnet18"])
    with pytest.raises(SystemExit, match="ConvNeXt"):
        TN.adabn(goi, b, tmp_path / "o", ["convnext_tiny"])
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("pham_vi", ["dau", "tang_cuoi"])
def test_finetune(tmp_path, goi, pham_vi):
    ds = bon_lop(tmp_path, giay=2.1)
    m = goi.cnn("resnet18", 0)
    truoc = {k: v.clone() for k, v in m.state_dict().items()}
    TN.finetune(goi, ds, tmp_path / "o", ["resnet18"], pham_vi, epochs=6 if pham_vi == "dau" else 3, lr=3e-3 if pham_vi == "dau" else 1e-4)
    assert all(torch.equal(truoc[k], v) for k, v in m.state_dict().items())
    m2 = TN.GoiGian(goi, tmp_path / "o", "finetune").cnn("resnet18", 0)
    X, rpm, y = TN.cua_so_cua(ds)
    lpi = torch.log(torch.tensor(goi.ty_le[("resnet18", 0)], dtype=torch.float32))
    with torch.no_grad():                                          # loss tren cua so sach, khong dropout
        ce = [float(torch.nn.functional.cross_entropy(q(*TN._lo(goi, X, rpm)) - lpi, torch.tensor(y))) for q in (m, m2)]
    assert ce[1] < ce[0] - 0.05
    sau = m2.state_dict()
    khac = {k for k in truoc if not torch.equal(truoc[k], sau[k])}
    duoc = ("fc.",) if pham_vi == "dau" else ("fc.", "features.8.", "features.9.")
    assert khac and all(k.startswith(duoc) for k in khac)


def test_finetune_convnext_tang_cuoi_dung_khoi(goi):
    ten = TN._tham_so(goi.cnn("convnext_tiny", 0), "tang_cuoi")
    assert {k.split(".")[0] for k in ten} == {"features", "pre_head", "fc"}
    assert sum(p.numel() for k, p in ten.items() if k.startswith("features")) > 10_000_000


def test_finetune_tu_choi(tmp_path, goi):
    ds = bon_lop(tmp_path, giay=2.1)
    with pytest.raises(SystemExit, match="ball"):
        TN.finetune(goi, ds[:3], tmp_path / "o", ["convnext_tiny"])


def test_ban_thich_nghi_cu_bi_tu_choi(tmp_path, goi):
    TN.adabn(goi, bon_lop(tmp_path, giay=2.1), tmp_path / "o", ["resnet18"])
    f = tmp_path / "o" / TN.META
    j = json.loads(f.read_text())
    j["adabn"]["mo_hinh"]["resnet18"]["0"] = "b" * 64
    f.write_text(json.dumps(j))
    with pytest.raises(SystemExit, match="bo mo hinh khac"):
        TN.GoiGian(goi, tmp_path / "o", "adabn").cnn("resnet18", 0)


# ---------------------------------------------------------------- cham + giao dien
def test_danh_gia_loai_ro_ri(tmp_path, goi):
    ft, moi = bon_lop(tmp_path / "ft", giay=2.1), bon_lop(tmp_path / "moi", "2", giay=2.1)
    them = BT.doc_ban_thu(tao(tmp_path / "them", "outer", "o1", 2.1, seed=77))       # ban thu khac cua vong bi da fine-tune
    out = tmp_path / "o"
    TN.finetune(goi, ft, out, ["resnet18"], epochs=1)
    ds = DG.tap_test([*ft, them, *moi], TN.doc_meta(out))
    assert [b.ten for b in ds] == [b.ten for b in moi]
    dong = DG.cham(goi, ds, out, ["resnet18"])
    assert {d["kieu"] for d in dong} == {"goc", "finetune"} and len(dong) == 2 * 4 * 3
    assert "Recall ball" in DG.bang(dong)


def test_giao_dien_gian(tmp_path, goi):
    pytest.importorskip("plotly")
    from giao_dien import xu_ly as X
    d = tao(tmp_path / "web", "outer", "o1")
    rac = tao(tmp_path / "web", "normal", "b01", hong=0.087, seed=5)
    TN.tao_nen([BT.doc_ban_thu(tao(tmp_path / "khoe"))], tmp_path / "o")
    gian = X.Gian(goi, str(tmp_path / "web"), str(tmp_path / "o"))
    assert {p for _, p in gian.danh_sach()} == {str(d), str(rac)} and gian.danh_sach("/khong/co") == []
    ra, xem = X.chay_gian(gian, "resnet18", str(d), "goc", 2, True, 0, "trang", True)
    assert len(ra["bang"]) == 2 and "Đáp án thật" in ra["tong_quan"] and "mốc gộp" not in ra["tong_quan"]
    assert np.isclose(xem["kq"]["cuoi"].sum(), 1)
    X.ve_cua_so(X.goi_cua(goi, gian, xem), xem, 3, True)
    for f, loi in ((lambda: X.chay_gian(gian, "resnet18", str(rac), "goc", 5, True, 0, "trang"), "mẫu piezo bị hỏng"),
                   (lambda: X.chay_gian(gian, "resnet18", str(d), "adabn", 5, True, 0, "trang"), "Chưa có bản AdaBN"),
                   (lambda: X.chay_gian(gian, "resnet18", None, "goc", 5, True, 0, "trang"), "Chưa chọn")):
        with pytest.raises(X.LoiDauVao, match=loi):
            f()
