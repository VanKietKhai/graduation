"""selftest_demo.py - kiem thu demo tren KHO GIA LAP (CPU, khong can du lieu that, ~15 phut).

  python selftest_demo.py

Dung lai chuoi gia lap cua selftest_model.py (pilot P3 + khoa, v8 giao thuc 2, HUST H1-H3), roi:
  1. danh gia lai cac lan chay v8 o 6 muc SNR + p3_giao_thuc2 (tham chieu da khoa nhu tren may that);
  2. xuat_mo_hinh_demo.py: tu choi khi SHA best.pt khac selection; xuat goi; kiem tra khop 100 %;
  3. suy_luan.py: chong ro ri theo vong, HUST dung 5 vong, nhieu co dinh theo seed, doc tep tai len (npz/csv/wav/mat),
     tep tai len trung dung cua so luc cham, nen khoe nguoi dung, goi bi sua thi tu choi;
  4. giai_thich.py: Grad-CAM dung kich thuoc, khong doi trong so / du doan, HUST TB 5 vong;
  5. giao dien: bo loc mau, chan doan mau / tep, doi cua so, loi dau vao, HTML an toan.

  python selftest_demo.py --giu-goi <thu_muc>   # giu lai goi gia lap de mo thu giao dien
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import suy_luan as SL                                   # noqa: E402
import selftest_model as T                              # noqa: E402  (tu thu muc model, SL da them vao sys.path)

OK = T.OK
check = T.check
BBS = ("resnet18", "efficientnet_b0", "convnext_tiny")
G8 = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in BBS]


def refused(fn) -> bool:
    try:
        fn()
        return False
    except SystemExit:
        return True


def chuan_bi(tmp: Path) -> dict:
    """Chuoi gia lap cua selftest_model + tham chieu giao thuc 2 cua v8 (giong thu tu tren may that)."""
    import evaluate as E
    import p3_giao_thuc2 as P2
    T.t_p3(tmp)
    T.t_p3_ci(tmp)
    v8 = T.t_v8(tmp)
    T.t_p3_hust(tmp, v8[1], v8[2])
    rd, store, split = tmp / "runs_p3h", tmp / "store_p3h", v8[1]
    print("\n[demo] danh gia lai v8 giao thuc 2 (6 SNR) + p3_giao_thuc2 cho 3 nhom v8")
    for r in range(5):
        for g in G8:
            for f in ("preds_test_p2.csv.gz", "metrics_test_p2.json"):
                (rd / f"{g}_r{r}" / f).unlink(missing_ok=True)
        E.main(["--store", str(store), "--run", str(rd / f"{G8[0]}_r{r}"), "--noise", "noise15", "--noise-split", split,
                "--workers", "0"])
        for g in G8[1:]:                                   # 3 nhom gia lap cung trong so -> cung du doan
            for f in ("preds_test_p2.csv.gz", "metrics_test_p2.json"):
                shutil.copy(rd / f"{G8[0]}_r{r}" / f, rd / f"{g}_r{r}" / f)
    for g in G8:                                           # p3_giao_thuc2 doc khoa P3 trong thu muc lan chay v6 cua pilot
        for r in range(5):
            shutil.copytree(rd / f"{g}_r{r}", tmp / "runs_p3" / f"{g}_r{r}", ignore=shutil.ignore_patterns("*.pt"),
                            dirs_exist_ok=True)
    P2.main(["--store", str(store), "--runs", str(tmp / "runs_p3"), "--p3", str(tmp / "p3_out"), "--noise-split", split,
             "--out", str(rd / "p3_p2_v8"), "--groups", ",".join(G8)])
    return {"rd": rd, "store": store, "split": split}


def t_xuat(tmp: Path, env: dict) -> Path:
    import xuat_mo_hinh_demo as X
    rd = env["rd"]
    out = tmp / "demo_models"
    args = ["--store", str(env["store"]), "--runs", str(rd), "--p3", str(tmp / "p3_out"), "--p3-runs", str(tmp / "runs_p3"),
            "--noise-split", env["split"], "--out", str(out), "--thiet-bi", "cpu", "--kiem-tra-snr", "clean,0"]
    print("\n[demo] xuat_mo_hinh_demo.py")
    check("xuat: selection_v8 chua co SHA best.pt -> tu choi", refused(lambda: X.main(args)) and not out.exists())
    s = json.loads((rd / "selection_v8.json").read_text())
    s["candidates"] = [{"group": g, "best_pt_sha256": {str(r): SL.sha_file(rd / f"{g}_r{r}" / "best.pt") for r in range(5)}}
                       for g in s["final_groups"]]
    bad = json.loads(json.dumps(s))
    bad["candidates"][1]["best_pt_sha256"]["3"] = "0" * 64
    (rd / "selection_v8.json").write_text(json.dumps(bad))
    check("xuat: best.pt khac SHA da khoa -> tu choi, chua ghi goi", refused(lambda: X.main(args)) and not out.exists())
    (rd / "selection_v8.json").write_text(json.dumps(s))
    res = X.main(args)
    check("xuat: kiem tra khop ket qua da khoa 100% (CNN, P3, gop; trong mien + HUST)",
          res["dat"] and res["cnn_trung"] == 1.0 and res["p3_trung"] == 1.0 and res["gop_trung"] == 1.0
          and set(res["theo_nguon"]) == {"trong_mien", "hust"}, json.dumps(res)[:300])
    mf = json.loads((out / SL.MANIFEST).read_text())
    check("xuat: 15 mo hinh CNN + 5 P3 + nen A HUST + kho Noise15, moi file co SHA256",
          len(list((out / "cnn").glob("*.pt"))) == 15 and len(list((out / "p3").glob("p3_r*.pt"))) == 5
          and (out / "p3" / "nen_hust_A.npy").is_file() and (out / "nhieu" / "noise15_test.npz").is_file()
          and all((out / k).is_file() for k in mf["sha256"]))
    check("xuat: chay lai khong --ghi-de -> tu choi (khong ghi de goi da kiem tra)", refused(lambda: X.main(args)))
    return out


def t_suy_luan(tmp: Path, env: dict, out: Path) -> None:
    from dataset import Store, round_split
    print("\n[demo] suy_luan.py: chong ro ri, nhieu, tep tai len, nen khoe")
    goi = SL.GoiDemo(out)
    m = Store(str(env["store"])).m
    gfold = m.groupby("group")["fold"].first()
    mien = goi.mau[goi.mau.nguon == "trong_mien"]
    ok = all(int(gfold[g]) == int(v) for g, v in zip(mien.group, mien.vong))
    for v, b in mien.groupby("vong"):
        sp = round_split(m, int(v))
        ok &= not (set(b.group) & set(m.group.values[np.r_[sp["train"], sp["val"]]]))
    check("chong ro ri: moi mau trong mien thuoc fold TEST cua dung vong duoc ghi; vong bi khong co trong train/val vong do", ok)
    r0 = int(mien.rid.iloc[0])
    k1 = SL.chan_doan_mau(goi, r0, "resnet18", "clean")
    check("mau trong mien chi dung mo hinh cua 1 vong (vong cua mau)", k1["vong"] == [int(mien.vong.iloc[0])])
    rh = int(goi.mau[goi.mau.nguon == "hust"].rid.iloc[0])
    kh = SL.chan_doan_mau(goi, rh, "resnet18", "clean")
    check("mau HUST dung TB 5 vong + nen A", kh["vong"] == [0, 1, 2, 3, 4] and kh["nen"].startswith("A"))
    a = SL.chan_doan_mau(goi, r0, "resnet18", -5)
    b = SL.chan_doan_mau(goi, r0, "resnet18", -5)
    c = SL.chan_doan_mau(goi, r0, "resnet18", -5, nguon="trang")
    check("nhieu co dinh theo seed: chay lai trung het; Noise15 khac nhieu trang khac sach",
          np.array_equal(a["cua_so"], b["cua_so"]) and np.array_equal(a["cuoi"], b["cuoi"])
          and not np.allclose(a["cua_so"], c["cua_so"]) and not np.allclose(a["cua_so"], k1["cua_so"]))
    check("xac suat hop le (tong = 1) cho CNN, P3, gop",
          all(abs(k[x].sum() - 1) < 1e-6 for k in (k1, kh, a) for x in ("cnn", "p3", "gop")))

    # tep tai len = tin hieu lien tuc cua mau HUST (noi 22 cua so buoc 1024) -> phai ra DUNG cac cua so luc cham
    w, _ = goi.cua_so(rh)
    x = np.r_[w[0], *[w[k, SL.HOP:] for k in range(1, SL.REC)]].astype(np.float64)
    d = tmp / "tai_len"
    d.mkdir()
    from scipy.io import savemat, wavfile
    np.savez(d / "a.npz", rung=x, fs=np.array(12000.0))
    pd.DataFrame({"t": np.arange(x.size) / 12000, "gia_toc": x}).to_csv(d / "a.csv", index=False)
    wavfile.write(d / "a.wav", 12000, x.astype(np.float32))
    savemat(d / "a.mat", {"DE_time": x[:, None], "fs": 12000.0})
    doc = {k: SL.doc_file_tin_hieu(str(d / f"a.{k}"), "gia_toc" if k == "csv" else None) for k in ("npz", "csv", "wav", "mat")}
    check("doc tep tai len .npz/.csv/.wav/.mat: cung tin hieu, doc duoc fs trong npz/wav/mat",
          all(np.allclose(v[0], x, atol=1e-5) for v in doc.values()) and doc["npz"][1] == 12000 and doc["wav"][1] == 12000
          and doc["mat"][1] == 12000 and "gia_toc" in doc["csv"][2])
    bg, uid = SL.thanh_ban_ghi(doc["npz"][0], 12000, "a", 5)
    check("tep 12 kHz -> 1 ban ghi trung tung mau voi cua so trong kho", bg.shape == (1, 22, 2048) and np.array_equal(bg[0], w))
    row = goi.mau.iloc[rh]
    o = SL.orders_mau(row["dataset"], row["group"])
    ku = SL.chan_doan_tai_len(goi, bg, uid, float(row["rpm"]), "resnet18", "clean", "noise15", o)
    check("tep tai len (sach) cho CNN trung mau HUST cung cua so (TB 5 vong)", np.allclose(ku[0]["cnn"], kh["cnn"], atol=1e-6))
    x24 = SL.resample_to(x, 12000, 24000)
    bg24, _ = SL.thanh_ban_ghi(x24, 24000, "b", 5)
    check("tep 24 kHz duoc dua ve 12 kHz (gan dung tin hieu goc)",
          bg24.shape[1:] == (22, 2048) and np.corrcoef(bg24[0, 3], w[3])[0, 1] > 0.99)
    try:
        SL.thanh_ban_ghi(x[:10000], 12000, "c", 5)
        ngan = False
    except ValueError as e:
        ngan = "qua ngan" in str(e)
    check("tep ngan hon 1 ban ghi -> bao loi ro rang", ngan)
    check("thong so vong bi tu nhap sai -> khong tinh P3; dung -> 4 bac loi",
          SL.orders_vong_bi(n=2, d=1, D=5) is None and SL.orders_vong_bi(n=9, d=5, D=4) is None
          and np.allclose(SL.orders_vong_bi(n=9, d=0.3126, D=1.537), SL.orders_vong_bi("cwru_6205")))
    khoe = np.stack([goi.cua_so(int(r))[0] for r in goi.mau[goi.mau.label_id == 0].rid[:6]])
    k_nen = SL.chan_doan_tai_len(goi, bg, uid, float(row["rpm"]), "resnet18", "clean", "noise15", o, khoe)
    k_it = SL.chan_doan_tai_len(goi, bg, uid, float(row["rpm"]), "resnet18", "clean", "noise15", o, khoe[:3])
    check("nen khoe nguoi dung (>= 5 ban ghi) doi P3; < 5 ban ghi -> nen gop (giong khong tai)",
          len(khoe) >= 5 and not np.allclose(k_nen[0]["p3"], ku[0]["p3"]) and np.allclose(k_it[0]["p3"], ku[0]["p3"])
          and "máy bạn" in k_nen[0]["nen"] and "gộp" in k_it[0]["nen"])
    kc = SL.chan_doan_tai_len(goi, bg, uid, float(row["rpm"]), "resnet18", "clean", "noise15", None)
    check("khong co thong so vong bi -> chi CNN", kc[0]["p3"] is None and kc[0]["gop"] is None
          and np.allclose(kc[0]["cuoi"], kc[0]["cnn"]))
    img = SL.anh_cwt(k1["cua_so"][0])
    f, S, dai, vach = SL.pho_bao(k1["cua_so"], k1["rpm"], k1["orders"])
    check("hinh giai thich: anh CWT 224x224x3, pho bao co 4 vach tan so", img.shape == (224, 224, 3) and img.dtype == np.uint8
          and len(f) == len(S) and len(vach) == 4)
    mc = out / "mau" / "mau.csv"
    keep = mc.read_bytes()
    mc.write_bytes(keep.replace(b"trong_mien", b"hust", 1))
    check("goi demo bi sua (SHA256 khong khop) -> tu choi mo", refused(lambda: SL.GoiDemo(out)))
    mc.write_bytes(keep)


def t_giai_thich(out: Path) -> None:
    import torch
    import giai_thich as GT
    print("\n[demo] giai_thich.py: Grad-CAM")
    goi = SL.GoiDemo(out)
    rh = int(goi.mau[goi.mau.nguon == "hust"].rid.iloc[0])
    for bb in BBS:
        kq = SL.chan_doan_mau(goi, 0, bb, "clean")
        truoc = {k: v.detach().clone() for k, v in goi.cnn(bb, kq["vong"][0]).state_dict().items()}
        cam = GT.grad_cam(goi, bb, kq["vong"], kq["cua_so"][3], kq["rpm"], kq["lop"])
        sau = goi.cnn(bb, kq["vong"][0]).state_dict()
        kq2 = SL.chan_doan_mau(goi, 0, bb, "clean")
        ok = {"hinh": cam.shape == (224, 224), "mien": bool(np.isfinite(cam).all() and cam.min() >= 0
                                                          and (abs(cam.max() - 1) < 1e-5 or cam.max() == 0)),
              "trong_so": all(torch.equal(truoc[k], sau[k]) for k in truoc),
              "du_doan": bool(np.array_equal(kq["cuoi"], kq2["cuoi"])),
              "grad": all(p.grad is None for p in goi.cnn(bb, kq["vong"][0]).parameters())}
        check(f"grad-cam {bb}: [224,224] trong [0,1], khong doi trong so, khong doi du doan, khong de lai gradient",
              all(ok.values()), f"{ok} max={cam.max():.3g}")
    kh = SL.chan_doan_mau(goi, rh, "resnet18", "clean")
    c5 = GT.grad_cam(goi, "resnet18", kh["vong"], kh["cua_so"][0], kh["rpm"], kh["lop"])
    yy, xx = np.mgrid[0:224, 0:224]
    gia = np.exp(-((yy - 111.5) ** 2 + (xx - 56) ** 2) / 200.0).astype(np.float32)      # dinh o giua truc tan so, 1/4 cua so
    v = GT.vung_tap_trung(gia)
    f_giua = float(np.sqrt(5400.0 * 50.0))
    check("grad-cam HUST (TB 5 vong) hop le; tom tat vung tap trung dung truc (dinh giua = TB nhan 50-5400 Hz, 1/4 cua so)",
          c5.shape == (224, 224) and np.isfinite(c5).all() and abs(v["tan_dinh"] / f_giua - 1) < 0.03
          and v["tan_thap"] < v["tan_dinh"] < v["tan_cao"] and abs(v["thoi_gian_dinh_ms"] - 56 / 223 * GT.THOI_GIAN_MS) < 1.0,
          json.dumps(v))


def t_app(out: Path, tmp: Path) -> None:
    print("\n[demo] giao dien (app.py + giao_dien/)")
    import app  # noqa: F401  (nap duoc, khong mo trinh duyet)
    from giao_dien import bieu_do as BD
    from giao_dien import bo_cuc
    from giao_dien import the_html as H
    from giao_dien import xu_ly as X
    goi = SL.GoiDemo(out)
    demo = bo_cuc.build(goi)
    check("app: dung duoc giao dien Gradio (sidebar, the ket qua)", demo is not None)
    tat_ca = X.loc_mau(goi)
    hust = X.loc_mau(goi, "HUST (máy khác)")
    binh = X.loc_mau(goi, "Tất cả", "Bình thường")
    check("bo loc mau: day du, loc theo bo / lop dung; gian 608 chua co mau -> rong",
          len(tat_ca) == len(goi.mau) and len(hust) == int((goi.mau.nguon == "hust").sum())
          and all(int(goi.mau.label_id.iloc[r]) == 0 for _, r in binh) and X.loc_mau(goi, "Giàn vật lý 608") == [])
    ra, xem = X.chay_mau(goi, "resnet18", 0, True, 0, "noise15", True)
    kq = xem["kq"]
    khoa = [k for k in ("tong_quan", "xac_suat", "dai", "song", "cwt", "cam", "chu_cam", "pho", "truy_vet", "cua_so")
            if k not in ra]
    check("chan doan mau: du cac o hien thi; ket luan + dap an + dong thuan cua so; ket luan = suy_luan",
          not khoa and SL.TEN_LOP[kq["lop"]] in ra["tong_quan"] and "Đáp án thật" in ra["tong_quan"]
          and "/22" in ra["tong_quan"] and np.array_equal(kq["cuoi"], SL.chan_doan_mau(goi, 0, "resnet18", "clean")["cuoi"]),
          ",".join(khoa))
    check("dai 22 cua so co 22 o, cua so mac dinh = cua so CNN tin nhat cho lop ket luan",
          ra["dai"].count('class="cs ') == 22 and ra["cua_so"] - 1 == int(np.asarray(kq["p_cua_so"])[:, kq["lop"]].argmax()))
    v = X.ve_cua_so(goi, xem, 5, False)
    check("doi cua so: ve lai song/CWT/dai, Grad-CAM tat thi khong tinh", 'cs lop' in v["dai"] and "Bật Grad-CAM" in v["chu_cam"])
    ra_n, xem_n = X.chay_mau(goi, "resnet18", 0, False, -5, "noise15", False)
    check("co nhieu: dang song ve ca tin hieu goc va sau tron nhieu", len(ra_n["song"].data) == 2 and len(ra["song"].data) == 1)
    loi = []
    for f in (lambda: X.chay_mau(goi, "resnet18", None, True, 0, "noise15"),
              lambda: X.chay_tep(goi, "resnet18", None, None, 12000, 1800, "Không rõ (chỉ dùng CNN)", None, None, None, 0,
                                 None, 5, True, 0, "noise15"),
              lambda: X.chay_tep(goi, "resnet18", "x.npz", None, None, 1800, "Không rõ (chỉ dùng CNN)", None, None, None, 0,
                                 None, 5, True, 0, "noise15"),
              lambda: X.chay_tep(goi, "resnet18", "x.npz", None, 12000, None, "Không rõ (chỉ dùng CNN)", None, None, None, 0,
                                 None, 5, True, 0, "noise15")):
        try:
            f()
            loi.append(False)
        except X.LoiDauVao as ex:
            loi.append(bool(ex.cach_sua))
    d = tmp / "tai_len_app"
    d.mkdir()
    np.savez(d / "ngan.npz", rung=np.random.default_rng(0).standard_normal(9000), fs=np.array(12000.0))
    try:
        X.chay_tep(goi, "resnet18", str(d / "ngan.npz"), None, 12000, 1800, "Không rõ (chỉ dùng CNN)", None, None, None, 0,
                   None, 5, True, 0, "noise15")
        loi.append(False)
    except X.LoiDauVao as ex:
        loi.append("ngắn" in str(ex) or "ngan" in str(ex))
    check("loi dau vao (chua chon mau, thieu tep / fs / rpm, tep qua ngan) -> LoiDauVao co huong dan sua",
          all(loi), str(loi))
    w, _ = goi.cua_so(0)
    x = np.r_[w[0], *[w[k, SL.HOP:] for k in range(1, SL.REC)]]
    x = np.r_[x, x, x]
    np.savez(d / "dai.npz", rung=x, fs=np.array(12000.0))
    rt, xt = X.chay_tep(goi, "resnet18", str(d / "dai.npz"), None, 12000, float(goi.mau.rpm.iloc[0]), "6205 (CWRU, đầu dẫn động)",
                        None, None, None, 0, None, 5, True, 0, "noise15", True)
    check("tep dai 3 ban ghi: bang 3 dong, dong thoi gian ban ghi, khong co dap an, co canh bao ngoai mien",
          len(rt["bang"]) == 3 and 'class="bg ' in rt["dai"] and "Không có nhãn" in rt["tong_quan"]
          and "ngoài miền" in rt["tong_quan"] and xt["ban_ghi"] is not None)
    h = H.loi("Tệp <script>", "sửa")
    check("HTML an toan: chuoi tu nguoi dung duoc escape", "<script>" not in h and "&lt;script&gt;" in h)
    BD.trong()
    check("bang do tin cay du 3 mo hinh", all(SL.TEN_MO_HINH[b] in H.bang_tin_cay("resnet18") for b in BBS))


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--giu-goi", default=None, help="chep goi demo gia lap ra thu muc nay (de mo thu giao dien)")
    a = ap.parse_args(argv)
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="aip491_demo_"))
    try:
        env = chuan_bi(tmp)
        n0 = len(OK)
        out = t_xuat(tmp, env)
        if a.giu_goi:
            shutil.copytree(out, a.giu_goi, dirs_exist_ok=True)
            print(f"da chep goi gia lap ra {a.giu_goi}")
        t_suy_luan(tmp, env, out)
        t_giai_thich(out)
        t_app(out, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSELFTEST DEMO PASS ({len(OK) - n0} kiem tra demo, {n0} kiem tra chuoi gia lap, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
