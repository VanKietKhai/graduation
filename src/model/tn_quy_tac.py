"""GD0 - khoa quyet dinh va luat chon TRUOC khi do bat cu diem dev nao. Chay 1 lan; da co file thi chi kiem tra trung khop.
  python tn_quy_tac.py      -> result_tn/quy_tac.json
"""
import json
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent / "result_tn"
W = [0.0, 0.25, 0.5, 0.75, 1.0]
ALPHA = [0.0, 0.25, 0.5, 0.75, 1.0]
TAU = [0.0, 0.5, 1.0]
Q = [0.95, 0.99, 1.0]
HOA, TM_GIAM, DEV_TANG, NHAM_TANG = 0.005, 0.01, 0.02, 0.05
DELTA_RPM = [0.5, 1, 2, 3, 5]
SEED = 2026
DAC_TRUNG_T1 = ["bsao_luoc_bpfo", "bsao_luoc_bpfi", "bsao_luoc_2bsf", "logkurt_bsao", "logkurt_cuaso", "crest", "log_rms"]

QUY_TAC = {
    "quyet_dinh": {
        "1_dev": "chon tren hust_adapt cheo 6204<->6205; hust_test cham dung 1 lan o GD7",
        "2_luat_nhan": "dong y muc 5 cua ke hoach",
        "3_GD6": "khong train trong dot nay; chi de xuat lai neu recall ball D1 (TB 6 SNR) cua he chon < 0.5",
        "4_gian_608": "chua co du lieu -> GD9 cho"},
    "dev": {"D1": "nen/thich nghi 6204, do 6205", "D2": "nen/thich nghi 6205, do 6204", "diem": "TB(D1, D2), TB 6 SNR, TB 3 CNN; accuracy ban ghi 22 cua so",
            "nhieu_do": "v8val: 1/2 kho val that + 1/2 nhieu mau, seed 2026", "nhieu_thich_nghi": "v9tr: 1/2 kho train that + 1/2 nhieu mau, seed 2026",
            "CNN": "TB softmax 5 vong", "P3": "TB xac suat 5 vong, nen A = normal sach cua vong bi kia"},
    "trong_mien": "fold val tung vong (ab_phieu_p3/val_cnn + cache), acc deu bo, TB 6 SNR, 5 vong, 3 CNN; nen P3 = train+val nhu pilot",
    "moc": "G0 = lsm(TB log p CNN) + log p P3, nen A, 1:1",
    "GD2": {"G1": {"w": W}, "G2": "normal: log pc(N)+lp3(N); loi k: log(1-pc(N))+lp3(k)"},
    "GD3": {"tang1": {"dac_trung": DAC_TRUNG_T1, "diem": "TB z^2", "q": Q, "loo": "bo 1 ban ghi (ca cac ban nhieu cua no)",
                      "nen": {"S": "chi ban ghi khoe sach (dung ke hoach)",
                              "N": "THEM so voi ke hoach, chot truoc khi do: ban ghi khoe sach + tron nhieu kho train o 5 SNR"},
                      "san_sd": "0.1 x sd nen gop (nhu base_A)", "trong_mien": "nen = normal train cua cung bo; < 5 ban ghi -> nen gop train"},
            "tang2": {"a": "P3 bo cot normal", "b": "luat luoc lon nhat", "c": {"P3 + w*CNN tren 3 lop loi, w": W[1:]}},
            "rpm": {"delta_%": DELTA_RPM, "sut_manh": "acc TB +-2% giam > 0.05 so voi 0%", "noi": "chi khi sut manh: PEAK_REL 0.03, ap cho tang 1 + tang 2b"}},
    "GD4": {"alpha": ALPHA, "BN": "resnet18, efficientnet_b0; alpha rieng tung backbone; convnext giu nguyen",
            "FS": "feat_mu/feat_sd ca 3 backbone, alpha rieng", "trong_mien": "khong doi (chi dung thong ke moi tren may la)"},
    "GD5": {"tau": TAU, "chon": "acc D1, cung rang buoc", "ban_ghi_44": "chi bao cao -5/-10 dB"},
    "chon": {"rang_buoc": f"trong mien giam <= {TM_GIAM}; bao nham normal dev tang <= {NHAM_TANG} so voi G0", "toi_uu": "diem dev cao nhat",
             "hoa": HOA, "khi_hoa": "don gian hon truoc (w=1 / alpha nho / tau nho / G0>G1>G2; tang 2: b, a, c; nen S truoc N; q lon truoc)",
             "khong_ung_vien_nao_dat": "lay diem dev cao nhat, danh dau KHONG NHAN, van bao cao"},
    "nhan": {"dev_tang >=": DEV_TANG, "trong_mien_giam <=": TM_GIAM, "bao_nham_tang <=": NHAM_TANG},
    "he_chinh_thuc": "trong cac thay doi duoc nhan, diem dev cao nhat (hoa: G1, G2, FS, BN, tau, hai tang); khong co -> giu G0",
    "chi_tham_chieu": ["CNN rieng", "P3 A", "P3 B", "G0 nen B", "luat vat ly"],
    "khai_bao": "6206-6208 da bi xem 2 lan truoc va phan tich 23/12 da nhin; lan cham nay la lan 3",
    "seed": SEED}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f = OUT / "quy_tac.json"
    q = json.loads(json.dumps(QUY_TAC))
    if f.is_file():
        old = json.loads(f.read_text(encoding="utf-8")); old.pop("thoi_diem")
        assert old == q, "quy_tac.json da khoa khac voi code"
        print("quy tac trung khop")
    else:
        f.write_text(json.dumps(dict(q, thoi_diem=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False), encoding="utf-8")
        print("da khoa", f)
