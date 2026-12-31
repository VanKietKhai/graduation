"""Cham he da khoa (3 CNN v8 + P3, gop 1:1) tren SDUST, may chua tung dung. Luat: quy_tac_sdust.json (khoa truoc khi cham).

  set AIP491_PIPELINE=<thu muc pipeline>
  1) python cham_sdust.py --kiem   ...   kiem moi SHA, tai lap P3, do toc do; KHONG in diem nao
  2) python cham_sdust.py --cham   ...   cham DUNG 1 LAN; mat dien giua chung thi chay lai dung lenh cu, phan da xong duoc giu
  tham so chung: --store <store_v41> --kho <store_sdust> --runs result --p3 result\\p3_pilot --noise-split noise_v8\\noise_split.json

Khong train, khong chinh gi: 15 best.pt phai trung SHA256 trong selection_v8.json, P3 phai trung P3_KHOA.json va tai lap >= 99,9%.
Ket qua: result_sdust/ (sdust_ket_qua.md, .csv, sdust_ci.csv, sdust_ban_ghi.csv.gz, SDUST_DA_CHAM.lock).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import engine

engine.add_pipeline_path(None)

import chi_so_ban_ghi as BG                         # noqa: E402
import p3_dac_trung as P                            # noqa: E402
import p3_hust as PH                                # noqa: E402
import p3_pilot as PP                               # noqa: E402
from hinh_hoc_vong_bi import fault_orders           # noqa: E402

HERE = Path(__file__).resolve().parent
LUAT = HERE / "quy_tac_sdust.json"
LOCK = "SDUST_DA_CHAM.lock"
SNRS = ["clean", 10, 5, 0, -5, -10]
KEY = ["snr", "file", "j"]
log = PP.log


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_code(p: Path) -> str:
    """SHA cua file code sau khi doi CRLF -> LF (Windows co the doi xuong dong khi tai ve)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lsm(a):
    return a - np.logaddexp.reduce(a, axis=-1, keepdims=True)


def chinh_tau(p, pi, tau):
    q = p * (1.0 / pi) ** tau                       # giong tn_chung.chinh_tau
    return q / q.sum(-1, keepdims=True)


# ---------------------------------------------------------------- kiem tra truoc khi cham
def kiem(a):
    from chia_nhieu import load_split
    from dataset import Store
    from p3_khoa_ci import lock_or_verify
    q = json.loads(LUAT.read_text(encoding="utf-8"))
    for f, h in q["sha_code"].items():
        if sha_code(HERE / f) != h:
            raise SystemExit(f"{f} khac ban da khoa trong quy_tac_sdust.json")
    kho, runs, p3 = Path(a.kho), Path(a.runs), Path(a.p3)
    for f, k in (("manifest.csv", "manifest_sha256"), ("windows.f32", "windows_sha256")):
        if sha(kho / f) != q["kho"][k]:
            raise SystemExit(f"{kho / f} khac kho da khoa")
    s8 = json.loads((runs / "selection_v8.json").read_text(encoding="utf-8"))
    nsp = load_split(a.noise_split)
    if not q["noise_split_sha256"] == s8["noise_split_sha256"] == [nsp["sha256"]]:      # ca hai file khoa ghi SHA dang danh sach
        raise SystemExit("noise_split.json khac ban da khoa")
    ds = {}
    for g in q["nhom"]:
        c = next(x for x in s8["candidates"] if x["group"] == g)
        ds[g] = [runs / f"{g}_r{r}" for r in range(5)]
        for r, d in enumerate(ds[g]):
            h = sha(d / "best.pt")
            if h != q["best_pt_sha256"][g][str(r)] or h != c["best_pt_sha256"][str(r)]:
                raise SystemExit(f"{d / 'best.pt'} khac SHA256 da khoa")
    lock_or_verify(p3, Path(a.p3_runs or a.runs))
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    log("moi SHA khop: code, kho SDUST, chia nhieu, 15 best.pt, P3")
    return q, ds, nsp, reg, Store(a.store), Store(str(kho))


def p3_mo_hinh(a, st, reg) -> dict:
    from cwt_core import SNR_LEVELS
    from dataset import pu_cap_mask
    PP.P_SNR = list(SNR_LEVELS)
    cap, old = pu_cap_mask(st.m), pd.read_csv(Path(a.p3) / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
    return {r: PH.refit_round(st, st.m, r, reg, Path(a.p3), cap, old)[:2] for r in range(5)}


# ---------------------------------------------------------------- CNN
def cnn(ds, st2, idx, pool, out: Path, batch: int, workers: int, thu: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Softmax tung cua so [3,5,6,N,4] va ty le lop luc train [3,5,4]. Luu cache tung lan chay de chay tiep khi bi ngat."""
    import torch
    from cwt_core import CLASSES, MorletCWT, windows_to_images
    from dataset import EvalSet
    from models import build_model
    from torch.utils.data import DataLoader
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cwt, st_l = MorletCWT(device=dev), engine.light_store(st2)
    rpm = torch.tensor(st2.m["rpm"].values.astype(np.float32))
    G, Pi = [], []
    for g, dd in ds.items():
        ms, pg, cfs = [], [], []
        for r, d in enumerate(dd):
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if c["recipe"] != "v8" or not c["hybrid"] or c.get("fault_feats"):
                raise SystemExit(f"{d.name}: khong phai cau hinh v8")
            w = c["train"]["windows_per_class"]
            pg.append([w[k] for k in CLASSES])
            m = build_model(c["backbone"], c["cbam"], pretrained=False, hybrid=True, fault=False).to(dev).eval()
            m.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=False)["model"])
            ms.append(m)
            cfs.append(c)
        amp = dev.type == "cuda" and all(engine.fp16_duoc(m) for m in ms)
        S = []
        for s in (SNRS[:1] if thu else SNRS):
            cf = out / "cache" / f"cnn_{g}_{s}.npy"
            if not thu and cf.is_file():
                S.append(np.load(cf))
                continue
            t0, X = time.time(), []
            dl = DataLoader(EvalSet(st_l, idx[:thu] if thu else idx, s, "p2", pool=pool), batch_size=batch, num_workers=workers)
            with torch.no_grad():
                for x, _, i in dl:
                    xd = x.to(dev)
                    img = windows_to_images(xd, cwt, already_normalized=True)
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                        X.append(torch.stack([torch.softmax(engine.forward(m, img, xd, rpm[i].to(dev)).float(), 1) for m in ms]).cpu().numpy())
            X = np.concatenate(X, 1)                                   # [5,N,4]
            if thu:
                n_cs = len(idx) * len(SNRS)
                log(f"  {g}: {thu} cua so x 5 mo hinh {time.time() - t0:.1f} s -> ca bai khoang {(time.time() - t0) / thu * n_cs / 60:.0f} phut")
            else:
                np.save(cf, X)
                log(f"  {g} SNR {s}: {X.shape[1]} cua so, {time.time() - t0:.0f} s")
            S.append(X)
        G.append(np.stack(S, 1))
        Pi.append(pg)
    Pi = np.array(Pi, float)
    return np.stack(G), Pi / Pi.sum(-1, keepdims=True)


# ---------------------------------------------------------------- P3
def dac_trung(st2, meta, rows, s, pool, orders) -> np.ndarray:
    from noise import eval_window_v8
    uid = st2.m["uid"].values
    get = lambda i: np.stack([eval_window_v8(np.asarray(st2.w[r], np.float64), uid[r], s, "p2", pool, 42) for r in rows[i]])
    F = P.features_for_records(get, meta["rpm"].values / 60.0, np.tile(np.asarray(orders, np.float32), (len(meta), 1)))
    if not np.isfinite(F).all():
        raise SystemExit("dac trung P3 co NaN: tan so loi vuot dai pho bao 1000 Hz")
    return F


def p3_logp(mdls, meta, F, Fk) -> np.ndarray:
    """log cua TB xac suat 5 vong. Fk = dac trung sach cua vong bi khoe SDUST (nen A) hoac None (nen B = nen gop train+val)."""
    T = pd.concat([meta.reset_index(drop=True), pd.DataFrame(F, columns=PP.FC)], axis=1)
    pr = np.zeros((len(T), 4))
    for mdl, cal in mdls.values():
        mdl.cal = cal if Fk is None else dict(cal, sdust=PH.base_A(Fk, cal))
        pr += np.exp(mdl.logp(T)) / len(mdls)
        mdl.cal = cal
    return np.log(np.clip(pr, 1e-12, None))


# ---------------------------------------------------------------- bang ban ghi va bao cao
def bang_ban_ghi(q, st2, mdls, G, Pi, meta, rows, nen, rows_nen, pool, idx, nhom) -> pd.DataFrame:
    vt = np.full(len(st2.m), -1)
    vt[idx] = np.arange(len(idx))
    pos = vt[rows]                                                    # [R,22] vi tri cua so trong G
    if (pos < 0).any():
        raise AssertionError("ban ghi co cua so khong duoc suy luan")
    gom = lambda pw: lsm(np.log(np.clip(pw, 1e-6, None))[:, pos].mean(2))      # [S,N,4] -> [S,R,4]
    A = {}
    for i, g in enumerate(nhom):
        A[g] = gom(G[i].mean(0)), gom(chinh_tau(G[i], Pi[i][:, None, None, :], q["tau"]).mean(0))
    hh = {k: fault_orders(*q["hinh_hoc"][k]) for k in ("do", "tai_lieu")}
    chinh, phu = q["hinh_hoc_chinh"], [k for k in hh if k != q["hinh_hoc_chinh"]][0]
    Fk = {k: dac_trung(st2, nen, rows_nen, "clean", pool, o) for k, o in hh.items()}
    out = []
    for si, s in enumerate(SNRS):
        F = {k: dac_trung(st2, meta, rows, s, pool, o) for k, o in hh.items()}
        lA, lB, lP = p3_logp(mdls, meta, F[chinh], Fk[chinh]), p3_logp(mdls, meta, F[chinh], None), p3_logp(mdls, meta, F[phu], Fk[phu])
        d = meta[["file", "j", "group", "label_id", "rpm"]].copy()
        d.insert(0, "snr", str(s))
        d["p3"], d["p3_nen_gop"], d["p3_hinh_hoc_phu"] = lA.argmax(1), lB.argmax(1), lP.argmax(1)
        d["luat"] = P.rule_predict(F[chinh])
        for i, g in enumerate(nhom):
            a, at = A[g][0][si], A[g][1][si]
            for ten, v in (("cnn", a), ("cnn_tau", at), ("gop", a + lA), ("gop_tau", at + lA), ("gop_nen_gop", a + lB), ("gop_hinh_hoc_phu", a + lP)):
                d[f"{ten}|{g}"] = v.argmax(1)
        out.append(d)
        log(f"  P3 SNR {s}: xong")
    return pd.concat(out, ignore_index=True)


HE = [("cnn", "CNN riêng"), ("p3", "P3 riêng"), ("gop", "CNN + P3 (chính)"), ("cnn_tau", "CNN, τ = 0,5"), ("gop_tau", "CNN + P3, τ = 0,5"),
      ("gop_nen_gop", "CNN + P3, không dùng nền khỏe của máy"), ("p3_nen_gop", "P3, không dùng nền khỏe của máy"),
      ("gop_hinh_hoc_phu", "CNN + P3, hình học phụ"), ("p3_hinh_hoc_phu", "P3, hình học phụ"), ("luat", "Luật vật lý, không học")]


def bao_cao(D: pd.DataFrame, q: dict, nhom: list[str]) -> tuple[str, pd.DataFrame, pd.DataFrame, dict]:
    cot = lambda he: [f"{he}|{g}" for g in nhom] if f"{he}|{nhom[0]}" in D else [he]
    y, c = D.label_id.values, D.snr.isin(BG.SNR_CHINH).values
    acc = lambda he, k: float(np.mean([(D[x].values[k] == y[k]).mean() for x in cot(he)]))
    rec = lambda he, l, k: float(np.mean([(D[x].values[k & (y == l)] == l).mean() for x in cot(he)]))
    f1 = lambda he, k: float(np.mean([engine.macro_f1(y[k], D[x].values[k]) for x in cot(he)]))
    rows = []
    for he, ten in HE:
        o = {"he": he, "ten": ten, "acc": acc(he, c), "macro_f1": f1(he, c)}
        o.update({f"recall_{l}": rec(he, i, c) for i, l in enumerate(BG.LOP)})
        o["acc_can_bang_lop"] = float(np.mean([o[f"recall_{l}"] for l in BG.LOP]))
        o.update({f"snr_{s}": acc(he, D.snr.values == str(s)) for s in SNRS})
        o.update({f"rpm_{int(v)}": acc(he, c & (D.rpm.values == v)) for v in sorted(set(D.rpm))})
        if len(cot(he)) > 1:
            o.update({f"mo_hinh_{g.split('_cbam')[0]}": float((D[f"{he}|{g}"].values[c] == y[c]).mean()) for g in nhom})
        rows.append(o)
    R = pd.DataFrame(rows)
    B = D[c][["group", "label_id"]].rename(columns={"group": "vong_bi"}).reset_index(drop=True)
    cc = [x for he in ("cnn", "p3", "gop", "gop_tau", "luat") for x in cot(he)]
    B = B.assign(**{x: (D[x].values[c] == y[c]).astype(float) for x in cc})
    tb = lambda he: (lambda t: np.mean([t[x] for x in cot(he)], axis=0))
    hieu = lambda u, v: (lambda t: tb(u)(t) - tb(v)(t))
    C = PH.boot_ci(B, {"CNN riêng": (tb("cnn"), cot("cnn")), "P3 riêng": (tb("p3"), cot("p3")), "CNN + P3": (tb("gop"), cot("gop")),
                       "CNN + P3, τ": (tb("gop_tau"), cot("gop_tau")), "Luật vật lý": (tb("luat"), cot("luat")),
                       "(CNN + P3) trừ CNN": (hieu("gop", "cnn"), cot("gop") + cot("cnn")),
                       "(CNN + P3) trừ P3": (hieu("gop", "p3"), cot("gop") + cot("p3"))})
    r = R.set_index("he")
    d1 = C[C.chi_so == "(CNN + P3) trừ CNN"].iloc[0]
    db, da = r.recall_ball.gop_tau - r.recall_ball.gop, r.acc.gop_tau - r.acc.gop
    kl = {"H1": bool(d1.ci_thap > 0), "H2": bool(db > 0 and da >= -0.01), "h1_hieu": float(d1.uoc_luong),
          "h1_ci": [float(d1.ci_thap), float(d1.ci_cao)], "h2_recall_ball": float(db), "h2_acc": float(da)}
    f = lambda x: f"{100 * x:.1f}".replace(".", ",")
    hang = float(np.bincount(y[c]).max() / c.sum())
    o = ["# SDUST (máy chưa từng dùng), chấm một lần", "",
         f"**CNN + P3 đúng {f(r.acc.gop)}% bản ghi** (CNN riêng {f(r.acc.cnn)}%, P3 riêng {f(r.acc.p3)}%, luôn đoán một lớp {f(hang)}%). "
         f"Trung bình 3 CNN, 4 mức nhiễu sạch/10/5/0 dB, {len(set(D.group))} vòng bi, {int((D.snr == 'clean').sum())} bản ghi mỗi mức nhiễu. "
         f"Hình học chính: {q['hinh_hoc_chinh']}.", "",
         f"- H1 (ghép tốt hơn CNN, khoảng tin cậy của hiệu không chứa 0): **{'ĐẠT' if kl['H1'] else 'KHÔNG ĐẠT'}**, hiệu {f(d1.uoc_luong)} điểm "
         f"[{f(d1.ci_thap)}; {f(d1.ci_cao)}].",
         f"- H2 (τ = 0,5 tăng recall bi, độ chính xác giảm không quá 1 điểm): **{'ĐẠT' if kl['H2'] else 'KHÔNG ĐẠT'}**, recall bi {f(db)} điểm, "
         f"độ chính xác {f(da)} điểm.", "",
         "| Hệ | Đúng (%) | Cân bằng lớp (%) | Macro-F1 (%) | Bình thường | Vòng ngoài | Vòng trong | Bi |", "|---|---|---|---|---|---|---|---|"]
    o += ["| " + " | ".join([x.ten, f(x.acc), f(x.acc_can_bang_lop), f(x.macro_f1)] + [f(x[f"recall_{l}"]) for l in BG.LOP]) + " |" for _, x in R.iterrows()]
    for tua, pre in (("mức nhiễu", "snr_"), ("tốc độ (v/ph)", "rpm_"), ("mô hình", "mo_hinh_")):
        cs = [k for k in R if k.startswith(pre)]
        o += ["", f"## Đúng (%) theo {tua}", "", "| Hệ | " + " | ".join(k[len(pre):] for k in cs) + " |", "|---|" + "---|" * len(cs)]
        o += [f"| {x.ten} | " + " | ".join(f(x[k]) for k in cs) + " |" for _, x in R.iterrows() if not pd.isna(x[cs[0]])]
    o += ["", f"## Khoảng tin cậy 95% (bootstrap theo vòng bi, phân tầng theo lớp, B = {PH.NBOOT}, seed {PH.BOOT_SEED})", "",
          "| Chỉ số | Ước lượng | 95% |", "|---|---|---|"]
    o += [f"| {x.chi_so} | {f(x.uoc_luong)} | [{f(x.ci_thap)}; {f(x.ci_cao)}] |" for _, x in C.iterrows()]
    o += ["", "Khoảng tin cậy rất thô: chỉ có 10 vòng bi, trong đó 1 vòng khỏe. Vòng khỏe đó vừa làm nền cho P3 (tải 0), vừa được chấm (tải 20/40/60), "
          "nên recall bình thường của P3 là lạc quan. CWRU trong tập train cũng ghi mã 6205."]
    return "\n".join(o) + "\n", R, C, kl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kiem", action="store_true")
    ap.add_argument("--cham", action="store_true")
    ap.add_argument("--store", required=True, help="store_v41 (de tai lap P3 va lay kho nhieu)")
    ap.add_argument("--kho", required=True, help="store_sdust")
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot")
    ap.add_argument("--p3-runs", default=None)
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--out", default="result_sdust")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    a = ap.parse_args(argv)
    if a.kiem == a.cham:
        raise SystemExit("chon dung 1 trong --kiem / --cham")
    from noise import NoisePool
    out = Path(a.out)
    lk = json.loads((out / LOCK).read_text(encoding="utf-8")) if (out / LOCK).is_file() else None
    if lk and "xong" in lk:
        raise SystemExit(f"{out / LOCK}: SDUST da cham xong, khong cham lai")
    q, ds, nsp, reg, st, st2 = kiem(a)
    m = st2.m
    pool = NoisePool.from_bank(st.bank, nsp, "test")
    idx = np.where(m.role.values == "sdust_test")[0]
    meta, rows = PP.make_records(m, idx)
    nen, rows_nen = PP.make_records(m, np.where(m.role.values == "sdust_nen")[0])
    if len(meta) != q["n_ban_ghi"] or set(nen.group) != {"sdust:NC"} or set(nen.file) & set(meta.file):
        raise SystemExit("so ban ghi hoac nen khoe khac luat")
    mdls = p3_mo_hinh(a, st, reg)
    if a.kiem:
        if lk is None:                                                 # chi do toc do tren cua so dau, khong in xac suat
            cnn(ds, st2, idx, pool, out, a.batch, 0, thu=a.batch * 2)
        print("\nKIEM TRA DAT. Chua cham gi. Buoc sau: chay lai lenh nay, doi --kiem thanh --cham (chi 1 lan).")
        return None
    (out / "cache").mkdir(parents=True, exist_ok=True)
    luat = sha_code(LUAT)
    if lk is None:
        lk = {"bat_dau": time.strftime("%Y-%m-%d %H:%M:%S"), "quy_tac_sha256": luat}
        (out / LOCK).write_text(json.dumps(lk, indent=1), encoding="utf-8")
    elif lk["quy_tac_sha256"] != luat:
        raise SystemExit("quy_tac_sdust.json da doi sau khi bat dau cham")
    G, Pi = cnn(ds, st2, idx, pool, out, a.batch, a.workers)
    D = bang_ban_ghi(q, st2, mdls, G, Pi, meta, rows, nen, rows_nen, pool, idx, q["nhom"])
    md, R, C, kl = bao_cao(D, q, q["nhom"])
    D.to_csv(out / "sdust_ban_ghi.csv.gz", index=False)
    R.to_csv(out / "sdust_ket_qua.csv", index=False)
    C.to_csv(out / "sdust_ci.csv", index=False)
    (out / "sdust_ket_qua.md").write_text(md, encoding="utf-8")
    lk.update({"xong": time.strftime("%Y-%m-%d %H:%M:%S"), "ket_luan": kl, "ban_ghi_sha256": sha(out / "sdust_ban_ghi.csv.gz")})
    (out / LOCK).write_text(json.dumps(lk, indent=1), encoding="utf-8")
    print(md)
    return kl


if __name__ == "__main__":
    main()
