"""Thi nghiem bo sung A + B: giam phieu P3 khi ban ghi bi nhieu manh. He cuoi (v8 + P3, 1:1) khong doi.

  diem = log_softmax(TB log p 22 cua so CNN) + w * log p_P3,  0 <= w <= 1
  B  (chinh): w = 1 - (1 - w_thap) * q, q = xac suat nhieu manh (-5/-10 dB) doan tu 57 dac trung P3 da chuan hoa nen khoe
  A  (phu)  : w co dinh (tuong duong nhiet do T = 1/w cho P3)
  AB (phu)  : w = w_cao - (w_cao - w_thap) * q
  TRAN      : nhu B nhung biet truoc muc nhieu that, khong dung duoc khi chay that

Moi vong chon w bang fold val cua chinh vong do. Khong gop val cua 5 vong: fold val cua vong r la fold test cua vong r + 1.

  set AIP491_PIPELINE=<thu muc pipeline>
  python gop_theo_nhieu.py --chuan-bi --mot-run --store <store_v41> --noise-split noise_v8\\noise_split.json   # do thoi gian
  python gop_theo_nhieu.py --chuan-bi --store <store_v41> --noise-split noise_v8\\noise_split.json
  python gop_theo_nhieu.py --chon     --store <store_v41> --noise-split noise_v8\\noise_split.json
  python gop_theo_nhieu.py --cham     --store <store_v41> --noise-split noise_v8\\noise_split.json
Ghi vao <runs>/ab_phieu_p3: ab_quy_tac.json, val_cnn/, cache/, ab_da_chot.json, ab_ket_qua.md/.csv, ab_ci.csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import engine

engine.add_pipeline_path(None)

import chi_so_ban_ghi as BG                         # noqa: E402
import ghep_ensemble as GE                          # noqa: E402
import hieu_chinh_khoe as HK                        # noqa: E402
import p3_dac_trung as P                            # noqa: E402
import p3_hust as PH                                # noqa: E402
import p3_pilot as PP                               # noqa: E402
from hinh_hoc_vong_bi import orders_for_rows        # noqa: E402

KEY = ["snr", "file", "j"]
SNRS = ["clean", 10, 5, 0, -5, -10]
MANH = ("-5", "-10")
LUOI = (0.0, 0.25, 0.5, 0.75, 1.0)
HOA = 0.005
SEED, SEED_TEST = 2026, 42
LAM = 1e-2
AUC_MIN, NHAM_MAX = 0.85, 0.10
DAT, GHI_NHAN, GIU_CHINH, GIU_M5 = 0.621, 0.598, 0.773, 0.718
LECH_VAL = 0.005
TRUNG_MIN = 0.999
NBOOT = 2000
PA = ("B", "A", "AB", "TRAN")
QUY_TAC_F, CHOT_F, KHOA_F = "ab_quy_tac.json", "ab_da_chot.json", "AB_DA_CHAM.lock"
QUY_TAC = {
    "phuong_an_chinh": "B", "luoi_w": list(LUOI), "hoa": HOA, "nhieu_manh": list(MANH), "lam": LAM, "seed": SEED,
    "chon": "moi vong tu chon tren fold val cua minh; accuracy ban ghi deu bo, TB 6 SNR va 3 CNN; hoa thi lay w lon hon",
    "cong_dung": {"auc_-10_vs_sach..0 (TB 5 vong) >=": AUC_MIN, "ty_le sach..0 co q > .5 (TB 5 vong) <=": NHAM_MAX},
    "luat": {"dat_-10 >=": DAT, "ghi_nhan_-10 >=": GHI_NHAN, "giu_sach..0 >=": GIU_CHINH, "giu_-5 >=": GIU_M5},
    "ghi_chu": "phan tich bo sung, dat nguong sau khi da biet diem test cua he 1:1; khong doi he cuoi; HUST chi bao cao"}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- toan
def trong_so(pa: str, ts, q: np.ndarray) -> np.ndarray:
    """ts: w_thap (B, TRAN), w (A) hoac (w_cao, w_thap) (AB)."""
    if pa == "A":
        return np.full(len(q), float(ts))
    cao, thap = ts if pa == "AB" else (1.0, ts)
    return cao - (cao - thap) * q


def gop(a: np.ndarray, lp3: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (a + w[:, None] * lp3).argmax(1)


def ung_vien(pa: str) -> list:
    """Xep theo thu tu uu tien khi hoa: phieu P3 lon nhat truoc."""
    if pa != "AB":
        return sorted(LUOI, reverse=True)
    return sorted([(c, t) for c, t in itertools.product(LUOI, LUOI) if t <= c], key=lambda x: (-(x[0] + x[1]), -x[0]))


def chon_ts(diem: dict):
    best = max(diem.values())
    return next(t for t, s in diem.items() if s >= best - HOA - 1e-12)


def fit_nhieu(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Hoi quy logistic L2, LBFGS."""
    import torch
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = torch.tensor(np.clip((X - mu) / sd, -10, 10), dtype=torch.float64)
    t, v = torch.tensor(y, dtype=torch.float64), torch.tensor(w / w.sum(), dtype=torch.float64)
    th = torch.zeros(Z.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        e = torch.nn.functional.binary_cross_entropy_with_logits(Z @ th[:-1] + th[-1], t, reduction="none")
        loss = (e * v).sum() + LAM * th[:-1].pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return {"mu": mu, "sd": sd, "th": th.detach().numpy()}


def doan_nhieu(h: dict, X: np.ndarray) -> np.ndarray:
    z = np.clip((X - h["mu"]) / h["sd"], -10, 10) @ h["th"][:-1] + h["th"][-1]
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def auc(q1: np.ndarray, q0: np.ndarray) -> float:
    r = pd.Series(np.r_[q1, q0]).rank().to_numpy()
    n1, n0 = len(q1), len(q0)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def can_bang(D: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Moi cap (bo du lieu, nhieu manh/nhe) co tong trong so bang nhau."""
    k = D.dataset.astype(str) + "|" + pd.Series(y.astype(int).astype(str), index=D.index)
    return 1.0 / k.map(k.value_counts()).to_numpy(float)


# ---------------------------------------------------------------- du lieu
class Nen:
    """Store, ban chia nhieu, pilot P3 da khoa, 15 run v8 da khoa."""

    def __init__(self, a):
        from chia_nhieu import load_split
        from cwt_core import SNR_LEVELS
        from dataset import Store, pu_cap_mask
        from p3_khoa_ci import KHOA, lock_or_verify
        self.runs, self.p3 = Path(a.runs), Path(a.p3)
        self.out = Path(a.out or self.runs / "ab_phieu_p3")
        self.out.mkdir(parents=True, exist_ok=True)
        if not (self.p3 / KHOA).is_file():
            raise SystemExit(f"chua co {self.p3 / KHOA}")
        lock_or_verify(self.p3, Path(a.p3_runs or a.runs))
        self.reg = json.loads((self.p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
        PP.P_SNR = list(SNR_LEVELS)
        self.nsp = load_split(a.noise_split)
        self.groups = GE.final_groups(self.runs)
        self.st = Store(a.store)
        self.m = self.st.m
        self.cap = pu_cap_mask(self.m)
        self.old = pd.read_csv(self.p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str})
        self.sub = f"{self.reg['params_sha'][:10]}_{self.nsp['sha256'][:10]}"
        self.p3_p2 = Path(a.p3_p2)
        self._pools = None

    def pools(self) -> dict:
        if self._pools is None:
            from chia_nhieu import ensure_pools
            self._pools = ensure_pools(self.st.bank, self.nsp, self.runs / "_noise_v8", roles=("train", "val"), log=log)
        return self._pools

    def ban_ghi(self, r: int, tap: str):
        from dataset import round_split
        i = round_split(self.m, r)[tap]
        return PP.make_records(self.m, i if tap == "test" else i[self.cap[i]])

    def cache(self, r: int) -> Path:
        d = self.out / "cache" / f"r{r}_{self.sub}"
        d.mkdir(parents=True, exist_ok=True)
        return d


def ghi_quy_tac(out: Path) -> None:
    f = out / QUY_TAC_F
    q = json.loads(json.dumps(QUY_TAC))
    if f.is_file():
        old = PH._json(f)
        if {k: old.get(k) for k in q} != q:
            raise SystemExit(f"{f} da chot voi quy tac KHAC -> dung")
        return
    f.write_text(json.dumps(dict(q, thoi_diem=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False), encoding="utf-8")


def dac_trung(N: Nen, meta: pd.DataFrame, rows: np.ndarray, snr_rec, kind: str, pool, cf: Path) -> np.ndarray:
    """57 dac trung P3 cua tung ban ghi, tron nhieu v8 (kind: v8val / v9tr, seed 2026), snr_rec: SNR tung ban ghi."""
    from noise import eval_window_v8
    if cf.is_file():
        F = np.load(cf)["F"]
        if len(F) == len(meta):
            return F
        raise SystemExit(f"{cf} co {len(F)} ban ghi, can {len(meta)}: cache cua store khac")
    uid, w = N.m["uid"].values, N.st.w
    t0 = time.time()
    F = P.features_for_records(
        lambda i: np.stack([eval_window_v8(np.asarray(w[q], np.float64), uid[q], snr_rec[i], kind, pool, SEED) for q in rows[i]]),
        meta["rpm"].values / 60.0, orders_for_rows(meta.dataset.values, meta.group.values))
    np.savez(cf, F=F)
    log(f"  {cf.parent.name}/{cf.stem}: {len(meta)} ban ghi, {time.time() - t0:.0f} s")
    return F


def bang(meta: pd.DataFrame, F: np.ndarray, snr) -> pd.DataFrame:
    d = meta.reset_index(drop=True).copy()
    d["snr"] = [str(s) for s in snr] if not np.isscalar(snr) else str(snr)
    return pd.concat([d, pd.DataFrame(F, columns=PP.FC)], axis=1)


def p3_val(N: Nen, r: int) -> pd.DataFrame:
    meta, rows = N.ban_ghi(r, "val")
    return pd.concat([bang(meta, dac_trung(N, meta, rows, [s] * len(meta), "v8val", N.pools()["val"], N.cache(r) / f"val_{s}.npz"), s)
                      for s in SNRS], ignore_index=True)


def p3_train(N: Nen, r: int) -> pd.DataFrame:
    """Ban ghi train de hoc bo doan nhieu: 4 ban cua pilot (sach + 3 nhieu mau) + 2 ban nhieu kho train, SNR rut khong lap."""
    from noise import fixed_rng
    meta, rows = N.ban_ghi(r, "train")
    prm = N.reg["params"]
    cdir = N.p3 / "cache" / f"r{r}_{N.reg['params_sha'][:10]}"
    T0 = PP.split_features(N.st, meta, rows, [(f"train{c}", None, f"train{c}") for c in range(prm["train_copies"] + 1)], prm["seed"], cdir)
    hv = np.array([fixed_rng(f"{f}/{j}", "ab_train", "colored", SEED).permutation(len(SNRS))[:2] for f, j in zip(meta.file, meta.j)])
    out = [T0[list(meta.columns) + ["snr"] + PP.FC]]
    for c in range(2):
        s = [SNRS[k] for k in hv[:, c]]
        out.append(bang(meta, dac_trung(N, meta, rows, s, "v9tr", N.pools()["train"], N.cache(r) / f"train_that{c}.npz"), s))
    return pd.concat(out, ignore_index=True)


def chay_cnn(N: Nen, d: Path, idx: np.ndarray, batch: int, workers: int) -> pd.DataFrame:
    """Xac suat CNN tren cac cua so val, 6 SNR, nhieu kho val (kieu v8val, cung seed voi luc train)."""
    import torch
    from cwt_core import CLASSES
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = HK._load(d, dev)
    if cfg.get("noise_split_sha256") != N.nsp["sha256"] or int(cfg["seed"]) != SEED:
        raise SystemExit(f"{d.name}: ban chia nhieu hoac seed khac luc train")
    _, pr, y, R, S = HK.embed(model, engine.light_store(N.st), idx, SNRS, "v8val", N.pools()["val"], dev, batch, workers, SEED)
    D = pd.DataFrame({"uid": N.m["uid"].values[R], "label_id": y, "snr": [str(SNRS[k]) for k in S]})
    D[[f"p_{c}" for c in CLASSES]] = pr
    return D


def lech_lich_su(d: Path, D: pd.DataFrame) -> float:
    """|macro-F1 val tinh lai - val_f1_ema trong history.csv o epoch cua best.pt|, cung cac muc SNR luc train."""
    import torch
    cfg = PH._json(d / "config.json")
    ep = torch.load(d / "best.pt", map_location="cpu", weights_only=False)["epoch"]
    h = pd.read_csv(d / "history.csv").drop_duplicates("epoch", keep="last").set_index("epoch")
    f = [engine.macro_f1(g.label_id.values, g[BG.PC].to_numpy().argmax(1))
         for s in engine.parse_snrs(cfg.get("val_snr", "10,0,-10")) for g in [D[D.snr == str(s)]]]
    return abs(float(np.mean(f)) - float(h.loc[ep, "val_f1_ema"]))


# ---------------------------------------------------------------- buoc 1
def chuan_bi(a) -> None:
    from dataset import round_split
    N = Nen(a)
    if (N.out / CHOT_F).exists():
        raise SystemExit(f"{N.out / CHOT_F} da co: w da chot")
    ghi_quy_tac(N.out)
    dirs = HK._v8_runs(N.runs, N.groups)
    vd = N.out / "val_cnn"
    vd.mkdir(exist_ok=True)
    viec = [(g, r) for g in N.groups for r in sorted(dirs[g])]
    for k, (g, r) in enumerate(viec[:1] if a.mot_run else viec):
        f = vd / f"{g}_r{r}.csv.gz"
        if f.is_file():
            log(f"da co {f.name}")
            continue
        t0 = time.time()
        i = round_split(N.m, r)["val"]
        D = chay_cnn(N, dirs[g][r], i[N.cap[i]], a.batch, a.workers)
        e = lech_lich_su(dirs[g][r], D)
        if e > LECH_VAL:
            raise SystemExit(f"{g}_r{r}: macro-F1 val lech lich su train {e:.4f} > {LECH_VAL} -> dung")
        tmp = f.with_name("tam_" + f.name)
        D.to_csv(tmp, index=False)
        tmp.replace(f)
        log(f"[{k + 1}/{len(viec)}] {g}_r{r}: {len(D)} anh, lech lich su {e:.4f}, {time.time() - t0:.0f} s")
    for r in ([0] if a.mot_run else range(5)):
        p3_val(N, r)
        p3_train(N, r)
    log("xong mot run: xem thoi gian o tren" if a.mot_run else "xong --chuan-bi; tiep theo: --chon")


# ---------------------------------------------------------------- buoc 2
def bo_doan(N: Nen, r: int, cal: dict) -> dict:
    T = p3_train(N, r)
    y = T.snr.isin(MANH).to_numpy(float)
    return fit_nhieu(PP.apply_calib(T, cal), y, can_bang(T, y))


def diem_val(V: pd.DataFrame, A: dict, lp3: np.ndarray, q: np.ndarray, pa: str) -> dict:
    out = {}
    ix = [np.where(V.snr.values == str(s))[0] for s in SNRS]
    subs = [V.iloc[i] for i in ix]
    for t in ung_vien(pa):
        w = trong_so(pa, t, q)
        out[t] = float(np.mean([PP.acc_deu(b, gop(a_[i], lp3[i], w[i])) for a_ in A.values() for i, b in zip(ix, subs)]))
    return out


def chon(a) -> dict:
    from dataset import round_split
    N = Nen(a)
    if (N.out / CHOT_F).exists():
        raise SystemExit(f"{N.out / CHOT_F} da co: khong chon lai")
    ghi_quy_tac(N.out)
    vong, sha = {}, {}
    for r in range(5):
        mdl, cal, tl = PH.refit_round(N.st, N.m, r, N.reg, N.p3, N.cap, N.old)
        te = set(N.m["group"].values[round_split(N.m, r)["test"]])
        V = p3_val(N, r)
        if te & (set(cal["_groups"]) | set(V.group) | set(N.ban_ghi(r, "train")[0].group)):
            raise SystemExit(f"ro ri: vong bi test vong {r} co trong train/val/nen khoe")
        h = bo_doan(N, r, cal)
        q = doan_nhieu(h, PP.apply_calib(V, cal))
        lp3 = mdl.logp(V)
        A = {}
        for g in N.groups:
            f = N.out / "val_cnn" / f"{g}_r{r}.csv.gz"
            if not f.is_file():
                raise SystemExit(f"thieu {f}: chay --chuan-bi truoc")
            sha[f.name] = PH.sha(f)
            A[g] = GE.align(V, PP.v6_records(pd.read_csv(f, dtype={"snr": str})), f.name)
        nhe = ~V.snr.isin(MANH).values
        qt = V.snr.isin(MANH).to_numpy(float)
        x = {"auc": auc(q[V.snr.values == "-10"], q[nhe]), "bao_nham": float((q[nhe] > .5).mean()),
             "bat_-10": float((q[V.snr.values == "-10"] > .5).mean()), "bat_-5": float((q[V.snr.values == "-5"] > .5).mean()),
             "nen_khoe": cal["_info"], "p3_tai_lap": tl["ty_le_trung"], "chon": {}, "diem_val": {},
             "bo_doan": {k: v.tolist() for k, v in h.items()}}
        for pa in PA:
            s = diem_val(V, A, lp3, qt if pa == "TRAN" else q, pa)
            x["chon"][pa] = chon_ts(s)
            x["diem_val"][pa] = {str(k): round(v, 4) for k, v in s.items()}
        vong[str(r)] = x
        log(f"vong {r}: AUC {x['auc']:.3f}, bao nham {x['bao_nham']:.3f}, bat -5/-10 dB {x['bat_-5']:.2f}/{x['bat_-10']:.2f}, "
            f"chon {x['chon']}, val B {x['diem_val']['B']}")
    m_auc, m_nham = (float(np.mean([x[k] for x in vong.values()])) for k in ("auc", "bao_nham"))
    ok = m_auc >= AUC_MIN and m_nham <= NHAM_MAX
    res = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"), "di_tiep": bool(ok), "auc_tb": m_auc, "bao_nham_tb": m_nham, "vong": vong,
           "val_cnn_sha256": sha, "quy_tac_sha256": PH.sha(N.out / QUY_TAC_F), "code_sha": engine.code_sha()}
    (N.out / CHOT_F).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"AUC TB {m_auc:.3f} (can >= {AUC_MIN}), bao nham TB {m_nham:.3f} (can <= {NHAM_MAX}) -> "
        + ("DI TIEP: chay --cham" if ok else "DUNG, khong mo test") + f"; da khoa {CHOT_F}")
    return res


# ---------------------------------------------------------------- buoc 3
def bo_doan_khoa(x: dict) -> dict:
    return {k: np.array(v) for k, v in x["bo_doan"].items()}


def cot(groups) -> list[str]:
    return [f"{c}|{g}" for g in groups for c in ("cnn", "goc") + PA] + ["p3"]


def boot(D: pd.DataFrame, cols, snrs) -> dict:
    """Accuracy deu bo, TB vong (cac SNR gop trong tang vi cung so ban ghi); phan tu 0 = uoc luong diem, con lai = bootstrap vong bi trong tang (vong, bo)."""
    from p3_khoa_ci import draw_weights
    D = D[D.snr.isin(snrs)]
    B = D.assign(**{c: (D[c].values == D.label_id.values).astype(float) for c in cols}).groupby("group").agg(
        round=("round", "first"), dataset=("dataset", "first"), n=("label_id", "size"), **{c: (c, "sum") for c in cols}).reset_index()
    B = B.rename(columns={"group": "vong_bi"})
    W = np.vstack([np.ones(len(B)), draw_weights(B, NBOOT, SEED)])
    out = {}
    for c in cols:
        vong = []
        for _, b in B.groupby("round"):
            bo = [(W[:, i] @ B[c].values[i]) / (W[:, i] @ B.n.values[i]) for i in (x.index.to_numpy() for _, x in b.groupby("dataset"))]
            vong.append(np.mean(bo, 0))
        out[c] = np.mean(vong, 0)
    return out


def dong_ci(ten: str, v: np.ndarray) -> dict:
    return {"chi_so": ten, "uoc_luong": float(v[0]), "ci_thap": float(np.percentile(v[1:], 2.5)),
            "ci_cao": float(np.percentile(v[1:], 97.5)), "p_le_0": float((v[1:] <= 0).mean())}


def ket_luan(d10: float, d5: float, chinh: float) -> str:
    if chinh < GIU_CHINH or d5 < GIU_M5 or d10 < GHI_NHAN:
        return "KHONG DAT"
    return "DAT" if d10 >= DAT else "GHI NHAN"


def trong_mien(N: Nen, chot: dict) -> tuple[pd.DataFrame, dict]:
    from noise import NoisePool
    from p3_giao_thuc2 import test_p2_features
    pool = NoisePool.from_bank(N.st.bank, N.nsp, "test")
    recs, cals = [], {}
    for r in range(5):
        x = chot["vong"][str(r)]
        mdl, cal, _ = PH.refit_round(N.st, N.m, r, N.reg, N.p3, N.cap, N.old)
        cals[r] = cal
        cdir = N.p3_p2 / "cache" / f"r{r}_{N.sub}"
        meta, rows = N.ban_ghi(r, "test")
        T = test_p2_features(N.st, meta, rows, pool, SNRS, cdir if cdir.is_dir() else N.cache(r))
        lp3 = mdl.logp(T)
        q = doan_nhieu(bo_doan_khoa(x), PP.apply_calib(T, cal))
        qt = T.snr.isin(MANH).to_numpy(float)
        D = T[KEY + ["dataset", "group", "label_id"]].assign(round=r, q=q, p3=lp3.argmax(1))
        for g in N.groups:
            f = N.runs / f"{g}_r{r}" / "preds_test_p2.csv.gz"
            A = GE.align(T, PP.v6_records(pd.read_csv(f, dtype={"snr": str})), f"{g}_r{r}")
            D[f"cnn|{g}"], D[f"goc|{g}"] = A.argmax(1), gop(A, lp3, np.ones(len(T)))
            for pa in PA:
                D[f"{pa}|{g}"] = gop(A, lp3, trong_so(pa, x["chon"][pa], qt if pa == "TRAN" else q))
        recs.append(D)
    return pd.concat(recs, ignore_index=True), cals


def kiem_tra_goc(N: Nen, D: pd.DataFrame) -> float:
    """w = 1 phai ra dung du doan da cong bo cua he 1:1 (p3_p2_ban_ghi_test.csv.gz)."""
    f = N.p3_p2 / "p3_p2_ban_ghi_test.csv.gz"
    O = pd.read_csv(f, dtype={"snr": str})
    thap = 1.0
    for g in N.groups:
        M = D[KEY + ["round", f"goc|{g}", f"cnn|{g}"]].merge(O[O.group == g][KEY + ["round", "gop", "cnn"]], on=KEY + ["round"])
        same = float(((M[f"goc|{g}"] == M.gop) & (M[f"cnn|{g}"] == M.cnn)).mean()) if len(M) == len(D) else 0.0
        thap = min(thap, same)
    if thap < TRUNG_MIN:
        raise SystemExit(f"w = 1 khong tai lap he 1:1 trong {f} ({thap:.4f}) -> dung, chua cham")
    log(f"w = 1 trung he 1:1 da cong bo: {thap * 100:.2f}%")
    return thap


def tb(acc: dict, c: str, groups) -> np.ndarray:
    return np.mean([acc[f"{c}|{g}"] for g in groups], 0)


def hust(N: Nen, chot: dict, cals: dict) -> pd.DataFrame | None:
    """Tinh lai tu log p va dac trung P3 da luu. P3 = TB 5 vong (nen A), w = TB w cua 5 vong."""
    from noise import NoisePool
    from p3_giao_thuc2 import test_p2_features
    ph = N.runs / "p3_hust"
    lk, rg = PH._json(ph / PH.LOCK3), PH._json(ph / PH.REG)
    if lk is None or "done" not in lk:
        log("[HUST] chua co P3_HUST_DA_CHAM.lock -> bo qua")
        return None
    if PH.sha(ph / PH.LOGP) != rg["logp_sha256"]:
        raise SystemExit(f"{ph / PH.LOGP} da doi sau khi chot")
    cdir = ph / "cache" / f"hust_{N.sub}"
    if not (cdir / "adapt_normal_clean.npz").is_file():
        log(f"[HUST] khong co cache {cdir} -> bo qua")
        return None
    from dataset import round_split
    meta, rows = PP.make_records(N.m, round_split(N.m, 0)["hust_test"])
    T = test_p2_features(N.st, meta, rows, NoisePool.from_bank(N.st.bank, N.nsp, "test"), SNRS, cdir)
    Fa = np.load(cdir / "adapt_normal_clean.npz")["F"]
    L = T[KEY].merge(pd.read_csv(ph / PH.LOGP, dtype={"snr": str}), on=KEY, how="left")
    if L[PH.LA].isna().any().any():
        raise SystemExit("HUST: ban ghi dac trung va log p khong khop")
    lp3 = L[PH.LA].to_numpy(float)
    Q = {r: doan_nhieu(bo_doan_khoa(chot["vong"][str(r)]), PP.apply_calib(T, dict(cal, hust=PH.base_A(Fa, cal)))) for r, cal in cals.items()}
    qt = T.snr.isin(MANH).to_numpy(float)
    D = T[KEY + ["dataset", "group", "label_id"]].assign(vong_bi=T.group, q=np.mean(list(Q.values()), 0), p3=lp3.argmax(1))
    D["_i"] = np.arange(len(D))
    out = None
    for g in N.groups:
        V = PP.v6_records(pd.read_csv(N.runs / "hust" / g / "preds_hust_p2.csv.gz", dtype={"snr": str}))
        if out is None:
            out = D[D.snr.isin(set(V.snr))].reset_index(drop=True)
        i = out["_i"].values
        A = GE.align(out, V, f"HUST {g}")
        out[f"cnn|{g}"], out[f"goc|{g}"] = A.argmax(1), gop(A, lp3[i], np.ones(len(i)))
        for pa in PA:
            w = np.mean([trong_so(pa, chot["vong"][str(r)]["chon"][pa], qt if pa == "TRAN" else Q[r]) for r in cals], 0)
            out[f"{pa}|{g}"] = gop(A, lp3[i], w[i])
    R = pd.read_csv(ph / "p3_hust_ket_qua.csv", dtype={"snr": str}).set_index(["group", "snr"])["gopa_acc"]
    for g in N.groups:
        for s, b in out.groupby("snr"):
            if abs((b[f"goc|{g}"] == b.label_id).mean() - R[(g, s)]) > 1e-9:
                raise SystemExit(f"HUST {g} {s}: w = 1 khong ra diem da cong bo -> dung")
    return out


TEN = {"cnn": "CNN rieng", "goc": "He cuoi 1:1", "B": "**B (chinh)**", "A": "A", "AB": "A + B", "TRAN": "Tran (biet truoc nhieu)"}


def cham(a) -> dict:
    N = Nen(a)
    chot = PH._json(N.out / CHOT_F)
    if chot is None:
        raise SystemExit(f"chua co {CHOT_F}: chay --chon truoc")
    if not chot["di_tiep"]:
        raise SystemExit("cong dung tren val khong dat: khong mo test")
    if (N.out / KHOA_F).exists():
        raise SystemExit(f"{KHOA_F} da co: da cham, khong cham lai")
    ghi_quy_tac(N.out)
    if PH.sha(N.out / QUY_TAC_F) != chot["quy_tac_sha256"]:
        raise SystemExit(f"{QUY_TAC_F} da doi sau khi chot")
    G = N.groups
    D, cals = trong_mien(N, chot)
    kiem_tra_goc(N, D)
    khoa = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "chot_sha256": PH.sha(N.out / CHOT_F)}
    (N.out / KHOA_F).write_text(json.dumps(khoa), encoding="utf-8")

    vung = {"sach..0": list(BG.SNR_CHINH), **{str(s): [str(s)] for s in SNRS}}
    acc = {k: boot(D, cot(G), v) for k, v in vung.items()}
    rows = [{"phan": "trong_mien", "phuong_an": c, "vung": k, "acc": float(tb(v, c, G)[0]), **{g.split("_cbam")[0]: float(v[f"{c}|{g}"][0]) for g in G}}
            for k, v in acc.items() for c in TEN]
    s = {k: float(tb(v, "B", G)[0]) for k, v in acc.items()}
    kl = ket_luan(s["-10"], s["-5"], s["sach..0"])
    cis = [dict(phan="trong_mien", **dong_ci(f"B - {t}, {k}", tb(acc[k], "B", G) - tb(acc[k], c, G)))
           for k in ("-10", "-5", "sach..0") for c, t in (("goc", "he 1:1"), ("cnn", "CNN"))]
    tang = 0
    for r in range(5):
        x = D[(D["round"] == r) & (D.snr == "-10")]
        tang += sum(PP.acc_deu(x, x[f"B|{g}"].values) > PP.acc_deu(x, x[f"goc|{g}"].values) for g in G)
    f3 = lambda v: f"{v:.3f}"
    md = ["# A + B: giam phieu P3 khi nhieu manh (phan tich bo sung, he cuoi khong doi)", "",
          f"## Ket luan theo luat dat truoc: {kl}", "",
          f"Phuong an B: -10 dB {f3(s['-10'])} (dat >= {DAT}, ghi nhan >= {GHI_NHAN}); sach..0 dB {f3(s['sach..0'])} (giu >= {GIU_CHINH}); "
          f"-5 dB {f3(s['-5'])} (giu >= {GIU_M5}). So cap tang o -10 dB: {tang}/15.", "",
          "Accuracy ban ghi deu bo, TB 3 CNN va 5 vong, nhieu test Noise15.", "",
          "| Phuong an | " + " | ".join(vung) + " |", "|---|" + "---|" * len(vung)]
    md += [f"| {TEN[c]} | " + " | ".join(f3(tb(acc[k], c, G)[0]) for k in vung) + " |" for c in TEN]
    md += ["", "| So sanh | Chenh | KTC 95% | P(<= 0) |", "|---|---|---|---|"]
    md += [f"| {x['chi_so']} | {x['uoc_luong']:+.3f} | [{x['ci_thap']:+.3f}, {x['ci_cao']:+.3f}] | {x['p_le_0']:.3f} |" for x in cis]
    md += ["", "| Vong | w_thap (B) | w (A) | w_cao, w_thap (A + B) | AUC val | Bao nham val |", "|---|---|---|---|---|---|"]
    md += [f"| {r} | {x['chon']['B']} | {x['chon']['A']} | {x['chon']['AB']} | {x['auc']:.3f} | {x['bao_nham']:.3f} |" for r, x in chot["vong"].items()]
    for ten, sn in (("sach..0 dB", list(BG.SNR_CHINH)), ("-10 dB", ["-10"])):
        b = D[D.snr.isin(sn)]
        md += ["", f"Ti le nhan ra tung lop, {ten} (gop ban ghi, TB 3 CNN):", "", "| Phuong an | " + " | ".join(BG.LOP) + " |", "|---|---|---|---|---|"]
        md += [f"| {TEN[c]} | " + " | ".join(f3(np.mean([(b[b.label_id == k][f"{c}|{g}"] == k).mean() for g in G])) for k in range(4)) + " |" for c in TEN]
    md += ["", "Bo doan nhieu tren test, ti le q > .5: " + ", ".join(f"{k} {f3((D[D.snr == k].q > .5).mean())}" for k in map(str, SNRS))]

    ghi = lambda: (pd.DataFrame(rows).to_csv(N.out / "ab_ket_qua.csv", index=False), pd.DataFrame(cis).to_csv(N.out / "ab_ci.csv", index=False),
                   (N.out / "ab_ket_qua.md").write_text("\n".join(md) + "\n", encoding="utf-8"))
    D.to_csv(N.out / "ab_ban_ghi_test.csv.gz", index=False)
    ghi()
    H = hust(N, chot, cals)
    if H is not None:
        md += ["", "## HUST, tinh lai sau khi da cham (chi bao cao, khong thay .730)", ""]
        co = [k for k, v in vung.items() if set(v) & set(H.snr)]
        ok = {c: (H[c].values == H.label_id.values) for c in cot(G)}
        md += ["| Phuong an | " + " | ".join(co) + " |", "|---|" + "---|" * len(co)]
        for c in TEN:
            v = {k: float(np.mean([ok[f"{c}|{g}"][H.snr.isin(vung[k]).values].mean() for g in G])) for k in co}
            md.append(f"| {TEN[c]} | " + " | ".join(f3(v[k]) for k in co) + " |")
            rows += [{"phan": "hust", "phuong_an": c, "vung": k, "acc": v[k]} for k in co]
        B = H[H.snr.isin(BG.SNR_CHINH)]
        cs = [f"{c}|{g}" for g in G for c in ("B", "goc")]
        B = B.assign(**{c: (B[c].values == B.label_id.values).astype(float) for c in cs})
        ci = PH.boot_ci(B, {"B - he 1:1, sach..0": (lambda z: tb(z, "B", G) - tb(z, "goc", G), cs)}, NBOOT, SEED)
        x = ci.iloc[0]
        cis.append(dict(phan="hust", **{k: x[k] for k in ("chi_so", "uoc_luong", "ci_thap", "ci_cao")}))
        md += ["", f"B - he 1:1, sach..0 dB: {x.uoc_luong:+.3f}, KTC 95% [{x.ci_thap:+.3f}, {x.ci_cao:+.3f}]. "
               "Bo doan nhieu, ti le q > .5: " + ", ".join(f"{k} {f3((H[H.snr == k].q > .5).mean())}" for k in map(str, SNRS) if (H.snr == k).any())]
        H.drop(columns="_i").to_csv(N.out / "ab_ban_ghi_hust.csv.gz", index=False)
        ghi()
    khoa.update(done=time.strftime("%Y-%m-%d %H:%M:%S"), ket_luan=kl, ket_qua_sha256=PH.sha(N.out / "ab_ket_qua.csv"))
    (N.out / KHOA_F).write_text(json.dumps(khoa, indent=1), encoding="utf-8")
    print("\n".join(md))
    return {"D": D, "H": H, "ket_luan": kl, "s": s}


def main(argv=None):
    ap = argparse.ArgumentParser()
    b = ap.add_mutually_exclusive_group(required=True)
    b.add_argument("--chuan-bi", action="store_true")
    b.add_argument("--chon", action="store_true")
    b.add_argument("--cham", action="store_true")
    ap.add_argument("--mot-run", action="store_true", help="chi chay 1 CNN va vong 0 de do thoi gian")
    ap.add_argument("--store", required=True)
    ap.add_argument("--noise-split", required=True)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--p3", default="result/p3_pilot")
    ap.add_argument("--p3-runs", default=None, help="thu muc lan chay v6 trong P3_KHOA.json (mac dinh = --runs)")
    ap.add_argument("--p3-p2", default="result/p3_p2_v8")
    ap.add_argument("--out", default=None, help="mac dinh <runs>/ab_phieu_p3")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    a = ap.parse_args(argv)
    return chuan_bi(a) if a.chuan_bi else chon(a) if a.chon else cham(a)


if __name__ == "__main__":
    main()
