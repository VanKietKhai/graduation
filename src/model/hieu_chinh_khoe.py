"""hieu_chinh_khoe.py - v9a: HIEU CHINH THEO NEN MAY KHOE tren 15 mo hinh v8 da khoa (ke hoach v9, 17/12/2026).

Khong train lai backbone. Voi moi lan chay v8 (best.pt dung SHA trong selection_v8.json):
  1. Lay vector ngay truoc lop cuoi (anh + nhanh dac trung) cho cua so train (kho nhieu TRAIN, kieu v9tr),
     val (kho VAL, kieu v8val = dung cua so val luc train) va test (Noise15, kieu p2 = dung cua so da cham).
  2. "May" = bo du lieu (cwru / mfpt / pu / ottawa). Moc khoe cua may = trung binh (va do lech) vector cua cac
     cua so NORMAL cua may do (tron nhieu nhu val: kho val, SNR val, seed co dinh): luc chon bien the lay tu vong bi
     TRAIN; luc cham test lay tu TRAIN + VAL.
     KHONG BAO GIO lay tu vong bi test (assert theo nhom). May khong co vong bi normal ngoai fold test -> moc gop 4 may.
  3. Bien the: H0 = khong hieu chinh (chi fit lai lop cuoi, doi chung), H1 = tru trung binh khoe cua may,
     H2 = z-score theo trung binh + do lech khoe cua may. Lop cuoi moi = hoi quy logistic (L2, LBFGS) tren vector train.
  4. Chon bien the bang VAL (macro-F1 TB cac muc SNR val, TB 15 lan chay); chenh < 0.005 = hoa, uu tien H1 > H2 > H0.

Ba buoc, moi buoc ghi file khoa 1 lan:
  python hieu_chinh_khoe.py --store <store_v41> --runs result --noise-split noise_v8\\noise_split.json --chon [--preview]
     -> <run>/v9a_lop_cuoi.npz (3 lop cuoi + moc khoe), result/bien_the_v9a.json (KHONG doc file test nao)
  python hieu_chinh_khoe.py --store <store_v41> --runs result --noise-split noise_v8\\noise_split.json --cham
     -> <run>/preds_test_p2_v9a.csv.gz + metrics_test_p2_v9a.json (doi chieu: lop cuoi goc phai tai lap preds_test_p2 >= 99,9%)
  python hieu_chinh_khoe.py --runs result --quyet-dinh [--preview]
     -> result/selection_v9a.json + summary_v9a.md. Quy tac (chot truoc): TB 3 model acc ban ghi deu bo sach..0 dB
        >= v8 + 0.02 VA Chi so 1 (giao thuc 2) >= v8 - 0.005.
Chi numpy + pandas + torch (khong sklearn).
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

BB = ("resnet18", "efficientnet_b0", "convnext_tiny")
V8_GROUPS = [f"{b}_cbam1_pre1_bal0_hyb1_v8" for b in BB]
BIEN_THE = ("H1", "H2", "H0")            # thu tu uu tien khi hoa
TEN = {"H0": "khong hieu chinh, chi fit lai lop cuoi", "H1": "tru trung binh khoe cua may",
       "H2": "z-score theo nen khoe cua may"}
HOA = 0.005
N_TRAIN_WIN = 10000                      # so cua so train (sau got PU) moi vong, x 6 muc SNR
TRAIN_SNRS = ["clean", 10, 5, 0, -5, -10]
LAM = 1e-3                               # L2 cua lop cuoi (tren vector da chuan hoa), chot truoc
SEED = 2026
NGUONG_NHAN, SAN_CS1 = 0.02, 0.005
TAI_LAP_MIN = 0.999
HEADS = "v9a_lop_cuoi.npz"
PRED = "preds_test_p2_v9a.csv.gz"


# ---------------------------------------------------------------- toan hoc (khong phu thuoc du lieu that)
def ref_stats(E: np.ndarray, ds: np.ndarray, normal: np.ndarray) -> dict:
    """Moc khoe theo may: {may: (mu, sd, n)} + '_gop' (moi cua so normal). E [N,D]; normal: mask cua so dung lam moc."""
    out = {}
    for d in sorted(set(ds[normal])):
        g = E[normal & (ds == d)]
        out[d] = (g.mean(0), g.std(0), int(len(g)))
    g = E[normal]
    if not len(g):
        raise SystemExit("khong co cua so normal nao de lam moc khoe")
    out["_gop"] = (g.mean(0), g.std(0), int(len(g)))
    return out


def calib(E: np.ndarray, ds: np.ndarray, st: dict, bt: str) -> tuple[np.ndarray, dict]:
    """Ap bien the H0/H1/H2. May khong co moc -> moc gop (dem lai so cua so dung moc gop)."""
    if bt == "H0":
        return E.astype(np.float32), {}
    Z = np.empty_like(E, dtype=np.float32)
    gop = {}
    for d in sorted(set(ds)):
        k = ds == d
        mu, sd, _ = st.get(d, st["_gop"])
        if d not in st:
            gop[d] = int(k.sum())
        if bt == "H1":
            Z[k] = E[k] - mu
        else:
            s = np.maximum(sd, 1e-3 * float(np.mean(sd)) + 1e-8)
            Z[k] = (E[k] - mu) / s
    return Z, gop


def fit_head(Z: np.ndarray, y: np.ndarray, lam: float = LAM, iters: int = 300) -> dict:
    """Hoi quy logistic 4 lop (L2) tren Z da chuan hoa toan cuc (tu chinh Z train). LBFGS, tat dinh."""
    import torch
    torch.manual_seed(SEED)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    X = torch.tensor((Z - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long)
    W = torch.zeros(X.shape[1], 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, Y) + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return {"W": W.detach().numpy(), "b": b.detach().numpy(), "mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}


def head_proba(h: dict, Z: np.ndarray) -> np.ndarray:
    z = ((Z - h["mu"]) / h["sd"]) @ h["W"] + h["b"]
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def f1_mean_snr(y: np.ndarray, p: np.ndarray, s: np.ndarray) -> float:
    return float(np.mean([engine.macro_f1(y[s == k], p[s == k]) for k in sorted(set(s))]))


def chon(scores: dict) -> str:
    """scores {bien the: diem val}. Lay cao nhat; bien the trong HOA cua diem cao nhat -> theo thu tu BIEN_THE."""
    top = max(scores.values())
    return next(b for b in BIEN_THE if b in scores and top - scores[b] < HOA)


# ---------------------------------------------------------------- trich vector
def embed(model, store, idx, snrs, kind, pool, dev, batch, workers, seed):
    """(vector truoc lop cuoi [N,D], xac suat lop cuoi goc [N,4], nhan, dong, so thu tu SNR)."""
    import torch
    from cwt_core import MorletCWT
    buf = []
    h = model.fc.register_forward_hook(lambda m, i, o: buf.append(i[0].detach().float().cpu()))
    try:
        loader = engine.make_loader(engine.MultiSNRSet(store, idx, snrs, kind, base_seed=seed, pool=pool), batch, workers, dev)
        P, Y, R, S = engine.predict(model, loader, MorletCWT(device=dev), dev, dev.type == "cuda",
                                    rpm_rows=engine.model_rpm_table(model, store, need=idx))
    finally:
        h.remove()
    E = torch.cat(buf).numpy()
    assert len(E) == len(P)
    return E, P, Y, R, S


def _v8_runs(runs: Path, groups: list[str]) -> dict:
    """{nhom: {vong: thu muc}}; best.pt phai trung SHA da khoa trong selection_v8.json."""
    p8 = runs / "selection_v8.json"
    if not p8.is_file():
        raise SystemExit("can selection_v8.json da khoa (summarize.py --v8) truoc v9a")
    s8 = json.loads(p8.read_text(encoding="utf-8"))
    if not s8.get("adopt_v8"):
        raise SystemExit("selection_v8.json: v8 khong duoc nhan -> v9a ap tren bo dung tiep, can sua --groups")
    cand = {c["group"]: c for c in s8["candidates"]}
    out = {}
    for g in groups:
        if g not in cand:
            raise SystemExit(f"{g} khong co trong selection_v8.json")
        out[g] = {}
        for r, d in cand[g]["run_dirs"].items():
            d = runs / Path(str(d).replace("\\", "/")).name      # duong dan Windows trong file khoa
            if hashlib.sha256((d / "best.pt").read_bytes()).hexdigest() != cand[g]["best_pt_sha256"][r]:
                raise SystemExit(f"{d / 'best.pt'} khac SHA256 luc khoa v8")
            out[g][int(r)] = d
        if sorted(out[g]) != [0, 1, 2, 3, 4]:
            raise SystemExit(f"{g}: can du 5 vong")
    return out


def _load(d: Path, dev):
    import torch
    from models import build_model
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    model = build_model(cfg["backbone"], cfg["cbam"], pretrained=False, hybrid=cfg.get("hybrid", False),
                        fault=cfg.get("fault_feats", False)).to(dev)
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=False)["model"])
    model.eval()
    return cfg, model


def _split(st, cfg):
    import evaluate as EV
    import train as T
    from dataset import pu_cap_mask
    sp = T.make_split(st.m, EV.split_args(cfg))
    cap = pu_cap_mask(st.m)
    return sp, cap


# ---------------------------------------------------------------- buoc 1: chon bien the theo VAL
def buoc_chon(a, runs: Path, dirs: dict) -> None:
    import torch
    from chia_nhieu import ensure_pools, load_split
    from dataset import Store
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = Store(a.store)
    nsp = load_split(a.noise_split)
    pools = ensure_pools(st.bank, nsp, runs / "_noise_v8", roles=("train", "val"))
    light0 = engine.light_store(st)
    m = st.m
    ds_all, grp_all, lab_all = m["dataset"].values, m["group"].values, m["label"].values
    res = {}
    for g, rr in dirs.items():
        for r, d in sorted(rr.items()):
            t0 = time.time()
            cfg, model = _load(d, dev)
            if cfg.get("noise_split_sha256") != nsp["sha256"]:
                raise SystemExit(f"{d.name}: ban chia nhieu khac luc train")
            sp, cap = _split(st, cfg)
            from dataset import with_order
            light = with_order(light0, cfg)                     # v9b (neu ap len lan chay v9): keo gian ve ref_rpm
            tr = sp["train"][cap[sp["train"]]]
            rng = np.random.default_rng([SEED, r])
            tr = np.sort(rng.choice(tr, min(N_TRAIN_WIN, len(tr)), replace=False))
            va = sp["val"][cap[sp["val"]]]
            te_groups = set(grp_all[sp["test"]])
            assert not te_groups & set(grp_all[tr]) and not te_groups & set(grp_all[va]), "ro ri: vong bi test trong train/val"
            vs = engine.parse_snrs(cfg.get("val_snr", "10,0,-10"))
            Etr, _, Ytr, Rtr, _ = embed(model, light, tr, TRAIN_SNRS, "v9tr", pools["train"], dev, a.batch, a.workers, cfg["seed"])
            Ev, Pv, Yv, Rv, Sv = embed(model, light, va, vs, "v8val", pools["val"], dev, a.batch, a.workers, cfg["seed"])
            # moc khoe (ke hoach v9): cua so NORMAL cua vong bi train, tron nhieu NHU VAL (kho val, SNR val, seed co dinh)
            nm_tr = tr[lab_all[tr] == "normal"]
            Eref, _, _, Rref, _ = embed(model, light, nm_tr, vs, "v8val", pools["val"], dev, a.batch, a.workers, cfg["seed"])
            st_tr = ref_stats(Eref, ds_all[Rref], np.ones(len(Rref), bool))
            st_trv = ref_stats(np.r_[Eref, Ev], np.r_[ds_all[Rref], ds_all[Rv]],
                               np.r_[np.ones(len(Rref), bool), lab_all[Rv] == "normal"])
            ref_groups = set(grp_all[Rref]) | set(grp_all[Rv][lab_all[Rv] == "normal"])
            assert not ref_groups & te_groups, "ro ri: moc khoe chua vong bi test"
            sc = {"goc": f1_mean_snr(Yv, Pv.argmax(1), Sv)}
            save = {}
            for bt in ("H0", "H1", "H2"):
                Ztr, _ = calib(Etr, ds_all[Rtr], st_tr, bt)
                h = fit_head(Ztr, Ytr)
                Zv, gop = calib(Ev, ds_all[Rv], st_tr, bt)
                sc[bt] = f1_mean_snr(Yv, head_proba(h, Zv).argmax(1), Sv)
                save.update({f"{bt}_{k}": v for k, v in h.items()})
            for nm, s in (("tr", st_tr), ("trv", st_trv)):
                for may, (mu, sd, n) in s.items():
                    save[f"moc_{nm}_{may}_mu"], save[f"moc_{nm}_{may}_sd"], save[f"moc_{nm}_{may}_n"] = mu, sd, np.array(n)
            np.savez(d / HEADS, **save)
            thieu = sorted(set(ds_all[sp["test"]]) - set(st_trv))
            res[f"{g}_r{r}"] = {"group": g, "round": r, "val": sc, "n_train": int(len(Etr)), "n_val": int(len(Ev)),
                                "n_moc_tr": {k: v[2] for k, v in st_tr.items()}, "n_moc_trv": {k: v[2] for k, v in st_trv.items()},
                                "may_thieu_moc_khi_cham": thieu}
            print(f"  {d.name}: val goc {sc['goc']:.4f} | H0 {sc['H0']:.4f} H1 {sc['H1']:.4f} H2 {sc['H2']:.4f} | "
                  f"thieu moc {thieu or '-'} | {time.time() - t0:.0f} s", flush=True)
    mean = {bt: float(np.mean([v["val"][bt] for v in res.values()])) for bt in ("goc", "H0", "H1", "H2")}
    win = chon({k: mean[k] for k in ("H0", "H1", "H2")})
    print(f"\nv9a buoc 1 - VAL (TB {len(res)} lan chay): lop cuoi goc {mean['goc']:.4f} | "
          + " | ".join(f"{b} {mean[b]:.4f}" for b in ("H0", "H1", "H2")) + f"\n=> bien the {win}: {TEN[win]}")
    if win == "H0":
        print("   H0 thang: hieu chinh khong giup tren val -> v9a se bi loai o buoc quyet dinh")
    out_f = runs / "bien_the_v9a.json"
    if a.preview:
        print("[preview] khong ghi bien_the_v9a.json"); return
    if out_f.exists():
        raise SystemExit("bien_the_v9a.json da ton tai: bien the v9a da chot")
    out_f.write_text(json.dumps({"bien_the": win, "ten": TEN[win], "diem_val_tb": mean, "tung_lan_chay": res,
                                 "quy_tac": f"max macro-F1 val (TB SNR val, TB 15 lan chay); hoa < {HOA}, uu tien {' > '.join(BIEN_THE)}",
                                 "noise_split_sha256": nsp["sha256"], "n_train_win": N_TRAIN_WIN, "lam": LAM,
                                 "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()},
                                indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"da ghi {out_f}")


# ---------------------------------------------------------------- buoc 2: cham test (giao thuc 2)
def buoc_cham(a, runs: Path, dirs: dict) -> None:
    import torch
    from chia_nhieu import load_split
    from cwt_core import CLASSES, SNR_LEVELS
    from dataset import Store
    from noise import NoisePool
    bf = runs / "bien_the_v9a.json"
    if not bf.is_file():
        raise SystemExit("chua co bien_the_v9a.json: chay --chon (khong --preview) truoc")
    bt = json.loads(bf.read_text(encoding="utf-8"))["bien_the"]
    nsp = load_split(a.noise_split)
    for g, rr in dirs.items():
        for r, d in rr.items():
            if (d / PRED).exists():
                raise SystemExit(f"{d / PRED} da co: khong cham lai")
            if not (d / HEADS).is_file():
                raise SystemExit(f"{d / HEADS} chua co: chay --chon truoc")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = Store(a.store)
    pool = NoisePool.from_bank(st.bank, nsp, "test")                    # Noise15: chi mo o buoc cham
    light0 = engine.light_store(st)
    m = st.m
    from dataset import with_order
    for g, rr in dirs.items():
        for r, d in sorted(rr.items()):
            t0 = time.time()
            cfg, model = _load(d, dev)
            sp, _ = _split(st, cfg)
            light = with_order(light0, cfg)
            te = sp["test"]
            H = dict(np.load(d / HEADS))
            h = {k: H[f"{bt}_{k}"] for k in ("W", "b", "mu", "sd")}
            moc = {}
            for k in H:
                if k.startswith("moc_trv_") and k.endswith("_mu"):
                    may = k[len("moc_trv_"):-3]
                    moc[may] = (H[k], H[f"moc_trv_{may}_sd"], int(H[f"moc_trv_{may}_n"]))
            snrs = list(SNR_LEVELS)
            E, P, Y, R, S = embed(model, light, te, snrs, "p2", pool, dev, a.batch, a.workers, 42)
            o = pd.read_csv(d / "preds_test_p2.csv.gz", dtype={"snr": str})
            ref = o.set_index(["row", "snr"])["pred"]
            mine = pd.Series(P.argmax(1), index=pd.MultiIndex.from_arrays([R, [str(snrs[k]) for k in S]]))
            same = float((ref.reindex(mine.index).values == mine.values).mean())
            if same < TAI_LAP_MIN:
                raise SystemExit(f"{d.name}: lop cuoi goc chi tai lap {same:.4f} preds_test_p2 -> sai cua so/nhieu, dung")
            Z, gop = calib(E, m["dataset"].values[R], moc, bt)
            Q = head_proba(h, Z)
            out = pd.DataFrame({"uid": m["uid"].values[R], "row": R, "dataset": m["dataset"].values[R],
                                "group": m["group"].values[R], "label_id": Y, "snr": [engine.snr_tag(snrs[k]) for k in S]})
            for k, c in enumerate(CLASSES):
                out[f"p_{c}"] = Q[:, k]
            out["pred"] = Q.argmax(1)
            out.to_csv(d / PRED, index=False)
            import evaluate as EV
            met = EV.metrics_from_preds(out)
            met.update({"bien_the": bt, "tai_lap_lop_cuoi_goc": same, "may_dung_moc_gop": gop,
                        "noise_split_sha256": nsp["sha256"], "test_protocol": "p2_noise15_v9a"})
            (d / "metrics_test_p2_v9a.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
            print(f"  {d.name}: tai lap goc {same * 100:.2f}% | v9a {bt} Chi so 1 {met['macro_f1_mean_snr']:.4f} | "
                  f"moc gop {gop or '-'} | {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- buoc 3: quyet dinh
def _cs1_rec(ds: dict, fname: str) -> tuple[float, float, dict]:
    import chi_so_ban_ghi as BG
    import evaluate as EV
    cs, R = [], []
    for r, d in ds.items():
        p = pd.read_csv(d / fname, dtype={"snr": str})
        cs.append(EV.metrics_from_preds(p)["macro_f1_mean_snr"])
        t, _ = BG.run_tables(p)
        t["group"], t["round"] = "g", r
        R.append(t)
    S = BG.summarize_groups(pd.concat(R, ignore_index=True)).iloc[0]
    return float(np.mean(cs)), float(S.chinh_tb), {"tung_vong_cs1": cs}


def buoc_quyet_dinh(a, runs: Path, dirs: dict) -> None:
    if not (runs / "bien_the_v9a.json").is_file():
        raise SystemExit("chua co bien_the_v9a.json")
    sv = json.loads((runs / "bien_the_v9a.json").read_text(encoding="utf-8"))
    rows, c8, r8, c9, r9 = [], [], [], [], []
    for g, rr in dirs.items():
        for d in rr.values():
            if not (d / PRED).is_file():
                raise SystemExit(f"thieu {d / PRED}: chay --cham truoc")
        a8, b8, _ = _cs1_rec(rr, "preds_test_p2.csv.gz")
        a9, b9, x9 = _cs1_rec(rr, PRED)
        c8.append(a8); r8.append(b8); c9.append(a9); r9.append(b9)
        rows.append({"nhom": g, "cs1_v8": a8, "cs1_v9a": a9, "ban_ghi_v8": b8, "ban_ghi_v9a": b9})
    m = {k: float(np.mean(v)) for k, v in (("cs1_v8", c8), ("cs1_v9a", c9), ("ban_ghi_v8", r8), ("ban_ghi_v9a", r9))}
    nguong, san = m["ban_ghi_v8"] + NGUONG_NHAN, m["cs1_v8"] - SAN_CS1
    nhan = sv["bien_the"] != "H0" and m["ban_ghi_v9a"] >= nguong and m["cs1_v9a"] >= san
    lines = ["# v9a - hieu chinh theo nen may khoe (giao thuc 2, Noise15)", "",
             f"Bien the (chon theo val): {sv['bien_the']} = {sv['ten']}", "",
             "| Nhom | Chi so 1 v8 | Chi so 1 v9a | Acc ban ghi deu bo v8 | v9a |", "|---|---|---|---|---|"]
    lines += [f"| {x['nhom']} | {x['cs1_v8']:.4f} | {x['cs1_v9a']:.4f} | {x['ban_ghi_v8']:.4f} | {x['ban_ghi_v9a']:.4f} |" for x in rows]
    lines += ["", f"TB 3 model: ban ghi v8 {m['ban_ghi_v8']:.4f} -> v9a {m['ban_ghi_v9a']:.4f} (nguong {nguong:.4f}); "
                  f"Chi so 1 v8 {m['cs1_v8']:.4f} -> v9a {m['cs1_v9a']:.4f} (san {san:.4f})",
              f"=> {'NHAN v9a' if nhan else 'GIU v8 (v9a khong dat)'}"]
    md = "\n".join(lines)
    print(md)
    if a.preview:
        print("[preview] khong ghi selection_v9a.json"); return
    out_f = runs / "selection_v9a.json"
    if out_f.exists():
        raise SystemExit("selection_v9a.json da ton tai")
    out_f.write_text(json.dumps({"adopt_v9a": bool(nhan), "bien_the": sv["bien_the"], "tb": m, "nguong_ban_ghi": nguong,
                                 "san_cs1": san, "nhom": rows, "test_protocol": "p2_noise15",
                                 "rule": "ke hoach v9 (17/12/2026): ban ghi >= v8 + 0.02 va Chi so 1 >= v8 - 0.005; H0 thang = loai",
                                 "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()},
                                indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary_v9a.md").write_text(md + "\n", encoding="utf-8")
    print(f"da ghi {out_f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=None)
    ap.add_argument("--runs", default="result")
    ap.add_argument("--noise-split", default=None)
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--groups", default=",".join(V8_GROUPS))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=engine.default_workers())
    ap.add_argument("--preview", action="store_true")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--chon", action="store_true")
    g.add_argument("--cham", action="store_true")
    g.add_argument("--quyet-dinh", action="store_true")
    a = ap.parse_args(argv)
    engine.add_pipeline_path(a.pipeline)
    runs = Path(a.runs)
    dirs = _v8_runs(runs, a.groups.split(","))
    if (a.chon or a.cham) and not (a.store and a.noise_split):
        raise SystemExit("--chon / --cham can --store va --noise-split")
    if a.chon:
        buoc_chon(a, runs, dirs)
    elif a.cham:
        buoc_cham(a, runs, dirs)
    else:
        buoc_quyet_dinh(a, runs, dirs)


if __name__ == "__main__":
    main()
