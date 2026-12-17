"""p3_pilot.py - PILOT P3 (nhanh BO SUNG, gop voi CWT-CNN v6), ke hoach da duyet 2026-12-14 ("Dong y trien khai").

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  python p3_pilot.py --store <store_v41> --runs result --out result\\p3_pilot

Chay tren CPU, KHONG train lai CNN, KHONG sua file nao trong thu muc run v6 (chi doc preds_test.csv.gz).

Thu tu (chot truoc, khong doi sau khi thay so test):
  0. Kiem tra v6 rieng tai lap dung chi so ban ghi da cong bo (.718 / .712 / .708), sai -> dung.
  1. Moi vong r (round_split giong v6): ban ghi = 22 cua so lien tiep (giong chi_so_ban_ghi.py).
     train: cua so train SAU GOT PU (pu_cap_mask, de vua CPU; moi bo du lieu deu co trong so bang nhau nen anh huong nho);
            moi ban ghi 1 ban sach + 3 ban nhieu mau (SNR rut trong 6 muc, cung SNR cho ca 22 cua so; rpm lech +-2 %).
     val  : fold val (got PU nhu v6), nhieu mau co dinh (seed 2026), SNR 10 / 0 / -10 (giong val v6) + ban sach de hieu chinh.
     test : fold test DAY DU, nhieu moi truong TAO LAI DUNG cua so CNN da thay (noise.eval_window(..., 'env', bank, 42)).
  2. Hieu chinh nen khoe: z-score tung dac trung theo ban ghi normal SACH cua CUNG bo du lieu trong train+val (khong bao gio test);
     bo nao khong co -> nen gop moi bo (ghi log).
  3. 4 bien the theo thu tu uu tien: lr_hc, lr_tho, mlp_hc, mlp_tho (hc = co hieu chinh). Chon theo chi so chinh tren VAL
     (accuracy ban ghi deu bo, TB 10/0/-10 dB); hon kem <= .005 -> bien the dung truoc.
  4. Ghi pre_registration_p3.json (bien the tung vong + quy tac) TRUOC khi tinh bat ky so test nao.
  5. Gop: log_softmax(TB log p cua 22 cua so v6) + log p_P3 (trong so 1:1 co dinh). Quy tac:
       Delta = (gop - v6) chi so chinh (deu bo, sach/10/5/0 dB); TB 3 mo hinh >= +.03 VA Delta > 0 o >= 10/15 cap -> DI TIEP;
       0 < Delta < .03 -> GHI NHAN; Delta <= 0 -> DUNG.
Ghi: <out>/pre_registration_p3.json, p3_vong.json, p3_ket_qua.md/.csv, p3_ban_ghi_test.csv.gz, cache/ (dac trung, chay lai nhanh).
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
import torch

import engine

engine.add_pipeline_path(None)

import chi_so_ban_ghi as BG                         # noqa: E402
import p3_dac_trung as P                            # noqa: E402
from chi_so_phu import standard                     # noqa: E402
from hinh_hoc_vong_bi import orders_for_rows        # noqa: E402

VARIANTS = ("lr_hc", "lr_tho", "mlp_hc", "mlp_tho")
TIE = 0.005
VAL_SNR = (10, 0, -10)
GO_DELTA, GO_PAIRS = 0.03, 10
MIN_BASE = 5                                        # it nhat 5 ban ghi normal sach moi lay nen rieng cua bo
EXPECT_V6 = "resnet18=0.718,efficientnet_b0=0.712,convnext_tiny=0.708"
LC = [f"l{i}" for i in range(4)]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- ban ghi
def make_records(m: pd.DataFrame, idx: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Chi so dong idx -> (meta 1 dong/ban ghi: file, j, dataset, group, label_id, rpm; rows [R,22]). Chi ban ghi du 22 cua so."""
    uid = m["uid"].values[idx]
    sp = pd.Series(uid).str.rsplit("/", n=1)
    d = pd.DataFrame({"row": idx, "file": sp.str[0].values, "k": sp.str[1].astype(int).values})
    d["j"] = d["k"] // BG.REC
    g = d.groupby(["file", "j"])["k"]
    d = d[(g.transform("size") == BG.REC) & (g.transform("nunique") == BG.REC)].sort_values(["file", "j", "k"])
    rows = d["row"].values.reshape(-1, BG.REC)
    first = rows[:, 0]
    meta = pd.DataFrame({"file": d["file"].values[::BG.REC], "j": d["j"].values[::BG.REC],
                         "dataset": m["dataset"].values[first], "group": m["group"].values[first],
                         "label_id": m["label_id"].values[first].astype(int), "rpm": m["rpm"].values[first].astype(float)})
    assert (m["label_id"].values[rows] == meta["label_id"].values[:, None]).all(), "1 ban ghi co 2 nhan"
    return meta, rows


def split_features(st, meta: pd.DataFrame, rows: np.ndarray, plan: list[tuple], seed: int, cache: Path | None) -> pd.DataFrame:
    """plan: danh sach (ten, snr, kieu) voi kieu 'train<c>' / 'val' / 'test'. Tra DataFrame: meta + ten, snr, f0..f56."""
    from noise import add_noise, eval_window, fixed_rng
    orders = orders_for_rows(meta["dataset"].values, meta["group"].values)
    uid = st.m["uid"].values
    out = []
    for name, snr, kind in plan:
        cf = cache / f"{name}.npz" if cache is not None else None
        if cf is not None and cf.is_file():
            z = np.load(cf)
            F, snr_rec = z["F"], z["snr"].astype(str)
        else:
            t0 = time.time()
            fr = meta["rpm"].values / 60.0
            if kind.startswith("train"):
                c = int(kind[5:])
                snr_rec = np.empty(len(meta), dtype=object)
                fr = fr.copy()
                for i, (f, j) in enumerate(zip(meta["file"].values, meta["j"].values)):
                    rg = fixed_rng(f"{f}/{j}", f"p3tr{c}", "colored", seed)
                    snr_rec[i] = "clean" if c == 0 else P_SNR[int(rg.integers(len(P_SNR)))]
                    if c > 0:
                        fr[i] *= 1 + rg.uniform(-0.02, 0.02)

                def get(i, c=c):
                    s = snr_rec[i]
                    return np.stack([add_noise(np.asarray(st.w[r], np.float64), s, "colored",
                                               fixed_rng(uid[r], f"p3tr{c}|{s}", "colored", seed)) for r in rows[i]])
            else:
                snr_rec = np.full(len(meta), snr, dtype=object)
                nk, bs, bank = ("colored", seed, None) if kind == "val" else ("env", 42, st.bank)

                def get(i, s=snr, nk=nk, bs=bs, bank=bank):
                    return np.stack([eval_window(np.asarray(st.w[r], np.float64), uid[r], s, nk, bank, bs) for r in rows[i]])
            F = P.features_for_records(get, fr, orders)
            snr_rec = np.array([str(s) for s in snr_rec])
            if cf is not None:
                np.savez(cf, F=F, snr=snr_rec)
            log(f"  {name}: {len(meta)} ban ghi, {time.time() - t0:.0f} s")
        df = meta.copy()
        df["ten"], df["snr"] = name, snr_rec
        out.append(pd.concat([df.reset_index(drop=True), pd.DataFrame(F, columns=[f"f{i}" for i in range(P.N_FEAT)])], axis=1))
    return pd.concat(out, ignore_index=True)


FC = [f"f{i}" for i in range(P.N_FEAT)]


# ---------------------------------------------------------------- hieu chinh nen khoe + mo hinh
def calib_stats(D: pd.DataFrame) -> dict:
    """D = ban ghi train + val. Nen = ban ghi normal SACH. Tra {bo: (mu, sd)} + '_gop' + log nguon."""
    base = D[(D.label_id == 0) & (D.snr == "clean")]
    X = base[FC].to_numpy(float)
    if len(X) < MIN_BASE:
        raise SystemExit("qua it ban ghi normal sach trong train+val de hieu chinh")
    mu0, sd0 = X.mean(0), X.std(0)
    floor = 0.1 * sd0 + 1e-6
    st = {"_gop": (mu0, np.maximum(sd0, floor))}
    info = {}
    for ds in sorted(set(D.dataset)):
        b = base[base.dataset == ds]
        if len(b) >= MIN_BASE:
            x = b[FC].to_numpy(float)
            st[ds] = (x.mean(0), np.maximum(x.std(0), floor))
            info[ds] = f"rieng ({len(b)} ban ghi, {b.group.nunique()} vong bi)"
        else:
            info[ds] = f"GOP (bo nay chi co {len(b)} ban ghi normal sach trong train+val)"
    st["_info"] = info
    st["_groups"] = sorted(set(base.group))
    return st


def apply_calib(D: pd.DataFrame, st: dict) -> np.ndarray:
    X = D[FC].to_numpy(float).copy()
    for ds in set(D.dataset):
        mu, sd = st.get(ds, st["_gop"])
        s = (D.dataset == ds).values
        X[s] = (X[s] - mu) / sd
    return X


def build_net(kind: str) -> torch.nn.Module:
    if kind == "lr":
        return torch.nn.Linear(P.N_FEAT, 4)
    return torch.nn.Sequential(torch.nn.Linear(P.N_FEAT, 32), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 4))


class Variant:
    def __init__(self, name: str, steps: int, seed: int):
        self.name, self.steps, self.seed = name, steps, seed
        self.kind, self.hc = name.split("_")[0], name.endswith("_hc")

    def _x(self, D: pd.DataFrame) -> np.ndarray:
        X = apply_calib(D, self.cal) if self.hc else D[FC].to_numpy(float)
        return np.clip((X - self.mu) / self.sd, -10, 10)

    def fit(self, Tr: pd.DataFrame, cal: dict) -> "Variant":
        self.cal = cal
        X = apply_calib(Tr, cal) if self.hc else Tr[FC].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = torch.tensor(self._x(Tr), dtype=torch.float32)
        y = torch.tensor(Tr.label_id.values, dtype=torch.long)
        cnt = Tr.dataset.map(Tr.dataset.value_counts()).to_numpy(float)
        w = torch.tensor(1.0 / cnt, dtype=torch.float32)                  # moi bo du lieu tong trong so bang nhau
        torch.manual_seed(self.seed)
        self.net = build_net(self.kind)
        opt = torch.optim.Adam(self.net.parameters(), lr=0.01 if self.kind == "lr" else 0.005, weight_decay=1e-3)
        self.net.train()
        for _ in range(self.steps):
            loss = (torch.nn.functional.cross_entropy(self.net(X), y, reduction="none") * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def logp(self, D: pd.DataFrame) -> np.ndarray:
        return torch.log_softmax(self.net(torch.tensor(self._x(D), dtype=torch.float32)), 1).numpy().astype(float)


def acc_deu(D: pd.DataFrame, pred: np.ndarray) -> float:
    ok = pd.Series(D.label_id.values == pred)
    return float(ok.groupby(D.dataset.values).mean().mean())


def val_score(D: pd.DataFrame, pred: np.ndarray) -> float:
    return float(np.mean([acc_deu(D[m], pred[m.values]) for s in VAL_SNR for m in [D.snr == str(s)]]))


def choose(scores: dict) -> str:
    best = max(scores.values())
    return next(v for v in VARIANTS if scores[v] >= best - TIE)


def fuse(l_v6_sum: np.ndarray, logp3: np.ndarray, n: int = BG.REC) -> np.ndarray:
    """log_softmax(TB log p cua n cua so v6) + log p_P3 (1:1)."""
    a = l_v6_sum / n
    a = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
    return a + logp3


# ---------------------------------------------------------------- v6
def v6_records(d: pd.DataFrame) -> pd.DataFrame:
    """preds_test v6 -> 1 dong/ban ghi (snr, file, j) voi tong log p (cat 1e-6) l0..l3 (giong chi_so_ban_ghi.records)."""
    d = d.copy()
    d["file"] = d["uid"].str.rsplit("/", n=1).str[0]
    d["k"] = d["uid"].str.rsplit("/", n=1).str[1].astype(int)
    d["j"] = d["k"] // BG.REC
    g0 = d.groupby(["snr", "file", "j"])["k"]
    d = d[(g0.transform("size") == BG.REC) & (g0.transform("nunique") == BG.REC)]
    d = d.assign(**dict(zip(LC, np.log(np.clip(d[BG.PC].to_numpy(float), 1e-6, None)).T)))
    return d.groupby(["snr", "file", "j"])[LC].sum().reset_index()


def v6_dirs(runs: Path, g: str, rounds) -> dict:
    out = {}
    for r in rounds:
        d = runs / f"{g}_r{r}"
        if (d / "preds_test.csv.gz").is_file() and (d / "config.json").is_file() and standard(d):
            out[r] = d
    return out


def check_v6(runs: Path, groups: list[str], expect: dict | None, rounds) -> dict:
    """Chi so chinh cua v6 RIENG tinh bang chi_so_ban_ghi.py; so voi gia tri da cong bo."""
    res = {}
    for g in groups:
        dirs = v6_dirs(runs, g, rounds)
        if not dirs:
            raise SystemExit(f"khong tim thay lan chay v6 nao cua {g} trong {runs}")
        R = []
        for r, d in dirs.items():
            t, _ = BG.run_tables(pd.read_csv(d / "preds_test.csv.gz", dtype={"snr": str}))
            t["group"], t["round"] = g, r
            R.append(t)
        s = BG.summarize_groups(pd.concat(R, ignore_index=True)).iloc[0]
        res[g] = float(s.chinh_tb)
        bb = g.split("_cbam")[0]
        if expect is not None:
            if bb not in expect:
                raise SystemExit(f"--expect-v6 thieu gia tri cho {bb}")
            if abs(round(res[g], 3) - expect[bb]) > 0.0005:
                raise SystemExit(f"v6 {g}: chi so ban ghi {res[g]:.4f} KHAC gia tri da cong bo {expect[bb]:.3f} -> "
                                 "sai thu muc --runs hoac file preds_test da bi thay; DUNG.")
        log(f"v6 rieng {g}: {res[g]:.4f}" + ("" if expect is None else f" (khop {expect[bb]:.3f})"))
    return res


# ---------------------------------------------------------------- chinh
def params_of(a) -> dict:
    return {"rec": BG.REC, "train_copies": a.train_copies, "seed": a.seed, "steps": a.steps, "val_snr": list(VAL_SNR),
            "train_pu_cap": True, "val_pu_cap": True, "rpm_jitter": 0.02, "variants": list(VARIANTS), "tie": TIE,
            "bands": P.BANDS, "nfft": P.NFFT, "fmax": P.FMAX, "peak_rel": P.PEAK_REL, "bg_rel": P.BG_REL, "min_base": MIN_BASE,
            "fusion": "log_softmax(mean window log p_v6) + log p_P3, 1:1", "go_delta": GO_DELTA, "go_pairs": GO_PAIRS,
            "groups": a.groups, "rounds": a.rounds}


P_SNR = None


def main(argv=None) -> dict:
    global P_SNR
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", default="result", help="thu muc chua cac lan chay v6 (chi doc)")
    ap.add_argument("--out", default="result/p3_pilot")
    ap.add_argument("--groups", default=",".join(BG.V6_GROUPS))
    ap.add_argument("--rounds", default="0,1,2,3,4")
    ap.add_argument("--train-copies", type=int, default=3, help="so ban nhieu mau moi ban ghi train (them 1 ban sach)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--expect-v6", default=EXPECT_V6, help="'off' de bo kiem tra (chi dung cho selftest)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    from cwt_core import SNR_LEVELS
    from dataset import Store, pu_cap_mask, round_split
    P_SNR = list(SNR_LEVELS)
    if a.threads:
        torch.set_num_threads(a.threads)
    rounds = [int(x) for x in a.rounds.split(",")]
    groups = a.groups.split(",")
    runs, out = Path(a.runs), Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    expect = None if a.expect_v6 == "off" else {k: float(v) for k, v in (t.split("=") for t in a.expect_v6.split(","))}
    prm = params_of(a)
    psha = hashlib.sha256(json.dumps(prm, sort_keys=True).encode()).hexdigest()
    pre = out / "pre_registration_p3.json"
    if pre.is_file() and json.loads(pre.read_text(encoding="utf-8"))["params_sha"] != psha:
        raise SystemExit(f"{pre} da chot voi tham so KHAC. Doi tham so = pilot moi: dung --out khac va ghi ro trong bao cao.")

    v6_main = check_v6(runs, groups, expect, rounds)                 # buoc 0
    st = Store(a.store)
    m = st.m
    cap = pu_cap_mask(m)
    csha = psha[:10]

    # ---- buoc 1-3: train / val / chon bien the (KHONG dung test)
    vong, models, metas = {}, {}, {}
    for r in rounds:
        log(f"== vong {r}: dac trung train / val")
        sp = round_split(m, r)
        tr_meta, tr_rows = make_records(m, sp["train"][cap[sp["train"]]])
        va_meta, va_rows = make_records(m, sp["val"][cap[sp["val"]]])
        cdir = out / "cache" / f"r{r}_{csha}"
        cdir.mkdir(exist_ok=True)
        Tr = split_features(st, tr_meta, tr_rows, [(f"train{c}", None, f"train{c}") for c in range(a.train_copies + 1)], a.seed, cdir)
        Va = split_features(st, va_meta, va_rows, [("val_clean", "clean", "val")] + [(f"val_{s}", s, "val") for s in VAL_SNR], a.seed, cdir)
        cal = calib_stats(pd.concat([Tr[Tr.ten == "train0"], Va[Va.ten == "val_clean"]], ignore_index=True))
        Vs = Va[Va.ten != "val_clean"].reset_index(drop=True)
        scores, fitted = {}, {}
        for v in VARIANTS:
            fitted[v] = Variant(v, a.steps, a.seed + r).fit(Tr, cal)
            scores[v] = val_score(Vs, fitted[v].logp(Vs).argmax(1))
        ch = choose(scores)
        models[r] = fitted[ch]
        test_groups = sorted(set(m["group"].values[sp["test"]]))
        assert not set(cal["_groups"]) & set(test_groups), "ro ri: nen hieu chinh co vong bi test"
        vong[r] = {"chon": ch, "val": {k: round(x, 4) for k, x in scores.items()}, "hieu_chinh": cal["_info"],
                   "nen_vong_bi": cal["_groups"], "n_ban_ghi_train": int(len(tr_meta)), "n_ban_ghi_val": int(len(va_meta)),
                   "train_bo": tr_meta.dataset.value_counts().to_dict()}
        log(f"vong {r}: val {vong[r]['val']} -> chon {ch}; hieu chinh {cal['_info']}")
    (out / "p3_vong.json").write_text(json.dumps(vong, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- buoc 4: chot truoc khi xem test
    reg = {"params": prm, "params_sha": psha, "manifest_sha256": st.info.get("manifest_sha256"), "code_sha": engine.code_sha(),
           "chon": {str(r): vong[r]["chon"] for r in rounds}, "v6_rieng": v6_main,
           "quy_tac": f"Delta TB 3 mo hinh >= +{GO_DELTA} va Delta>0 o >= {GO_PAIRS}/15 cap -> DI TIEP; 0<Delta<{GO_DELTA} -> GHI NHAN; <=0 -> DUNG",
           "chi_so": "accuracy ban ghi (22 cua so), TB deu cac bo, TB sach/10/5/0 dB, TB 5 vong"}
    if pre.is_file():
        old = json.loads(pre.read_text(encoding="utf-8"))
        if old["chon"] != reg["chon"]:
            raise SystemExit(f"chay lai cho bien the khac ban da chot ({old['chon']} vs {reg['chon']}) -> DUNG")
        log(f"{pre.name} da co, cung tham so va cung bien the -> chay lai de tai lap")
    else:
        reg["thoi_diem"] = time.strftime("%Y-%m-%d %H:%M:%S")
        pre.write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"da chot {pre}")

    # ---- buoc 5: test + gop
    rows_out, recs = [], []
    for r in rounds:
        log(f"== vong {r}: dac trung test (nhieu moi truong, tao lai dung cua so CNN)")
        sp = round_split(m, r)
        te_meta, te_rows = make_records(m, sp["test"])
        cdir = out / "cache" / f"r{r}_{csha}"
        Te = split_features(st, te_meta, te_rows, [(f"test_{s}", s, "test") for s in SNR_LEVELS], a.seed, cdir)
        Te["l3"] = list(models[r].logp(Te))
        lp3 = np.stack(Te["l3"].values)
        Te["p3"] = lp3.argmax(1)
        Te["luat"] = P.rule_predict(Te[FC].to_numpy(float))
        key = ["snr", "file", "j"]
        for g in groups:
            d = v6_dirs(runs, g, [r]).get(r)
            if d is None:
                log(f"[canh bao] thieu {g}_r{r}")
                continue
            V = v6_records(pd.read_csv(d / "preds_test.csv.gz", dtype={"snr": str}))
            M = Te[key + ["dataset", "label_id", "p3", "luat"]].assign(i=np.arange(len(Te))).merge(V, on=key, how="outer", indicator=True)
            if (M["_merge"] != "both").any():
                raise SystemExit(f"{g}_r{r}: ban ghi P3 va v6 khong khop ({(M._merge != 'both').sum()} ban ghi) -> sai --store hoac --runs")
            lv = M[LC].to_numpy(float)
            fz = fuse(lv, lp3[M["i"].values])
            M["v6"], M["gop"] = lv.argmax(1), fz.argmax(1)
            for s in BG.SNR_ORDER:
                b = M[M.snr == s]
                if not len(b):
                    continue
                row = {"group": g, "round": r, "snr": s, "n_ban_ghi": len(b)}
                for c in ("v6", "p3", "gop", "luat"):
                    row[f"{c}_deu"] = acc_deu(b, b[c].values)
                    row[f"{c}_gop"] = float((b.label_id.values == b[c].values).mean())
                for ds in BG.DS:
                    bx = b[b.dataset == ds]
                    for c in ("v6", "p3", "gop"):
                        row[f"{c}_{ds}"] = float((bx.label_id == bx[c]).mean()) if len(bx) else np.nan
                rows_out.append(row)
            recs.append(M[key + ["dataset", "label_id", "v6", "p3", "gop", "luat"]].assign(group=g, round=r))
    R = pd.DataFrame(rows_out)
    R.to_csv(out / "p3_ket_qua.csv", index=False)
    pd.concat(recs, ignore_index=True).to_csv(out / "p3_ban_ghi_test.csv.gz", index=False)
    S, verdict = summarize(R, groups, rounds)
    for g in groups:                                               # v6 tai lap trong pilot == chi_so_ban_ghi
        x = S[S.group == g]
        if len(x) and abs(x.v6.iloc[0] - v6_main[g]) > 1e-9:
            raise SystemExit(f"v6 trong pilot ({x.v6.iloc[0]:.4f}) khac chi_so_ban_ghi ({v6_main[g]:.4f}) -> loi noi bo, DUNG")
    md = to_markdown(R, S, verdict, vong)
    (out / "p3_ket_qua.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return {"S": S, "verdict": verdict, "R": R, "vong": vong}


def summarize(R: pd.DataFrame, groups, rounds) -> tuple[pd.DataFrame, dict]:
    c = R[R.snr.isin(BG.SNR_CHINH)]
    per = c.groupby(["group", "round"])[["v6_deu", "p3_deu", "gop_deu", "luat_deu", "v6_gop", "gop_gop"]].mean().reset_index()
    per["delta"] = per.gop_deu - per.v6_deu
    S = per.groupby("group").agg(v6=("v6_deu", "mean"), p3=("p3_deu", "mean"), gop=("gop_deu", "mean"), luat=("luat_deu", "mean"),
                                 v6_gopchung=("v6_gop", "mean"), gop_gopchung=("gop_gop", "mean"),
                                 delta=("delta", "mean"), vong_tang=("delta", lambda x: int((x > 0).sum())),
                                 n_vong=("delta", "size")).reset_index()
    md, up = float(per.delta.mean()), int((per.delta > 0).sum())
    full = len(per) == 15 and len(set(groups)) == 3 and len(rounds) == 5
    if not full:
        kl = "CHUA DU (can 3 mo hinh x 5 vong)"
    elif md >= GO_DELTA and up >= GO_PAIRS:
        kl = "DI TIEP"
    elif md > 0:
        kl = "GHI NHAN (co tang nhung duoi nguong)"
    else:
        kl = "DUNG"
    return S, {"delta_tb": md, "cap_tang": up, "n_cap": int(len(per)), "ket_luan": kl, "tung_cap": per}


def to_markdown(R: pd.DataFrame, S: pd.DataFrame, v: dict, vong: dict) -> str:
    f = lambda x: "-" if pd.isna(x) else f"{x:.3f}"
    o = ["# Pilot P3 - ket qua (chi so ban ghi, deu bo, sach/10/5/0 dB, nhieu moi truong)", "",
         f"**Ket luan: {v['ket_luan']}** - Delta TB (gop - v6) = {v['delta_tb']:+.4f}; tang o {v['cap_tang']}/{v['n_cap']} cap "
         f"(nguong: >= +{GO_DELTA} va >= {GO_PAIRS}/15).", "",
         "| mo hinh | v6 rieng | P3 rieng | gop v6+P3 | Delta | vong tang | luat vat ly (khong hoc) | v6 gop chung | gop (gop chung) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, s in S.iterrows():
        o.append(f"| {s.group} | {f(s.v6)} | {f(s.p3)} | {f(s.gop)} | {s.delta:+.4f} | {s.vong_tang}/{s.n_vong} | {f(s.luat)} | "
                 f"{f(s.v6_gopchung)} | {f(s.gop_gopchung)} |")
    o += ["", "## Tung vong (TB sach/10/5/0 dB)", "", "| mo hinh | vong | v6 | P3 | gop | Delta | bien the P3 |", "|---|---|---|---|---|---|---|"]
    for _, p in v["tung_cap"].iterrows():
        o.append(f"| {p.group} | {p['round']} | {f(p.v6_deu)} | {f(p.p3_deu)} | {f(p.gop_deu)} | {p.delta:+.4f} | {vong[p['round']]['chon']} |")
    o += ["", "## Theo bo du lieu (TB vong va sach/10/5/0 dB)", "", "| mo hinh | bo | v6 | P3 | gop |", "|---|---|---|---|---|"]
    c = R[R.snr.isin(BG.SNR_CHINH)]
    for g, gd in c.groupby("group", sort=False):
        for ds in BG.DS:
            o.append(f"| {g} | {ds} | {f(gd[f'v6_{ds}'].mean())} | {f(gd[f'p3_{ds}'].mean())} | {f(gd[f'gop_{ds}'].mean())} |")
    o += ["", "## Theo muc SNR (TB 5 vong, deu bo)", "", "| mo hinh | SNR | v6 | P3 | gop |", "|---|---|---|---|---|"]
    for (g, s), gd in R.groupby(["group", "snr"], sort=False):
        o.append(f"| {g} | {s} | {f(gd.v6_deu.mean())} | {f(gd.p3_deu.mean())} | {f(gd.gop_deu.mean())} |")
    o += ["", "## Chon bien the tren VAL (chot truoc khi xem test)", "", "| vong | chon | " + " | ".join(VARIANTS) + " |",
          "|---|---|" + "---|" * len(VARIANTS)]
    for r, x in vong.items():
        o.append(f"| {r} | {x['chon']} | " + " | ".join(f"{x['val'][k]:.3f}" for k in VARIANTS) + " |")
    o += ["", "Hieu chinh nen khoe (nguon theo vong):"] + [f"- vong {r}: {x['hieu_chinh']}" for r, x in vong.items()]
    o += ["", "Ghi chu: ban ghi train dung cua so SAU GOT PU (pu_cap_mask) de vua CPU (v6 balance off dung toan bo cua so train); "
          "trong so moi bo du lieu bang nhau nen anh huong nho. Test KHONG got."]
    return "\n".join(o)


if __name__ == "__main__":
    main()
