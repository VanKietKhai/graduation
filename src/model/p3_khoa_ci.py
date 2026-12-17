"""p3_khoa_ci.py - (a) KHOA ket qua pilot P3 bang SHA256 va (b) KHOANG TIN CAY bootstrap theo VONG BI (duyet 2026-12-14).

  set AIP491_PIPELINE=C:\\FPT\\AIP491\\Bearing_Fault_Diagnosis_Project\\pipeline1
  python p3_khoa_ci.py --p3 result\\p3_pilot --runs result --store <store_v41>

(a) Lan dau: ghi <p3>/P3_KHOA.json = SHA256 cua 5 file ket qua pilot, 15 file preds_test.csv.gz v6 da dung va 2 file code P3.
    Cac lan sau: KIEM TRA lai tung SHA; file nao bi doi -> dung (khong bao gio ghi de file khoa).
(b) Bootstrap ghep cap theo vong bi (khong train lai, chi doc p3_ban_ghi_test.csv.gz):
    - don vi lay mau = VONG BI (group trong manifest), vi loi chu yeu theo tung vong bi, cac ban ghi cung vong bi khong doc lap;
    - phan tang theo (vong, bo du lieu): moi lan lap rut co hoan lai dung so vong bi cua tang do -> giu cau truc fold
      va giu cac bo co mat trong tung vong (chi so chinh van la TB deu bo);
    - GHEP CAP: cung 1 tap vong bi rut ra dung cho v6, P3, gop va cho ca 3 mo hinh;
    - chi so = chi so chinh (accuracy ban ghi, deu bo, TB sach/10/5/0 dB, TB 5 vong) va accuracy gop chung;
    - B = 2000 lan, seed 2026, khoang phan vi 95 %. Kiem tra: diem uoc luong (trong so = 1) PHAI trung p3_ket_qua.csv.
    Chi do bien thien do MAU VONG BI TEST (mo hinh co dinh), khong do bien thien do train lai / seed khac.
Ghi: <p3>/P3_KHOA.json, <p3>/p3_ci.md, <p3>/p3_ci.csv. Chi numpy + pandas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import chi_so_ban_ghi as BG

HERE = Path(__file__).resolve().parent
KHOA = "P3_KHOA.json"
OUT_FILES = ("pre_registration_p3.json", "p3_vong.json", "p3_ket_qua.csv", "p3_ket_qua.md", "p3_ban_ghi_test.csv.gz")
CODE_FILES = ("p3_dac_trung.py", "p3_pilot.py")
METHODS = ("v6", "p3", "gop")
MOC = 0.75


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files_to_lock(p3: Path, runs: Path) -> dict[str, Path]:
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    prm = reg["params"]
    out = {f"p3/{f}": p3 / f for f in OUT_FILES}
    for g in prm["groups"].split(","):
        for r in prm["rounds"].split(","):
            out[f"v6/{g}_r{r}/preds_test.csv.gz"] = runs / f"{g}_r{r}" / "preds_test.csv.gz"
    out.update({f"code/{f}": HERE / f for f in CODE_FILES})
    missing = [k for k, p in out.items() if not p.is_file()]
    if missing:
        raise SystemExit(f"thieu file de khoa: {missing}")
    return out


def lock_or_verify(p3: Path, runs: Path) -> dict:
    """Chua co khoa -> ghi; da co -> so tung SHA, sai -> dung."""
    kp = p3 / KHOA
    if kp.is_file():
        k = json.loads(kp.read_text(encoding="utf-8"))
        bad = []
        for name, h in k["sha256"].items():
            sub, rest = name.split("/", 1)
            p = {"p3": p3 / rest, "v6": runs / rest, "code": HERE / rest}[sub]
            if not p.is_file() or sha(p) != h:
                bad.append(name)
        if bad:
            raise SystemExit(f"KHOA P3 BI VI PHAM: cac file da doi hoac mat so voi {kp}: {bad}")
        print(f"[khoa] {kp}: {len(k['sha256'])} file khop SHA256 (khoa luc {k['thoi_diem']})")
        return k
    fl = files_to_lock(p3, runs)
    reg = json.loads((p3 / "pre_registration_p3.json").read_text(encoding="utf-8"))
    k = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"), "params_sha": reg["params_sha"],
         "sha256": {n: sha(p) for n, p in fl.items()},
         "ghi_chu": "Ket qua pilot P3 (ket luan theo quy tac chot truoc). Khong sua cac file nay; doi bat cu gi = pilot moi, --out moi."}
    kp.write_text(json.dumps(k, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[khoa] da ghi {kp} ({len(fl)} file)")
    return k


# ---------------------------------------------------------------- bootstrap
def bearing_table(rec: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Gan vong bi (group) cho moi ban ghi qua manifest (file = uid bo phan '/k' cuoi)."""
    fk = manifest["uid"].str.rsplit("/", n=1).str[0]
    fmap = pd.Series(manifest["group"].values, index=fk.values)
    fmap = fmap[~fmap.index.duplicated()]
    rec = rec.copy()
    rec["vong_bi"] = rec["file"].map(fmap)
    if rec["vong_bi"].isna().any():
        raise SystemExit(f"{rec.vong_bi.isna().sum()} ban ghi khong tim thay vong bi trong manifest -> sai --store")
    rr = rec.groupby("vong_bi")["round"].nunique()
    if (rr > 1).any():
        raise SystemExit(f"vong bi nam o nhieu vong test: {list(rr[rr > 1].index)[:5]}")
    return rec


def prepare(rec: pd.DataFrame, snrs=BG.SNR_CHINH):
    """-> (bang vong bi: vong_bi, round, dataset; n [K,S]; dung {(g, c): [K,S]}; groups)."""
    rec = rec[rec.snr.isin(snrs)]
    groups = sorted(rec.group.unique())
    B = rec.drop_duplicates("vong_bi")[["vong_bi", "round", "dataset"]].sort_values(["round", "dataset", "vong_bi"]).reset_index(drop=True)
    kid = {b: i for i, b in enumerate(B.vong_bi)}
    sid = {s: i for i, s in enumerate(snrs)}
    g0 = rec[rec.group == groups[0]]
    n = np.zeros((len(B), len(snrs)))
    np.add.at(n, (g0.vong_bi.map(kid).values, g0.snr.map(sid).values), 1)
    corr = {}
    for g in groups:
        x = rec[rec.group == g]
        if len(x) != len(g0):
            raise SystemExit(f"{g}: so ban ghi khac nhom dau ({len(x)} vs {len(g0)})")
        ki, si = x.vong_bi.map(kid).values, x.snr.map(sid).values
        for c in METHODS:
            a = np.zeros_like(n)
            np.add.at(a, (ki, si), (x[c].values == x.label_id.values).astype(float))
            corr[(g, c)] = a
    return B, n, corr, groups


def draw_weights(B: pd.DataFrame, nboot: int, seed: int) -> np.ndarray:
    """[nboot, K] so lan moi vong bi duoc rut; rut co hoan lai TRONG tung tang (vong, bo), giu kich thuoc tang."""
    rng = np.random.default_rng(seed)
    W = np.zeros((nboot, len(B)))
    for _, ix in B.groupby(["round", "dataset"]).indices.items():
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=nboot)
    return W


def metrics(W: np.ndarray, B: pd.DataFrame, n: np.ndarray, corr: dict, groups) -> dict:
    """W [nb, K] -> {(g, c, 'deu'|'gop'): [nb]}: chi so chinh (deu bo) va gop chung, TB SNR roi TB vong."""
    out = {}
    rounds = sorted(B["round"].unique())
    for g in groups:
        for c in METHODS:
            a = corr[(g, c)]
            deu_r, gop_r = [], []
            for r in rounds:
                ir = np.where(B["round"].values == r)[0]
                accs = []
                for d in sorted(set(B.dataset.values[ir])):
                    k = ir[B.dataset.values[ir] == d]
                    accs.append((W[:, k] @ a[k]) / (W[:, k] @ n[k]))        # [nb, S]
                deu_r.append(np.mean(accs, 0).mean(1))
                gop_r.append(((W[:, ir] @ a[ir]) / (W[:, ir] @ n[ir])).mean(1))
            out[(g, c, "deu")] = np.mean(deu_r, 0)
            out[(g, c, "gop")] = np.mean(gop_r, 0)
    return out


def bootstrap(rec: pd.DataFrame, nboot: int = 2000, seed: int = 2026) -> tuple[pd.DataFrame, dict]:
    B, n, corr, groups = prepare(rec)
    pt = {k: float(v[0]) for k, v in metrics(np.ones((1, len(B))), B, n, corr, groups).items()}
    bs = metrics(draw_weights(B, nboot, seed), B, n, corr, groups)
    rows = []

    def add(name, g, est, dist, moc=None):
        lo, hi = np.percentile(dist, [2.5, 97.5])
        row = {"chi_so": name, "mo_hinh": g, "uoc_luong": est, "ci_thap": float(lo), "ci_cao": float(hi),
               "p_le_0": float((dist <= 0).mean())}
        if moc is not None:
            row["p_duoi_75"] = float((dist < moc).mean())
        rows.append(row)
    for g in groups:
        for c in METHODS:
            add(f"{c} (deu bo)", g, pt[(g, c, "deu")], bs[(g, c, "deu")], MOC)
        add("gop (gop chung)", g, pt[(g, "gop", "gop")], bs[(g, "gop", "gop")], MOC)
        add("Delta gop - v6", g, pt[(g, "gop", "deu")] - pt[(g, "v6", "deu")], bs[(g, "gop", "deu")] - bs[(g, "v6", "deu")])
        add("Delta gop - P3", g, pt[(g, "gop", "deu")] - pt[(g, "p3", "deu")], bs[(g, "gop", "deu")] - bs[(g, "p3", "deu")])
    m = lambda c, t="deu": np.mean([bs[(g, c, t)] for g in groups], 0)
    mp = lambda c, t="deu": float(np.mean([pt[(g, c, t)] for g in groups]))
    add("Delta gop - v6", "TB cac mo hinh", mp("gop") - mp("v6"), m("gop") - m("v6"))
    add("Delta gop - P3", "TB cac mo hinh", mp("gop") - mp("p3"), m("gop") - m("p3"))
    add("gop (deu bo)", "TB cac mo hinh", mp("gop"), m("gop"), MOC)
    info = {"n_vong_bi": int(len(B)), "tang": B.groupby(["round", "dataset"]).size().to_dict(), "nboot": nboot, "seed": seed,
            "diem": pt}
    return pd.DataFrame(rows), info


def check_point(info: dict, p3: Path) -> None:
    """Diem uoc luong bootstrap (trong so 1) phai trung p3_ket_qua.csv."""
    R = pd.read_csv(p3 / "p3_ket_qua.csv", dtype={"snr": str})
    c = R[R.snr.isin(BG.SNR_CHINH)].groupby(["group", "round"]).mean(numeric_only=True).groupby("group").mean()
    for g in c.index:
        for m in METHODS:
            for t in ("deu", "gop"):
                a, b = info["diem"][(g, m, t)], float(c.loc[g, f"{m}_{t}"])
                if abs(a - b) > 1e-9:
                    raise SystemExit(f"bootstrap: diem uoc luong {g} {m}_{t} {a:.6f} khac p3_ket_qua.csv {b:.6f} -> DUNG")


def to_markdown(T: pd.DataFrame, info: dict) -> str:
    o = ["# Pilot P3 - khoang tin cay 95 % (bootstrap ghep cap theo vong bi)", "",
         f"{info['nboot']} lan lap, seed {info['seed']}, {info['n_vong_bi']} vong bi test, phan tang theo (vong, bo du lieu). "
         "Chi so chinh = accuracy ban ghi, deu bo, TB sach/10/5/0 dB, TB 5 vong. "
         "Chi phan anh bien thien do mau vong bi test (mo hinh co dinh).", "",
         "| chi so | mo hinh | uoc luong | CI 95 % | P(<= 0) | P(< 0,75) |", "|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        p75 = "-" if pd.isna(r.get("p_duoi_75", np.nan)) else f"{r.p_duoi_75:.3f}"
        p0 = f"{r.p_le_0:.3f}" if r.chi_so.startswith("Delta") else "-"
        o.append(f"| {r.chi_so} | {r.mo_hinh} | {r.uoc_luong:.4f} | [{r.ci_thap:.4f}, {r.ci_cao:.4f}] | {p0} | {p75} |")
    o += ["", "So vong bi moi tang (vong, bo): " + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in info["tang"].items())]
    return "\n".join(o)


def main(argv=None) -> tuple[pd.DataFrame, dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", default="result/p3_pilot", help="thu muc --out cua p3_pilot.py")
    ap.add_argument("--runs", default="result", help="thu muc chua cac run v6 (chi doc)")
    ap.add_argument("--store", required=True, help="chi doc manifest.csv de biet ban ghi thuoc vong bi nao")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    p3, runs = Path(a.p3), Path(a.runs)
    lock_or_verify(p3, runs)
    man = pd.read_csv(Path(a.store) / "manifest.csv", usecols=["uid", "group"])
    rec = bearing_table(pd.read_csv(p3 / "p3_ban_ghi_test.csv.gz", dtype={"snr": str}), man)
    T, info = bootstrap(rec, a.nboot, a.seed)
    check_point(info, p3)
    T.to_csv(p3 / "p3_ci.csv", index=False)
    md = to_markdown(T, info)
    (p3 / "p3_ci.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return T, info


if __name__ == "__main__":
    main()
