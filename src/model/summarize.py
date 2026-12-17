"""summarize.py - gop cac lan chay, ap dung QUY TAC CHON MO HINH GHI TRUOC (ke hoach v4.1 muc 4.5), ghi selection.json.

  python summarize.py --runs runs                 # can du 5 vong cho moi backbone, ghi selection.json + summary.md
  python summarize.py --runs runs --preview       # xem bang khi chua du 5 vong; KHONG ghi selection.json

Quy tac (chot truoc khi train):
  1. Chi so chinh: macro-F1 tren fold test, trung binh deu 6 muc SNR, roi trung binh 5 vong.
  2. Pha hoa chi khi chenh nhau duoi 0.01 so voi mo hinh dung dau. Xet lan luot:
     (a) macro-F1 trung binh o 0/-5/-10 dB, (b) recall lop ball, (c) it tham so hon.
     O (a) va (b) dung cung nguong 0.01: chenh duoi 0.01 thi coi la hoa va xet tieu chi ke tiep.
Chi tinh cac lan chay chinh: co CBAM, pretrained, can bang (ten nhom *_cbam1_pre1_bal1).

v4.2 (ke hoach v4.2, ghi truoc khi chay):  python summarize.py --runs runs --v42 [--preview]
  Can selection.json (v4.1) da khoa. Doc 3 nhom *_cbam1_pre1_bal1_hyb1 (du 5 vong).
  1. Hybrid co giup khong: tung backbone, Chi so 1 hybrid - Chi so 1 ban chi CWT (cung 5 fold); "giup" khi >= +0.01.
  2. Thang v4.2: cung quy tac 4.5 tren 3 nhom hybrid.
  3. Mo hinh CUOI (cham HUST, gian 608): thang v4.2 neu hon thang v4.1 it nhat 0.01, neu khong giu thang v4.1.
  Ghi selection_v42.json + summary_v42.md (1 lan, khong ghi de). selection.json KHONG bi dong vao.

v5 (ke hoach v5, ghi truoc khi chay):  python summarize.py --runs runs --v5 [--preview]
  Can selection_v42.json da khoa. Doc 3 nhom v4.2 *_hyb1 va 3 nhom v5 *_hyb1_v5 (du 5 vong).
  1. NHAN v5 cho CA 3 model neu TB Chi so 1 cua 3 nhom v5 >= TB cua 3 nhom v4.2 + 0.01 (moc v4.2 0.4201 -> nguong 0.4301).
     Khong tron (model nay v5, model kia v4.2).
  2. Bo dang dung (v5 neu nhan, neu khong v4.2): ghi ca 3 nhom (final_groups). Nhom 'final_group' (bat buoc co khi cham
     HUST) = thang theo quy tac 4.5 trong bo dang dung.
  Ghi selection_v5.json + summary_v5.md (1 lan, khong ghi de). selection.json, selection_v42.json KHONG bi dong vao.
v6 (ke hoach v6, ghi truoc):  python summarize.py --runs runs --v6 [--preview]
  Can selection_v5.json da khoa. Moc = 3 nhom "bo dung tiep" trong selection_v5.json (final_groups). v6 = 3 nhom
  <backbone>_cbam1_pre1_bal0_hyb1_v6 (du 5 vong). NHAN v6 cho CA 3 model neu TB Chi so 1 v6 >= TB moc + 0.01
  (moc v5 0.5356 -> nguong 0.5456); khong dat thi giu bo cu. Bang phu (CHI bao cao): quy tac chon checkpoint cu trong
  cung lan chay (metrics_test_quytaccu.json) va doi chung B3 *_bal0_hyb1_v5 neu co. Ghi selection_v6.json + summary_v6.md 1 lan.
v7 (ke hoach v7, ghi truoc):  python summarize.py --runs runs --v7 [--preview]
  Can selection_v6.json da khoa. Moc = 3 nhom "bo dung tiep" trong selection_v6.json. v7 = 3 nhom
  <backbone>_cbam1_pre1_bal0_hyb1_v7 (= v6 + 14 dac trung tan so loi). NHAN v7 cho CA 3 model neu TB Chi so 1 v7 >= TB moc
  + 0.01 (moc v6 0.5586 -> nguong 0.5686); khong dat thi giu bo cu va bao cao ket qua am. Chi so phu (CHI bao cao):
  ty le inner -> outer, recall ball o -10 dB (gop 5 vong), quy tac checkpoint cu. Ghi selection_v7.json + summary_v7.md 1 lan.
v8 (ke hoach nhieu da dang, ghi truoc 2026-12-14). MOI so sanh v8 dung GIAO THUC 2 (test chi nhieu Noise15, file *_p2).
  Buoc 1 - chon bien the CHI THEO VAL:  python summarize.py --runs runs --v8-bien-the [--preview]
    3 nhom ResNet18: A1 *_v8_env0 (chi nhieu mau), A2 *_v8 (50% nhieu that), A3 *_v8_env100 (chi nhieu that), du 5 vong.
    Diem = macro-F1 val (trong so EMA) tai epoch duoc chon (quy tac v6), TB 3 muc SNR val, TB 5 vong. KHONG doc file test.
    Thang = diem cao nhat; chenh < 0.005 coi la hoa, uu tien A2 > A1 > A3. Ghi bien_the_v8.json 1 lan.
  Buoc 2 - quyet dinh v8:  python summarize.py --runs runs --v8 [--preview]
    Can bien_the_v8.json + lock moi nhat (selection_v7.json neu co, khong thi selection_v6.json). A0 = 3 nhom bo dang dung
    cham lai bang giao thuc 2 (evaluate.py --noise noise15). v8 = 3 nhom cua bien the thang. NHAN v8 cho CA 3 model neu
    TB Chi so 1 (p2) v8 >= TB A0 + 0.01 VA accuracy ban ghi deu bo (sach..0 dB, p2) v8 >= A0 - 0.005; khong thi giu bo cu.
    Bao cao them: ty le sup ve normal o -5/-10 dB, khoang ho mien nhieu (p2v - p2), epoch tot nhat. Ghi selection_v8.json 1 lan.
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

MAIN_BACKBONES = ("resnet18", "efficientnet_b0", "convnext_tiny")
TOL = 0.01
LOW = ("0", "-5", "-10")


def load_runs(runs: Path) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = {}
    for cfgf in sorted(runs.glob("*/config.json")):
        d = cfgf.parent
        if not (d / "metrics_test.json").is_file() or not (d / "preds_test.csv.gz").is_file():
            continue
        cfg = json.loads(cfgf.read_text(encoding="utf-8"))
        if cfg.get("epochs") != 25 or cfg.get("samples") != 20000:
            print(f"[bo qua] {d.name}: lan chay thu (epochs={cfg.get('epochs')}, samples={cfg.get('samples')}), khong tinh vao ket qua")
            continue
        if cfg.get("protocol", "bearing") != "bearing":
            print(f"[rieng] {d.name}: cap 1 (vong bi da biet), khong dung de chon mo hinh")
            continue
        if int(cfg["round"]) == -1:
            print(f"[rieng] {d.name}: moc train toan bo (khong co fold test), chi dung khi cham HUST")
            continue
        out.setdefault(cfg["group"], {})[int(cfg["round"])] = d
    return out


def group_row(group: str, rounds: dict[int, Path], tag: str = "") -> dict:
    """tag '' = giao thuc 1 (metrics_test.json); '_p2' = giao thuc 2 (v8)."""
    mets = {r: json.loads((d / f"metrics_test{tag}.json").read_text(encoding="utf-8")) for r, d in rounds.items()}
    per_round = [mets[r]["macro_f1_mean_snr"] for r in sorted(mets)]
    preds = pd.concat([pd.read_csv(rounds[r] / f"preds_test{tag}.csv.gz", dtype={"snr": str}) for r in sorted(rounds)], ignore_index=True)
    preds["snr"] = preds["snr"].astype(str)
    oof = {s: engine.macro_f1(g["label_id"].values, g["pred"].values) for s, g in preds.groupby("snr", sort=False)}
    oof_rec = {s: engine.recalls(g["label_id"].values, g["pred"].values) for s, g in preds.groupby("snr", sort=False)}
    cfg = json.loads((next(iter(rounds.values())) / "config.json").read_text(encoding="utf-8"))
    return {"group": group, "backbone": cfg["backbone"], "rounds": sorted(rounds), "params": cfg["params"],
            "main": float(np.mean(per_round)), "main_std": float(np.std(per_round, ddof=1)) if len(per_round) > 1 else 0.0,
            "per_round": per_round,
            "low": float(np.mean([mets[r]["macro_f1_low_snr"] for r in mets])),
            "ball": float(np.mean([mets[r]["ball_recall_mean_snr"] for r in mets])),
            "oof_main": float(np.mean(list(oof.values()))),
            "oof_low": float(np.mean([oof[s] for s in LOW if s in oof])),
            "oof_recall_mean_snr": [float(v) for v in np.mean(list(oof_rec.values()), axis=0)],
            "oof_per_snr": oof,
            "inner_to_outer": _rate(preds, 2, 1), "ball_recall_m10": _rate(preds[preds["snr"] == "-10"], 3, 3),
            "best_pt_sha256": {str(r): _sha(rounds[r] / "best.pt") for r in sorted(rounds)},
            "run_dirs": {str(r): str(rounds[r]) for r in sorted(rounds)}}


def select(rows: list[dict], tol: float = TOL) -> tuple[dict, list[str]]:
    """Ap dung quy tac muc 4.5. Tra ve (mo hinh thang, cac buoc da xet)."""
    trail = []
    top = max(rows, key=lambda r: r["main"])
    cand = [r for r in rows if top["main"] - r["main"] < tol]
    trail.append(f"chi so chinh: dung dau {top['backbone']} {top['main']:.4f}; trong nguong {tol}: {[r['backbone'] for r in cand]}")
    if len(cand) == 1:
        return cand[0], trail
    for key, name in (("low", "macro-F1 0/-5/-10 dB"), ("ball", "recall ball")):
        best = max(r[key] for r in cand)
        cand = [r for r in cand if best - r[key] < tol]
        trail.append(f"pha hoa theo {name}: con {[r['backbone'] for r in cand]}")
        if len(cand) == 1:
            return cand[0], trail
    win = min(cand, key=lambda r: r["params"])
    trail.append(f"pha hoa theo so tham so: {win['backbone']} ({win['params']:,})")
    return win, trail


def _rate(preds: pd.DataFrame, true: int, pred: int) -> float | None:
    """Ty le cua so lop that `true` bi du doan la `pred` (gop moi vong / SNR trong preds). Chi de bao cao."""
    g = preds[preds["label_id"] == true]
    return float((g["pred"] == pred).mean()) if len(g) else None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def table_md(rows: list[dict]) -> str:
    lines = ["| Nhom | Vong | Tham so | Chi so 1 (TB 5 vong +- SD) | OOF | 0/-5/-10 dB | Recall ball |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["main"]):
        lines.append(f"| {r['group']} | {len(r['rounds'])} | {r['params'] / 1e6:.2f} M | {r['main']:.4f} +- {r['main_std']:.4f} | "
                     f"{r['oof_main']:.4f} | {r['low']:.4f} | {r['ball']:.4f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--backbones", default=",".join(MAIN_BACKBONES))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--v42", action="store_true", help="chon mo hinh v4.2 (hybrid), ghi selection_v42.json")
    ap.add_argument("--v5", action="store_true", help="quyet dinh v5 cho ca 3 model, ghi selection_v5.json")
    ap.add_argument("--v6", action="store_true", help="quyet dinh v6 cho ca 3 model, ghi selection_v6.json")
    ap.add_argument("--v7", action="store_true", help="quyet dinh v7 cho ca 3 model, ghi selection_v7.json")
    ap.add_argument("--v8-bien-the", action="store_true", help="v8 buoc 1: chon bien the A1/A2/A3 theo VAL, ghi bien_the_v8.json")
    ap.add_argument("--v8", action="store_true", help="v8 buoc 2: quyet dinh v8 (giao thuc 2), ghi selection_v8.json")
    ap.add_argument("--v9b-bien-the", action="store_true",
                    help="v9b buoc 1: chon dai tan B1 (full) / B2 (cat) theo VAL tren ResNet18 + dieu kien di tiep, ghi bien_the_v9b.json")
    ap.add_argument("--v9", action="store_true", help="v9b buoc 2: quyet dinh v9b so voi v8 (giao thuc 2), ghi selection_v9.json")
    ap.add_argument("--dung-som", action="store_true",
                    help="--v9: DUNG SOM v9b (ke hoach HUST 2026-12-17) khi chi co ResNet18 v9b va moc .01 khong the dat; ghi selection_v9.json = GIU v8")
    a = ap.parse_args()
    if a.v8_bien_the:
        return main_v8_bien_the(Path(a.runs), a)
    if a.v9b_bien_the:
        return main_v9b_bien_the(Path(a.runs), a)
    if a.v9:
        return main_v9(Path(a.runs), a)
    runs = Path(a.runs)
    groups = load_runs(runs)
    rows = [group_row(g, rs) for g, rs in sorted(groups.items())]
    print(table_md(rows))
    if a.v42:
        return main_v42(runs, groups, rows, a)
    if a.v5:
        return main_v5(runs, groups, rows, a)
    if a.v6:
        return main_v6(runs, groups, rows, a)
    if a.v7:
        return main_v7(runs, groups, rows, a)
    if a.v8:
        return main_v8(runs, a)
    main_groups = [f"{b}_cbam1_pre1_bal1" for b in a.backbones.split(",")]
    cand = [r for r in rows if r["group"] in main_groups]
    missing = [g for g in main_groups if g not in groups or sorted(groups[g]) != [0, 1, 2, 3, 4]]
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] da du 5 vong nhung dang o che do preview; khong ghi selection.json"); return
    if (runs / "selection.json").exists():
        raise SystemExit("selection.json da ton tai: lua chon da khoa, khong chon lai")
    win, trail = select(cand)
    sel = {"winner_backbone": win["backbone"], "winner_group": win["group"], "rule": "ke hoach v4.1 muc 4.5", "tol": TOL,
           "trail": trail, "candidates": cand, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary.md").write_text("# Ket qua trong mien (fold test)\n\n" + table_md(rows) + "\n\n## Chon mo hinh\n\n"
                                     + "\n".join(f"- {t}" for t in trail) + f"\n\n**Thang: {win['backbone']}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> THANG: {win['backbone']} (da ghi {runs / 'selection.json'})")


def main_v42(runs: Path, groups: dict, rows: list[dict], a) -> None:
    selp = runs / "selection.json"
    if not selp.is_file():
        raise SystemExit("can selection.json (v4.1) da khoa truoc khi chon v4.2")
    sel = json.loads(selp.read_text(encoding="utf-8"))
    bbs = a.backbones.split(",")
    hyb = [f"{b}_cbam1_pre1_bal1_hyb1" for b in bbs]
    missing = [g for g in hyb if g not in groups or sorted(groups[g]) != [0, 1, 2, 3, 4]]
    by = {r["group"]: r for r in rows}
    v41 = {c["group"]: c for c in sel["candidates"]}
    lines = ["| Backbone | Chi CWT (v4.1) | Hybrid (v4.2) | Chenh TB | Chenh tung vong | Giup (>= +0.01) |", "|---|---|---|---|---|---|"]
    compare = {}
    for b, g in zip(bbs, hyb):
        base = v41.get(f"{b}_cbam1_pre1_bal1")
        if g not in by or base is None:
            continue
        h = by[g]
        n = min(len(h["per_round"]), len(base["per_round"]))
        diffs = [h["per_round"][k] - base["per_round"][k] for k in range(n)] if h["rounds"] == base["rounds"][:len(h["rounds"])] else []
        d = h["main"] - base["main"]
        compare[b] = {"cwt": base["main"], "hybrid": h["main"], "diff": d, "diff_per_round": diffs, "helps": d >= TOL}
        lines.append(f"| {b} | {base['main']:.4f} | {h['main']:.4f} | {d:+.4f} | {' '.join('%+.3f' % x for x in diffs)} | "
                     f"{'co' if d >= TOL else 'khong'} |")
    print("\n" + "\n".join(lines))
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v42.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi selection_v42.json"); return
    if (runs / "selection_v42.json").exists():
        raise SystemExit("selection_v42.json da ton tai: lua chon v4.2 da khoa")
    cand = [by[g] for g in hyb]
    win, trail = select(cand)
    w41 = v41[sel["winner_group"]]
    gain = win["main"] - w41["main"]
    final = win if gain >= TOL else w41
    trail.append(f"so voi thang v4.1 {w41['group']} {w41['main']:.4f}: chenh {gain:+.4f} -> mo hinh cuoi {final['group']}")
    out = {"winner_v42_group": win["group"], "winner_v42_backbone": win["backbone"], "final_group": final["group"],
           "final_backbone": final["backbone"], "rule": "ke hoach v4.2 (ghi truoc)", "tol": TOL, "trail": trail,
           "hybrid_vs_cwt": compare, "candidates": cand, "v41_winner": w41,
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v42.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary_v42.md").write_text("# v4.2 hybrid (fold test, nhieu moi truong)\n\n" + table_md(cand) + "\n\n## Hybrid so voi chi CWT\n\n"
                                         + "\n".join(lines) + "\n\n## Chon mo hinh\n\n" + "\n".join(f"- {t}" for t in trail)
                                         + f"\n\n**Thang v4.2: {win['backbone']} | Mo hinh cuoi: {final['group']}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> THANG v4.2: {win['backbone']} | MO HINH CUOI: {final['group']} (da ghi selection_v42.json)")


def main_v5(runs: Path, groups: dict, rows: list[dict], a) -> None:
    p42 = runs / "selection_v42.json"
    if not p42.is_file():
        raise SystemExit("can selection_v42.json da khoa truoc khi quyet dinh v5")
    bbs = a.backbones.split(",")
    g42 = [f"{b}_cbam1_pre1_bal1_hyb1" for b in bbs]
    g5 = [g + "_v5" for g in g42]
    by = {r["group"]: r for r in rows}
    missing = [g for g in g42 + g5 if g not in groups or sorted(groups[g]) != [0, 1, 2, 3, 4]]
    lines = ["| Backbone | v4.2 | v5 | Chenh | Chenh tung vong | Low-SNR v4.2 / v5 | Ball v4.2 / v5 |", "|---|---|---|---|---|---|---|"]
    compare = {}
    for b, x, y in zip(bbs, g42, g5):
        if x not in by or y not in by:
            continue
        o, n = by[x], by[y]
        diffs = [n["per_round"][k] - o["per_round"][k] for k in range(min(len(o["per_round"]), len(n["per_round"])))] \
            if n["rounds"] == o["rounds"][:len(n["rounds"])] else []
        compare[b] = {"v42": o["main"], "v5": n["main"], "diff": n["main"] - o["main"], "diff_per_round": diffs,
                      "low_v42": o["low"], "low_v5": n["low"], "ball_v42": o["ball"], "ball_v5": n["ball"]}
        lines.append(f"| {b} | {o['main']:.4f} | {n['main']:.4f} | {n['main'] - o['main']:+.4f} | {' '.join('%+.3f' % d for d in diffs)} | "
                     f"{o['low']:.4f} / {n['low']:.4f} | {o['ball']:.4f} / {n['ball']:.4f} |")
    print("\n" + "\n".join(lines))
    if compare:
        m42 = float(np.mean([c["v42"] for c in compare.values()])); m5 = float(np.mean([c["v5"] for c in compare.values()]))
        print(f"\nTB {len(compare)} model: v4.2 {m42:.4f} | v5 {m5:.4f} | chenh {m5 - m42:+.4f} (nguong +{TOL})")
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v5.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi selection_v5.json"); return
    if (runs / "selection_v5.json").exists():
        raise SystemExit("selection_v5.json da ton tai: quyet dinh v5 da khoa")
    m42 = float(np.mean([by[g]["main"] for g in g42])); m5 = float(np.mean([by[g]["main"] for g in g5]))
    adopt = m5 >= m42 + TOL - 1e-12
    use = g5 if adopt else g42
    cand = [by[g] for g in use]
    win, trail = select(cand)
    trail.insert(0, f"TB Chi so 1 3 model: v4.2 {m42:.4f}, v5 {m5:.4f}, chenh {m5 - m42:+.4f} -> "
                    + ("NHAN v5 cho ca 3 model" if adopt else "GIU v4.2 cho ca 3 model"))
    out = {"adopt_v5": bool(adopt), "mean_v42": m42, "mean_v5": m5, "threshold": m42 + TOL, "final_groups": use,
           "final_group": win["group"], "final_backbone": win["backbone"], "rule": "ke hoach v5 (ghi truoc)", "tol": TOL,
           "trail": trail, "v5_vs_v42": compare, "candidates": [by[g] for g in g42 + g5],
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v5.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary_v5.md").write_text("# v5 so voi v4.2 (fold test, nhieu moi truong)\n\n" + table_md([by[g] for g in g42 + g5])
                                        + "\n\n## Tung model\n\n" + "\n".join(lines) + "\n\n## Quyet dinh\n\n"
                                        + "\n".join(f"- {t}" for t in trail) + f"\n\n**Bo dung tiep: {', '.join(use)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> {'NHAN v5' if adopt else 'GIU v4.2'} | bo dung tiep: {use} (da ghi selection_v5.json)")


def _quytaccu(rounds: dict[int, Path]) -> float | None:
    """TB Chi so 1 theo quy tac chon checkpoint cu (file *_quytaccu trong lan chay v6). Chi de bao cao."""
    vals = []
    for d in rounds.values():
        f = d / "metrics_test_quytaccu.json"
        if not f.is_file():
            return None
        vals.append(json.loads(f.read_text(encoding="utf-8"))["macro_f1_mean_snr"])
    return float(np.mean(vals)) if vals else None


def main_v6(runs: Path, groups: dict, rows: list[dict], a) -> None:
    p5 = runs / "selection_v5.json"
    if not p5.is_file():
        raise SystemExit("can selection_v5.json da khoa truoc khi quyet dinh v6")
    s5 = json.loads(p5.read_text(encoding="utf-8"))
    bbs = a.backbones.split(",")
    base = list(s5["final_groups"])                       # bo dang dung (v5 neu da nhan)
    by_bb = {g.split("_cbam")[0]: g for g in base}
    g6 = [f"{b}_cbam1_pre1_bal0_hyb1_v6" for b in bbs]
    by = {r["group"]: r for r in rows}
    missing = [g for g in [by_bb.get(b, f"{b}?") for b in bbs] + g6 if g not in groups or sorted(groups[g]) != [0, 1, 2, 3, 4]]
    lines = ["| Backbone | Moc (bo dang dung) | v6 | Chenh | Chenh tung vong | Low-SNR moc / v6 | Ball moc / v6 | v6 quy tac cu (bao cao) | B3 seed 42 (bao cao) |",
             "|---|---|---|---|---|---|---|---|---|"]
    compare = {}
    for b, y in zip(bbs, g6):
        x = by_bb.get(b)
        if x not in by or y not in by:
            continue
        o, n = by[x], by[y]
        diffs = [n["per_round"][k] - o["per_round"][k] for k in range(min(len(o["per_round"]), len(n["per_round"])))] \
            if n["rounds"] == o["rounds"][:len(n["rounds"])] else []
        qc = _quytaccu(groups[y])
        b3 = by.get(f"{b}_cbam1_pre1_bal0_hyb1_v5")
        compare[b] = {"base_group": x, "base": o["main"], "v6": n["main"], "diff": n["main"] - o["main"], "diff_per_round": diffs,
                      "low_base": o["low"], "low_v6": n["low"], "ball_base": o["ball"], "ball_v6": n["ball"],
                      "v6_quy_tac_cu_chi_bao_cao": qc, "b3_seed42_chi_bao_cao": b3["main"] if b3 else None}
        lines.append(f"| {b} | {o['main']:.4f} | {n['main']:.4f} | {n['main'] - o['main']:+.4f} | {' '.join('%+.3f' % d for d in diffs)} | "
                     f"{o['low']:.4f} / {n['low']:.4f} | {o['ball']:.4f} / {n['ball']:.4f} | "
                     f"{'-' if qc is None else '%.4f' % qc} | {'-' if b3 is None else '%.4f' % b3['main']} |")
    print("\n" + "\n".join(lines))
    if compare:
        mb = float(np.mean([c["base"] for c in compare.values()])); m6 = float(np.mean([c["v6"] for c in compare.values()]))
        print(f"\nTB {len(compare)} model: moc {mb:.4f} | v6 {m6:.4f} | chenh {m6 - mb:+.4f} (nguong +{TOL})")
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v6.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi selection_v6.json"); return
    if (runs / "selection_v6.json").exists():
        raise SystemExit("selection_v6.json da ton tai: quyet dinh v6 da khoa")
    gb = [by_bb[b] for b in bbs]
    mb = float(np.mean([by[g]["main"] for g in gb])); m6 = float(np.mean([by[g]["main"] for g in g6]))
    adopt = m6 >= mb + TOL - 1e-12
    use = g6 if adopt else gb
    win, trail = select([by[g] for g in use])
    trail.insert(0, f"TB Chi so 1 3 model: moc {mb:.4f}, v6 {m6:.4f}, chenh {m6 - mb:+.4f}, nguong {mb + TOL:.4f} -> "
                    + ("NHAN v6 cho ca 3 model" if adopt else "GIU bo cu cho ca 3 model"))
    out = {"adopt_v6": bool(adopt), "mean_base": mb, "mean_v6": m6, "threshold": mb + TOL, "base_groups": gb, "final_groups": use,
           "final_group": win["group"], "final_backbone": win["backbone"], "rule": "ke hoach v6 (ghi truoc)", "tol": TOL,
           "trail": trail, "v6_vs_base": compare, "candidates": [by[g] for g in gb + g6],
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v6.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary_v6.md").write_text("# v6 so voi bo dang dung (fold test, nhieu moi truong)\n\n" + table_md([by[g] for g in gb + g6])
                                        + "\n\n## Tung model\n\n" + "\n".join(lines) + "\n\n## Quyet dinh\n\n"
                                        + "\n".join(f"- {t}" for t in trail) + f"\n\n**Bo dung tiep: {', '.join(use)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> {'NHAN v6' if adopt else 'GIU bo cu'} | bo dung tiep: {use} (da ghi selection_v6.json)")


def _f(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def main_v7(runs: Path, groups: dict, rows: list[dict], a) -> None:
    p6 = runs / "selection_v6.json"
    if not p6.is_file():
        raise SystemExit("can selection_v6.json da khoa truoc khi quyet dinh v7")
    s6 = json.loads(p6.read_text(encoding="utf-8"))
    bbs = a.backbones.split(",")
    by_bb = {g.split("_cbam")[0]: g for g in s6["final_groups"]}      # bo dang dung (v6 neu da nhan)
    g7 = [f"{b}_cbam1_pre1_bal0_hyb1_v7" for b in bbs]
    by = {r["group"]: r for r in rows}
    missing = [g for g in [by_bb.get(b, f"{b}?") for b in bbs] + g7 if g not in groups or sorted(groups[g]) != [0, 1, 2, 3, 4]]
    lines = ["| Backbone | Moc (bo dang dung) | v7 | Chenh | Chenh tung vong | Low-SNR moc / v7 | Ball moc / v7 | "
             "inner->outer moc / v7 | Ball -10 dB moc / v7 | v7 quy tac cu (bao cao) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    compare = {}
    for b, y in zip(bbs, g7):
        x = by_bb.get(b)
        if x not in by or y not in by:
            continue
        o, n = by[x], by[y]
        diffs = [n["per_round"][k] - o["per_round"][k] for k in range(min(len(o["per_round"]), len(n["per_round"])))] \
            if n["rounds"] == o["rounds"][:len(n["rounds"])] else []
        qc = _quytaccu(groups[y])
        compare[b] = {"base_group": x, "base": o["main"], "v7": n["main"], "diff": n["main"] - o["main"], "diff_per_round": diffs,
                      "low_base": o["low"], "low_v7": n["low"], "ball_base": o["ball"], "ball_v7": n["ball"],
                      "inner_to_outer_base": o["inner_to_outer"], "inner_to_outer_v7": n["inner_to_outer"],
                      "ball_m10_base": o["ball_recall_m10"], "ball_m10_v7": n["ball_recall_m10"],
                      "v7_quy_tac_cu_chi_bao_cao": qc}
        lines.append(f"| {b} | {o['main']:.4f} | {n['main']:.4f} | {n['main'] - o['main']:+.4f} | {' '.join('%+.3f' % d for d in diffs)} | "
                     f"{o['low']:.4f} / {n['low']:.4f} | {o['ball']:.4f} / {n['ball']:.4f} | "
                     f"{_f(o['inner_to_outer'])} / {_f(n['inner_to_outer'])} | {_f(o['ball_recall_m10'])} / {_f(n['ball_recall_m10'])} | {_f(qc)} |")
    print("\n" + "\n".join(lines))
    if compare:
        mb = float(np.mean([c["base"] for c in compare.values()])); m7 = float(np.mean([c["v7"] for c in compare.values()]))
        print(f"\nTB {len(compare)} model: moc {mb:.4f} | v7 {m7:.4f} | chenh {m7 - mb:+.4f} (nguong +{TOL})")
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v7.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi selection_v7.json"); return
    if (runs / "selection_v7.json").exists():
        raise SystemExit("selection_v7.json da ton tai: quyet dinh v7 da khoa")
    gb = [by_bb[b] for b in bbs]
    mb = float(np.mean([by[g]["main"] for g in gb])); m7 = float(np.mean([by[g]["main"] for g in g7]))
    adopt = m7 >= mb + TOL - 1e-12
    use = g7 if adopt else gb
    win, trail = select([by[g] for g in use])
    trail.insert(0, f"TB Chi so 1 3 model: moc {mb:.4f}, v7 {m7:.4f}, chenh {m7 - mb:+.4f}, nguong {mb + TOL:.4f} -> "
                    + ("NHAN v7 cho ca 3 model" if adopt else "GIU bo cu cho ca 3 model (ket qua am, van bao cao)"))
    out = {"adopt_v7": bool(adopt), "mean_base": mb, "mean_v7": m7, "threshold": mb + TOL, "base_groups": gb, "final_groups": use,
           "final_group": win["group"], "final_backbone": win["backbone"], "rule": "ke hoach v7 (ghi truoc)", "tol": TOL,
           "trail": trail, "v7_vs_base": compare, "candidates": [by[g] for g in gb + g7],
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v7.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (runs / "summary_v7.md").write_text("# v7 so voi bo dang dung (fold test, nhieu moi truong)\n\n" + table_md([by[g] for g in gb + g7])
                                        + "\n\n## Tung model\n\n" + "\n".join(lines) + "\n\n## Quyet dinh\n\n"
                                        + "\n".join(f"- {t}" for t in trail) + f"\n\n**Bo dung tiep: {', '.join(use)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> {'NHAN v7' if adopt else 'GIU bo cu'} | bo dung tiep: {use} (da ghi selection_v7.json)")


# ---------------------------------------------------------------- v8 (giao thuc 2)
V8_BIEN_THE = (("", "A2: 50% nhieu that + 50% nhieu mau v8"), ("_env0", "A1: chi nhieu mau v8"),
               ("_env100", "A3: chi nhieu that"))          # thu tu = uu tien khi hoa
V8_HOA = 0.005


def _v8_group(b: str, sfx: str) -> str:
    return f"{b}_cbam1_pre1_bal0_hyb1_v8{sfx}"


def _standard_dirs(runs: Path, group: str, need: tuple[str, ...]) -> dict[int, Path]:
    out = {}
    for r in range(5):
        d = runs / f"{group}_r{r}"
        if not all((d / f).is_file() for f in ("config.json",) + need):
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if cfg.get("epochs") == 25 and cfg.get("samples") == 20000 and cfg.get("protocol", "bearing") == "bearing":
            out[r] = d
    return out


def _best_row(d: Path) -> dict:
    """Dong history.csv cua epoch duoc chon: lap lai dung quy tac luu best.pt (val_ma tang hon 1e-6)."""
    h = pd.read_csv(d / "history.csv")
    best, row = float("-inf"), None
    for _, x in h.iterrows():
        if x["val_ma"] > best + 1e-6:
            best, row = x["val_ma"], x
    return row.to_dict()


def main_v8_bien_the(runs: Path, a) -> None:
    out_f = runs / "bien_the_v8.json"
    res, missing = {}, []
    for sfx, name in V8_BIEN_THE:
        g = _v8_group("resnet18", sfx)
        ds = _standard_dirs(runs, g, ("history.csv", "metrics_test_p2.json"))    # chi kiem tra lan chay da xong, KHONG doc so test
        if sorted(ds) != [0, 1, 2, 3, 4]:
            missing.append(f"{g} ({len(ds)}/5 vong)")
        if not ds:
            continue
        per = {}
        for r, d in ds.items():
            br = _best_row(d)
            per[r] = {"epoch": int(br["epoch"]), "val_f1_ema": float(br["val_f1_ema"]), "train_acc": float(br["train_acc"])}
        res[sfx] = {"group": g, "ten": name, "diem_val": float(np.mean([v["val_f1_ema"] for v in per.values()])), "tung_vong": per}
    print("\nv8 buoc 1 - chon bien the theo VAL (macro-F1 EMA tai epoch duoc chon, TB 5 vong); KHONG doc file test")
    for sfx, v in res.items():
        print(f"  {v['ten']:<42} {v['group']:<45} {v['diem_val']:.4f} | epoch {[x['epoch'] for x in v['tung_vong'].values()]}")
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi bien_the_v8.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi bien_the_v8.json"); return
    if out_f.exists():
        raise SystemExit("bien_the_v8.json da ton tai: bien the v8 da chot")
    top = max(v["diem_val"] for v in res.values())
    win = next(sfx for sfx, _ in V8_BIEN_THE if top - res[sfx]["diem_val"] < V8_HOA)
    out = {"bien_the": win, "group_resnet18": res[win]["group"], "ten": res[win]["ten"], "diem": res,
           "quy_tac": f"max macro-F1 val EMA tai epoch chon (TB 5 vong); chenh < {V8_HOA} = hoa, uu tien A2 > A1 > A3",
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    out_f.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    p_env = {"": 0.5, "_env0": 0.0, "_env100": 1.0}[win]
    print(f"\n=> BIEN THE v8: {res[win]['ten']} -> chay EfficientNet-B0 va ConvNeXt-Tiny voi --p-env {p_env} (da ghi {out_f.name})")


def _ban_ghi_p2(ds: dict[int, Path]) -> float:
    import chi_so_ban_ghi as BG
    R = []
    for r, d in ds.items():
        t, _ = BG.run_tables(pd.read_csv(d / "preds_test_p2.csv.gz", dtype={"snr": str}))
        t["group"], t["round"] = "g", r
        R.append(t)
    return float(BG.summarize_groups(pd.concat(R, ignore_index=True)).iloc[0].chinh_tb)


def _v8_extra(ds: dict[int, Path]) -> dict:
    """Chi so phu (CHI bao cao): sup ve normal o -5/-10 dB, khoang ho p2v - p2, epoch tot nhat, train acc tai epoch do."""
    P = pd.concat([pd.read_csv(d / "preds_test_p2.csv.gz", dtype={"snr": str}) for d in ds.values()], ignore_index=True)
    out = {}
    for s in ("-5", "-10"):
        g = P[(P.snr == s) & (P.label_id != 0)]
        out[f"sup_normal_{s}"] = float((g.pred == 0).mean()) if len(g) else None
    gaps = []
    for d in ds.values():
        if (d / "preds_test_p2v.csv.gz").is_file():
            v = pd.read_csv(d / "preds_test_p2v.csv.gz", dtype={"snr": str})
            q = pd.read_csv(d / "preds_test_p2.csv.gz", dtype={"snr": str})
            ss = sorted(set(v.snr) & set(q.snr) - {"clean"})
            f = lambda x: np.mean([engine.macro_f1(x[x.snr == t].label_id.values, x[x.snr == t].pred.values) for t in ss])
            gaps.append(f(v) - f(q))
    out["khoang_ho_p2v_tru_p2"] = float(np.mean(gaps)) if len(gaps) == len(ds) else None
    rows = [_best_row(d) if (d / "history.csv").is_file() else None for d in ds.values()]
    out["epoch_tot_nhat"] = [int(x["epoch"]) if x else None for x in rows]
    out["train_acc_tai_epoch_tot"] = float(np.mean([x["train_acc"] for x in rows if x])) if all(rows) else None
    return out


def main_v8(runs: Path, a) -> None:
    pb = runs / "selection_v7.json"
    if not pb.is_file():
        if any(runs.glob("*_v7_r[0-4]")):
            raise SystemExit("co lan chay v7 nhung chua co selection_v7.json: khoa v7 truoc (summarize.py --v7)")
        pb = runs / "selection_v6.json"
    if not pb.is_file():
        raise SystemExit("can selection_v6.json (hoac selection_v7.json) da khoa truoc khi quyet dinh v8")
    sb = json.loads(pb.read_text(encoding="utf-8"))
    pv = runs / "bien_the_v8.json"
    if not pv.is_file():
        raise SystemExit("can bien_the_v8.json (summarize.py --v8-bien-the) truoc khi quyet dinh v8")
    sv = json.loads(pv.read_text(encoding="utf-8"))
    bbs = a.backbones.split(",")
    by_bb = {g.split("_cbam")[0]: g for g in sb["final_groups"]}
    gb = [by_bb[b] for b in bbs]
    g8 = [_v8_group(b, sv["bien_the"]) for b in bbs]
    ctrl = [_v8_group("resnet18", sfx) for sfx, _ in V8_BIEN_THE if _v8_group("resnet18", sfx) not in g8]
    need = ("metrics_test_p2.json", "preds_test_p2.csv.gz")
    dirs = {g: _standard_dirs(runs, g, need) for g in gb + g8 + ctrl}
    shas = set()
    for g, ds in dirs.items():
        for d in ds.values():
            m = json.loads((d / "metrics_test_p2.json").read_text(encoding="utf-8"))
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            shas.add(m.get("noise_split_sha256") or c.get("noise_split_sha256"))
    if len(shas - {None}) > 1:
        raise SystemExit(f"cac lan cham giao thuc 2 dung ban chia nhieu KHAC nhau: {shas}")
    rows = {g: dict(group_row(g, ds, "_p2"), ban_ghi=_ban_ghi_p2(ds), phu=_v8_extra(ds)) for g, ds in dirs.items() if ds}
    lines = ["| Nhom | Vong | Chi so 1 p2 (TB +- SD) | 0/-5/-10 dB | Ball | Ban ghi deu bo sach..0 dB | Sup normal -5 / -10 | "
             "Ho p2v - p2 | Epoch tot | Train acc |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in gb + g8 + ctrl:
        if g not in rows:
            lines.append(f"| {g} | 0 | - | - | - | - | - | - | - | - |"); continue
        r, x = rows[g], rows[g]["phu"]
        lines.append(f"| {g} | {len(r['rounds'])} | {r['main']:.4f} +- {r['main_std']:.4f} | {r['low']:.4f} | {r['ball']:.4f} | "
                     f"{r['ban_ghi']:.4f} | {_f(x['sup_normal_-5'])} / {_f(x['sup_normal_-10'])} | {_f(x['khoang_ho_p2v_tru_p2'])} | "
                     f"{x['epoch_tot_nhat']} | {_f(x['train_acc_tai_epoch_tot'])} |")
    print("\nv8 - GIAO THUC 2 (nhieu test chi tu Noise15). A0 = bo dang dung cham lai; doi chung ResNet18 chi de bao cao\n")
    print("\n".join(lines))
    missing = [f"{g} ({len(dirs[g])}/5)" for g in gb + g8 if sorted(dirs[g]) != [0, 1, 2, 3, 4]]
    if not missing:
        m0 = float(np.mean([rows[g]["main"] for g in gb])); m8 = float(np.mean([rows[g]["main"] for g in g8]))
        r0 = float(np.mean([rows[g]["ban_ghi"] for g in gb])); r8 = float(np.mean([rows[g]["ban_ghi"] for g in g8]))
        print(f"\nTB 3 model: Chi so 1 p2 A0 {m0:.4f} | v8 {m8:.4f} (nguong {m0 + TOL:.4f}) ; "
              f"ban ghi deu bo A0 {r0:.4f} | v8 {r8:.4f} (san {r0 - 0.005:.4f})")
    if missing:
        msg = f"chua du 5 vong giao thuc 2: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v8.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam; A0: evaluate.py --noise noise15 cho 15 lan chay bo dang dung)")
    if a.preview:
        print("\n[preview] du 5 vong nhung dang o che do preview; khong ghi selection_v8.json"); return
    if (runs / "selection_v8.json").exists():
        raise SystemExit("selection_v8.json da ton tai: quyet dinh v8 da khoa")
    adopt = (m8 >= m0 + TOL - 1e-12) and (r8 >= r0 - 0.005 - 1e-12)
    use = g8 if adopt else gb
    win, trail = select([rows[g] for g in use])
    trail.insert(0, f"Chi so 1 p2: A0 {m0:.4f}, v8 {m8:.4f}, nguong {m0 + TOL:.4f}; ban ghi deu bo: A0 {r0:.4f}, v8 {r8:.4f}, "
                    f"san {r0 - 0.005:.4f} -> " + ("NHAN v8 cho ca 3 model" if adopt else "GIU bo cu cho ca 3 model (ket qua am, van bao cao)"))
    cands = []
    for g in gb + g8:
        c = {k: v for k, v in rows[g].items() if k != "phu"}
        c["phu"] = rows[g]["phu"]
        cands.append(c)
    out = {"adopt_v8": bool(adopt), "test_protocol": "p2_noise15", "noise_split_sha256": sorted(shas - {None}),
           "bien_the": sv["bien_the"], "mean_base_p2": m0, "mean_v8_p2": m8, "threshold": m0 + TOL,
           "ban_ghi_base_p2": r0, "ban_ghi_v8_p2": r8, "ban_ghi_san": r0 - 0.005, "base_lock": pb.name,
           "base_groups": gb, "final_groups": use, "final_group": win["group"], "final_backbone": win["backbone"],
           "rule": "ke hoach v8 (ghi truoc 2026-12-14)", "tol": TOL, "trail": trail, "candidates": cands,
           "doi_chung_resnet18": {g: rows[g] for g in ctrl if g in rows},
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v8.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (runs / "summary_v8.md").write_text("# v8 so voi A0 (giao thuc 2: nhieu test Noise15)\n\n" + "\n".join(lines)
                                        + "\n\n## Quyet dinh\n\n" + "\n".join(f"- {t}" for t in trail)
                                        + f"\n\n**Bo dung tiep: {', '.join(use)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> {'NHAN v8' if adopt else 'GIU bo cu'} | bo dung tiep: {use} (da ghi selection_v8.json)")


# ---------------------------------------------------------------- v9b (ke hoach v9, chot truoc 2026-12-17)
V9_BIEN_THE = (("cat", "B2: keo ve 900 v/ph + loc 2,47 kHz"), ("full", "B1: keo ve 900 v/ph, giu dai tan"))   # thu tu uu tien khi hoa
V9_HOA = 0.005


def _v9_group(b: str, band: str) -> str:
    return f"{b}_cbam1_pre1_bal0_hyb1_v9_{band}"


def _val_score(ds: dict[int, Path]) -> tuple[float, dict]:
    per = {}
    for r, d in ds.items():
        br = _best_row(d)
        per[r] = {"epoch": int(br["epoch"]), "val_f1_ema": float(br["val_f1_ema"]), "train_acc": float(br["train_acc"])}
    return float(np.mean([v["val_f1_ema"] for v in per.values()])), per


def main_v9b_bien_the(runs: Path, a) -> None:
    """Chon B1/B2 bang VAL (macro-F1 EMA tai epoch chon, TB 5 vong, ResNet18); hoa < .005 -> B2. Di tiep EFF/CNX chi khi
    diem val bien the thang >= diem val ResNet18 v8 (tinh lai tu history.csv, cung quy tac). KHONG doc file test."""
    out_f = runs / "bien_the_v9b.json"
    p8 = runs / "selection_v8.json"
    if not p8.is_file():
        raise SystemExit("can selection_v8.json da khoa truoc v9b")
    s8 = json.loads(p8.read_text(encoding="utf-8"))
    g8 = next(g for g in s8["final_groups"] if g.startswith("resnet18_"))
    d8 = _standard_dirs(runs, g8, ("history.csv",))
    if sorted(d8) != [0, 1, 2, 3, 4]:
        raise SystemExit(f"{g8}: can du 5 vong co history.csv de lay diem val moc")
    v8_val, _ = _val_score(d8)
    res, missing = {}, []
    for band, name in V9_BIEN_THE:
        g = _v9_group("resnet18", band)
        ds = _standard_dirs(runs, g, ("history.csv", "metrics_test_p2.json"))     # chi kiem tra da xong, KHONG doc so test
        if sorted(ds) != [0, 1, 2, 3, 4]:
            missing.append(f"{g} ({len(ds)}/5 vong)")
        if not ds:
            continue
        sc, per = _val_score(ds)
        res[band] = {"group": g, "ten": name, "diem_val": sc, "tung_vong": per}
    print(f"\nv9b buoc 1 - chon dai tan theo VAL (TB 5 vong, ResNet18); moc di tiep = val ResNet18 v8 {g8}: {v8_val:.4f}")
    for band, v in res.items():
        print(f"  {v['ten']:<40} {v['group']:<45} {v['diem_val']:.4f} | epoch {[x['epoch'] for x in v['tung_vong'].values()]}")
    if missing:
        msg = f"chua du 5 vong: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi bien_the_v9b.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    top = max(v["diem_val"] for v in res.values())
    win = next(b for b, _ in V9_BIEN_THE if top - res[b]["diem_val"] < V9_HOA)
    go = res[win]["diem_val"] >= v8_val - 1e-12
    print(f"\n=> bien the {res[win]['ten']} ({res[win]['diem_val']:.4f}); di tiep EFF/CNX: "
          + ("CO" if go else f"KHONG (< {v8_val:.4f}) -> dung v9b, bao cao ket qua am"))
    if a.preview:
        print("[preview] khong ghi bien_the_v9b.json"); return
    if out_f.exists():
        raise SystemExit("bien_the_v9b.json da ton tai: bien the v9b da chot")
    out = {"bien_the": win, "group_resnet18": res[win]["group"], "ten": res[win]["ten"], "diem": res, "di_tiep": bool(go),
           "moc_val_v8_resnet18": v8_val, "nhom_v8": g8,
           "quy_tac": f"max macro-F1 val EMA (TB 5 vong); chenh < {V9_HOA} = hoa, uu tien B2 (cat) > B1 (full); "
                      "di tiep khi diem val >= val ResNet18 v8",
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    out_f.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"da ghi {out_f.name}" + (f" -> chay EfficientNet-B0 va ConvNeXt-Tiny voi --bang-tan {win}" if go else ""))


def main_v9(runs: Path, a) -> None:
    """Quyet dinh v9b (giao thuc 2): nhan neu TB 3 model Chi so 1 >= v8 + .01 VA ban ghi deu bo >= v8 - .005."""
    p8, pv = runs / "selection_v8.json", runs / "bien_the_v9b.json"
    if not p8.is_file() or not pv.is_file():
        raise SystemExit("can selection_v8.json va bien_the_v9b.json truoc khi quyet dinh v9b")
    s8, sv = json.loads(p8.read_text(encoding="utf-8")), json.loads(pv.read_text(encoding="utf-8"))
    if not sv["di_tiep"]:
        raise SystemExit("bien_the_v9b.json: khong dat dieu kien di tiep -> v9b dung o ResNet18, khong co quyet dinh 3 model")
    bbs = a.backbones.split(",")
    by_bb = {g.split("_cbam")[0]: g for g in s8["final_groups"]}
    gb = [by_bb[b] for b in bbs]
    g9 = [_v9_group(b, sv["bien_the"]) for b in bbs]
    ctrl = [_v9_group("resnet18", b) for b, _ in V9_BIEN_THE if _v9_group("resnet18", b) not in g9]
    need = ("metrics_test_p2.json", "preds_test_p2.csv.gz")
    dirs = {g: _standard_dirs(runs, g, need) for g in gb + g9 + ctrl}
    shas = set()
    for g, ds in dirs.items():
        for d in ds.values():
            m = json.loads((d / "metrics_test_p2.json").read_text(encoding="utf-8"))
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            shas.add(m.get("noise_split_sha256") or c.get("noise_split_sha256"))
    if len(shas - {None}) > 1:
        raise SystemExit(f"cac lan cham giao thuc 2 dung ban chia nhieu KHAC nhau: {shas}")
    rows = {g: dict(group_row(g, ds, "_p2"), ban_ghi=_ban_ghi_p2(ds), phu=_v8_extra(ds)) for g, ds in dirs.items() if ds}
    lines = ["| Nhom | Vong | Chi so 1 p2 (TB +- SD) | 0/-5/-10 dB | Ball | Ban ghi deu bo sach..0 dB | Sup normal -5 / -10 | Epoch tot |",
             "|---|---|---|---|---|---|---|---|"]
    for g in gb + g9 + ctrl:
        if g not in rows:
            lines.append(f"| {g} | 0 | - | - | - | - | - | - |"); continue
        r, x = rows[g], rows[g]["phu"]
        lines.append(f"| {g} | {len(r['rounds'])} | {r['main']:.4f} +- {r['main_std']:.4f} | {r['low']:.4f} | {r['ball']:.4f} | "
                     f"{r['ban_ghi']:.4f} | {_f(x['sup_normal_-5'])} / {_f(x['sup_normal_-10'])} | {x['epoch_tot_nhat']} |")
    print("\nv9b - GIAO THUC 2 (Noise15). Moc = bo v8 da khoa; doi chung ResNet18 (bien the thua) chi de bao cao\n")
    print("\n".join(lines))
    missing = [f"{g} ({len(dirs[g])}/5)" for g in gb + g9 if sorted(dirs[g]) != [0, 1, 2, 3, 4]]
    if getattr(a, "dung_som", False):
        return _v9_dung_som(runs, a, s8, sv, gb, g9, ctrl, dirs, rows, lines, shas)
    if missing:
        msg = f"chua du 5 vong giao thuc 2: {missing}"
        if a.preview:
            print(f"\n[preview] {msg}; khong ghi selection_v9.json"); return
        raise SystemExit(msg + " (dung --preview de xem tam)")
    m0 = float(np.mean([rows[g]["main"] for g in gb])); m9 = float(np.mean([rows[g]["main"] for g in g9]))
    r0 = float(np.mean([rows[g]["ban_ghi"] for g in gb])); r9 = float(np.mean([rows[g]["ban_ghi"] for g in g9]))
    print(f"\nTB 3 model: Chi so 1 p2 v8 {m0:.4f} | v9b {m9:.4f} (nguong {m0 + TOL:.4f}) ; "
          f"ban ghi deu bo v8 {r0:.4f} | v9b {r9:.4f} (san {r0 - 0.005:.4f})")
    if a.preview:
        print("\n[preview] khong ghi selection_v9.json"); return
    if (runs / "selection_v9.json").exists():
        raise SystemExit("selection_v9.json da ton tai: quyet dinh v9b da khoa")
    adopt = (m9 >= m0 + TOL - 1e-12) and (r9 >= r0 - 0.005 - 1e-12)
    use = g9 if adopt else gb
    win, trail = select([rows[g] for g in use])
    trail.insert(0, f"Chi so 1 p2: v8 {m0:.4f}, v9b {m9:.4f}, nguong {m0 + TOL:.4f}; ban ghi deu bo: v8 {r0:.4f}, v9b {r9:.4f}, "
                    f"san {r0 - 0.005:.4f} -> " + ("NHAN v9b cho ca 3 model" if adopt else "GIU v8 cho ca 3 model (ket qua am, van bao cao)"))
    cands = [rows[g] for g in gb + g9]
    out = {"adopt_v9b": bool(adopt), "test_protocol": "p2_noise15", "noise_split_sha256": sorted(shas - {None}),
           "bien_the": sv["bien_the"], "mean_v8_p2": m0, "mean_v9b_p2": m9, "threshold": m0 + TOL,
           "ban_ghi_v8_p2": r0, "ban_ghi_v9b_p2": r9, "ban_ghi_san": r0 - 0.005,
           "base_groups": gb, "final_groups": use, "final_group": win["group"], "final_backbone": win["backbone"],
           "rule": "ke hoach v9 (ghi truoc 2026-12-17)", "tol": TOL, "trail": trail, "candidates": cands,
           "doi_chung_resnet18": {g: rows[g] for g in ctrl if g in rows},
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v9.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (runs / "summary_v9.md").write_text("# v9b so voi v8 (giao thuc 2: nhieu test Noise15)\n\n" + "\n".join(lines)
                                        + "\n\n## Quyet dinh\n\n" + "\n".join(f"- {t}" for t in trail)
                                        + f"\n\n**Bo dung tiep: {', '.join(use)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> {'NHAN v9b' if adopt else 'GIU v8'} | bo dung tiep: {use} (da ghi selection_v9.json)")


V9_DUNG_SOM_BIEN = 0.02          # "khong the dat": TB can co cua cac model chua chay >= TB v8 cua chung + 0.02 (= 2 x TOL)


def _v9_dung_som(runs: Path, a, s8, sv, gb, g9, ctrl, dirs, rows, lines, shas) -> None:
    """Dung som v9b (ke hoach HUST, nguoi dung chon 2026-12-17): chi ResNet18 v9b da chay du 5 vong, cac model con lai CHUA chay
    lan nao, va moc Chi so 1 (TB v8 + .01) khong the dat: TB can co cua cac model con lai >= TB v8 cua chung + 0.02.
    Ghi selection_v9.json 1 lan voi adopt_v9b = False, bo dung tiep = 3 nhom v8 (giu mo hinh tieu bieu cua selection_v8.json).
    Dung som chi co the lam v9b thiet (khong lam dep ket qua); bao cao ghi ro: dung SAU khi xem test ResNet18 v9b."""
    if a.preview:
        raise SystemExit("--dung-som khong dung cung --preview")
    if (runs / "selection_v9.json").exists():
        raise SystemExit("selection_v9.json da ton tai: quyet dinh v9b da khoa")
    done = [g for g in g9 if sorted(dirs[g]) == [0, 1, 2, 3, 4]]
    rest = [g for g in g9 if g not in done]
    if [g.split("_cbam")[0] for g in done] != ["resnet18"]:
        raise SystemExit(f"--dung-som chi dung khi DUNG ResNet18 v9b da du 5 vong (da du: {done})")
    started = [g for g in rest if any(runs.glob(f"{g}_r*"))]
    if started:
        raise SystemExit(f"--dung-som: {started} da co lan chay -> chay cho du roi dung --v9 binh thuong")
    if any(sorted(dirs[g]) != [0, 1, 2, 3, 4] for g in gb):
        raise SystemExit("--dung-som: can du 5 vong giao thuc 2 cua 3 nhom v8")
    m0 = float(np.mean([rows[g]["main"] for g in gb]))
    thr = m0 + TOL
    need = (len(g9) * thr - sum(rows[g]["main"] for g in done)) / len(rest)
    v8_rest = float(np.mean([rows[gb[g9.index(g)]]["main"] for g in rest]))
    if need < v8_rest + V9_DUNG_SOM_BIEN - 1e-12:
        raise SystemExit(f"--dung-som: TB can co cua {len(rest)} model con lai = {need:.4f} < v8 cua chung {v8_rest:.4f} + "
                         f"{V9_DUNG_SOM_BIEN} -> chua chac khong the dat, phai chay K18 va dung --v9 binh thuong")
    r18 = done[0]
    trail = [f"DUNG SOM v9b (ke hoach HUST 2026-12-17): ResNet18 v9b Chi so 1 p2 {rows[r18]['main']:.4f} "
             f"(v8 {rows[gb[0]]['main']:.4f}), ban ghi deu bo {rows[r18]['ban_ghi']:.4f} (v8 {rows[gb[0]]['ban_ghi']:.4f})",
             f"Moc nhan = TB v8 {m0:.4f} + {TOL} = {thr:.4f} -> {len(rest)} model con lai phai dat TB >= {need:.4f}, "
             f"trong khi v8 cua chung TB {v8_rest:.4f} (can hon >= {V9_DUNG_SOM_BIEN}) -> khong the dat, KHONG chay K18",
             "GIU v8 cho ca 3 model (ket qua am, van bao cao). Dung sau khi da xem test ResNet18 v9b (ghi ro trong bao cao)."]
    cands = [rows[g] for g in gb + done + [c for c in ctrl if c in rows]]
    out = {"adopt_v9b": False, "dung_som": True, "test_protocol": "p2_noise15", "noise_split_sha256": sorted(shas - {None}),
           "bien_the": sv["bien_the"], "mean_v8_p2": m0, "threshold": thr, "can_co_model_con_lai": need,
           "v8_model_con_lai": v8_rest, "bien_dung_som": V9_DUNG_SOM_BIEN, "nhom_chua_chay": rest,
           "base_groups": gb, "final_groups": gb, "final_group": s8["final_group"],
           "final_backbone": s8.get("final_backbone", s8["final_group"].split("_cbam")[0]),
           "rule": "ke hoach v9 (ghi truoc 2026-12-17) + dung som (ke hoach HUST 2026-12-17)", "tol": TOL, "trail": trail,
           "candidates": cands, "doi_chung_resnet18": {g: rows[g] for g in done + ctrl if g in rows},
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": engine.code_sha()}
    (runs / "selection_v9.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (runs / "summary_v9.md").write_text("# v9b so voi v8 (giao thuc 2) - DUNG SOM\n\n" + "\n".join(lines)
                                        + "\n\n## Quyet dinh\n\n" + "\n".join(f"- {t}" for t in trail)
                                        + f"\n\n**Bo dung tiep: {', '.join(gb)}**\n", encoding="utf-8")
    print("\n" + "\n".join(trail) + f"\n=> GIU v8 | bo dung tiep: {gb} (da ghi selection_v9.json)")


if __name__ == "__main__":
    main()
