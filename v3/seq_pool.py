#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gated attention pooling over 10 consecutive windows instead of the mean softmax (rejected experiment).

At -10 dB many windows are mostly noise while ball-fault impacts show in only a few, so the plain mean is
pulled the wrong way. A small module learns per-window weights (Ilse et al., 2018):
    a_t = w^T (tanh(V h_t) * sigmoid(U h_t)),  alpha = softmax(a) over real windows
  --head weights: p = sum_t alpha_t softmax(logits_t), keeps the trained classifier
  --head embed:   p = softmax(W sum_t alpha_t h_t), relearns the classifier
The main model is frozen; h_t and logits_t are extracted once.

Evaluation: train on the run's own training files for a fixed number of epochs (no early stopping on val),
then compare with the mean softmax on the same val segments. h_t of training images is overconfident, which
is partly offset by noise on h_t and random window masking.

    !python seq_pool.py --data-root <store> --features-dir <features> --run-dir /kaggle/working/runs_v2/<run_cv{k}>
    !python seq_pool.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from dataset import CWTDataset, Item, _loader, load_store, split_cv
from metrics import compute_metrics


class SequenceAttentionPooling(nn.Module):
    def __init__(self, d: int, hidden: int = 128, num_classes: int = C.NUM_CLASSES, head: str = "weights",
                 p_drop: float = 0.2):
        super().__init__()
        self.head = head
        self.norm = nn.LayerNorm(d)
        self.V, self.U, self.w = nn.Linear(d, hidden), nn.Linear(d, hidden), nn.Linear(hidden, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)          # uniform alpha at start = plain mean softmax
        self.cls = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d, num_classes)) if head == "embed" else None

    def forward(self, h: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """h [B, T, D], logits [B, T, K], mask [B, T] (True = real window) -> (segment log-probs, alpha)."""
        hn = self.norm(h)
        a = self.w(torch.tanh(self.V(hn)) * torch.sigmoid(self.U(hn))).squeeze(-1)
        alpha = torch.softmax(a.masked_fill(~mask, float("-inf")), dim=1)
        if self.head == "embed":
            return F.log_softmax(self.cls((alpha.unsqueeze(-1) * hn).sum(1)), dim=1), alpha
        p = (alpha.unsqueeze(-1) * torch.softmax(logits, dim=-1)).sum(1)
        return torch.log(p.clamp_min(1e-8)), alpha


class _EmbedLogits(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x, f):
        h = self.m.embed(x, f)
        return h, self.m.classify(h)


@torch.no_grad()
def extract(model: nn.Module, items: Sequence[Item], cfg: C.TrainConfig, feats, norm, dev) -> Tuple[np.ndarray, np.ndarray]:
    loader = _loader(CWTDataset(items, cfg, False, feats, norm), cfg)
    net = _EmbedLogits(model).to(dev).eval()
    if dev.type == "cuda" and torch.cuda.device_count() > 1 and cfg.multi_gpu:
        net = nn.DataParallel(net)
    H = np.zeros((len(items), model.embed_dim), dtype=np.float16)
    L = np.zeros((len(items), C.NUM_CLASSES), dtype=np.float32)
    for k, (x, f, _, i) in enumerate(loader):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg.amp and dev.type == "cuda"):
            h, lg = net(x.to(dev, non_blocking=True), f.to(dev, non_blocking=True))
        H[i.numpy()] = h.float().cpu().numpy().astype(np.float16)
        L[i.numpy()] = lg.float().cpu().numpy()
        if k % 200 == 0:
            print(f"  extracted {min(len(items), (k + 1) * cfg.batch_size)}/{len(items)} images", flush=True)
    return H, L


def make_segments(items: Sequence[Item], n_win: int) -> List[List[int]]:
    """Segments of n_win consecutive windows of one file and SNR, cut exactly as train.vote_predictions."""
    groups: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for k, it in enumerate(items):
        file_id, win = Path(it.path).stem.rsplit("_w", 1)
        groups[(f"{it.dataset}/{file_id}", it.snr)].append((int(win), k))
    segs = []
    for key in sorted(groups):
        members = [k for _, k in sorted(groups[key])]
        chunks = [members[j:j + n_win] for j in range(0, len(members), n_win)]
        if len(chunks) > 1 and len(chunks[-1]) < n_win // 2:
            last = chunks.pop()
            chunks[-1] = chunks[-1] + last
        segs += chunks
    return segs


def pack(segs: List[List[int]], H: np.ndarray, L: np.ndarray, y_items: np.ndarray):
    T = max(len(s) for s in segs)
    idx = np.zeros((len(segs), T), dtype=np.int64)
    mask = np.zeros((len(segs), T), dtype=bool)
    for r, s in enumerate(segs):
        idx[r, :len(s)] = s
        mask[r, :len(s)] = True
    y = np.array([y_items[s[0]] for s in segs], dtype=np.int64)
    return torch.from_numpy(idx), torch.from_numpy(mask), torch.from_numpy(y)


def train_pool(Htr, Ltr, idx, mask, y, seg_keys, args, dev) -> SequenceAttentionPooling:
    torch.manual_seed(args.seed)
    pool = SequenceAttentionPooling(Htr.shape[1], args.hidden, head=args.head).to(dev)
    opt = torch.optim.AdamW(pool.parameters(), lr=args.lr, weight_decay=1e-2)
    Ht, Lt = torch.from_numpy(Htr.astype(np.float32)), torch.from_numpy(Ltr)
    # balance by (dataset, class) like the train.py sampler
    cnt = defaultdict(int)
    for k in seg_keys:
        cnt[k] += 1
    w = torch.tensor([1.0 / cnt[k] for k in seg_keys], dtype=torch.double)
    n = len(seg_keys)
    for ep in range(1, args.epochs + 1):
        order = torch.multinomial(w, n, replacement=True, generator=torch.Generator().manual_seed(args.seed + ep))
        tot, nb = 0.0, 0
        pool.train()
        for b in range(0, n, args.batch_size):
            sel = order[b:b + args.batch_size]
            ii, mm = idx[sel], mask[sel].clone()
            drop = (torch.rand(mm.shape) < args.win_drop) & mm          # random window masking, keep at least 1
            keep_one = mm & (torch.cumsum(mm.int(), 1) == 1)
            mm = mm & ~(drop & ~keep_one)
            h = Ht[ii]
            h = h + args.emb_noise * h.std() * torch.randn_like(h)
            lp, _ = pool(h.to(dev), Lt[ii].to(dev), mm.to(dev))
            loss = F.nll_loss(lp, y[sel].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"  [pool] epoch {ep:>2}/{args.epochs} loss {tot / max(1, nb):.4f}")
    return pool


@torch.no_grad()
def eval_pool(pool, H, L, idx, mask, dev, bs: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    pool.eval()
    Ht, Lt = torch.from_numpy(H.astype(np.float32)), torch.from_numpy(L)
    pa, pm = [], []
    for b in range(0, idx.shape[0], bs):
        ii, mm = idx[b:b + bs], mask[b:b + bs]
        lp, _ = pool(Ht[ii].to(dev), Lt[ii].to(dev), mm.to(dev))
        pa.append(lp.argmax(1).cpu().numpy())
        prob = torch.softmax(Lt[ii], -1) * mm.unsqueeze(-1)
        pm.append((prob.sum(1) / mm.sum(1, keepdim=True)).argmax(1).numpy())
    return np.concatenate(pm), np.concatenate(pa)


def report(segs, items, y, p_mean, p_att, out_csv: Path) -> List[dict]:
    keys = {"all": lambda it: "all", "snr": lambda it: it.snr, "dataset": lambda it: it.dataset,
            "dataset_snr": lambda it: f"{it.dataset}|{it.snr}"}
    rows = []
    for kind, fn in keys.items():
        by = defaultdict(list)
        for r, s in enumerate(segs):
            by[fn(items[s[0]])].append(r)
        for k in sorted(by):
            r = np.array(by[k])
            mm, ma = compute_metrics(y[r], p_mean[r]), compute_metrics(y[r], p_att[r])
            rows.append({"group_by": kind, "key": k, "n_segments": len(r), "mean_softmax_f1": round(mm["macro_f1"], 4),
                         "attention_f1": round(ma["macro_f1"], 4), "delta": round(ma["macro_f1"] - mm["macro_f1"], 4),
                         "mean_softmax_acc": round(mm["acc"], 4), "attention_acc": round(ma["acc"], 4)})
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'':<22}{'segs':>7}  mean-softmax  attention   diff")
    for r in rows:
        if r["group_by"] in ("all", "snr", "dataset"):
            print(f"{r['key']:<22}{r['n_segments']:>7}  {r['mean_softmax_f1']:>11.3f}  {r['attention_f1']:>9.3f}  {r['delta']:>+7.3f}")
    return rows


def run(args) -> Path:
    from train import device_and_wrap, model_from_ckpt, seed_everything
    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if ckpt.get("input_mode", "cnn") == "cnn":
        raise SystemExit("seq_pool needs a hybrid/phys run (fused vector)")
    cfg = C.TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in C.TrainConfig.__dataclass_fields__})
    cfg.data_root, cfg.extra_roots, cfg.features_dir = args.data_root, args.extra_roots, args.features_dir
    cfg.num_workers, cfg.out_dir, cfg.multi_gpu = args.num_workers, args.out_dir, not args.single_gpu
    cfg.batch_size, cfg.amp = args.extract_batch, not args.no_amp
    seed_everything(args.seed)
    cv_map = ckpt.get("cv_map")
    tr_parts, _, feats = load_store(cfg, "train_val", cfg.train_snr)
    va_parts, _, fv = load_store(cfg, "train_val", cfg.val_snr)
    if feats is not None:
        feats.update(fv)
    if cv_map:
        cfg.fold = ckpt["fold"]
        tr, va = split_cv(tr_parts, va_parts, cv_map, cfg.fold)
    else:
        tr, va = tr_parts.get("train", []), va_parts.get("val", [])
    # subsample training files by (file, SNR), not by image, for speed
    rng = np.random.default_rng(args.seed)
    keys = sorted({(it.dataset, Path(it.path).stem.rsplit("_w", 1)[0], it.snr) for it in tr})
    pick = {keys[i] for i in rng.permutation(len(keys))[:max(1, int(round(args.train_frac * len(keys))))]}
    tr = [it for it in tr if (it.dataset, Path(it.path).stem.rsplit("_w", 1)[0], it.snr) in pick]
    print(f"{run_dir.name}: train {len(tr)} images ({args.train_frac:.0%} of files), val {len(va)} images"
          + (f", CV fold {cfg.fold}" if cv_map else ""))
    model = model_from_ckpt(ckpt)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = ckpt.get("phys_norm")
    Htr, Ltr = extract(model, tr, cfg, feats, norm, dev)
    Hva, Lva = extract(model, va, cfg, feats, norm, dev)
    ytr, yva = np.array([it.label for it in tr]), np.array([it.label for it in va])
    s_tr, s_va = make_segments(tr, args.vote), make_segments(va, args.vote)
    i_tr, m_tr, y_tr = pack(s_tr, Htr, Ltr, ytr)
    i_va, m_va, y_va = pack(s_va, Hva, Lva, yva)
    pool = train_pool(Htr, Ltr, i_tr, m_tr, y_tr, [(tr[s[0]].dataset, tr[s[0]].label) for s in s_tr], args, dev)
    p_mean, p_att = eval_pool(pool, Hva, Lva, i_va, m_va, dev)
    out = Path(args.out_dir) / f"{run_dir.name}_seqpool_{args.head}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {args.vote}-window segment diagnosis on VAL{' fold ' + str(cfg.fold) if cv_map else ''}: "
          f"mean-softmax vs gated attention ({args.head}) ===")
    rows = report(s_va, va, y_va.numpy(), p_mean, p_att, out / "seq_pool_results.csv")
    torch.save({"state": pool.state_dict(), "args": vars(args), "embed_dim": int(Htr.shape[1]), "run": run_dir.name},
               out / "seq_pool.pt")
    (out / "seq_pool_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--extra-roots", nargs="*", default=[])
    ap.add_argument("--features-dir", default="")
    ap.add_argument("--run-dir")
    ap.add_argument("--out-dir", default="/kaggle/working/runs_v2")
    ap.add_argument("--head", choices=["weights", "embed"], default="weights")
    ap.add_argument("--vote", type=int, default=10)
    ap.add_argument("--train-frac", type=float, default=0.3, help="fraction of training (file, SNR) pairs used to learn the pooling")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--win-drop", type=float, default=0.3, help="probability of masking each window during training")
    ap.add_argument("--emb-noise", type=float, default=0.1, help="Gaussian noise added to h_t during training (x std of h)")
    ap.add_argument("--extract-batch", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


def selftest() -> None:
    import train as T
    pool = SequenceAttentionPooling(8)
    h, lg = torch.randn(3, 5, 8), torch.randn(3, 5, 4)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    lp, alpha = pool(h, lg, mask)
    ref = (torch.softmax(lg, -1) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    assert torch.allclose(lp.exp(), ref, atol=1e-5) and float(alpha[2, 1:].sum()) == 0.0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "cwt_v2"
        T.make_fake_store(root)
        cfg = C.TrainConfig(data_root=str(root), out_dir=str(Path(tmp) / "runs"), models=["resnet18"], pretrained=False,
                            epochs=1, patience=1, batch_size=16, epoch_samples=48, num_workers=0, val_max_images=0,
                            train_snr=["clean", "snr_m5dB"], val_snr=["clean", "snr_m5dB"], input_mode="hybrid",
                            cbam="none")
        rd = T.phase_train(cfg, dry_run=False)[0]
        segs = make_segments([Item(f"/x/cwru_A_w{w:05d}.png", 0, "cwru", "g", "", "clean") for w in range(23)], 10)
        assert [len(s) for s in segs] == [10, 13], segs          # last segment of 3 < 5 merges, as in vote_predictions
        for head in ("weights", "embed"):
            a = parse_args(["--data-root", str(root), "--run-dir", str(rd), "--out-dir", str(Path(tmp) / "runs"),
                            "--num-workers", "0", "--epochs", "3", "--train-frac", "1.0", "--vote", "3", "--head", head,
                            "--extract-batch", "16"])
            out = run(a)
            rows = list(csv.DictReader(open(out / "seq_pool_results.csv", encoding="utf-8")))
            assert rows[0]["key"] == "all" and int(rows[0]["n_segments"]) > 0
    print("SELFTEST PASS (seq_pool)")


if __name__ == "__main__":
    a = parse_args(sys.argv[1:])
    if a.selftest or not a.run_dir:
        selftest()
    else:
        run(a)
