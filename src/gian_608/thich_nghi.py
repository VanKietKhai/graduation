"""Cho mo hinh v8 lam quen voi gian 608 bang mot phan nho ban thu cua gian. Mo hinh goc khong bi sua: moi thu ghi
vao thu muc rieng (mac dinh ./thich_nghi_608), kem danh sach ban thu da dung de danh_gia.py loai chung khoi tap test.

  python thich_nghi.py nen      --khoe <thu muc ban thu normal...>        # moc may khoe cho P3 (>= 5 ban ghi, ~10 s)
  python thich_nghi.py adabn    --ban-thu <...> [--mo-hinh resnet18,efficientnet_b0] [--alpha 0.5]
  python thich_nghi.py finetune --ban-thu <...> [--mo-hinh convnext_tiny] [--pham-vi dau|tang_cuoi]

adabn    : khong dung nhan, khong doi trong so; chi tinh lai trung binh / phuong sai cua BatchNorm tren ban thu gian roi
           tron voi thong ke goc: (1 - alpha) * goc + alpha * gian. ConvNeXt dung LayerNorm nen khong ap dung duoc.
           Neu ban thu chi co 1 lop thi tu choi: BatchNorm se coi dac diem cua lop do la "nen cua may".
finetune : co nhan, can du 4 lop. 'dau' = chi lop cuoi; 'tang_cuoi' = ca tang cuoi cua backbone. Keo ve trong so goc (L2-SP)
           de khong quen du lieu cu. Tang cuong bang nhieu mau tong hop, KHONG dung Noise15 (de danh cho test).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ban_thu as BT                                     # noqa: E402  (them src/demo, src/model, src/pipeline vao sys.path)
import suy_luan as SL                                    # noqa: E402
import torch                                             # noqa: E402
from cwt_core import CLASSES, windows_to_images, zscore  # noqa: E402

META = "thich_nghi.json"
KIEU = ("goc", "adabn", "finetune")
CO_BN = ("resnet18", "efficientnet_b0")
BN = torch.nn.modules.batchnorm._BatchNorm
SNR_FT = ("clean", 10, 5, 0)
MAC_DINH = str(HERE / "thich_nghi_608")


# ---------------------------------------------------------------- luu / doc
def doc_meta(out) -> dict:
    f = Path(out) / META
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def _ghi_meta(out: Path, khoa: str, muc: dict, ds: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    m = doc_meta(out)
    m[khoa] = {**muc, "luc": time.strftime("%Y-%m-%d %H:%M:%S"),
               "ban_thu": [{"ten": b.ten, "sha": b.sha, "vong_bi": b.ma_vb, "ban_ghi": int(len(b.ban_ghi))} for b in ds]}
    (out / META).write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def dac_trung_nen(ds: list) -> np.ndarray:
    """Dac trung P3 tho [k,57] cua moi ban ghi khoe, moi ban thu theo toc do cua chinh no."""
    o = SL.orders_vong_bi(BT.VONG_BI_608)
    return np.concatenate([SL.dac_trung_p3([np.asarray(w, np.float64) for w in b.ban_ghi], b.rpm, o) for b in ds])


class GoiGian(SL.GoiDemo):
    """Goi demo goc + phan thich nghi cua mot kieu. Dung y nhu GoiDemo (suy luan, Grad-CAM); goi goc khong bi doi."""

    def __init__(self, goi: SL.GoiDemo, thu_muc=None, kieu: str = "goc"):
        if kieu not in KIEU:
            raise ValueError(f"kieu thich nghi khong hop le: {kieu}")
        self.__dict__.update(goi.__dict__)
        self._cnn = {}
        self.thu_muc, self.kieu = None if thu_muc is None else Path(thu_muc), kieu
        self.meta = {} if thu_muc is None else doc_meta(thu_muc)
        f = None if thu_muc is None else self.thu_muc / "nen_p3.npy"
        self.F_nen = np.load(f) if f is not None and f.is_file() else None

    def co(self, bb: str) -> bool:
        return self.kieu == "goc" or bb in self.meta.get(self.kieu, {}).get("mo_hinh", {})

    def cnn(self, bb: str, r: int):
        if self.kieu != "goc" and (bb, r) not in self._cnn:
            if not self.co(bb):
                raise ValueError(f"chua co ban {self.kieu} cho {bb}: chay thich_nghi.py {self.kieu} truoc")
            if self.meta[self.kieu]["mo_hinh"][bb] != self.mf["cnn"][bb]["best_pt_sha256"]:
                raise SystemExit(f"ban {self.kieu} cua {bb} duoc tao tu bo mo hinh khac: chay lai thich_nghi.py")
            va = torch.load(self.thu_muc / f"{self.kieu}_{bb}_r{r}.pt", map_location="cpu", weights_only=True)
            thua = super().cnn(bb, r).load_state_dict(va, strict=False).unexpected_keys
            if thua:
                del self._cnn[(bb, r)]                  # khong de lai mo hinh goc duoi ten ban thich nghi
                raise SystemExit(f"ban {self.kieu} khong khop kien truc {bb}: {thua[:3]}")
        return super().cnn(bb, r)


# ---------------------------------------------------------------- du lieu
def cua_so_cua(ds: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cua so tho [n,2048], rpm [n], nhan [n], -1 neu chua gan)."""
    X = np.concatenate([b.ban_ghi.reshape(-1, SL.WIN) for b in ds])
    n = [len(b.ban_ghi) * SL.REC for b in ds]
    return X, np.repeat([b.rpm for b in ds], n), np.repeat([-1 if b.nhan is None else b.nhan for b in ds], n)


def _lo(goi, X: np.ndarray, rpm: np.ndarray):
    """1 lo cua so -> (anh, x da z-score, rpm) tren thiet bi cua goi."""
    x = torch.from_numpy(np.stack([zscore(a) for a in X]).astype(np.float32)).to(goi.dev)
    return windows_to_images(x, goi.cwt(), already_normalized=True), x, torch.as_tensor(rpm, dtype=torch.float32, device=goi.dev)


def _bbs(chuoi: str, goi) -> list[str]:
    bbs = [b.strip() for b in chuoi.split(",") if b.strip()]
    la = [b for b in bbs if b not in goi.groups]
    if la or not bbs:
        raise SystemExit(f"mo hinh khong hop le: {la or chuoi} (co: {sorted(goi.groups)})")
    return bbs


# ---------------------------------------------------------------- 1. moc may khoe
def tao_nen(ds: list, out, log=print) -> np.ndarray:
    sai = [b.ten for b in ds if b.nhan != 0]
    if sai:
        raise SystemExit(f"moc khoe chi nhan ban thu nhan 'normal', cac ban thu nay khong phai: {sai}")
    n = sum(len(b.ban_ghi) for b in ds)
    if n < SL.MIN_NEN:
        raise SystemExit(f"moc khoe can it nhat {SL.MIN_NEN} ban ghi sach (~10 s), moi co {n}")
    F = dac_trung_nen(ds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "nen_p3.npy", F)
    _ghi_meta(out, "nen", {"so_ban_ghi": int(n)}, ds)
    log(f"moc khoe P3: {n} ban ghi tu {len({b.ma_vb for b in ds})} vong bi -> {out / 'nen_p3.npy'}")
    return F


# ---------------------------------------------------------------- 2. AdaBN
@torch.no_grad()
def thong_ke_bn(goi, m, X, rpm, batch: int = 64, seed: int = 42) -> dict:
    """{ten lop BN: (mean, var)} tren du lieu gian; m tra ve nguyen trang thai cu."""
    lop = {n: l for n, l in m.named_modules() if isinstance(l, BN)}
    cu = {n: (l.running_mean.clone(), l.running_var.clone(), l.num_batches_tracked.clone(), l.momentum) for n, l in lop.items()}
    m.eval()
    for l in lop.values():
        l.reset_running_stats(); l.momentum = None; l.train()
    ix = np.random.default_rng(seed).permutation(len(X))
    for i in np.array_split(ix, max(1, len(ix) // batch)):              # lo gan deu nhau, khong co lo le
        m.embed(_lo(goi, X[i], rpm[i])[0])
    out = {n: (l.running_mean.clone(), l.running_var.clone()) for n, l in lop.items()}
    for n, l in lop.items():
        a, b, c, mo = cu[n]
        l.running_mean.copy_(a); l.running_var.copy_(b); l.num_batches_tracked.copy_(c); l.momentum = mo
    m.eval()
    return out


def adabn(goi, ds: list, out, bbs: list[str], alpha: float = 0.5, cho_phep_mot_lop: bool = False, log=print) -> None:
    if not 0 < alpha <= 1:
        raise SystemExit("--alpha phai trong (0, 1]")
    if [b for b in bbs if b not in CO_BN]:
        raise SystemExit("AdaBN chi dung cho resnet18 va efficientnet_b0; ConvNeXt khong co BatchNorm, hay dung finetune")
    lop = {b.nhan for b in ds}
    if len(lop - {None}) < 2 and None not in lop and not cho_phep_mot_lop:
        raise SystemExit(f"ban thu chi co lop '{CLASSES[next(iter(lop))]}': AdaBN tren 1 lop de lam lech mo hinh. "
                         "Thu them vong bi loi, hoac them --cho-phep-mot-lop neu chi muon thu nghiem")
    if None in lop:
        log("canh bao: co ban thu chua gan nhan, khong kiem tra duoc du lieu co nhieu lop hay khong")
    X, rpm, _ = cua_so_cua(ds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for bb in bbs:
        for r in goi.rounds:
            m = goi.cnn(bb, r)
            moi, va = thong_ke_bn(goi, m, X, rpm), {}
            for n, l in m.named_modules():
                if isinstance(l, BN):
                    (m0, v0), (m1, v1) = (l.running_mean, l.running_var), moi[n]
                    va[f"{n}.running_mean"] = ((1 - alpha) * m0 + alpha * m1).cpu()
                    va[f"{n}.running_var"] = ((1 - alpha) * v0 + alpha * v1 + alpha * (1 - alpha) * (m0 - m1) ** 2).cpu()
            torch.save(va, out / f"adabn_{bb}_r{r}.pt")
        log(f"AdaBN {bb}: {len(goi.rounds)} vong, {len(X)} cua so, alpha {alpha}")
    _ghi_meta(out, "adabn", {"alpha": alpha, "mo_hinh": {b: goi.mf["cnn"][b]["best_pt_sha256"] for b in bbs}}, ds)


# ---------------------------------------------------------------- 3. fine-tune
def _tham_so(m, pham_vi: str) -> dict:
    if pham_vi == "dau":
        return dict(m.fc.named_parameters(prefix="fc"))
    if pham_vi == "tang_cuoi":
        # features[-2:] = khoi cuoi cua backbone + CBAM cuoi
        n = len(m.features)
        giu = (f"features.{n - 2}.", f"features.{n - 1}.", "pre_head.", "fc.")
        return {k: p for k, p in m.named_parameters() if k.startswith(giu)}
    raise SystemExit(f"--pham-vi khong hop le: {pham_vi}")


def _can_bang(y: np.ndarray, vb: np.ndarray, n: int, rng) -> np.ndarray:
    """Rut n chi so: lop deu nhau -> vong bi deu nhau trong lop -> cua so."""
    o = []
    for c in rng.permutation(np.arange(n) % 4):
        g = np.unique(vb[y == c])
        i = np.flatnonzero((y == c) & (vb == g[rng.integers(len(g))]))
        o.append(i[rng.integers(len(i))])
    return np.array(o)


def finetune_mot(goi, m, X, rpm, y, vb, pi, pham_vi: str, epochs: int, lr: float, lam: float, batch: int, seed: int) -> dict:
    """Train tham so trong pham_vi tren ban sao trong bo nho cua m; tra (state moi cua cac tham so do, loss tung epoch)."""
    from noise import add_noise
    ten = _tham_so(m, pham_vi)
    goc = {k: p.detach().clone() for k, p in ten.items()}
    for p in m.parameters():
        p.requires_grad_(False)
    for p in ten.values():
        p.requires_grad_(True)
    m.eval()                                            # BatchNorm giu thong ke goc
    m.dropout.train()
    opt = torch.optim.AdamW(ten.values(), lr=lr, weight_decay=0.0)
    lpi = torch.log(torch.as_tensor(np.asarray(pi), dtype=torch.float32, device=goi.dev))
    rng, ls = np.random.default_rng(seed), []
    torch.manual_seed(seed)
    try:
        for _ in range(epochs):
            ix, tong = _can_bang(y, vb, max(4, len(y)), rng), 0.0
            for s in range(0, len(ix), batch):
                i = ix[s:s + batch]
                Xn = np.stack([add_noise(X[j], SNR_FT[rng.integers(len(SNR_FT))], "colored", rng) for j in i])
                img, x, r = _lo(goi, Xn, rpm[i])
                # lo can bang lop, con mo hinh giu ty le lop cu de buoc hieu chinh tau sau do van dung nghia
                ce = torch.nn.functional.cross_entropy(m(img, x, r).float() - lpi, torch.as_tensor(y[i], device=goi.dev))
                keo = sum(((p - goc[k]) ** 2).sum() for k, p in ten.items())
                opt.zero_grad(set_to_none=True)
                (ce + lam / 2 * keo).backward()
                opt.step()
                tong += ce.item() * len(i)
            ls.append(tong / len(ix))
        return {k: p.detach().cpu().clone() for k, p in ten.items()}, ls
    finally:
        with torch.no_grad():
            for k, p in ten.items():
                p.copy_(goc[k])
        for p in m.parameters():
            p.requires_grad_(True); p.grad = None
        m.eval()


def finetune(goi, ds: list, out, bbs: list[str], pham_vi: str = "dau", epochs: int = 20, lr: float | None = None,
             lam: float = 0.01, batch: int = 32, seed: int = 42, log=print) -> None:
    lr = lr or (1e-3 if pham_vi == "dau" else 1e-5)
    khong = [b.ten for b in ds if b.nhan is None]
    if khong:
        raise SystemExit(f"fine-tune can nhan, cac ban thu nay chua gan nhan: {khong}")
    thieu = [c for k, c in enumerate(CLASSES) if k not in {b.nhan for b in ds}]
    if thieu:
        raise SystemExit(f"fine-tune can du 4 lop, dang thieu: {', '.join(thieu)}")
    X, rpm, y = cua_so_cua(ds)
    vb = np.repeat([b.ma_vb for b in ds], [len(b.ban_ghi) * SL.REC for b in ds])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for bb in bbs:
        for r in goi.rounds:
            va, ls = finetune_mot(goi, goi.cnn(bb, r), X, rpm, y, vb, goi.ty_le[(bb, r)], pham_vi, epochs, lr, lam, batch, seed + r)
            torch.save(va, out / f"finetune_{bb}_r{r}.pt")
            log(f"fine-tune {bb} vong {r + 1}: loss {ls[0]:.3f} -> {ls[-1]:.3f}")
    _ghi_meta(out, "finetune", {"pham_vi": pham_vi, "epochs": epochs, "lr": lr, "lam": lam,
                                "mo_hinh": {b: goi.mf["cnn"][b]["best_pt_sha256"] for b in bbs}}, ds)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="lenh", required=True)
    for ten in ("nen", "adabn", "finetune"):
        p = sp.add_parser(ten)
        p.add_argument("--out", default=MAC_DINH)
        p.add_argument("--khoe" if ten == "nen" else "--ban-thu", dest="ban_thu", nargs="+", required=True,
                       help="thu muc ban thu, hoac thu muc goc chua nhieu ban thu")
        if ten == "nen":
            continue
        p.add_argument("--goi", default=str(HERE.parent / "demo" / "demo_models"))
        p.add_argument("--thiet-bi", default="auto", help="cpu | auto (cuda -> mps -> cpu)")
        p.add_argument("--mo-hinh", default="resnet18,efficientnet_b0" if ten == "adabn" else "convnext_tiny")
        if ten == "adabn":
            p.add_argument("--alpha", type=float, default=0.5)
            p.add_argument("--cho-phep-mot-lop", action="store_true")
        else:
            p.add_argument("--pham-vi", default="dau", choices=["dau", "tang_cuoi"])
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--lr", type=float, default=None, help="mac dinh 1e-3 (dau) hoac 1e-5 (tang_cuoi)")
    a = ap.parse_args(argv)
    ds = BT.doc_nhieu(a.ban_thu)
    if not ds:
        raise SystemExit("khong co ban thu nao dung duoc")
    if a.lenh == "nen":
        tao_nen(ds, a.out)
        return
    goi = SL.GoiDemo(a.goi, thiet_bi=a.thiet_bi)
    bbs = _bbs(a.mo_hinh, goi)
    if a.lenh == "adabn":
        adabn(goi, ds, a.out, bbs, a.alpha, a.cho_phep_mot_lop)
    else:
        finetune(goi, ds, a.out, bbs, a.pham_vi, a.epochs, a.lr)
    print(f"xong -> {a.out}. Cham truoc/sau bang: python danh_gia.py --ban-thu <thu muc test>")


if __name__ == "__main__":
    main()
