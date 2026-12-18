"""giai_thich.py - Grad-CAM cho nhanh anh CWT cua CNN v8 (ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny).

Chi dung de GIAI THICH tren giao dien demo; KHONG dung trong quyet dinh, nen suy_luan.py khong doi va tieu chi khop ket qua
da khoa khong bi anh huong.

  - Lop dich: lop cuoi cung cua `model.features` (sau CBAM cua stage cuoi), luoi 7x7 tren anh 224x224.
  - Grad-CAM = ReLU(sum_k a_k * A_k), a_k = TB khong gian cua d(logit lop c)/dA_k  (Selvaraju va cs., 2017).
  - Mo hinh v8 la hybrid (anh CWT + 53 dac trung vat ly): Grad-CAM chi noi ve phan ANH, khong noi ve 53 dac trung hay P3.
  - Mau trong mien: mo hinh cua dung vong chua mau (chong ro ri). HUST / tep tai len: TB Grad-CAM cua 5 vong.
  - Dung torch.autograd.grad (khong .backward) nen khong de lai gradient trong tham so mo hinh dang cache.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import suy_luan as SL
from cwt_core import IMG, windows_to_images, zscore

CAO_TAN_HZ, THAP_TAN_HZ = 5400.0, 50.0      # hang 0 cua anh CWT = 5400 Hz (tren cung), hang cuoi = 50 Hz
THOI_GIAN_MS = SL.WIN / SL.FS * 1000.0      # 1 cua so = 2048 mau o 12 kHz = 170,7 ms


def _cam_mot_mo_hinh(m: torch.nn.Module, img: torch.Tensor, x: torch.Tensor, r: torch.Tensor, lop: int) -> torch.Tensor:
    """Grad-CAM [7,7] (chua chuan hoa) cua 1 mo hinh cho 1 anh."""
    giu: dict = {}
    h = m.features.register_forward_hook(lambda _m, _i, out: giu.__setitem__("A", out))
    try:
        with torch.enable_grad():
            logit = m(img, x, r)[0, lop]
            A = giu["A"]
            G, = torch.autograd.grad(logit, A)
    finally:
        h.remove()
    w = G.mean(dim=(2, 3), keepdim=True)                    # [1,C,1,1]
    return F.relu((w * A).sum(1))[0].detach()               # [h,w]


def grad_cam(goi: SL.GoiDemo, bb: str, vong: list[int], xn_cua_so: np.ndarray, rpm: float, lop: int) -> np.ndarray:
    """1 cua so da tron nhieu (2048,) -> ban do Grad-CAM [224,224] trong [0,1] cho lop `lop` (TB cac vong)."""
    xz = zscore(np.asarray(xn_cua_so, np.float64))[None].astype(np.float32)
    x = torch.from_numpy(xz).to(goi.dev)
    img = windows_to_images(x, goi.cwt(), already_normalized=True)
    r = torch.full((1,), float(rpm), dtype=torch.float32, device=goi.dev)
    tong = None
    for k in vong:
        c = _cam_mot_mo_hinh(goi.cnn(bb, k), img, x, r, int(lop))
        c = c / (c.max() + 1e-12)                            # moi vong dong gop ngang nhau
        tong = c if tong is None else tong + c
    cam = F.interpolate(tong[None, None].float(), size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    cam -= cam.min()
    return (cam / (cam.max() + 1e-12)).astype(np.float32)


def vung_tap_trung(cam: np.ndarray) -> dict:
    """Tom tat ban do: dai tan so va khoang thoi gian chua 50 % nang luong lon nhat (de ghi chu thich bang chu)."""
    n = cam.shape[0]
    tan = np.geomspace(CAO_TAN_HZ, THAP_TAN_HZ, n)
    hang, cot = cam.mean(1), cam.mean(0)
    i = int(hang.argmax())
    nguong = hang.max() * 0.5
    lo, hi = i, i
    while lo > 0 and hang[lo - 1] >= nguong:
        lo -= 1
    while hi < n - 1 and hang[hi + 1] >= nguong:
        hi += 1
    return {"tan_thap": float(tan[hi]), "tan_cao": float(tan[lo]), "tan_dinh": float(tan[i]),
            "thoi_gian_dinh_ms": float(cot.argmax() / (n - 1) * THOI_GIAN_MS)}
