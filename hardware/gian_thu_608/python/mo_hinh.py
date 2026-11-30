"""
CAU NOI MO HINH cho demo realtime.
demo_realtime.py goi:  nap(duong_dan, lop)  mot lan, roi  du_doan(anh, rpm, seg)  moi cua so.
  anh : anh scalogram RGB uint8 224x224x3 (da tao giong luc train)
  rpm : toc do truc do duoc tu IR
  seg : cua so tin hieu 2048 mau o 12 kHz (float, chua chuan hoa) - dung khi mo hinh can dac trung vat ly
Tra ve: dict {ten_lop: xac_suat} hoac None.

MAC DINH: nap checkpoint PyTorch dang anh-thuan (ResNet18 / EfficientNet-B0 / ConvNeXt-Tiny cua torchvision,
hoac nguyen ca nn.Module). Mo hinh HYBRID J2 cua nhom (anh CWT + 58 dac trung vat ly, 15 checkpoint)
can thay ham du_doan() bang code trong trinh_dien_core.py cua nhom.
"""
import numpy as np

LOP_MAC_DINH = ["normal", "ball", "inner", "outer"]
_m = None
_lop = LOP_MAC_DINH
_torch = None


def nap(duong_dan, lop=None):
    global _m, _lop, _torch
    import torch, torchvision
    _torch = torch
    _lop = lop or LOP_MAC_DINH
    obj = torch.load(duong_dan, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        _m = obj
    else:
        sd = obj.get("state_dict", obj.get("model_state_dict", obj)) if isinstance(obj, dict) else obj
        n = len(_lop)
        thu = [
            ("resnet18", lambda: torchvision.models.resnet18(num_classes=n)),
            ("efficientnet_b0", lambda: torchvision.models.efficientnet_b0(num_classes=n)),
            ("convnext_tiny", lambda: torchvision.models.convnext_tiny(num_classes=n)),
        ]
        loi = []
        for ten, tao in thu:
            m = tao()
            try:
                m.load_state_dict(sd, strict=True)
                _m = m
                print("Da nap mo hinh kieu", ten)
                break
            except Exception as e:
                loi.append(ten)
        if _m is None:
            raise RuntimeError("Checkpoint khong khop ResNet18/EfficientNet-B0/ConvNeXt-Tiny thuan. "
                               "Day co the la mo hinh hybrid: sua ham du_doan() trong mo_hinh.py theo code cua nhom.")
    _m.eval()


def du_doan(anh, rpm, seg):
    if _m is None:
        return None
    t = _torch.from_numpy(anh.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = _torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = _torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = ((t - mean) / std).unsqueeze(0)
    with _torch.no_grad():
        p = _torch.softmax(_m(t), dim=1)[0].numpy()
    return {l: float(v) for l, v in zip(_lop, p)}
