"""models.py - build_model(backbone, cbam, pretrained): mot ham tao moi mo hinh, dau ra luon 4 lop.

backbone: resnet18 | efficientnet_b0 | convnext_tiny | resnet50 (mo rong, chi doi 1 tham so).
CBAM (GatedCBAM) cam o 2 tang sau nhat:
  resnet          : sau layer3 va layer4
  efficientnet_b0 : sau features[7] (320 kenh) va features[8] (1280 kenh)
  convnext_tiny   : sau stage 3 (features[5]) va stage 4 (features[7])
Head: Global Average Pooling -> (LayerNorm cua ConvNeXt) -> Dropout -> Linear(4).

Dau vao cua model: anh [B,3,224,224] trong [0,1] (dung dau ra cua cwt_core.windows_to_images).
v7 (build_model(..., hybrid=True, fault=True)): nhanh dac trung 67 = 53 + 14 tan so loi theo hinh hoc vong bi
(dac_trung_torch.PhysFeaturesV7); rpm dua vao la [B,5] = (rpm, BPFO, BPFI, BSF, FTF). Phan con lai giong v4.2.
v4.2 HYBRID (build_model(..., hybrid=True)): them nhanh 53 dac trung vat ly (dac_trung_torch.PhysFeatures) tinh tu
CHINH cua so 1D da dua vao CWT: forward(img, x, rpm). Dac trung -> chuan hoa (feat_mu/feat_sd, tinh tu train, luu trong
best.pt) -> Linear(53,128) -> GELU -> Dropout, ghep voi vector anh -> Linear(4). hybrid=False: giu nguyen v4.1.
Chuan hoa ImageNet nam TRONG model, nen train / val / test / HUST / demo dung cung mot phep chuan hoa.
cnn1d (ablation T4, 22/12/2026, sau HUST, chi bao cao): ResNet 1D (4 tang x 2 khoi, 64-128-256-512 kenh, lop dau
rong 64 mau buoc 8 kieu WDCNN) tren cua so z-score [B,1,2048], khong ImageNet, khong CBAM; bat buoc hybrid
(+ 53 dac trung, giong v8). Moi tham so deu moi -> hoc voi lr dau (new_parameters).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

from cbam import GatedCBAM

NUM_CLASSES = 4
BACKBONES = ("resnet18", "efficientnet_b0", "convnext_tiny", "resnet50")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_WEIGHTS = {"resnet18": "ResNet18_Weights", "resnet50": "ResNet50_Weights",
            "efficientnet_b0": "EfficientNet_B0_Weights", "convnext_tiny": "ConvNeXt_Tiny_Weights"}


def _maybe(cbam: bool, ch: int) -> nn.Module:
    return GatedCBAM(ch) if cbam else nn.Identity()


class BearingNet(nn.Module):
    hybrid = False

    def __init__(self, features: nn.Sequential, pre_head: nn.Module, n_feat: int, dropout: float, backbone: str):
        super().__init__()
        self.backbone_name = backbone
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pre_head = pre_head            # LayerNorm2d cua ConvNeXt (pretrained), Identity voi mang khac
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_feat, NUM_CLASSES)

    def embed(self, img: torch.Tensor) -> torch.Tensor:
        """Dac trung lop ap chot [B, n_feat] (dung cho CORAL / probe / t-SNE o cac thread sau)."""
        x = (img - self.mean) / self.std
        x = self.pre_head(self.pool(self.features(x)))
        return torch.flatten(x, 1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.embed(img)))

    def new_parameters(self):
        """Tham so khoi tao moi (CBAM + head): hoc voi lr lon hon phan pretrained."""
        new = [p for m in self.modules() if isinstance(m, GatedCBAM) for p in m.parameters()]
        return new + list(self.fc.parameters())

    def cbam_gammas(self) -> list[float]:
        return [float(m.gamma.detach().cpu()) for m in self.modules() if isinstance(m, GatedCBAM)]


class HybridNet(BearingNet):
    """BearingNet + nhanh dac trung vat ly (v4.2). forward(img, x, rpm)."""
    hybrid = True

    def __init__(self, features, pre_head, n_feat: int, dropout: float, backbone: str, feat_hidden: int = 128,
                 fault: bool = False):
        super().__init__(features, pre_head, n_feat, dropout, backbone)
        from dac_trung_torch import N_FEAT, N_FEAT_V7, PhysFeatures, PhysFeaturesV7
        self.fault = bool(fault)                 # v7: them 14 dac trung tan so loi; rpm vao la [B,5]
        nf = N_FEAT_V7 if self.fault else N_FEAT
        self.phys = PhysFeaturesV7() if self.fault else PhysFeatures()
        self.register_buffer("feat_mu", torch.zeros(nf))
        self.register_buffer("feat_sd", torch.ones(nf))
        self.feat_branch = nn.Sequential(nn.Linear(nf, feat_hidden), nn.GELU(), nn.Dropout(dropout))
        self.fc = nn.Linear(n_feat + feat_hidden, NUM_CLASSES)
        self.n_img = n_feat

    def phys_norm(self, x: torch.Tensor, rpm: torch.Tensor) -> torch.Tensor:
        z = (self.phys(x, rpm) - self.feat_mu) / self.feat_sd
        return z.clamp(-10, 10)

    @torch.no_grad()
    def set_feature_stats(self, F: torch.Tensor) -> None:
        """F [N, 53 hoac 67] dac trung tho tu cac lo train -> trung binh / do lech (luu trong state_dict)."""
        self.feat_mu.copy_(F.mean(0)); self.feat_sd.copy_(F.std(0).clamp_min(1e-6))

    def forward(self, img: torch.Tensor, x: torch.Tensor | None = None, rpm: torch.Tensor | None = None) -> torch.Tensor:
        if x is None or rpm is None:
            raise ValueError("mo hinh hybrid can ca cua so 1D x va rpm: model(img, x, rpm)")
        f = self.feat_branch(self.phys_norm(x, rpm))                      # float32 (dac trung tinh ngoai autocast)
        e = self.dropout(self.embed(img))
        return self.fc(torch.cat([e, f.to(e.dtype)], 1))

    def new_parameters(self):
        return super().new_parameters() + list(self.feat_branch.parameters())

    def branch_weight_norms(self) -> dict:
        """Do lon trong so lop cuoi theo tung nhanh (bao cao: nhanh nao duoc dung)."""
        w = self.fc.weight.detach().float()
        return {"anh": float(w[:, :self.n_img].norm()), "dac_trung": float(w[:, self.n_img:].norm())}


class _Block1d(nn.Module):
    """Khoi ResNet co ban 1D: conv3-BN-ReLU-conv3-BN + nhanh tat (conv1 khi doi kenh/buoc)."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.short = (nn.Identity() if stride == 1 and cin == cout else
                      nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)))

    def forward(self, x):
        return self.relu(self.b2(self.c2(self.relu(self.b1(self.c1(x))))) + self.short(x))


def resnet1d_features(width=(64, 128, 256, 512)) -> nn.Sequential:
    """2048 mau -> lop dau (k 64, buoc 8) 256 -> maxpool 128 -> 128 / 64 / 32 / 16 diem thoi gian."""
    layers = [nn.Conv1d(1, width[0], 64, 8, 28, bias=False), nn.BatchNorm1d(width[0]), nn.ReLU(inplace=True),
              nn.MaxPool1d(3, 2, 1)]
    cin = width[0]
    for k, c in enumerate(width):
        layers += [_Block1d(cin, c, 1 if k == 0 else 2), _Block1d(c, c, 1)]
        cin = c
    return nn.Sequential(*layers)


class Hybrid1DNet(HybridNet):
    """CNN 1D + 53 dac trung (ablation T4). forward(x1d [B,1,2048], x [B,2048], rpm)."""

    def __init__(self, dropout: float, feat_hidden: int = 128):
        super().__init__(resnet1d_features(), nn.Identity(), 512, dropout, "cnn1d", feat_hidden, fault=False)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def embed(self, img: torch.Tensor) -> torch.Tensor:
        if img.dim() != 3:
            raise ValueError("cnn1d can cua so [B,1,L] (cwt_core.make_tf('raw')), khong phai anh")
        return torch.flatten(self.pool(self.features(img)), 1)

    def new_parameters(self):
        return list(self.parameters())             # khong co phan pretrained


def build_model(backbone: str = "resnet18", cbam: bool = True, pretrained: bool = True, dropout: float = 0.2,
                hybrid: bool = False, fault: bool = False) -> BearingNet:
    """fault=True (v7, chi voi hybrid): nhanh dac trung 67 = 53 + 14 tan so loi. fault=False: giu nguyen v4.2-v6."""
    if backbone == "cnn1d":
        if cbam or pretrained or fault or not hybrid:
            raise ValueError("cnn1d: chi ho tro hybrid=True, cbam=False, pretrained=False, fault=False")
        return Hybrid1DNet(dropout)
    if backbone not in BACKBONES:
        raise ValueError(f"backbone phai la mot trong {BACKBONES}, nhan duoc {backbone!r}")
    if fault and not hybrid:
        raise ValueError("fault=True (v7) chi dung voi hybrid=True")
    if hybrid:
        import functools
        Net = functools.partial(HybridNet, fault=fault)
    else:
        Net = BearingNet
    weights = getattr(tvm, _WEIGHTS[backbone]).IMAGENET1K_V1 if pretrained else None
    m = getattr(tvm, backbone)(weights=weights)
    if backbone.startswith("resnet"):
        c3, c4 = _out_ch(m.layer3), _out_ch(m.layer4)
        feats = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2,
                              m.layer3, _maybe(cbam, c3), m.layer4, _maybe(cbam, c4))
        return Net(feats, nn.Identity(), c4, dropout, backbone)
    if backbone == "efficientnet_b0":
        f = list(m.features)                                   # 9 khoi: 0..8
        c7, c8 = _out_ch(f[7]), _out_ch(f[8])
        feats = nn.Sequential(*f[:8], _maybe(cbam, c7), f[8], _maybe(cbam, c8))
        return Net(feats, nn.Identity(), c8, dropout, backbone)
    # convnext_tiny: features = [stem, stage1, down, stage2, down, stage3, down, stage4]
    f = list(m.features)
    c5, c7 = _out_ch(f[5]), _out_ch(f[7])
    feats = nn.Sequential(*f[:6], _maybe(cbam, c5), f[6], f[7], _maybe(cbam, c7))
    return Net(feats, m.classifier[0], c7, dropout, backbone)   # classifier[0] = LayerNorm2d pretrained


def _out_ch(block: nn.Module) -> int:
    """So kenh dau ra cua mot khoi = so kenh cua lop Conv2d/Linear cuoi cung trong khoi."""
    for mod in reversed(list(block.modules())):
        if isinstance(mod, nn.Conv2d):
            return mod.out_channels
        if isinstance(mod, nn.Linear):           # khoi CNBlock cua ConvNeXt ket thuc bang Linear
            return mod.out_features
    raise ValueError("khong xac dinh duoc so kenh")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
