# HUST (may khac) - cham 1 lan, giao thuc 2 (Noise15). CHI BAO CAO

Chot truoc luc 2026-12-18 01:08:06; nen chinh A = normal sach hust:6204_N4, hust:6205_N5 (30 ban ghi); 170 ban ghi test / SNR, 12 vong bi.

**So chinh: v8 + P3 (A), TB 3 nhom chinh = 0.730** (CNN rieng 0.483, P3 rieng (A) 0.712). Accuracy ban ghi, TB sach/10/5/0 dB.

| Nhom | Vai tro | CNN | P3 (A) | CNN+P3 (A) | Delta (A) | CNN+P3 (B) | P3 (B) | Luat vat ly | Macro-F1 ban ghi CNN+P3 (A) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | chinh | 0.500 | 0.712 | 0.760 | +0.260 | 0.722 | 0.871 | 0.750 | 0.742 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | chinh | 0.459 | 0.712 | 0.737 | +0.278 | 0.724 | 0.871 | 0.750 | 0.710 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | chinh | 0.490 | 0.712 | 0.694 | +0.204 | 0.671 | 0.871 | 0.750 | 0.640 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | doi_chung | 0.519 | 0.712 | 0.809 | +0.290 | 0.754 | 0.871 | 0.750 | 0.800 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | doi_chung | 0.466 | 0.712 | 0.832 | +0.366 | 0.772 | 0.871 | 0.750 | 0.836 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | doi_chung | 0.534 | 0.712 | 0.688 | +0.154 | 0.674 | 0.871 | 0.750 | 0.636 |
| resnet18_cbam1_pre1_bal0_hyb1_v9_full | doi_chung | 0.493 | 0.712 | 0.718 | +0.225 | 0.703 | 0.871 | 0.750 | 0.693 |
| **TB nhom chinh** | | 0.483 | 0.712 | **0.730** | +0.248 | 0.705 | 0.871 | 0.750 | 0.697 |

## Theo muc SNR (accuracy ban ghi, TB nhom chinh)

| SNR | CNN | P3 (A) | CNN+P3 (A) | CNN+P3 (B) | Ty le doan normal CNN / gop A |
|---|---|---|---|---|---|
| clean | 0.486 | 0.671 | 0.737 | 0.692 | 0.241 / 0.322 |
| 10 | 0.429 | 0.700 | 0.753 | 0.698 | 0.267 / 0.324 |
| 5 | 0.486 | 0.718 | 0.751 | 0.712 | 0.235 / 0.324 |
| 0 | 0.529 | 0.759 | 0.680 | 0.720 | 0.192 / 0.347 |
| -5 | 0.563 | 0.688 | 0.645 | 0.649 | 0.165 / 0.341 |
| -10 | 0.582 | 0.576 | 0.608 | 0.547 | 0.196 / 0.300 |

## Recall tung lop (TB sach..0 dB)

| Nhom | normal CNN / gop A | outer CNN / gop A | inner CNN / gop A | ball CNN / gop A |
|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 0.500 / 0.900 | 0.633 / 0.744 | 0.756 / 0.850 | 0.000 / 0.486 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 0.483 / 0.900 | 0.444 / 0.733 | 0.806 / 0.861 | 0.000 / 0.371 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 0.561 / 0.900 | 0.767 / 0.772 | 0.522 / 0.822 | 0.000 / 0.164 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.528 / 0.917 | 0.567 / 0.678 | 0.867 / 0.883 | 0.000 / 0.743 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.572 / 0.922 | 0.311 / 0.672 | 0.878 / 0.844 | 0.000 / 0.907 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.633 / 0.917 | 0.700 / 0.739 | 0.683 / 0.806 | 0.000 / 0.179 |
| resnet18_cbam1_pre1_bal0_hyb1_v9_full | 0.583 / 0.967 | 0.606 / 0.700 | 0.672 / 0.761 | 0.000 / 0.364 |
| P3 (A) | 0.833 | 0.567 | 0.511 | 1.000 |

## Theo loai vong bi (TB sach..0 dB, TB nhom chinh)

| Loai | CNN | P3 (A) | CNN+P3 (A) |
|---|---|---|---|
| 6206 | 0.469 | 0.629 | 0.732 |
| 6207 | 0.407 | 0.825 | 0.706 |
| 6208 | 0.582 | 0.671 | 0.756 |

## Macro-F1 cua so, TB 6 SNR (score_hust.py, noi tiep Chi so 2 cu)

| Nhom | Macro-F1 cua so |
|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 0.401 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 0.351 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 0.377 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.391 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.335 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.386 |
| resnet18_cbam1_pre1_bal0_hyb1_v9_full | 0.407 |

## Khoang tin cay 95% (bootstrap theo vong bi, phan tang theo lop, B = 2000, seed 2026; RAT THO: 12 vong bi)

| Chi so | Uoc luong | CI 95% | P(<= 0) |
|---|---|---|---|
| CNN+P3 (A), TB nhom chinh | 0.730 | [0.601, 0.852] | 0.000 |
| CNN rieng, TB nhom chinh | 0.483 | [0.301, 0.647] | 0.000 |
| P3 rieng (A) | 0.712 | [0.561, 0.862] | 0.000 |
| Delta CNN+P3 (A) - CNN | 0.248 | [0.156, 0.340] | 0.000 |
| Delta CNN chinh - CNN v6 | -0.024 | [-0.057, 0.009] | 0.918 |

Ghi chu: HUST la may khac (6206-6208); khong co nguong nhan/loai; muc 75% chi do tren 4 bo trong mien. Nen A dung them du lieu khoe cua may moi (6204/6205), CNN khong dung. D cua HUST la gia tri xap xi.
