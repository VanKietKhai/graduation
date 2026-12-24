# Huong B: ensemble 3 CNN v8 + P3 (PHAN TICH PHU, chi bao cao)

Quy tac (chot truoc): a_m = log_softmax(TB log p 22 cua so CNN m); ensemble = TB deu 3 a_m; ensemble + P3 = ensemble + log p_P3 (1:1); so voi TB 3 mo hinh ghep rieng; trong so co dinh, khong do, khong chon tap con; chi bao cao

## Trong mien (4 bo, giao thuc 2 Noise15)

Accuracy ban ghi, deu bo, TB sach/10/5/0 dB, TB 5 vong. CI: bootstrap vong bi trong tang (vong, bo).

| Mo hinh | CNN rieng | CNN + P3 |
|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 0.741 | 0.774 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 0.726 | 0.772 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 0.692 | 0.789 |
| TB 3 mo hinh | 0.720 | 0.778 |
| **Ensemble 3 CNN** | 0.734 | **0.782** |

| Chi so | Uoc luong | CI 95% | P(<= 0) |
|---|---|---|---|
| Ensemble 3 CNN + P3 | 0.782 | [0.719, 0.844] | 0.000 |
| TB 3 mo hinh ghep rieng (CNN + P3) | 0.778 | [0.716, 0.840] | 0.000 |
| Delta ensemble+P3 - TB ghep rieng | 0.003 | [0.002, 0.005] | 0.000 |
| Ensemble 3 CNN (khong P3) | 0.734 | [0.666, 0.801] | 0.000 |
| TB 3 CNN rieng | 0.720 | [0.652, 0.783] | 0.000 |
| Delta ensemble CNN - TB CNN rieng | 0.015 | [0.006, 0.024] | 0.000 |

## HUST - PHAN TICH SAU KHI CHAM (khong thay so chinh .730)

Accuracy ban ghi, TB sach/10/5/0 dB, nen P3 = A (da chot). CI: bootstrap vong bi trong tang lop. HUST da bi nhin truoc phan tich nay.

| Mo hinh | CNN rieng | CNN + P3 |
|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 0.500 | 0.760 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 0.459 | 0.737 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 0.490 | 0.694 |
| TB 3 mo hinh | 0.483 | 0.730 |
| **Ensemble 3 CNN** | 0.538 | **0.728** |

| Chi so | Uoc luong | CI 95% | P(<= 0) |
|---|---|---|---|
| Ensemble 3 CNN + P3 | 0.728 | [0.603, 0.850] | 0.000 |
| TB 3 mo hinh ghep rieng (CNN + P3) | 0.730 | [0.601, 0.852] | 0.000 |
| Delta ensemble+P3 - TB ghep rieng | -0.002 | [-0.015, 0.011] | 0.608 |
| Ensemble 3 CNN (khong P3) | 0.538 | [0.331, 0.719] | 0.000 |
| TB 3 CNN rieng | 0.483 | [0.301, 0.647] | 0.000 |
| Delta ensemble CNN - TB CNN rieng | 0.055 | [0.017, 0.098] | 0.000 |

