# v4.2 hybrid (fold test, nhieu moi truong)

| Nhom | Vong | Tham so | Chi so 1 (TB 5 vong +- SD) | OOF | 0/-5/-10 dB | Recall ball |
|---|---|---|---|---|---|---|
| efficientnet_b0_cbam1_pre1_bal1_hyb1 | 5 | 4.24 M | 0.4325 +- 0.0813 | 0.4444 | 0.3034 | 0.4185 |
| resnet18_cbam1_pre1_bal1_hyb1 | 5 | 11.23 M | 0.4202 +- 0.1024 | 0.4345 | 0.2943 | 0.3519 |
| convnext_tiny_cbam1_pre1_bal1_hyb1 | 5 | 27.92 M | 0.4076 +- 0.0952 | 0.4257 | 0.2829 | 0.4330 |

## Hybrid so voi chi CWT

| Backbone | Chi CWT (v4.1) | Hybrid (v4.2) | Chenh TB | Chenh tung vong | Giup (>= +0.01) |
|---|---|---|---|---|---|
| resnet18 | 0.3814 | 0.4202 | +0.0388 | +0.045 +0.090 +0.007 +0.049 +0.003 | co |
| efficientnet_b0 | 0.3668 | 0.4325 | +0.0657 | +0.073 +0.073 +0.022 +0.079 +0.081 | co |
| convnext_tiny | 0.3954 | 0.4076 | +0.0122 | +0.044 +0.011 -0.004 -0.040 +0.049 | co |

## Chon mo hinh

- chi so chinh: dung dau efficientnet_b0 0.4325; trong nguong 0.01: ['efficientnet_b0']
- so voi thang v4.1 convnext_tiny_cbam1_pre1_bal1 0.3954: chenh +0.0371 -> mo hinh cuoi efficientnet_b0_cbam1_pre1_bal1_hyb1

**Thang v4.2: efficientnet_b0 | Mo hinh cuoi: efficientnet_b0_cbam1_pre1_bal1_hyb1**
