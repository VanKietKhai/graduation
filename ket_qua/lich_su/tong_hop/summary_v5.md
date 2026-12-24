# v5 so voi v4.2 (fold test, nhieu moi truong)

| Nhom | Vong | Tham so | Chi so 1 (TB 5 vong +- SD) | OOF | 0/-5/-10 dB | Recall ball |
|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal1_hyb1_v5 | 5 | 11.23 M | 0.5462 +- 0.1081 | 0.5632 | 0.4714 | 0.5741 |
| convnext_tiny_cbam1_pre1_bal1_hyb1_v5 | 5 | 27.92 M | 0.5457 +- 0.1249 | 0.5605 | 0.4718 | 0.6214 |
| efficientnet_b0_cbam1_pre1_bal1_hyb1_v5 | 5 | 4.24 M | 0.5147 +- 0.1010 | 0.5349 | 0.4257 | 0.5085 |
| efficientnet_b0_cbam1_pre1_bal1_hyb1 | 5 | 4.24 M | 0.4325 +- 0.0813 | 0.4444 | 0.3034 | 0.4185 |
| resnet18_cbam1_pre1_bal1_hyb1 | 5 | 11.23 M | 0.4202 +- 0.1024 | 0.4345 | 0.2943 | 0.3519 |
| convnext_tiny_cbam1_pre1_bal1_hyb1 | 5 | 27.92 M | 0.4076 +- 0.0952 | 0.4257 | 0.2829 | 0.4330 |

## Tung model

| Backbone | v4.2 | v5 | Chenh | Chenh tung vong | Low-SNR v4.2 / v5 | Ball v4.2 / v5 |
|---|---|---|---|---|---|---|
| resnet18 | 0.4202 | 0.5462 | +0.1260 | +0.144 +0.091 +0.052 +0.145 +0.198 | 0.2943 / 0.4714 | 0.3519 / 0.5741 |
| efficientnet_b0 | 0.4325 | 0.5147 | +0.0822 | +0.109 +0.089 +0.036 +0.095 +0.083 | 0.3034 / 0.4257 | 0.4185 / 0.5085 |
| convnext_tiny | 0.4076 | 0.5457 | +0.1381 | +0.155 +0.156 +0.060 +0.130 +0.189 | 0.2829 / 0.4718 | 0.4330 / 0.6214 |

## Quyet dinh

- TB Chi so 1 3 model: v4.2 0.4201, v5 0.5356, chenh +0.1154 -> NHAN v5 cho ca 3 model
- chi so chinh: dung dau resnet18 0.5462; trong nguong 0.01: ['resnet18', 'convnext_tiny']
- pha hoa theo macro-F1 0/-5/-10 dB: con ['resnet18', 'convnext_tiny']
- pha hoa theo recall ball: con ['convnext_tiny']

**Bo dung tiep: resnet18_cbam1_pre1_bal1_hyb1_v5, efficientnet_b0_cbam1_pre1_bal1_hyb1_v5, convnext_tiny_cbam1_pre1_bal1_hyb1_v5**
