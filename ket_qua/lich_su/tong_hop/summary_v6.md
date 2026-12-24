# v6 so voi bo dang dung (fold test, nhieu moi truong)

| Nhom | Vong | Tham so | Chi so 1 (TB 5 vong +- SD) | OOF | 0/-5/-10 dB | Recall ball |
|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 5 | 11.23 M | 0.5604 +- 0.1026 | 0.5806 | 0.4971 | 0.5779 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 5 | 4.24 M | 0.5582 +- 0.1185 | 0.5750 | 0.4862 | 0.5425 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 5 | 27.92 M | 0.5571 +- 0.1018 | 0.5770 | 0.4963 | 0.5375 |
| resnet18_cbam1_pre1_bal1_hyb1_v5 | 5 | 11.23 M | 0.5462 +- 0.1081 | 0.5632 | 0.4714 | 0.5741 |
| convnext_tiny_cbam1_pre1_bal1_hyb1_v5 | 5 | 27.92 M | 0.5457 +- 0.1249 | 0.5605 | 0.4718 | 0.6214 |
| efficientnet_b0_cbam1_pre1_bal1_hyb1_v5 | 5 | 4.24 M | 0.5147 +- 0.1010 | 0.5349 | 0.4257 | 0.5085 |

## Tung model

| Backbone | Moc (bo dang dung) | v6 | Chenh | Chenh tung vong | Low-SNR moc / v6 | Ball moc / v6 | v6 quy tac cu (bao cao) | B3 seed 42 (bao cao) |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 0.5462 | 0.5604 | +0.0141 | +0.012 -0.015 +0.010 +0.022 +0.041 | 0.4714 / 0.4971 | 0.5741 / 0.5779 | 0.5847 | - |
| efficientnet_b0 | 0.5147 | 0.5582 | +0.0435 | +0.023 +0.074 +0.013 +0.031 +0.077 | 0.4257 / 0.4862 | 0.5085 / 0.5425 | 0.5484 | - |
| convnext_tiny | 0.5457 | 0.5571 | +0.0113 | +0.020 -0.050 +0.015 +0.057 +0.015 | 0.4718 / 0.4963 | 0.6214 / 0.5375 | 0.5646 | - |

## Quyet dinh

- TB Chi so 1 3 model: moc 0.5356, v6 0.5586, chenh +0.0230, nguong 0.5456 -> NHAN v6 cho ca 3 model
- chi so chinh: dung dau resnet18 0.5604; trong nguong 0.01: ['resnet18', 'efficientnet_b0', 'convnext_tiny']
- pha hoa theo macro-F1 0/-5/-10 dB: con ['resnet18', 'convnext_tiny']
- pha hoa theo recall ball: con ['resnet18']

**Bo dung tiep: resnet18_cbam1_pre1_bal0_hyb1_v6, efficientnet_b0_cbam1_pre1_bal0_hyb1_v6, convnext_tiny_cbam1_pre1_bal0_hyb1_v6**
