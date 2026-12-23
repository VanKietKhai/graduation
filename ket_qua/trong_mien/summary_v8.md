# v8 so voi A0 (giao thuc 2: nhieu test Noise15)

| Nhom | Vong | Chi so 1 p2 (TB +- SD) | 0/-5/-10 dB | Ball | Ban ghi deu bo sach..0 dB | Sup normal -5 / -10 | Ho p2v - p2 | Epoch tot | Train acc |
|---|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.5623 +- 0.1040 | 0.5024 | 0.5672 | 0.7193 | 0.1371 / 0.2286 | 0.0020 | [6, 0, 16, 11, 4] | 0.8199 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.5510 +- 0.1132 | 0.4737 | 0.4991 | 0.7044 | 0.2108 / 0.3339 | 0.0101 | [6, 4, 21, 14, 5] | 0.8476 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.5566 +- 0.1018 | 0.4987 | 0.5102 | 0.6921 | 0.1397 / 0.2098 | 0.0045 | [8, 0, 15, 6, 7] | 0.8326 |
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.6034 +- 0.1319 | 0.5651 | 0.6994 | 0.7415 | 0.0831 / 0.1029 | -0.0027 | [18, 3, 14, 5, 6] | 0.8781 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.5841 +- 0.1238 | 0.5364 | 0.6476 | 0.7262 | 0.0875 / 0.1223 | -0.0091 | [6, 3, 14, 9, 8] | 0.8430 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.5923 +- 0.1010 | 0.5574 | 0.6424 | 0.6915 | 0.0798 / 0.0972 | -0.0066 | [9, 0, 12, 3, 6] | 0.8271 |
| resnet18_cbam1_pre1_bal0_hyb1_v8_env0 | 5 | 0.5485 +- 0.0963 | 0.4855 | 0.5680 | 0.7002 | 0.1669 / 0.2684 | 0.0001 | [5, 0, 20, 11, 5] | 0.8188 |
| resnet18_cbam1_pre1_bal0_hyb1_v8_env100 | 5 | 0.5885 +- 0.1245 | 0.5541 | 0.6705 | 0.7445 | 0.1100 / 0.1404 | -0.0049 | [16, 1, 13, 4, 11] | 0.8808 |

## Quyet dinh

- Chi so 1 p2: A0 0.5566, v8 0.5933, nguong 0.5666; ban ghi deu bo: A0 0.7053, v8 0.7197, san 0.7003 -> NHAN v8 cho ca 3 model
- chi so chinh: dung dau resnet18 0.6034; trong nguong 0.01: ['resnet18']

**Bo dung tiep: resnet18_cbam1_pre1_bal0_hyb1_v8, efficientnet_b0_cbam1_pre1_bal0_hyb1_v8, convnext_tiny_cbam1_pre1_bal0_hyb1_v8**
