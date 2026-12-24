# v9b so voi v8 (giao thuc 2) - DUNG SOM

| Nhom | Vong | Chi so 1 p2 (TB +- SD) | 0/-5/-10 dB | Ball | Ban ghi deu bo sach..0 dB | Sup normal -5 / -10 | Epoch tot |
|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.6034 +- 0.1319 | 0.5651 | 0.6994 | 0.7415 | 0.0831 / 0.1029 | [18, 3, 14, 5, 6] |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.5841 +- 0.1238 | 0.5364 | 0.6476 | 0.7262 | 0.0875 / 0.1223 | [6, 3, 14, 9, 8] |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | 5 | 0.5923 +- 0.1010 | 0.5574 | 0.6424 | 0.6915 | 0.0798 / 0.0972 | [9, 0, 12, 3, 6] |
| resnet18_cbam1_pre1_bal0_hyb1_v9_full | 5 | 0.5601 +- 0.1102 | 0.5155 | 0.6966 | 0.7112 | 0.0863 / 0.1049 | [16, 0, 11, 9, 0] |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v9_full | 0 | - | - | - | - | - | - |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v9_full | 0 | - | - | - | - | - | - |
| resnet18_cbam1_pre1_bal0_hyb1_v9_cat | 5 | 0.5515 +- 0.0795 | 0.5036 | 0.6146 | 0.7153 | 0.1162 / 0.1379 | [18, 0, 9, 15, 4] |

## Quyet dinh

- DUNG SOM v9b (ke hoach HUST 2026-12-17): ResNet18 v9b Chi so 1 p2 0.5601 (v8 0.6034), ban ghi deu bo 0.7112 (v8 0.7415)
- Moc nhan = TB v8 0.5933 + 0.01 = 0.6033 -> 2 model con lai phai dat TB >= 0.6249, trong khi v8 cua chung TB 0.5882 (can hon >= 0.02) -> khong the dat, KHONG chay K18
- GIU v8 cho ca 3 model (ket qua am, van bao cao). Dung sau khi da xem test ResNet18 v9b (ghi ro trong bao cao).

**Bo dung tiep: resnet18_cbam1_pre1_bal0_hyb1_v8, efficientnet_b0_cbam1_pre1_bal0_hyb1_v8, convnext_tiny_cbam1_pre1_bal0_hyb1_v8**
