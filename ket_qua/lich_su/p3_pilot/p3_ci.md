# Pilot P3 - khoang tin cay 95 % (bootstrap ghep cap theo vong bi)

2000 lan lap, seed 2026, 69 vong bi test, phan tang theo (vong, bo du lieu). Chi so chinh = accuracy ban ghi, deu bo, TB sach/10/5/0 dB, TB 5 vong. Chi phan anh bien thien do mau vong bi test (mo hinh co dinh).

| chi so | mo hinh | uoc luong | CI 95 % | P(<= 0) | P(< 0,75) |
|---|---|---|---|---|---|
| v6 (deu bo) | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.7076 | [0.6344, 0.7787] | - | 0.867 |
| p3 (deu bo) | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.7298 | [0.6713, 0.7927] | - | 0.710 |
| gop (deu bo) | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.7832 | [0.7211, 0.8457] | - | 0.144 |
| gop (gop chung) | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.7480 | [0.6326, 0.8575] | - | 0.480 |
| Delta gop - v6 | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.0756 | [0.0122, 0.1485] | 0.009 | - |
| Delta gop - P3 | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.0534 | [0.0347, 0.0736] | 0.000 | - |
| v6 (deu bo) | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.7117 | [0.6485, 0.7749] | - | 0.870 |
| p3 (deu bo) | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.7298 | [0.6713, 0.7927] | - | 0.710 |
| gop (deu bo) | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.7820 | [0.7183, 0.8452] | - | 0.165 |
| gop (gop chung) | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.7405 | [0.6240, 0.8497] | - | 0.527 |
| Delta gop - v6 | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.0703 | [0.0107, 0.1351] | 0.012 | - |
| Delta gop - P3 | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.0522 | [0.0341, 0.0700] | 0.000 | - |
| v6 (deu bo) | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.7184 | [0.6492, 0.7883] | - | 0.797 |
| p3 (deu bo) | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.7298 | [0.6713, 0.7927] | - | 0.710 |
| gop (deu bo) | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.7690 | [0.7062, 0.8318] | - | 0.272 |
| gop (gop chung) | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.7450 | [0.6294, 0.8537] | - | 0.494 |
| Delta gop - v6 | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.0506 | [-0.0118, 0.1197] | 0.065 | - |
| Delta gop - P3 | resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.0392 | [0.0211, 0.0578] | 0.000 | - |
| Delta gop - v6 | TB cac mo hinh | 0.0655 | [0.0046, 0.1329] | 0.017 | - |
| Delta gop - P3 | TB cac mo hinh | 0.0483 | [0.0308, 0.0665] | 0.000 | - |
| gop (deu bo) | TB cac mo hinh | 0.7781 | [0.7153, 0.8402] | - | 0.194 |

So vong bi moi tang (vong, bo): 0/cwru=3, 0/mfpt=1, 0/ottawa=4, 0/pu=6, 1/cwru=3, 1/mfpt=1, 1/ottawa=4, 1/pu=6, 2/cwru=4, 2/ottawa=4, 2/pu=5, 3/cwru=3, 3/mfpt=1, 3/ottawa=4, 3/pu=6, 4/cwru=3, 4/mfpt=1, 4/ottawa=4, 4/pu=6
