# Chi so theo ban ghi (moc 75%), nhieu test: Noise15 (giao thuc 2, v8)

Ban ghi = 22 cua so lien tiep (~1,96 s), quyet dinh = argmax tong log-xac suat. Chi so chinh = accuracy ban ghi, trung binh deu cac bo trong fold test (vong 2 khong co MFPT), TB 4 muc sach/10/5/0 dB trong tung vong, roi TB +- SD qua 5 vong.

## Chi so chinh

| Nhom | So vong | Deu bo, sach..0 dB | Tung vong | Gop moi ban ghi, sach..0 dB | Moc 75% |
|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.719 +- 0.108 | 0.792 / 0.786 / 0.548 / 0.678 / 0.792 | 0.678 | CHUA DAT |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.704 +- 0.144 | 0.802 / 0.838 / 0.504 / 0.602 / 0.775 | 0.684 | CHUA DAT |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.692 +- 0.110 | 0.818 / 0.675 / 0.535 / 0.660 / 0.772 | 0.672 | CHUA DAT |

## Accuracy ban ghi, deu bo (CHINH) (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.716 +- 0.097 | 0.731 +- 0.109 | 0.717 +- 0.113 | 0.714 +- 0.116 | 0.617 +- 0.109 | 0.542 +- 0.072 | 0.719 +- 0.108 | 0.673 +- 0.092 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.720 +- 0.120 | 0.725 +- 0.152 | 0.715 +- 0.155 | 0.658 +- 0.151 | 0.585 +- 0.176 | 0.480 +- 0.127 | 0.704 +- 0.144 | 0.647 +- 0.141 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.732 +- 0.095 | 0.710 +- 0.121 | 0.681 +- 0.121 | 0.645 +- 0.154 | 0.583 +- 0.152 | 0.475 +- 0.167 | 0.692 +- 0.110 | 0.638 +- 0.116 |

## Accuracy ban ghi, gop (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.689 +- 0.133 | 0.680 +- 0.142 | 0.677 +- 0.140 | 0.665 +- 0.109 | 0.640 +- 0.077 | 0.582 +- 0.043 | 0.678 +- 0.130 | 0.656 +- 0.101 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.698 +- 0.136 | 0.688 +- 0.141 | 0.683 +- 0.131 | 0.667 +- 0.115 | 0.637 +- 0.095 | 0.567 +- 0.083 | 0.684 +- 0.130 | 0.657 +- 0.112 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.690 +- 0.077 | 0.669 +- 0.077 | 0.672 +- 0.072 | 0.657 +- 0.068 | 0.622 +- 0.066 | 0.582 +- 0.057 | 0.672 +- 0.071 | 0.649 +- 0.059 |

## Macro-F1 ban ghi, deu bo (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.687 +- 0.113 | 0.703 +- 0.127 | 0.687 +- 0.134 | 0.688 +- 0.138 | 0.599 +- 0.129 | 0.511 +- 0.110 | 0.691 +- 0.127 | 0.646 +- 0.115 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.704 +- 0.132 | 0.712 +- 0.160 | 0.699 +- 0.160 | 0.635 +- 0.159 | 0.556 +- 0.189 | 0.433 +- 0.124 | 0.688 +- 0.152 | 0.623 +- 0.148 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.693 +- 0.112 | 0.677 +- 0.145 | 0.654 +- 0.141 | 0.615 +- 0.171 | 0.553 +- 0.176 | 0.430 +- 0.185 | 0.660 +- 0.133 | 0.604 +- 0.137 |

## Macro-F1 ban ghi, gop (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.644 +- 0.143 | 0.648 +- 0.157 | 0.649 +- 0.167 | 0.642 +- 0.161 | 0.601 +- 0.144 | 0.475 +- 0.122 | 0.646 +- 0.156 | 0.610 +- 0.132 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.654 +- 0.143 | 0.669 +- 0.177 | 0.665 +- 0.165 | 0.621 +- 0.157 | 0.521 +- 0.177 | 0.411 +- 0.110 | 0.652 +- 0.160 | 0.590 +- 0.148 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.649 +- 0.113 | 0.628 +- 0.137 | 0.630 +- 0.143 | 0.609 +- 0.154 | 0.552 +- 0.128 | 0.416 +- 0.094 | 0.629 +- 0.134 | 0.581 +- 0.113 |

## Doi chieu: accuracy theo CUA SO, deu bo (khong gop) (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.710 +- 0.094 | 0.692 +- 0.102 | 0.664 +- 0.102 | 0.612 +- 0.088 | 0.516 +- 0.066 | 0.436 +- 0.045 | 0.670 +- 0.094 | 0.605 +- 0.076 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.709 +- 0.114 | 0.673 +- 0.131 | 0.643 +- 0.131 | 0.569 +- 0.105 | 0.485 +- 0.089 | 0.412 +- 0.064 | 0.649 +- 0.120 | 0.582 +- 0.103 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.714 +- 0.101 | 0.681 +- 0.107 | 0.647 +- 0.108 | 0.602 +- 0.110 | 0.522 +- 0.115 | 0.443 +- 0.095 | 0.661 +- 0.102 | 0.602 +- 0.097 |

## Do nhay: accuracy ban ghi deu bo, gop bang TB softmax (TB 5 vong +- SD)

| Nhom | clean | 10 | 5 | 0 | -5 | -10 | TB sach..0 dB | TB 6 SNR |
|---|---|---|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.716 +- 0.095 | 0.731 +- 0.106 | 0.718 +- 0.113 | 0.714 +- 0.118 | 0.623 +- 0.106 | 0.558 +- 0.079 | 0.720 +- 0.106 | 0.677 +- 0.092 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.723 +- 0.119 | 0.724 +- 0.150 | 0.713 +- 0.152 | 0.653 +- 0.154 | 0.583 +- 0.172 | 0.473 +- 0.134 | 0.703 +- 0.143 | 0.645 +- 0.140 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.732 +- 0.095 | 0.712 +- 0.121 | 0.685 +- 0.121 | 0.643 +- 0.150 | 0.587 +- 0.161 | 0.484 +- 0.180 | 0.693 +- 0.109 | 0.640 +- 0.119 |

## Accuracy ban ghi theo bo (TB sach..0 dB, TB cac vong co bo do)

| Nhom | cwru | mfpt | pu | ottawa |
|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.574 | 0.917 | 0.679 | 0.782 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.498 | 0.879 | 0.689 | 0.827 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.507 | 0.867 | 0.677 | 0.783 |

## Ty le dung theo bo x lop (gop cac vong, sach..0 dB)

| Nhom | Bo | normal | outer | inner | ball |
|---|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.04 | 0.47 | 0.46 | 0.93 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | mfpt | 0.92 | 1.00 | 0.75 | - |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | pu | 0.63 | 0.78 | 0.61 | - |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.83 | 0.78 | 0.94 | 0.54 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.12 | 0.47 | 0.32 | 0.75 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | mfpt | 1.00 | 0.86 | 0.82 | - |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | pu | 0.63 | 0.76 | 0.66 | - |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.89 | 0.74 | 1.00 | 0.60 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.01 | 0.44 | 0.28 | 0.89 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | mfpt | 0.61 | 1.00 | 0.86 | - |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | pu | 0.63 | 0.72 | 0.66 | - |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.86 | 0.78 | 1.00 | 0.43 |
