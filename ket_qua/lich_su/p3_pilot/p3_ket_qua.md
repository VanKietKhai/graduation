# Pilot P3 - ket qua (chi so ban ghi, deu bo, sach/10/5/0 dB, nhieu moi truong)

**Ket luan: DI TIEP** - Delta TB (gop - v6) = +0.0655; tang o 13/15 cap (nguong: >= +0.03 va >= 10/15).

| mo hinh | v6 rieng | P3 rieng | gop v6+P3 | Delta | vong tang | luat vat ly (khong hoc) | v6 gop chung | gop (gop chung) |
|---|---|---|---|---|---|---|---|---|
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0.708 | 0.730 | 0.783 | +0.0756 | 5/5 | 0.596 | 0.672 | 0.748 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0.712 | 0.730 | 0.782 | +0.0703 | 4/5 | 0.596 | 0.682 | 0.741 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0.718 | 0.730 | 0.769 | +0.0506 | 4/5 | 0.596 | 0.676 | 0.745 |

## Tung vong (TB sach/10/5/0 dB)

| mo hinh | vong | v6 | P3 | gop | Delta | bien the P3 |
|---|---|---|---|---|---|---|
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.820 | 0.767 | 0.840 | +0.0194 | lr_hc |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 1 | 0.734 | 0.800 | 0.869 | +0.1342 | lr_hc |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 2 | 0.557 | 0.713 | 0.701 | +0.1440 | mlp_hc |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 3 | 0.654 | 0.692 | 0.716 | +0.0619 | mlp_hc |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 4 | 0.772 | 0.676 | 0.791 | +0.0185 | mlp_hc |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.811 | 0.767 | 0.824 | +0.0136 | lr_hc |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 1 | 0.839 | 0.800 | 0.869 | +0.0292 | lr_hc |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 2 | 0.505 | 0.713 | 0.715 | +0.2101 | mlp_hc |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 3 | 0.613 | 0.692 | 0.724 | +0.1110 | mlp_hc |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 4 | 0.791 | 0.676 | 0.778 | -0.0124 | mlp_hc |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.796 | 0.767 | 0.826 | +0.0299 | lr_hc |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 1 | 0.785 | 0.800 | 0.866 | +0.0808 | lr_hc |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 2 | 0.551 | 0.713 | 0.711 | +0.1603 | mlp_hc |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 3 | 0.665 | 0.692 | 0.725 | +0.0601 | mlp_hc |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 4 | 0.795 | 0.676 | 0.717 | -0.0781 | mlp_hc |

## Theo bo du lieu (TB vong va sach/10/5/0 dB)

| mo hinh | bo | v6 | P3 | gop |
|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.575 | 0.618 | 0.630 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | mfpt | 0.910 | 0.863 | 0.913 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | pu | 0.676 | 0.720 | 0.746 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.785 | 0.748 | 0.828 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.522 | 0.618 | 0.627 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | mfpt | 0.879 | 0.863 | 0.968 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | pu | 0.684 | 0.720 | 0.740 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.836 | 0.748 | 0.844 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | cwru | 0.511 | 0.618 | 0.631 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | mfpt | 0.923 | 0.863 | 0.986 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | pu | 0.675 | 0.720 | 0.750 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | ottawa | 0.794 | 0.748 | 0.823 |

## Theo muc SNR (TB 5 vong, deu bo)

| mo hinh | SNR | v6 | P3 | gop |
|---|---|---|---|---|
| resnet18_cbam1_pre1_bal0_hyb1_v6 | clean | 0.716 | 0.731 | 0.762 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 10 | 0.732 | 0.732 | 0.766 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.728 | 0.728 | 0.778 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.698 | 0.728 | 0.770 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | -5 | 0.626 | 0.610 | 0.660 |
| resnet18_cbam1_pre1_bal0_hyb1_v6 | -10 | 0.535 | 0.466 | 0.546 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | clean | 0.720 | 0.731 | 0.780 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 10 | 0.732 | 0.732 | 0.791 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.719 | 0.728 | 0.785 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.676 | 0.728 | 0.773 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | -5 | 0.632 | 0.610 | 0.691 |
| efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | -10 | 0.519 | 0.466 | 0.538 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | clean | 0.732 | 0.731 | 0.793 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 10 | 0.720 | 0.732 | 0.799 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 5 | 0.710 | 0.728 | 0.781 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | 0 | 0.668 | 0.728 | 0.760 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | -5 | 0.612 | 0.610 | 0.658 |
| convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | -10 | 0.512 | 0.466 | 0.552 |

## Chon bien the tren VAL (chot truoc khi xem test)

| vong | chon | lr_hc | lr_tho | mlp_hc | mlp_tho |
|---|---|---|---|---|---|
| 0 | lr_hc | 0.731 | 0.639 | 0.722 | 0.628 |
| 1 | lr_hc | 0.691 | 0.603 | 0.674 | 0.638 |
| 2 | mlp_hc | 0.670 | 0.644 | 0.762 | 0.690 |
| 3 | mlp_hc | 0.758 | 0.637 | 0.781 | 0.687 |
| 4 | mlp_hc | 0.736 | 0.706 | 0.756 | 0.720 |

Hieu chinh nen khoe (nguon theo vong):
- vong 0: {'cwru': 'rieng (17 ban ghi, 1 vong bi)', 'mfpt': 'rieng (9 ban ghi, 1 vong bi)', 'ottawa': 'rieng (80 ban ghi, 16 vong bi)', 'pu': 'rieng (200 ban ghi, 5 vong bi)'}
- vong 1: {'cwru': 'rieng (17 ban ghi, 1 vong bi)', 'mfpt': 'GOP (bo nay chi co 0 ban ghi normal sach trong train+val)', 'ottawa': 'rieng (80 ban ghi, 16 vong bi)', 'pu': 'rieng (200 ban ghi, 5 vong bi)'}
- vong 2: {'cwru': 'GOP (bo nay chi co 0 ban ghi normal sach trong train+val)', 'mfpt': 'rieng (9 ban ghi, 1 vong bi)', 'ottawa': 'rieng (80 ban ghi, 16 vong bi)', 'pu': 'rieng (200 ban ghi, 5 vong bi)'}
- vong 3: {'cwru': 'rieng (17 ban ghi, 1 vong bi)', 'mfpt': 'rieng (9 ban ghi, 1 vong bi)', 'ottawa': 'rieng (80 ban ghi, 16 vong bi)', 'pu': 'rieng (160 ban ghi, 4 vong bi)'}
- vong 4: {'cwru': 'rieng (17 ban ghi, 1 vong bi)', 'mfpt': 'rieng (9 ban ghi, 1 vong bi)', 'ottawa': 'rieng (80 ban ghi, 16 vong bi)', 'pu': 'rieng (200 ban ghi, 5 vong bi)'}

Ghi chu: ban ghi train dung cua so SAU GOT PU (pu_cap_mask) de vua CPU (v6 balance off dung toan bo cua so train); trong so moi bo du lieu bang nhau nen anh huong nho. Test KHONG got.
