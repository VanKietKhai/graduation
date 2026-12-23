# So lieu bo sung cho bao ve (trich_so_bao_ve.py, 2026-12-22 11:15)

Thu muc ket qua: `C:\FPT\AIP491\Bearing_Fault_Diagnosis_Project\code\result`. Script chi doc; khong doi file nao trong cac thu muc run.

## A. File khoa

- `result\selection_v8.json` SHA256 `7ac01020d94d8aaed11897150780472cdc1ea2d1b0fc559a4c2897933c55c1c1`
```json
{
  "adopt_v8": true,
  "test_protocol": "p2_noise15",
  "noise_split_sha256": [
    "a1a4cf3346ae678c72a1a8adefafc72f11fdec4a497d050d55935b1a6075dd83"
  ],
  "bien_the": "",
  "mean_base_p2": 0.5565948978123142,
  "mean_v8_p2": 0.593284524460019,
  "threshold": 0.5665948978123142,
  "ban_ghi_base_p2": 0.7052557065695603,
  "ban_ghi_v8_p2": 0.7197376325402977,
  "ban_ghi_san": 0.7002557065695603,
  "base_lock": "selection_v6.json",
  "base_groups": [
    "resnet18_cbam1_pre1_bal0_hyb1_v6",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v6"
  ],
  "final_groups": [
    "resnet18_cbam1_pre1_bal0_hyb1_v8",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v8"
  ],
  "final_group": "resnet18_cbam1_pre1_bal0_hyb1_v8",
  "final_backbone": "resnet18",
  "rule": "ke hoach v8 (ghi truoc 2026-12-14)",
  "tol": 0.01,
  "trail": [
    "Chi so 1 p2: A0 0.5566, v8 0.5933, nguong 0.5666; ban ghi deu bo: A0 0.7053, v8 0.7197, san 0.7003 -> NHAN v8 cho ca 3 model",
    "chi so chinh: dung dau resnet18 0.6034; trong nguong 0.01: ['resnet18']"
  ],
  "candidates": [
    {
      "group": "resnet18_cbam1_pre1_bal0_hyb1_v6",
      "backbone": "resnet18",
      "rounds": [
        0,
        1,
        2,
        3,
        4
      ],
      "params": 11227146,
      "main": 0.5622564245777572,
      "main_std": 0.10395798734030555,
      "per_round": [
        0.5929060245923343,
        0.6656083153535279,
        0.38689563321579773,
        0.5837540603246126,
        0.5821180894025131
      ],
      "low": 0.502412567445356,
      "ball": 0.5671907561279825,
      "oof_main": 0.5832183556016598,
      "oof_low": 0.5222753756192788,
      "oof_recall_mean_snr": [
        0.555988737275287,
        0.6728428436754839,
        0.5716088670027023,
        0.5690695633091946
      ],
      "oof_per_snr": {
        "clean": 0.6548999603017023,
        "10": 0.6446828591711088,
        "5": 0.6329011872793121,
        "0": 0.5992177438949501,
        "-5": 0.5227322030568959,
        "-10": 0.4448761799059904
      },
      "inner_to_outer": 0.28416296950128916,
      "ball_recall_m10": 0.3120473996050033,
      "best_pt_sha256": {
        "0": "f0c10f2f9e5e635f80ec6319efaed042e1f3493eddb4e470a05845b08b62335c",
        "1": "e201856231cbf3bd4fdb19bcc88734d0a9900faeb53f1aecc4b6c929acbe8390",
        "2": "bad7410acf2685a82c82b279b2b3e2ac6f77b28606c0239633fd5949059f4834",
        "3": "5c0a639d63525e44cc75aa78958aed93a682c655f2fea2ed1024ab8567d90433",
        "4": "7d42872a4c68282a659e0522b0be4bd010d84eb0b2eab054af99f355bf964470"
      },
      "run_dirs": {
        "0": "result\\resnet18_cbam1_pre1_bal0_hyb1_v6_r0",
        "1": "result\\resnet18_cbam1_pre1_bal0_hyb1_v6_r1",
        "2": "result\\resnet18_cbam1_pre1_bal0_hyb1_v6_r2",
        "3": "result\\resnet18_cbam1_pre1_bal0_hyb1_v6_r3",
        "4": "result\\resnet18_cbam1_pre1_bal0_hyb1_v6_r4"
      },
      "ban_ghi": 0.7193030874940126,
      "phu": {
        "sup_normal_-5": 0.13706106586533867,
        "sup_normal_-10": 0.22860146320226807,
        "khoang_ho_p2v_tru_p2": 0.002023768980146545,
        "epoch_tot_nhat": [
          6,
          0,
          16,
          11,
          4
        ],
        "train_acc_tai_epoch_tot": 0.819851762820513
      }
    },
    {
      "group": "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6",
      "backbone": "efficientnet_b0",
      "rounds": [
        0,
        1,
        2,
        3,
        4
      ],
      "params": 4237894,
      "main": 0.5509672394606524,
      "main_std": 0.11315079533217887,
      "per_round": [
        0.567111083730863,
        0.7090069941110992,
        0.39026926754311003,
        0.5497222861419058,
        0.5387265657762842
      ],
      "low": 0.4736849981059037,
      "ball": 0.499132813508008,
      "oof_main": 0.5681421546474198,
      "oof_low": 0.48910690356107417,
      "oof_recall_mean_snr": [
        0.5966401342863331,
        0.6252738035823213,
        0.5780121251538872,
        0.4833772218564845
      ],
      "oof_per_snr": {
        "clean": 0.6614150291832428,
        "10": 0.649362287402162,
        "5": 0.6307549006158909,
        "0": 0.5670413080893579,
        "-5": 0.4896119480449082,
        "-10": 0.41066745454895637
      },
      "inner_to_outer": 0.24674610733006588,
      "ball_recall_m10": 0.2129690585911784,
      "best_pt_sha256": {
        "0": "4855c3f997c960f763ee6165527680f4f818ccf4d111ad589e22879134a1b078",
        "1": "3ede13d9e253c7adf2c17a18eba6aaffb913449e42e4cf18f288a1af80e1f0d1",
        "2": "b908ee7ce3e6e6958b4b08ab9cd4ebf7c5bfa8fcbf17ec803ecc1f02d460d1df",
        "3": "bd6b75705d3e91f871224bba98795fbce49f5b23dfefe2efbde79517fe03bc29",
        "4": "0c6f04e5ed87d56317a8606cedd4c67e499b8c40cdc1ad43922ed29691f4ba1b"
      },
      "run_dirs": {
        "0": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r0",
        "1": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r1",
        "2": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r2",
        "3": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r3",
        "4": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r4"
      },
      "ban_ghi": 0.7043667564259128,
      "phu": {
        "sup_normal_-5": 0.21078394937192732,
        "sup_normal_-10": 0.3338925640018264,
        "khoang_ho_p2v_tru_p2": 0.010072159882123944,
        "epoch_tot_nhat": [
          6,
          4,
          21,
          14,
          5
        ],
        "train_acc_tai_epoch_tot": 0.8475761217948717
      }
    },
    {
      "group": "convnext_tiny_cbam1_pre1_bal0_hyb1_v6",
      "backbone": "convnext_tiny",
      "rounds": [
        0,
        1,
        2,
        3,
        4
      ],
      "params": 27922986,
      "main": 0.5565610293985329,
      "main_std": 0.10180255611746802,
      "per_round": [
        0.6076094699602448,
        0.6617664470995669,
        0.39052471497712493,
        0.5523689596220047,
        0.5
... (cat bot)
```
- `result\bien_the_v8.json` SHA256 `335acf0e25d3552547d6ffb44ea69007d7a2b1a1cf09ecad64740cc684af5c23`
```json
{
  "bien_the": "",
  "group_resnet18": "resnet18_cbam1_pre1_bal0_hyb1_v8",
  "ten": "A2: 50% nhieu that + 50% nhieu mau v8",
  "diem": {
    "": {
      "group": "resnet18_cbam1_pre1_bal0_hyb1_v8",
      "ten": "A2: 50% nhieu that + 50% nhieu mau v8",
      "diem_val": 0.5562515901258209,
      "tung_vong": {
        "0": {
          "epoch": 18,
          "val_f1_ema": 0.6252355257051432,
          "train_acc": 0.8963842147435898
        },
        "1": {
          "epoch": 3,
          "val_f1_ema": 0.3661784209144436,
          "train_acc": 0.8415464743589743
        },
        "2": {
          "epoch": 14,
          "val_f1_ema": 0.6477871827707764,
          "train_acc": 0.916366185897436
        },
        "3": {
          "epoch": 5,
          "val_f1_ema": 0.5246107748103573,
          "train_acc": 0.8664362980769231
        },
        "4": {
          "epoch": 6,
          "val_f1_ema": 0.617446046428384,
          "train_acc": 0.8699919871794872
        }
      }
    },
    "_env0": {
      "group": "resnet18_cbam1_pre1_bal0_hyb1_v8_env0",
      "ten": "A1: chi nhieu mau v8",
      "diem_val": 0.5419833955938687,
      "tung_vong": {
        "0": {
          "epoch": 5,
          "val_f1_ema": 0.6040044012546751,
          "train_acc": 0.8417467948717948
        },
        "1": {
          "epoch": 0,
          "val_f1_ema": 0.3455679047461982,
          "train_acc": 0.58984375
        },
        "2": {
          "epoch": 20,
          "val_f1_ema": 0.6411159369398627,
          "train_acc": 0.919571314102564
        },
        "3": {
          "epoch": 11,
          "val_f1_ema": 0.529059882387425,
          "train_acc": 0.8879206730769231
        },
        "4": {
          "epoch": 5,
          "val_f1_ema": 0.5901688526411824,
          "train_acc": 0.8551181891025641
        }
      }
    },
    "_env100": {
      "group": "resnet18_cbam1_pre1_bal0_hyb1_v8_env100",
      "ten": "A3: chi nhieu that",
      "diem_val": 0.5438308074732017,
      "tung_vong": {
        "0": {
          "epoch": 16,
          "val_f1_ema": 0.6233007513139954,
          "train_acc": 0.9069511217948718
        },
        "1": {
          "epoch": 1,
          "val_f1_ema": 0.3618590671910489,
          "train_acc": 0.7935697115384616
        },
        "2": {
          "epoch": 13,
          "val_f1_ema": 0.6333475103756215,
          "train_acc": 0.9287359775641024
        },
        "3": {
          "epoch": 4,
          "val_f1_ema": 0.5035333296796365,
          "train_acc": 0.869140625
        },
        "4": {
          "epoch": 11,
          "val_f1_ema": 0.5971133788057058,
          "train_acc": 0.905448717948718
        }
      }
    }
  },
  "quy_tac": "max macro-F1 val EMA tai epoch chon (TB 5 vong); chenh < 0.005 = hoa, uu tien A2 > A1 > A3",
  "created": "2026-12-16 22:51:46",
  "code_sha256": "eba81b33160d7138388918c2a5e934c7f26c75bca8aed54b00bbc908e686b1f0"
}
```
- `result\p3_pilot\P3_KHOA.json` SHA256 `02170e649ee501cf91dd8e5bf96dc2c41ccb7bdb3213fa6995eaff26210d87ef`
```json
{
 "thoi_diem": "2026-12-14 17:47:32",
 "params_sha": "566bc04f8a69c864d66d298fa73bc79219ddc1e828daf87eaf025d40e09be6c6",
 "sha256": {
  "p3/pre_registration_p3.json": "a7877a325925e6559098e6c77ea15d3f372b5807095a91967183d903a2a9dc52",
  "p3/p3_vong.json": "fab81175eb133d1023fe9494609422fe7f6f35998e4ec41d8b59d73a39f2b507",
  "p3/p3_ket_qua.csv": "f8a498ed9b4ac0f7ab5463a329f69541ae9cf932a55fa449b68f87689c97798d",
  "p3/p3_ket_qua.md": "9375b8adcd9422aca205b603df254edfb389734c7911a51b113ae86f2c5fb935",
  "p3/p3_ban_ghi_test.csv.gz": "1ebf0896b53b6ff8006af7d14de1ab52aef7247397c84dab5b95be996babeae6",
  "v6/resnet18_cbam1_pre1_bal0_hyb1_v6_r0/preds_test.csv.gz": "97df7597776d51335e16b15d150bb4a10cc80090f7567f34110dda15df234376",
  "v6/resnet18_cbam1_pre1_bal0_hyb1_v6_r1/preds_test.csv.gz": "ecf8ca13babee7974b490f5a5c7d560dabf3a7f1b4cfd65832aa7728f6a227bf",
  "v6/resnet18_cbam1_pre1_bal0_hyb1_v6_r2/preds_test.csv.gz": "595e417f92a12cb8fcbe3b1f1e340a2acbff639a22888c1f7592491370622380",
  "v6/resnet18_cbam1_pre1_bal0_hyb1_v6_r3/preds_test.csv.gz": "ea3110e50779fbe76c6fe847feddbf7149032b417d462adca6d41d821b4c64b8",
  "v6/resnet18_cbam1_pre1_bal0_hyb1_v6_r4/preds_test.csv.gz": "966c0608176b3a878c557471635a270e15ab501003a14abde891a6753d956c8c",
  "v6/efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r0/preds_test.csv.gz": "c07ed4af631d93c7ad5257e891d120cacb8c114cdc05074330d9ad65ca46b66e",
  "v6/efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r1/preds_test.csv.gz": "bb297344f830780e495f52ad0d5916ec07e787639ea464412f8e96f918e552e4",
  "v6/efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r2/preds_test.csv.gz": "820b6b40a33bee47e727b0d45e556658bb4eb69abe2dd374dfe4319a61ca7276",
  "v6/efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r3/preds_test.csv.gz": "c7bf8f0f29050b384c0fee729b713ce23e5f370ec648f9894bc92a29999e3d5b",
  "v6/efficientnet_b0_cbam1_pre1_bal0_hyb1_v6_r4/preds_test.csv.gz": "443fabb05f3c4ca1d8a985e0f6f9830114f36e94d330f85282c5e60fc68f5a04",
  "v6/convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r0/preds_test.csv.gz": "ba04bdaeeaabed72350afd255813f723a6bdb573a70e2843b4be38d74ea9fa59",
  "v6/convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r1/preds_test.csv.gz": "4efacab3283c2971ac0d69f0ccb68ca9f32020e5a07f04fa5f841cc4efa4b241",
  "v6/convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r2/preds_test.csv.gz": "59d7e7e83cf81794dee21b2034d87bfddd3e1955d876d2f0169e15cfd4b46a80",
  "v6/convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r3/preds_test.csv.gz": "e5f13086c34b94279584f5af679810905f736f8a600a0550b7de23077ba177a3",
  "v6/convnext_tiny_cbam1_pre1_bal0_hyb1_v6_r4/preds_test.csv.gz": "d7e45bddd372c31a1ba86dee8f0434628daa701114d9e8d902f6d00cd38e4b6d",
  "code/p3_dac_trung.py": "631c013a165ee13540b411236186c8dc81eb19fff8b4eb56ce21a8bdc5039aba",
  "code/p3_pilot.py": "914318251d086c04932404166e24fcf39dc10c8dab8372382a7027fcab7a0380"
 },
 "ghi_chu": "Ket qua pilot P3 (ket luan theo quy tac chot truoc). Khong sua cac file nay; doi bat cu gi = pilot moi, --out moi."
}
```
- `result\HUST_DA_CHAM.lock` SHA256 `7d9dcef9eee0b543b43664221f63bda04035f12871c77e1d133d280887f239c5`
```json
{
  "started": "2026-12-18 01:09:47",
  "groups": [
    "resnet18_cbam1_pre1_bal0_hyb1_v8",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v8",
    "resnet18_cbam1_pre1_bal0_hyb1_v6",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v6",
    "resnet18_cbam1_pre1_bal0_hyb1_v9_full"
  ],
  "test_noise": "noise15",
  "noise_split_sha256": "a1a4cf3346ae678c72a1a8adefafc72f11fdec4a497d050d55935b1a6075dd83",
  "done": "2026-12-18 01:33:35",
  "macro_f1_mean_snr": {
    "resnet18_cbam1_pre1_bal0_hyb1_v8": 0.40087528368752884,
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8": 0.3509990562477288,
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v8": 0.3769128298649708,
    "resnet18_cbam1_pre1_bal0_hyb1_v6": 0.39068055055659795,
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6": 0.3353933177160375,
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v6": 0.38601105686353715,
    "resnet18_cbam1_pre1_bal0_hyb1_v9_full": 0.4074977901492165
  }
}
```
- `result\p3_hust\P3_HUST_DA_CHAM.lock` SHA256 `5afe05d3960ad61cd1de068dd6aa7d9f972ca6074386f0c46d75bf5be961e87a`
```json
{
 "started": "2026-12-18 01:39:24",
 "done": "2026-12-18 01:39:26",
 "nhom": [
  "resnet18_cbam1_pre1_bal0_hyb1_v8",
  "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
  "convnext_tiny_cbam1_pre1_bal0_hyb1_v8",
  "resnet18_cbam1_pre1_bal0_hyb1_v6",
  "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6",
  "convnext_tiny_cbam1_pre1_bal0_hyb1_v6",
  "resnet18_cbam1_pre1_bal0_hyb1_v9_full"
 ],
 "thieu": [],
 "ket_qua_sha256": "6e0e4e21cffd805c8c56c183415e58b4d2f755f6982f4f592ebd95b6ff4c9bb7"
}
```
- `result\selection_v9.json` SHA256 `d71b08ff4bd93f07db403adda7f52cfa4c8bbcce86a749cad072ce1701be2e77`
```json
{
  "adopt_v9b": false,
  "dung_som": true,
  "test_protocol": "p2_noise15",
  "noise_split_sha256": [
    "a1a4cf3346ae678c72a1a8adefafc72f11fdec4a497d050d55935b1a6075dd83"
  ],
  "bien_the": "full",
  "mean_v8_p2": 0.593284524460019,
  "threshold": 0.603284524460019,
  "can_co_model_con_lai": 0.6248833277212388,
  "v8_model_con_lai": 0.588212846027836,
  "bien_dung_som": 0.02,
  "nhom_chua_chay": [
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v9_full",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v9_full"
  ],
  "base_groups": [
    "resnet18_cbam1_pre1_bal0_hyb1_v8",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v8"
  ],
  "final_groups": [
    "resnet18_cbam1_pre1_bal0_hyb1_v8",
    "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
    "convnext_tiny_cbam1_pre1_bal0_hyb1_v8"
  ],
  "final_group": "resnet18_cbam1_pre1_bal0_hyb1_v8",
  "final_backbone": "resnet18",
  "rule": "ke hoach v9 (ghi truoc 2026-12-17) + dung som (ke hoach HUST 2026-12-17)",
  "tol": 0.01,
  "trail": [
    "DUNG SOM v9b (ke hoach HUST 2026-12-17): ResNet18 v9b Chi so 1 p2 0.5601 (v8 0.6034), ban ghi deu bo 0.7112 (v8 0.7415)",
    "Moc nhan = TB v8 0.5933 + 0.01 = 0.6033 -> 2 model con lai phai dat TB >= 0.6249, trong khi v8 cua chung TB 0.5882 (can hon >= 0.02) -> khong the dat, KHONG chay K18",
    "GIU v8 cho ca 3 model (ket qua am, van bao cao). Dung sau khi da xem test ResNet18 v9b (ghi ro trong bao cao)."
  ],
  "candidates": [
    {
      "group": "resnet18_cbam1_pre1_bal0_hyb1_v8",
      "backbone": "resnet18",
      "rounds": [
        0,
        1,
        2,
        3,
        4
      ],
      "params": 11227146,
      "main": 0.6034278813243852,
      "main_std": 0.1318713101522052,
      "per_round": [
        0.6273451174612454,
        0.764305146685906,
        0.3966710436595014,
        0.6220601618849356,
        0.6067579369303375
      ],
      "low": 0.565138037538641,
      "ball": 0.6993963956467175,
      "oof_main": 0.6222029999802778,
      "oof_low": 0.582057134472973,
      "oof_recall_mean_snr": [
        0.5649231102447477,
        0.7298667720290579,
        0.5698125479082947,
        0.6880074610489357
      ],
      "oof_per_snr": {
        "clean": 0.6743948596783662,
        "10": 0.6642695995975572,
        "5": 0.6483821371868248,
        "0": 0.6289186592017656,
        "-5": 0.5828009095899654,
        "-10": 0.534451834627188
      },
      "inner_to_outer": 0.31293117465331816,
      "ball_recall_m10": 0.46774193548387094,
      "best_pt_sha256": {
        "0": "1ec29b7664f829b1120b43a46b37cf1b919deb70d3b5517df1975a3105417341",
        "1": "a989e1f2bd0c69b76929cf867beb9c9babbe19ee999da4687ad21cb9c5b84d9d",
        "2": "f2992b06c17eeed42c87f2ab7bbea8372ccc81b95e7586b337b3c7d3abbc5950",
        "3": "738c9e7ff5a1266fc73cfc6d08db76c1b0680692329145b1c1c3ac8c60dadf1c",
        "4": "cab9fc2d1f11da40f41053dbeedc1976af97cd5ae0ccf43a6b8329378f5fb2eb"
      },
      "run_dirs": {
        "0": "result\\resnet18_cbam1_pre1_bal0_hyb1_v8_r0",
        "1": "result\\resnet18_cbam1_pre1_bal0_hyb1_v8_r1",
        "2": "result\\resnet18_cbam1_pre1_bal0_hyb1_v8_r2",
        "3": "result\\resnet18_cbam1_pre1_bal0_hyb1_v8_r3",
        "4": "result\\resnet18_cbam1_pre1_bal0_hyb1_v8_r4"
      },
      "ban_ghi": 0.7414910172736537,
      "phu": {
        "sup_normal_-5": 0.0830882274865413,
        "sup_normal_-10": 0.10291260074115761,
        "khoang_ho_p2v_tru_p2": -0.0026766700939619193,
        "epoch_tot_nhat": [
          18,
          3,
          14,
          5,
          6
        ],
        "train_acc_tai_epoch_tot": 0.8781450320512821
      }
    },
    {
      "group": "efficientnet_b0_cbam1_pre1_bal0_hyb1_v8",
      "backbone": "efficientnet_b0",
      "rounds": [
        0,
        1,
        2,
        3,
        4
      ],
      "params": 4237894,
      "main": 0.5841085778135807,
      "main_std": 0.12381601001848266,
      "per_round": [
        0.6187661139392395,
        0.7338345742507361,
        0.3913454021376996,
        0.6042647299157625,
        0.572332068824466
      ],
      "low": 0.536411515734816,
      "ball": 0.6475867880961073,
      "oof_main": 0.6050875334102963,
      "oof_low": 0.5548655573368863,
      "oof_recall_mean_snr": [
        0.5472168074507255,
        0.7131578217711971,
        0.5580358179833221,
        0.6335308316875138
      ],
      "oof_per_snr": {
        "clean": 0.6713193215320085,
        "10": 0.6534916139872436,
        "5": 0.6411175929318667,
        "0": 0.6159309252442967,
        "-5": 0.5501718782845988,
        "-10": 0.49849386848176336
      },
      "inner_to_outer": 0.32697653171045193,
      "ball_recall_m10": 0.3815009874917709,
      "best_pt_sha256": {
        "0": "88bf56afedfee56b1c3c9a82771bbd5b90f45588c523ed82348156679105340d",
        "1": "d50e2b699f8f5bac7ca847ddad00372f0fb1d7a65186ddcabf9cb0b281f1cc1d",
        "2": "8febf0de388cda25d1125aa6fafcc12ef6a09d8d96bae67769392d04111a898b",
        "3": "e7099389eec2caef6498f08b6d45b3f99763837f53e4cf5aa0aaf3368834f167",
        "4": "71a1864fa220b1dc3492e054d5afb80fa2c0e3b089897cec7d577cfeccfbd68b"
      },
      "run_dirs": {
        "0": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r0",
        "1": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r1",
        "2": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r2",
        "3": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r3",
        "4": "result\\efficientnet_b0_cbam1_pre1_bal0_hyb1_v8_r4"
      },
      "ban_ghi": 0.7262017985928477,
      "phu": {
        "sup_normal_-5": 0.08748420527304969,
        "sup_normal_-10": 0.12228038693099165,
        "khoang_ho_p2v_tru_p2": -0.009110230985507584,
        "epoch_tot_nhat": [
          6,
          3,
          14,
          9,
          8
        ],
        "train_acc_tai_epoch_tot": 0.8430488782051281
      }
    },
    {
      "group": "convnext_tiny_cbam1_pre1_bal0_hyb1_v8",
      "backbone": "convnext_tiny",
      "
... (cat bot)
```
- `noise_v8\noise_split.json` SHA256 `7a9ccf637a63b942471d8c3fcd6138dfb6d89a0bb1be96b20c0990b244dd94ad`
  - so file: train 94, val 17, test 15, loai 4

## B. Lan chay v8: chia du lieu, tham so, thoi gian

| nhom | vong | tham_so | gpu | torch | seed | train_cua_so | val_cua_so | test_cua_so | val_day_du | so_epoch | t_train_s_tb | t_val_s_tb | tong_gio | epoch_chon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 0 | 11227146 | Tesla T4 | 2.11.0+cu130 | 2026 | 70023 | 8077 | 24415 | 24363 | 24 | 44.352 | 50.801 | 0.634 | 18 |
| resnet18 | 1 | 11227146 | Tesla T4 | 2.11.0+cu130 | 2026 | 73355 | 7512 | 24363 | 21083 | 9 | 43.493 | 47.227 | 0.227 | 3 |
| resnet18 | 2 | 11227146 | Tesla T4 | 2.11.0+cu130 | 2026 | 73243 | 8219 | 21083 | 24475 | 20 | 43.351 | 51.703 | 0.528 | 14 |
| resnet18 | 3 | 11227146 | Tesla T4 | 2.11.0+cu130 | 2026 | 69861 | 8234 | 24475 | 24465 | 11 | 43.932 | 51.758 | 0.292 | 5 |
| resnet18 | 4 | 11227146 | Tesla T4 | 2.11.0+cu130 | 2026 | 69921 | 8196 | 24465 | 24415 | 12 | 43.577 | 51.448 | 0.317 | 6 |
| efficientnet_b0 | 0 | 4237894 | Tesla T4 | 2.11.0+cu130 | 2026 | 70023 | 8077 | 24415 | 24363 | 12 | 69.221 | 61.144 | 0.435 | 6 |
| efficientnet_b0 | 1 | 4237894 | Tesla T4 | 2.11.0+cu130 | 2026 | 73355 | 7512 | 24363 | 21083 | 9 | 67.047 | 56.599 | 0.309 | 3 |
| efficientnet_b0 | 2 | 4237894 | Tesla T4 | 2.11.0+cu130 | 2026 | 73243 | 8219 | 21083 | 24475 | 20 | 66.661 | 62.064 | 0.715 | 14 |
| efficientnet_b0 | 3 | 4237894 | Tesla T4 | 2.11.0+cu130 | 2026 | 69861 | 8234 | 24475 | 24465 | 15 | 66.865 | 62.337 | 0.538 | 9 |
| efficientnet_b0 | 4 | 4237894 | Tesla T4 | 2.11.0+cu130 | 2026 | 69921 | 8196 | 24465 | 24415 | 14 | 66.681 | 61.914 | 0.500 | 8 |
| convnext_tiny | 0 | 27922986 | Tesla T4 | 2.11.0+cu130 | 2026 | 70023 | 8077 | 24415 | 24363 | 15 | 109.586 | 103.566 | 0.888 | 9 |
| convnext_tiny | 1 | 27922986 | Tesla T4 | 2.11.0+cu130 | 2026 | 73355 | 7512 | 24363 | 21083 | 8 | 109.652 | 96.694 | 0.459 | 0 |
| convnext_tiny | 2 | 27922986 | Tesla T4 | 2.11.0+cu130 | 2026 | 73243 | 8219 | 21083 | 24475 | 18 | 108.752 | 105.494 | 1.071 | 12 |
| convnext_tiny | 3 | 27922986 | Tesla T4 | 2.11.0+cu130 | 2026 | 69861 | 8234 | 24475 | 24465 | 9 | 109.478 | 106.231 | 0.539 | 3 |
| convnext_tiny | 4 | 27922986 | Tesla T4 | 2.11.0+cu130 | 2026 | 69921 | 8196 | 24465 | 24415 | 12 | 109.121 | 105.221 | 0.714 | 6 |

So cua so / so vong bi theo lop (ResNet18; 3 mo hinh cung cach chia):

| vong | tap | normal | outer | inner | ball |
|---|---|---|---|---|---|
| 0 | test | 4082 (5) | 8550 (6) | 11082 (4) | 701 (2) |
| 0 | train | 16256 (17) | 28086 (15) | 24043 (13) | 1638 (5) |
| 0 | val | 1573 (6) | 3296 (5) | 2509 (4) | 699 (2) |
| 1 | test | 4286 (6) | 11452 (5) | 7926 (4) | 699 (2) |
| 1 | train | 15853 (16) | 28224 (16) | 27171 (13) | 2107 (6) |
| 1 | val | 1773 (6) | 2991 (5) | 2516 (4) | 232 (1) |
| 2 | test | 4485 (6) | 8412 (5) | 7954 (4) | 232 (1) |
| 2 | train | 12441 (16) | 31522 (16) | 27177 (13) | 2103 (6) |
| 2 | val | 2271 (6) | 2740 (5) | 2505 (4) | 703 (2) |
| 3 | test | 7698 (6) | 8154 (5) | 7920 (4) | 703 (2) |
| 3 | train | 12853 (17) | 28414 (16) | 26962 (12) | 1632 (5) |
| 3 | val | 1367 (5) | 3410 (5) | 2754 (5) | 703 (2) |
| 4 | test | 4073 (5) | 11520 (5) | 8169 (5) | 703 (2) |
| 4 | train | 16469 (18) | 28018 (15) | 23800 (12) | 1634 (5) |
| 4 | val | 1368 (5) | 3185 (6) | 2942 (4) | 701 (2) |


## C-D. CNN v8: per-class, weighted-F1, ma tran nham (cua so va ban ghi)

### resnet18 - cua_so - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 83464 | 32201 | 30582 | 1497 |
| outer | 14349 | 210587 | 57487 | 6105 |
| inner | 27333 | 80832 | 147186 | 2955 |
| ball | 2555 | 1579 | 1553 | 12541 |

### resnet18 - ban_ghi - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 4121 | 1175 | 1166 | 54 |
| outer | 386 | 9909 | 2133 | 286 |
| inner | 1183 | 3144 | 6934 | 121 |
| ball | 104 | 10 | 21 | 645 |

### efficientnet_b0 - cua_so - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 80848 | 37612 | 27552 | 1732 |
| outer | 18304 | 205766 | 59801 | 4657 |
| inner | 26951 | 84460 | 144144 | 2751 |
| ball | 3324 | 2112 | 1244 | 11548 |

### efficientnet_b0 - ban_ghi - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 4036 | 1342 | 1081 | 57 |
| outer | 394 | 9720 | 2384 | 216 |
| inner | 1075 | 3248 | 6955 | 104 |
| ball | 128 | 32 | 13 | 607 |

### convnext_tiny - cua_so - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 81179 | 32423 | 32316 | 1826 |
| outer | 13905 | 204230 | 64107 | 6286 |
| inner | 26229 | 74585 | 155143 | 2349 |
| ball | 3161 | 1933 | 1892 | 11242 |

### convnext_tiny - ban_ghi - ma tran nham (gop 5 vong, 6 SNR)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 3967 | 1309 | 1177 | 63 |
| outer | 359 | 9107 | 2950 | 298 |
| inner | 1134 | 2880 | 7278 | 90 |
| ball | 90 | 26 | 70 | 594 |

### Tong hop per-class (gop 5 vong; macro-F1 o day la gop chung, KHAC Chi so 1 = TB tung SNR roi TB 5 vong)

| nhom | muc | snr | accuracy | macro_f1 | weighted_f1 | n | P_normal | P_outer | P_inner | P_ball | R_normal | R_outer | R_inner | R_ball | F1_normal | F1_outer | F1_inner | F1_ball |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 | cua_so | 6 SNR | 0.637 | 0.623 | 0.634 | 712806 | 0.654 | 0.648 | 0.622 | 0.543 | 0.565 | 0.730 | 0.570 | 0.688 | 0.606 | 0.686 | 0.595 | 0.607 |
| resnet18 | cua_so | sach..0 dB | 0.667 | 0.654 | 0.665 | 475204 | 0.686 | 0.680 | 0.653 | 0.544 | 0.594 | 0.761 | 0.598 | 0.769 | 0.637 | 0.718 | 0.624 | 0.637 |
| resnet18 | ban_ghi | 6 SNR | 0.688 | 0.682 | 0.686 | 31392 | 0.711 | 0.696 | 0.676 | 0.583 | 0.632 | 0.779 | 0.609 | 0.827 | 0.670 | 0.735 | 0.641 | 0.684 |
| resnet18 | ban_ghi | sach..0 dB | 0.703 | 0.694 | 0.701 | 20928 | 0.729 | 0.710 | 0.694 | 0.576 | 0.633 | 0.793 | 0.631 | 0.860 | 0.678 | 0.749 | 0.661 | 0.690 |
| efficientnet_b0 | cua_so | 6 SNR | 0.621 | 0.607 | 0.618 | 712806 | 0.625 | 0.624 | 0.619 | 0.558 | 0.547 | 0.713 | 0.558 | 0.634 | 0.583 | 0.665 | 0.587 | 0.593 |
| efficientnet_b0 | cua_so | sach..0 dB | 0.656 | 0.646 | 0.654 | 475204 | 0.665 | 0.660 | 0.654 | 0.568 | 0.581 | 0.750 | 0.588 | 0.736 | 0.620 | 0.702 | 0.619 | 0.641 |
| efficientnet_b0 | ban_ghi | 6 SNR | 0.679 | 0.677 | 0.677 | 31392 | 0.716 | 0.678 | 0.667 | 0.617 | 0.619 | 0.765 | 0.611 | 0.778 | 0.664 | 0.719 | 0.638 | 0.688 |
| efficientnet_b0 | ban_ghi | sach..0 dB | 0.693 | 0.695 | 0.691 | 20928 | 0.714 | 0.697 | 0.684 | 0.617 | 0.632 | 0.770 | 0.629 | 0.873 | 0.671 | 0.731 | 0.655 | 0.723 |
| convnext_tiny | cua_so | 6 SNR | 0.634 | 0.611 | 0.633 | 712806 | 0.652 | 0.652 | 0.612 | 0.518 | 0.549 | 0.708 | 0.601 | 0.617 | 0.596 | 0.679 | 0.606 | 0.563 |
| convnext_tiny | cua_so | sach..0 dB | 0.659 | 0.640 | 0.658 | 475204 | 0.684 | 0.674 | 0.640 | 0.524 | 0.584 | 0.733 | 0.616 | 0.703 | 0.630 | 0.702 | 0.628 | 0.601 |
| convnext_tiny | ban_ghi | 6 SNR | 0.667 | 0.661 | 0.667 | 31392 | 0.715 | 0.684 | 0.634 | 0.568 | 0.609 | 0.716 | 0.639 | 0.762 | 0.658 | 0.700 | 0.637 | 0.651 |
| convnext_tiny | ban_ghi | sach..0 dB | 0.676 | 0.673 | 0.676 | 20928 | 0.733 | 0.687 | 0.647 | 0.557 | 0.632 | 0.725 | 0.637 | 0.823 | 0.678 | 0.705 | 0.642 | 0.665 |

### Theo SNR

| nhom | muc | snr | accuracy | macro_f1 | weighted_f1 | n | R_normal | R_outer | R_inner | R_ball |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 | cua_so | clean | 0.691 | 0.674 | 0.689 | 118801 | 0.622 | 0.783 | 0.621 | 0.796 |
| resnet18 | cua_so | 10 | 0.675 | 0.664 | 0.673 | 118801 | 0.596 | 0.764 | 0.611 | 0.812 |
| resnet18 | cua_so | 5 | 0.663 | 0.648 | 0.660 | 118801 | 0.590 | 0.759 | 0.591 | 0.752 |
| resnet18 | cua_so | 0 | 0.641 | 0.629 | 0.638 | 118801 | 0.567 | 0.737 | 0.570 | 0.715 |
| resnet18 | cua_so | -5 | 0.597 | 0.583 | 0.595 | 118801 | 0.523 | 0.689 | 0.539 | 0.585 |
| resnet18 | cua_so | -10 | 0.553 | 0.534 | 0.550 | 118801 | 0.492 | 0.648 | 0.488 | 0.468 |
| resnet18 | ban_ghi | clean | 0.706 | 0.698 | 0.704 | 5232 | 0.642 | 0.790 | 0.637 | 0.877 |
| resnet18 | ban_ghi | 10 | 0.704 | 0.701 | 0.702 | 5232 | 0.627 | 0.790 | 0.636 | 0.915 |
| resnet18 | ban_ghi | 5 | 0.705 | 0.694 | 0.703 | 5232 | 0.632 | 0.805 | 0.627 | 0.838 |
| resnet18 | ban_ghi | 0 | 0.697 | 0.685 | 0.695 | 5232 | 0.633 | 0.788 | 0.624 | 0.808 |
| resnet18 | ban_ghi | -5 | 0.669 | 0.663 | 0.667 | 5232 | 0.632 | 0.754 | 0.586 | 0.800 |
| resnet18 | ban_ghi | -10 | 0.650 | 0.654 | 0.647 | 5232 | 0.630 | 0.749 | 0.545 | 0.723 |
| efficientnet_b0 | cua_so | clean | 0.683 | 0.671 | 0.681 | 118801 | 0.616 | 0.771 | 0.616 | 0.778 |
| efficientnet_b0 | cua_so | 10 | 0.661 | 0.653 | 0.659 | 118801 | 0.592 | 0.745 | 0.598 | 0.780 |
| efficientnet_b0 | cua_so | 5 | 0.650 | 0.641 | 0.647 | 118801 | 0.583 | 0.744 | 0.577 | 0.730 |
| efficientnet_b0 | cua_so | 0 | 0.630 | 0.616 | 0.627 | 118801 | 0.534 | 0.739 | 0.560 | 0.655 |
| efficientnet_b0 | cua_so | -5 | 0.576 | 0.550 | 0.573 | 118801 | 0.482 | 0.680 | 0.521 | 0.476 |
| efficientnet_b0 | cua_so | -10 | 0.524 | 0.498 | 0.522 | 118801 | 0.476 | 0.600 | 0.475 | 0.382 |
| efficientnet_b0 | ban_ghi | clean | 0.703 | 0.698 | 0.701 | 5232 | 0.640 | 0.787 | 0.635 | 0.854 |
| efficientnet_b0 | ban_ghi | 10 | 0.690 | 0.697 | 0.688 | 5232 | 0.635 | 0.770 | 0.618 | 0.908 |
| efficientnet_b0 | ban_ghi | 5 | 0.688 | 0.699 | 0.687 | 5232 | 0.639 | 0.753 | 0.629 | 0.908 |
| efficientnet_b0 | ban_ghi | 0 | 0.690 | 0.686 | 0.688 | 5232 | 0.614 | 0.769 | 0.635 | 0.823 |
| efficientnet_b0 | ban_ghi | -5 | 0.667 | 0.666 | 0.665 | 5232 | 0.584 | 0.763 | 0.601 | 0.754 |
| efficientnet_b0 | ban_ghi | -10 | 0.637 | 0.603 | 0.634 | 5232 | 0.604 | 0.746 | 0.548 | 0.423 |
| convnext_tiny | cua_so | clean | 0.672 | 0.656 | 0.671 | 118801 | 0.602 | 0.745 | 0.624 | 0.774 |
| convnext_tiny | cua_so | 10 | 0.663 | 0.645 | 0.662 | 118801 | 0.592 | 0.737 | 0.618 | 0.719 |
| convnext_tiny | cua_so | 5 | 0.656 | 0.636 | 0.655 | 118801 | 0.585 | 0.734 | 0.609 | 0.674 |
| convnext_tiny | cua_so | 0 | 0.643 | 0.623 | 0.642 | 118801 | 0.556 | 0.717 | 0.611 | 0.647 |
| convnext_tiny | cua_so | -5 | 0.606 | 0.576 | 0.604 | 118801 | 0.500 | 0.677 | 0.592 | 0.514 |
| convnext_tiny | cua_so | -10 | 0.562 | 0.520 | 0.560 | 118801 | 0.462 | 0.637 | 0.549 | 0.373 |
| convnext_tiny | ban_ghi | clean | 0.688 | 0.682 | 0.688 | 5232 | 0.637 | 0.744 | 0.643 | 0.869 |
| convnext_tiny | ban_ghi | 10 | 0.672 | 0.667 | 0.672 | 5232 | 0.634 | 0.720 | 0.631 | 0.800 |
| convnext_tiny | ban_ghi | 5 | 0.670 | 0.668 | 0.669 | 5232 | 0.631 | 0.718 | 0.627 | 0.823 |
| convnext_tiny | ban_ghi | 0 | 0.675 | 0.673 | 0.675 | 5232 | 0.624 | 0.717 | 0.647 | 0.800 |
| convnext_tiny | ban_ghi | -5 | 0.666 | 0.662 | 0.665 | 5232 | 0.583 | 0.712 | 0.655 | 0.769 |
| convnext_tiny | ban_ghi | -10 | 0.633 | 0.608 | 0.632 | 5232 | 0.543 | 0.687 | 0.633 | 0.508 |


## E. v8 + P3 theo ban ghi

### v8 / P3 / v8+P3 theo SNR (TB 5 vong; _deu = deu bo, _gop = gop chung)

| group | snr | cnn_deu | cnn_gop | p3_deu | p3_gop | gop_deu | gop_gop |
|---|---|---|---|---|---|---|---|
| resnet18 | clean | 0.755 | 0.701 | 0.731 | 0.738 | 0.759 | 0.761 |
| resnet18 | 10 | 0.745 | 0.699 | 0.734 | 0.735 | 0.764 | 0.759 |
| resnet18 | 5 | 0.736 | 0.700 | 0.716 | 0.711 | 0.792 | 0.757 |
| resnet18 | 0 | 0.730 | 0.691 | 0.740 | 0.664 | 0.782 | 0.707 |
| resnet18 | -5 | 0.711 | 0.663 | 0.675 | 0.581 | 0.733 | 0.642 |
| resnet18 | -10 | 0.681 | 0.645 | 0.488 | 0.398 | 0.598 | 0.497 |
| efficientnet_b0 | clean | 0.748 | 0.699 | 0.731 | 0.738 | 0.764 | 0.749 |
| efficientnet_b0 | 10 | 0.732 | 0.686 | 0.734 | 0.735 | 0.756 | 0.749 |
| efficientnet_b0 | 5 | 0.723 | 0.683 | 0.716 | 0.711 | 0.788 | 0.747 |
| efficientnet_b0 | 0 | 0.702 | 0.685 | 0.740 | 0.664 | 0.782 | 0.701 |
| efficientnet_b0 | -5 | 0.661 | 0.663 | 0.675 | 0.581 | 0.731 | 0.644 |
| efficientnet_b0 | -10 | 0.605 | 0.634 | 0.488 | 0.398 | 0.574 | 0.484 |
| convnext_tiny | clean | 0.721 | 0.686 | 0.731 | 0.738 | 0.791 | 0.767 |
| convnext_tiny | 10 | 0.694 | 0.668 | 0.734 | 0.735 | 0.795 | 0.767 |
| convnext_tiny | 5 | 0.678 | 0.666 | 0.716 | 0.711 | 0.786 | 0.754 |
| convnext_tiny | 0 | 0.673 | 0.671 | 0.740 | 0.664 | 0.784 | 0.706 |
| convnext_tiny | -5 | 0.634 | 0.662 | 0.675 | 0.581 | 0.721 | 0.638 |
| convnext_tiny | -10 | 0.591 | 0.630 | 0.488 | 0.398 | 0.591 | 0.490 |

### v8+P3 theo bo (TB 5 vong, sach..0 dB)

| group | gop_cwru | gop_mfpt | gop_pu | gop_ottawa | cnn_cwru | cnn_mfpt | cnn_pu | cnn_ottawa |
|---|---|---|---|---|---|---|---|---|
| convnext_tiny | 0.642 | 1.000 | 0.749 | 0.825 | 0.503 | 0.855 | 0.677 | 0.786 |
| efficientnet_b0 | 0.635 | 0.913 | 0.735 | 0.849 | 0.564 | 0.877 | 0.688 | 0.844 |
| resnet18 | 0.643 | 0.920 | 0.746 | 0.831 | 0.611 | 0.895 | 0.695 | 0.826 |

### v8+P3 theo vong (deu bo, sach..0 dB)

| group | round | cnn_deu | p3_deu | gop_deu |
|---|---|---|---|---|
| convnext_tiny | 0 | 0.750 | 0.770 | 0.833 |
| convnext_tiny | 1 | 0.724 | 0.803 | 0.868 |
| convnext_tiny | 2 | 0.581 | 0.696 | 0.698 |
| convnext_tiny | 3 | 0.631 | 0.714 | 0.747 |
| convnext_tiny | 4 | 0.772 | 0.669 | 0.800 |
| efficientnet_b0 | 0 | 0.807 | 0.770 | 0.835 |
| efficientnet_b0 | 1 | 0.866 | 0.803 | 0.864 |
| efficientnet_b0 | 2 | 0.535 | 0.696 | 0.698 |
| efficientnet_b0 | 3 | 0.644 | 0.714 | 0.751 |
| efficientnet_b0 | 4 | 0.780 | 0.669 | 0.714 |
| resnet18 | 0 | 0.826 | 0.770 | 0.832 |
| resnet18 | 1 | 0.850 | 0.803 | 0.868 |
| resnet18 | 2 | 0.589 | 0.696 | 0.704 |
| resnet18 | 3 | 0.668 | 0.714 | 0.744 |
| resnet18 | 4 | 0.774 | 0.669 | 0.724 |

### resnet18 + P3 - ma tran nham ban ghi (gop 5 vong, sach..0 dB)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2947 | 455 | 892 | 50 |
| outer | 413 | 6655 | 1299 | 109 |
| inner | 772 | 874 | 5823 | 119 |
| ball | 79 | 95 | 84 | 262 |

### efficientnet_b0 + P3 - ma tran nham ban ghi (gop 5 vong, sach..0 dB)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2938 | 549 | 800 | 57 |
| outer | 457 | 6524 | 1384 | 111 |
| inner | 796 | 908 | 5760 | 124 |
| ball | 79 | 102 | 80 | 259 |

### convnext_tiny + P3 - ma tran nham ban ghi (gop 5 vong, sach..0 dB)

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2916 | 535 | 839 | 54 |
| outer | 402 | 6714 | 1253 | 107 |
| inner | 760 | 861 | 5854 | 113 |
| ball | 81 | 96 | 86 | 257 |

### Per-class theo ban ghi, sach..0 dB, gop chung moi bo (cnn / p3 / gop = v8+P3)

| nhom | nhanh | accuracy | macro_f1 | weighted_f1 | n | P_normal | P_outer | P_inner | P_ball | R_normal | R_outer | R_inner | R_ball | F1_normal | F1_outer | F1_inner | F1_ball |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 | cnn | 0.703 | 0.694 | 0.701 | 20928 | 0.729 | 0.710 | 0.694 | 0.576 | 0.633 | 0.793 | 0.631 | 0.860 | 0.678 | 0.749 | 0.661 | 0.690 |
| resnet18 | p3 | 0.714 | 0.617 | 0.721 | 20928 | 0.542 | 0.883 | 0.725 | 0.303 | 0.710 | 0.712 | 0.744 | 0.367 | 0.615 | 0.788 | 0.734 | 0.332 |
| resnet18 | gop | 0.750 | 0.682 | 0.750 | 20928 | 0.700 | 0.824 | 0.719 | 0.485 | 0.678 | 0.785 | 0.767 | 0.504 | 0.689 | 0.804 | 0.742 | 0.494 |
| efficientnet_b0 | cnn | 0.693 | 0.695 | 0.691 | 20928 | 0.714 | 0.697 | 0.684 | 0.617 | 0.632 | 0.770 | 0.629 | 0.873 | 0.671 | 0.731 | 0.655 | 0.723 |
| efficientnet_b0 | p3 | 0.714 | 0.617 | 0.721 | 20928 | 0.542 | 0.883 | 0.725 | 0.303 | 0.710 | 0.712 | 0.744 | 0.367 | 0.615 | 0.788 | 0.734 | 0.332 |
| efficientnet_b0 | gop | 0.740 | 0.673 | 0.740 | 20928 | 0.688 | 0.807 | 0.718 | 0.470 | 0.676 | 0.770 | 0.759 | 0.498 | 0.682 | 0.788 | 0.738 | 0.484 |
| convnext_tiny | cnn | 0.676 | 0.673 | 0.676 | 20928 | 0.733 | 0.687 | 0.647 | 0.557 | 0.632 | 0.725 | 0.637 | 0.823 | 0.678 | 0.705 | 0.642 | 0.665 |
| convnext_tiny | p3 | 0.714 | 0.617 | 0.721 | 20928 | 0.542 | 0.883 | 0.725 | 0.303 | 0.710 | 0.712 | 0.744 | 0.367 | 0.615 | 0.788 | 0.734 | 0.332 |
| convnext_tiny | gop | 0.752 | 0.682 | 0.752 | 20928 | 0.701 | 0.818 | 0.729 | 0.484 | 0.671 | 0.792 | 0.771 | 0.494 | 0.686 | 0.805 | 0.750 | 0.489 |


## F. HUST

### HUST theo ban ghi, TB sach..0 dB

| chi_so | resnet18_cbam1_pre1_bal0_hyb1_v8 | efficientnet_b0_cbam1_pre1_bal0_hyb1_v8 | convnext_tiny_cbam1_pre1_bal0_hyb1_v8 | resnet18_cbam1_pre1_bal0_hyb1_v6 | efficientnet_b0_cbam1_pre1_bal0_hyb1_v6 | convnext_tiny_cbam1_pre1_bal0_hyb1_v6 | resnet18_cbam1_pre1_bal0_hyb1_v9_full |
|---|---|---|---|---|---|---|---|
| cnn_acc | 0.500 | 0.459 | 0.490 | 0.519 | 0.466 | 0.534 | 0.493 |
| cnn_f1 | 0.421 | 0.377 | 0.413 | 0.435 | 0.375 | 0.453 | 0.422 |
| cnn_recall_normal | 0.500 | 0.483 | 0.561 | 0.528 | 0.572 | 0.633 | 0.583 |
| cnn_recall_outer | 0.633 | 0.444 | 0.767 | 0.567 | 0.311 | 0.700 | 0.606 |
| cnn_recall_inner | 0.756 | 0.806 | 0.522 | 0.867 | 0.878 | 0.683 | 0.672 |
| cnn_recall_ball | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| p3a_acc | 0.712 | 0.712 | 0.712 | 0.712 | 0.712 | 0.712 | 0.712 |
| p3a_f1 | 0.706 | 0.706 | 0.706 | 0.706 | 0.706 | 0.706 | 0.706 |
| p3a_recall_normal | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 |
| p3a_recall_outer | 0.567 | 0.567 | 0.567 | 0.567 | 0.567 | 0.567 | 0.567 |
| p3a_recall_inner | 0.511 | 0.511 | 0.511 | 0.511 | 0.511 | 0.511 | 0.511 |
| p3a_recall_ball | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| p3b_acc | 0.871 | 0.871 | 0.871 | 0.871 | 0.871 | 0.871 | 0.871 |
| p3b_f1 | 0.876 | 0.876 | 0.876 | 0.876 | 0.876 | 0.876 | 0.876 |
| p3b_recall_normal | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 |
| p3b_recall_outer | 0.689 | 0.689 | 0.689 | 0.689 | 0.689 | 0.689 | 0.689 |
| p3b_recall_inner | 0.889 | 0.889 | 0.889 | 0.889 | 0.889 | 0.889 | 0.889 |
| p3b_recall_ball | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| gopa_acc | 0.760 | 0.737 | 0.694 | 0.809 | 0.832 | 0.688 | 0.718 |
| gopa_f1 | 0.742 | 0.710 | 0.640 | 0.800 | 0.836 | 0.636 | 0.693 |
| gopa_recall_normal | 0.900 | 0.900 | 0.900 | 0.917 | 0.922 | 0.917 | 0.967 |
| gopa_recall_outer | 0.744 | 0.733 | 0.772 | 0.678 | 0.672 | 0.739 | 0.700 |
| gopa_recall_inner | 0.850 | 0.861 | 0.822 | 0.883 | 0.844 | 0.806 | 0.761 |
| gopa_recall_ball | 0.486 | 0.371 | 0.164 | 0.743 | 0.907 | 0.179 | 0.364 |
| luat_acc | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 |
| luat_f1 | 0.737 | 0.737 | 0.737 | 0.737 | 0.737 | 0.737 | 0.737 |
| luat_recall_normal | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 |
| luat_recall_outer | 0.622 | 0.622 | 0.622 | 0.622 | 0.622 | 0.622 | 0.622 |
| luat_recall_inner | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| luat_recall_ball | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### HUST resnet18 CNN theo cua so (6 SNR; nhieu vong thi TB xac suat da co san trong file)

accuracy 0.480 | macro-F1 0.401 | weighted-F1 0.422 | n 23784

| lop | precision | recall | f1 | support |
|---|---|---|---|---|
| normal | 0.538 | 0.442 | 0.485 | 6264 |
| outer | 0.537 | 0.702 | 0.608 | 6264 |
| inner | 0.408 | 0.680 | 0.510 | 6264 |
| ball | 0.000 | 0.000 | 0.000 | 4992 |

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2766 | 1522 | 1976 | 0 |
| outer | 1526 | 4398 | 340 | 0 |
| inner | 521 | 1485 | 4258 | 0 |
| ball | 331 | 791 | 3870 | 0 |

### HUST efficientnet_b0 CNN theo cua so (6 SNR; nhieu vong thi TB xac suat da co san trong file)

accuracy 0.425 | macro-F1 0.354 | weighted-F1 0.373 | n 23784

| lop | precision | recall | f1 | support |
|---|---|---|---|---|
| normal | 0.433 | 0.433 | 0.433 | 6264 |
| outer | 0.455 | 0.524 | 0.487 | 6264 |
| inner | 0.398 | 0.656 | 0.496 | 6264 |
| ball | 0.000 | 0.000 | 0.000 | 4992 |

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2710 | 1727 | 1827 | 0 |
| outer | 2614 | 3284 | 366 | 0 |
| inner | 698 | 1459 | 4107 | 0 |
| ball | 240 | 740 | 4012 | 0 |

### HUST convnext_tiny CNN theo cua so (6 SNR; nhieu vong thi TB xac suat da co san trong file)

accuracy 0.451 | macro-F1 0.377 | weighted-F1 0.398 | n 23784

| lop | precision | recall | f1 | support |
|---|---|---|---|---|
| normal | 0.583 | 0.473 | 0.522 | 6264 |
| outer | 0.405 | 0.736 | 0.522 | 6264 |
| inner | 0.432 | 0.504 | 0.465 | 6264 |
| ball | 0.000 | 0.000 | 0.000 | 4992 |

| that | du_doan_normal | du_doan_outer | du_doan_inner | du_doan_ball |
|---|---|---|---|---|
| normal | 2965 | 1380 | 1919 | 0 |
| outer | 1402 | 4609 | 253 | 0 |
| inner | 435 | 2675 | 3154 | 0 |
| ball | 285 | 2728 | 1979 | 0 |


## G. Bien the P3 da chot

`result\p3_pilot\pre_registration_p3.json`:
```json
{
 "params": {
  "rec": 22,
  "train_copies": 3,
  "seed": 2026,
  "steps": 500,
  "val_snr": [
   10,
   0,
   -10
  ],
  "train_pu_cap": true,
  "val_pu_cap": true,
  "rpm_jitter": 0.02,
  "variants": [
   "lr_hc",
   "lr_tho",
   "mlp_hc",
   "mlp_tho"
  ],
  "tie": 0.005,
  "bands": [
   [
    500.0,
    5800.0
   ],
   [
    500.0,
    1000.0
   ],
   [
    670.2055242877091,
    1340.4110485754181
   ],
   [
    898.350889571526,
    1796.701779143052
   ],
   [
    1204.1594578792287,
    2408.3189157584575
   ],
   [
    1614.0686415879059,
    3228.1372831758117
   ],
   [
    2163.515440343546,
    4327.030880687092
   ],
   [
    2900.0,
    5800.0
   ]
  ],
  "nfft": 8192,
  "fmax": 1000.0,
  "peak_rel": 0.02,
  "bg_rel": 0.2,
  "min_base": 5,
  "fusion": "log_softmax(mean window log p_v6) + log p_P3, 1:1",
  "go_delta": 0.03,
  "go_pairs": 10,
  "groups": "resnet18_cbam1_pre1_bal0_hyb1_v6,efficientnet_b0_cbam1_pre1_bal0_hyb1_v6,convnext_tiny_cbam1_pre1_bal0_hyb1_v6",
  "rounds": "0,1,2,3,4"
 },
 "params_sha": "566bc04f8a69c864d66d298fa73bc79219ddc1e828daf87eaf025d40e09be6c6",
 "manifest_sha256": "ad38e16b84401716225e24710ad420be5547377e261ab85dbca541ab8b7f0023",
 "code_sha": "2cd2663cda9c3768936948724359e5476b53ab9184deda2be475ebf059ee2b34",
 "chon": {
  "0": "lr_hc",
  "1": "lr_hc",
  "2": "mlp_hc",
  "3": "mlp_hc",
  "4": "mlp_hc"
 },
 "v6_rieng": {
  "resnet18_cbam1_pre1_bal0_hyb1_v6": 0.718388385137537,
  "efficientnet_b0_cbam1_pre1_bal0_hyb1_v6": 0.7116736095342404,
  "convnext_tiny_cbam1_pre1_bal0_hyb1_v6": 0.7076188427199974
 },
 "quy_tac": "Delta TB 3 mo hinh >= +0.03 va Delta>0 o >= 10/15 cap -> DI TIEP; 0<Delta<0.03 -> GHI NHAN; <=0 -> DUNG",
 "chi_so": "accuracy ban ghi (22 cua so), TB deu cac bo, TB sach/10/5/0 dB, TB 5 vong",
 "thoi_diem": "2026-12-14 17:24:34"
}
```
`result\p3_pilot\p3_vong.json`:
```json
{
 "0": {
  "chon": "lr_hc",
  "val": {
   "lr_hc": 0.7308,
   "lr_tho": 0.6389,
   "mlp_hc": 0.7216,
   "mlp_tho": 0.6282
  },
  "hieu_chinh": {
   "cwru": "rieng (17 ban ghi, 1 vong bi)",
   "mfpt": "rieng (9 ban ghi, 1 vong bi)",
   "ottawa": "rieng (80 ban ghi, 16 vong bi)",
   "pu": "rieng (200 ban ghi, 5 vong bi)"
  },
  "nen_vong_bi": [
   "cwru:Normal",
   "mfpt:1",
   "ottawa:1",
   "ottawa:11",
   "ottawa:12",
   "ottawa:13",
   "ottawa:14",
   "ottawa:16",
   "ottawa:17",
   "ottawa:18",
   "ottawa:2",
   "ottawa:20",
   "ottawa:3",
   "ottawa:5",
   "ottawa:6",
   "ottawa:7",
   "ottawa:8",
   "ottawa:9",
   "pu:K001",
   "pu:K002",
   "pu:K003",
   "pu:K004",
   "pu:K005"
  ],
  "n_ban_ghi_train": 1041,
  "n_ban_ghi_val": 354,
  "train_bo": {
   "pu": 680,
   "cwru": 197,
   "ottawa": 150,
   "mfpt": 14
  }
 },
 "1": {
  "chon": "lr_hc",
  "val": {
   "lr_hc": 0.6913,
   "lr_tho": 0.6027,
   "mlp_hc": 0.6741,
   "mlp_tho": 0.6383
  },
  "hieu_chinh": {
   "cwru": "rieng (17 ban ghi, 1 vong bi)",
   "mfpt": "GOP (bo nay chi co 0 ban ghi normal sach trong train+val)",
   "ottawa": "rieng (80 ban ghi, 16 vong bi)",
   "pu": "rieng (200 ban ghi, 5 vong bi)"
  },
  "nen_vong_bi": [
   "cwru:Normal",
   "ottawa:1",
   "ottawa:10",
   "ottawa:11",
   "ottawa:12",
   "ottawa:14",
   "ottawa:15",
   "ottawa:16",
   "ottawa:17",
   "ottawa:18",
   "ottawa:19",
   "ottawa:3",
   "ottawa:4",
   "ottawa:5",
   "ottawa:6",
   "ottawa:8",
   "ottawa:9",
   "pu:K002",
   "pu:K003",
   "pu:K004",
   "pu:K005",
   "pu:K006"
  ],
  "n_ban_ghi_train": 1073,
  "n_ban_ghi_val": 327,
  "train_bo": {
   "pu": 720,
   "cwru": 180,
   "ottawa": 150,
   "mfpt": 23
  }
 },
 "2": {
  "chon": "mlp_hc",
  "val": {
   "lr_hc": 0.6696,
   "lr_tho": 0.6442,
   "mlp_hc": 0.7622,
   "mlp_tho": 0.6897
  },
  "hieu_chinh": {
   "cwru": "GOP (bo nay chi co 0 ban ghi normal sach trong train+val)",
   "mfpt": "rieng (9 ban ghi, 1 vong bi)",
   "ottawa": "rieng (80 ban ghi, 16 vong bi)",
   "pu": "rieng (200 ban ghi, 5 vong bi)"
  },
  "nen_vong_bi": [
   "mfpt:1",
   "ottawa:10",
   "ottawa:12",
   "ottawa:13",
   "ottawa:14",
   "ottawa:15",
   "ottawa:17",
   "ottawa:18",
   "ottawa:19",
   "ottawa:2",
   "ottawa:20",
   "ottawa:3",
   "ottawa:4",
   "ottawa:5",
   "ottawa:6",
   "ottawa:7",
   "ottawa:8",
   "pu:K001",
   "pu:K003",
   "pu:K004",
   "pu:K005",
   "pu:K006"
  ],
  "n_ban_ghi_train": 1070,
  "n_ban_ghi_val": 357,
  "train_bo": {
   "pu": 720,
   "cwru": 180,
   "ottawa": 145,
   "mfpt": 25
  }
 },
 "3": {
  "chon": "mlp_hc",
  "val": {
   "lr_hc": 0.7577,
   "lr_tho": 0.6371,
   "mlp_hc": 0.7812,
   "mlp_tho": 0.6872
  },
  "hieu_chinh": {
   "cwru": "rieng (17 ban ghi, 1 vong bi)",
   "mfpt": "rieng (9 ban ghi, 1 vong bi)",
   "ottawa": "rieng (80 ban ghi, 16 vong bi)",
   "pu": "rieng (160 ban ghi, 4 vong bi)"
  },
  "nen_vong_bi": [
   "cwru:Normal",
   "mfpt:1",
   "ottawa:1",
   "ottawa:10",
   "ottawa:11",
   "ottawa:13",
   "ottawa:14",
   "ottawa:15",
   "ottawa:16",
   "ottawa:17",
   "ottawa:19",
   "ottawa:2",
   "ottawa:20",
   "ottawa:3",
   "ottawa:4",
   "ottawa:6",
   "ottawa:7",
   "ottawa:9",
   "pu:K001",
   "pu:K002",
   "pu:K004",
   "pu:K006"
  ],
  "n_ban_ghi_train": 1040,
  "n_ban_ghi_val": 357,
  "train_bo": {
   "pu": 680,
   "cwru": 197,
   "ottawa": 145,
   "mfpt": 18
  }
 },
 "4": {
  "chon": "mlp_hc",
  "val": {
   "lr_hc": 0.7361,
   "lr_tho": 0.706,
   "mlp_hc": 0.756,
   "mlp_tho": 0.7198
  },
  "hieu_chinh": {
   "cwru": "rieng (17 ban ghi, 1 vong bi)",
   "mfpt": "rieng (9 ban ghi, 1 vong bi)",
   "ottawa": "rieng (80 ban ghi, 16 vong bi)",
   "pu": "rieng (200 ban ghi, 5 vong bi)"
  },
  "nen_vong_bi": [
   "cwru:Normal",
   "mfpt:1",
   "ottawa:1",
   "ottawa:10",
   "ottawa:11",
   "ottawa:12",
   "ottawa:13",
   "ottawa:15",
   "ottawa:16",
   "ottawa:18",
   "ottawa:19",
   "ottawa:2",
   "ottawa:20",
   "ottawa:4",
   "ottawa:5",
   "ottawa:7",
   "ottawa:8",
   "ottawa:9",
   "pu:K001",
   "pu:K002",
   "pu:K003",
   "pu:K005",
   "pu:K006"
  ],
  "n_ban_ghi_train": 1038,
  "n_ban_ghi_val": 359,
  "train_bo": {
   "pu": 680,
   "cwru": 197,
   "ottawa": 145,
   "mfpt": 16
  }
 }
}
```

## H. Gamma CBAM va trong so lop cuoi

gamma = 0 nghia la CBAM bi tat hoan toan (y = x); |gamma| lon = mang dung CBAM.

| nhom | vong | gamma_cbam_tang_3 | gamma_cbam_tang_4 | norm_fc_anh | norm_fc_dac_trung | so_chieu_anh | so_chieu_dac_trung |
|---|---|---|---|---|---|---|---|
| resnet18 | 0 | 0.1370 | 0.5285 | 1.0355 | 0.8667 | 512 | 128 |
| resnet18 | 1 | 0.1207 | 0.2940 | 0.8889 | 0.8838 | 512 | 128 |
| resnet18 | 2 | 0.1864 | 0.4967 | 0.9638 | 0.9726 | 512 | 128 |
| resnet18 | 3 | -0.1234 | 0.3783 | 0.8884 | 0.8735 | 512 | 128 |
| resnet18 | 4 | -0.1145 | 0.4159 | 0.9086 | 0.8956 | 512 | 128 |
| efficientnet_b0 | 0 | -0.1501 | 0.2464 | 1.8037 | 1.0462 | 1280 | 128 |
| efficientnet_b0 | 1 | -0.0662 | 0.1212 | 1.5792 | 0.9914 | 1280 | 128 |
| efficientnet_b0 | 2 | 0.1562 | 0.3110 | 2.0377 | 1.0709 | 1280 | 128 |
| efficientnet_b0 | 3 | -0.1708 | 0.2525 | 1.9078 | 0.9902 | 1280 | 128 |
| efficientnet_b0 | 4 | -0.1481 | 0.2625 | 1.8927 | 0.9949 | 1280 | 128 |
| convnext_tiny | 0 | 0.0675 | -0.1924 | 1.2261 | 0.7599 | 768 | 128 |
| convnext_tiny | 1 | 0.0192 | -0.0078 | 1.1129 | 0.6857 | 768 | 128 |
| convnext_tiny | 2 | 0.0475 | -0.2114 | 1.1929 | 0.8491 | 768 | 128 |
| convnext_tiny | 3 | 0.0349 | -0.0608 | 1.1487 | 0.7918 | 768 | 128 |
| convnext_tiny | 4 | 0.1067 | -0.1505 | 1.1973 | 0.7856 | 768 | 128 |


## I. Do tre suy luan CPU

May: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | Windows 10 | torch 2.5.1+cu121 | 8 luong CPU | float32 | trung vi 10 lan | 1 ban ghi = 22 cua so (~1,96 s tin hieu). Chua tinh P3 va doc file.

| mo_hinh | tham_so | cwt_ms_ban_ghi | cnn_53dt_ms_ban_ghi | tong_ms_ban_ghi | ms_moi_cua_so |
|---|---|---|---|---|---|
| resnet18 | 11227146 | 101.3 | 383.4 | 484.1 | 22.0 |
| efficientnet_b0 | 4237894 | 103.1 | 311.9 | 413.9 | 18.8 |
| convnext_tiny | 27922986 | 106.5 | 911.8 | 1017.8 | 46.3 |


