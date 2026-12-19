# Đối chiếu kết quả với W&B

ACC tính theo phần trăm. Mỗi mã mở trực tiếp một run công khai. Mốc K=10 từ notebook 01 dùng lại run im1120jg trong notebook 02. ACC nhiều–một ở mốc này được tính từ ma trận đếm đã lưu.

[Về README](../README.md)

## 01

| Tệp kết quả | Seed | ACC (%) | NMI | ARI | W&B |
| --- | ---: | ---: | ---: | ---: | --- |
| [ae_gmm](../results/01_mnist_benchmark/full/ae_gmm_seed123.json) | 123 | 77.63 | 0.7107 | 0.6355 | [ijcsws8d](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ijcsws8d) |
| [ae_gmm](../results/01_mnist_benchmark/full/ae_gmm_seed2026.json) | 2026 | 67.99 | 0.6729 | 0.5572 | [b1x47ja7](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/b1x47ja7) |
| [ae_gmm](../results/01_mnist_benchmark/full/ae_gmm_seed42.json) | 42 | 72.85 | 0.6675 | 0.5658 | [h8btpv1b](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/h8btpv1b) |
| [gmm](../results/01_mnist_benchmark/full/gmm_seed123.json) | 123 | 37.25 | 0.3006 | 0.1864 | [sqlm14ek](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/sqlm14ek) |
| [gmm](../results/01_mnist_benchmark/full/gmm_seed2026.json) | 2026 | 41.47 | 0.3275 | 0.2127 | [i79ocj4w](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/i79ocj4w) |
| [gmm](../results/01_mnist_benchmark/full/gmm_seed42.json) | 42 | 41.02 | 0.2941 | 0.1954 | [5na94ka6](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/5na94ka6) |
| [vade](../results/01_mnist_benchmark/full/vade_seed123.json) | 123 | 87.00 | 0.8164 | 0.7607 | [df9ir3h7](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/df9ir3h7) |
| [vade](../results/01_mnist_benchmark/full/vade_seed2026.json) | 2026 | 77.91 | 0.8024 | 0.6989 | [im1120jg](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/im1120jg) |
| [vade](../results/01_mnist_benchmark/full/vade_seed42.json) | 42 | 81.16 | 0.7963 | 0.7195 | [hbwmarvf](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/hbwmarvf) |
| [vae_gmm](../results/01_mnist_benchmark/full/vae_gmm_seed123.json) | 123 | 51.12 | 0.4324 | 0.2985 | [tuctlu4w](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/tuctlu4w) |
| [vae_gmm](../results/01_mnist_benchmark/full/vae_gmm_seed2026.json) | 2026 | 45.07 | 0.4070 | 0.2589 | [g4f6p058](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/g4f6p058) |
| [vae_gmm](../results/01_mnist_benchmark/full/vae_gmm_seed42.json) | 42 | 54.43 | 0.4470 | 0.3162 | [f1ueqfyk](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/f1ueqfyk) |

## 02

| Tệp kết quả | Seed | ACC (%) | NMI | ARI | W&B |
| --- | ---: | ---: | ---: | ---: | --- |
| [baseline_k10](../results/02_mnist_cluster_count/full/baseline_k10_seed2026.json) | 2026 | 77.91 | 0.8024 | 0.6989 | [im1120jg](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/im1120jg) |
| [k10](../results/02_mnist_cluster_count/full/k10_seed2026.json) | 2026 | 75.17 | 0.7831 | 0.6782 | [evl5ma8n](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/evl5ma8n) |
| [k14](../results/02_mnist_cluster_count/full/k14_seed2026.json) | 2026 | 74.97 | 0.7944 | 0.6863 | [p1p89hjr](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/p1p89hjr) |
| [k7](../results/02_mnist_cluster_count/full/k7_seed2026.json) | 2026 | 67.56 | 0.7512 | 0.5902 | [ypf5xn6r](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ypf5xn6r) |

## 03

| Tệp kết quả | Seed | ACC (%) | NMI | ARI | W&B |
| --- | ---: | ---: | ---: | ---: | --- |
| [gmm](../results/03_gmm_init_ablation/full/gmm_seed123.json) | 123 | 81.92 | 0.8319 | 0.7591 | [maybrz3h](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/maybrz3h) |
| [gmm](../results/03_gmm_init_ablation/full/gmm_seed2026.json) | 2026 | 78.77 | 0.8111 | 0.7180 | [nna0cnf4](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/nna0cnf4) |
| [gmm](../results/03_gmm_init_ablation/full/gmm_seed42.json) | 42 | 73.49 | 0.7543 | 0.6385 | [ocf144et](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ocf144et) |
| [random](../results/03_gmm_init_ablation/full/random_seed123.json) | 123 | 72.75 | 0.7656 | 0.6142 | [h1a46kcv](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/h1a46kcv) |
| [random](../results/03_gmm_init_ablation/full/random_seed2026.json) | 2026 | 71.30 | 0.7790 | 0.6687 | [8a7tuss4](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/8a7tuss4) |
| [random](../results/03_gmm_init_ablation/full/random_seed42.json) | 42 | 63.19 | 0.6809 | 0.5107 | [gydvl3u9](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/gydvl3u9) |

## 04

| Tệp kết quả | Seed | ACC (%) | NMI | ARI | W&B |
| --- | ---: | ---: | ---: | ---: | --- |
| [ae_gmm](../results/04_fashion_mnist/full/ae_gmm_seed123.json) | 123 | 54.00 | 0.5589 | 0.4076 | [pej9o41v](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/pej9o41v) |
| [ae_gmm](../results/04_fashion_mnist/full/ae_gmm_seed2026.json) | 2026 | 55.76 | 0.5623 | 0.4149 | [283y0inr](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/283y0inr) |
| [ae_gmm](../results/04_fashion_mnist/full/ae_gmm_seed42.json) | 42 | 53.83 | 0.5711 | 0.4019 | [dbyj6g0v](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/dbyj6g0v) |
| [gmm](../results/04_fashion_mnist/full/gmm_seed123.json) | 123 | 53.06 | 0.5327 | 0.3801 | [247s4p3a](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/247s4p3a) |
| [gmm](../results/04_fashion_mnist/full/gmm_seed2026.json) | 2026 | 49.01 | 0.5089 | 0.3588 | [rappk86d](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/rappk86d) |
| [gmm](../results/04_fashion_mnist/full/gmm_seed42.json) | 42 | 45.61 | 0.5072 | 0.3406 | [6dcsrt3w](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/6dcsrt3w) |
| [vade](../results/04_fashion_mnist/full/vade_seed123.json) | 123 | 55.50 | 0.5796 | 0.4039 | [92mp94pg](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/92mp94pg) |
| [vade](../results/04_fashion_mnist/full/vade_seed2026.json) | 2026 | 57.92 | 0.6235 | 0.4571 | [7zenavsn](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/7zenavsn) |
| [vade](../results/04_fashion_mnist/full/vade_seed42.json) | 42 | 49.50 | 0.5846 | 0.3943 | [wh1okstg](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/wh1okstg) |
