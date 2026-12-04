# CodecMem warp-tubelet results

Status: **PASS**. Seed mean ± sample std (n = 3).

| Method | PSNR (dB) | Probe RMSE (px) |
|---|---:|---:|
| dense | 99.00 ± 0.00 | 0.02 ± 0.03 |
| uniform | 8.87 ± 0.05 | 21.14 ± 3.31 |
| nowarp | 11.92 ± 0.02 | 2.21 ± 3.10 |
| codec | 67.68 ± 15.84 | 0.02 ± 0.02 |

Codec token ratio: 0.077 ± 0.001.
Codec encode rate: 118.6 ± 1.2 frames/s on this CPU, 64×64.

## Per seed

| Seed | Codec PSNR | Uniform | No warp | Ratio | Codec RMSE | Uniform RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.91 | 8.87 | 11.91 | 0.078 | 0.01 | 20.44 |
| 1 | 69.76 | 8.92 | 11.94 | 0.079 | 0.01 | 18.23 |
| 2 | 82.38 | 8.83 | 11.91 | 0.076 | 0.05 | 24.75 |

## Checks

- psnr_min_db: 67.6836 vs 28.0000 (met)
- token_ratio_max: 0.0775 vs 0.2000 (met)
- psnr_margin_vs_uniform_db: 58.8108 vs 2.0000 (met)
- psnr_margin_vs_nowarp_db: 55.7627 vs 1.0000 (met)
- probe_rmse_max_px: 0.0243 vs 4.0000 (met)
- probe_not_worse_than_uniform: -21.1145 vs 0.0000 (met)
- dense_probe_rmse_max_px: 0.0164 vs 1.5000 (met)

## Per clip

| Seed | Kind | Codec PSNR | Uniform | No warp | Codec RMSE | Uniform RMSE | No-warp RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | scroll_h | 52.42 | 8.53 | 11.60 | 0.04 | 22.65 | 0.29 |
| 0 | scroll_v | 44.99 | 8.55 | 11.57 | 0.00 | 16.03 | 0.36 |
| 0 | scroll_diag | 55.32 | 9.53 | 12.55 | 0.00 | 22.63 | 0.39 |
| 1 | scroll_h | 99.00 | 8.59 | 11.59 | 0.00 | 22.65 | 0.63 |
| 1 | scroll_v | 55.99 | 8.59 | 11.62 | 0.03 | 16.01 | 16.02 |
| 1 | scroll_diag | 54.29 | 9.58 | 12.61 | 0.00 | 16.03 | 0.73 |
| 2 | scroll_h | 49.15 | 8.58 | 11.65 | 0.00 | 19.61 | 0.63 |
| 2 | scroll_v | 99.00 | 8.50 | 11.60 | 0.00 | 32.00 | 0.42 |
| 2 | scroll_diag | 99.00 | 9.41 | 12.48 | 0.15 | 22.63 | 0.42 |
