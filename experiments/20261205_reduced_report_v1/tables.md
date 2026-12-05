# REDUCED-SCALE CPU ablation (2 layers, d_model 64; not the dissertation protocol)

Experiment fingerprint `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`  
Corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`

Mean [95% t interval] across training seeds. Corpus and split are fixed. The target domain is simulated from public benchmarks; it is not Nigerian telemetry.

## Simulated target domain (held-out test)

| Variant | AUPRC | F1 | RUL RMSE (cycles, CMAPSS only) | seeds |
|---|---|---|---|---|
| full_nadip | 0.462 [0.430, 0.495] | 0.445 [0.399, 0.490] | 40.40 [34.21, 46.58] | 10 |
| grl_only | 0.370 [0.335, 0.405] | 0.378 [0.320, 0.435] | 35.28 [32.55, 38.01] | 10 |
| grl_weibull | 0.444 [0.413, 0.475] | 0.438 [0.412, 0.465] | 40.92 [34.92, 46.91] | 10 |
| no_3w_espset | 0.428 [0.418, 0.437] | 0.443 [0.429, 0.457] | 36.42 [32.53, 40.30] | 10 |
| no_grl | 0.452 [0.420, 0.485] | 0.442 [0.406, 0.478] | 42.80 [36.15, 49.45] | 10 |
| no_pretrain | 0.451 [0.420, 0.482] | 0.464 [0.427, 0.500] | 46.55 [41.09, 52.00] | 10 |
| no_simclr | 0.464 [0.437, 0.491] | 0.427 [0.368, 0.486] | 38.69 [33.39, 43.98] | 10 |
| no_weibull | 0.400 [0.369, 0.430] | 0.379 [0.342, 0.416] | 40.45 [33.89, 47.02] | 10 |
| no_xgb | 0.421 [0.391, 0.451] | 0.413 [0.370, 0.457] | 42.87 [36.42, 49.32] | 10 |
| simclr_only | 0.381 [0.347, 0.415] | 0.366 [0.337, 0.395] | 35.72 [31.70, 39.74] | 10 |
| source_only_lstm | 0.249 [0.206, 0.291] | 0.257 [0.239, 0.276] | 72.28 [66.91, 77.65] | 10 |
| source_only_transformer | 0.397 [0.352, 0.442] | 0.395 [0.353, 0.436] | 45.96 [41.78, 50.14] | 10 |
| source_only_xgboost | 0.266 [0.266, 0.266] | 0.308 [0.308, 0.308] | 54.46 [54.46, 54.46] | 10 |
| source_pretrained_transformer | 0.399 [0.364, 0.434] | 0.402 [0.370, 0.435] | 34.30 [32.52, 36.08] | 10 |

## All held-out test rows

| Variant | AUPRC | F1 | RUL RMSE (cycles, CMAPSS only) | seeds |
|---|---|---|---|---|
| full_nadip | 0.557 [0.518, 0.595] | 0.521 [0.481, 0.562] | 34.66 [30.75, 38.58] | 10 |
| grl_only | 0.418 [0.386, 0.450] | 0.435 [0.392, 0.479] | 32.81 [31.25, 34.37] | 10 |
| grl_weibull | 0.490 [0.464, 0.517] | 0.489 [0.470, 0.509] | 36.97 [33.35, 40.59] | 10 |
| no_3w_espset | 0.520 [0.505, 0.535] | 0.519 [0.507, 0.532] | 32.28 [29.90, 34.66] | 10 |
| no_grl | 0.547 [0.504, 0.590] | 0.521 [0.483, 0.558] | 36.22 [31.83, 40.62] | 10 |
| no_pretrain | 0.570 [0.540, 0.600] | 0.547 [0.514, 0.579] | 38.39 [34.79, 41.99] | 10 |
| no_simclr | 0.559 [0.534, 0.585] | 0.505 [0.456, 0.554] | 33.66 [30.35, 36.97] | 10 |
| no_weibull | 0.506 [0.463, 0.548] | 0.468 [0.426, 0.511] | 34.55 [30.22, 38.89] | 10 |
| no_xgb | 0.473 [0.440, 0.505] | 0.472 [0.444, 0.499] | 38.02 [34.20, 41.84] | 10 |
| simclr_only | 0.432 [0.394, 0.471] | 0.425 [0.404, 0.447] | 32.83 [30.38, 35.28] | 10 |
| source_only_lstm | 0.245 [0.211, 0.279] | 0.331 [0.305, 0.358] | 56.46 [52.66, 60.25] | 10 |
| source_only_transformer | 0.436 [0.393, 0.479] | 0.453 [0.420, 0.485] | 38.72 [36.03, 41.41] | 10 |
| source_only_xgboost | 0.410 [0.410, 0.410] | 0.399 [0.399, 0.399] | 43.35 [43.35, 43.35] | 10 |
| source_pretrained_transformer | 0.441 [0.413, 0.470] | 0.442 [0.413, 0.471] | 32.05 [30.98, 33.12] | 10 |

## Source domain (held-out test)

| Variant | AUPRC | F1 | RUL RMSE (cycles, CMAPSS only) | seeds |
|---|---|---|---|---|
| full_nadip | 0.755 [0.732, 0.777] | 0.683 [0.663, 0.703] | 25.41 [24.94, 25.89] | 10 |
| grl_only | 0.501 [0.469, 0.534] | 0.518 [0.487, 0.550] | 29.36 [28.76, 29.95] | 10 |
| grl_weibull | 0.572 [0.550, 0.594] | 0.564 [0.544, 0.585] | 30.93 [29.64, 32.23] | 10 |
| no_3w_espset | 0.684 [0.672, 0.696] | 0.649 [0.627, 0.671] | 26.05 [25.53, 26.57] | 10 |
| no_grl | 0.751 [0.717, 0.786] | 0.683 [0.651, 0.716] | 25.47 [25.04, 25.89] | 10 |
| no_pretrain | 0.756 [0.740, 0.771] | 0.696 [0.675, 0.717] | 24.55 [24.22, 24.88] | 10 |
| no_simclr | 0.767 [0.752, 0.782] | 0.687 [0.666, 0.708] | 25.78 [25.26, 26.29] | 10 |
| no_weibull | 0.717 [0.672, 0.763] | 0.667 [0.641, 0.693] | 25.04 [24.78, 25.30] | 10 |
| no_xgb | 0.563 [0.530, 0.595] | 0.555 [0.526, 0.583] | 30.43 [29.35, 31.51] | 10 |
| simclr_only | 0.523 [0.481, 0.566] | 0.514 [0.494, 0.535] | 28.65 [28.01, 29.28] | 10 |
| source_only_lstm | 0.566 [0.497, 0.635] | 0.609 [0.556, 0.661] | 25.66 [24.45, 26.87] | 10 |
| source_only_transformer | 0.601 [0.577, 0.626] | 0.589 [0.575, 0.604] | 27.05 [26.68, 27.42] | 10 |
| source_only_xgboost | 0.749 [0.749, 0.749] | 0.682 [0.682, 0.682] | 23.15 [23.15, 23.15] | 10 |
| source_pretrained_transformer | 0.530 [0.511, 0.549] | 0.509 [0.477, 0.541] | 28.99 [28.69, 29.29] | 10 |

## CMAPSS target

| Variant | AUPRC | F1 | RUL RMSE (cycles, CMAPSS only) | seeds |
|---|---|---|---|---|
| full_nadip | 0.601 [0.589, 0.612] | 0.497 [0.451, 0.544] | 40.40 [34.21, 46.58] | 10 |
| grl_only | 0.551 [0.530, 0.572] | 0.523 [0.469, 0.577] | 35.28 [32.55, 38.01] | 10 |
| grl_weibull | 0.594 [0.577, 0.610] | 0.582 [0.566, 0.597] | 40.92 [34.92, 46.91] | 10 |
| no_3w_espset | 0.608 [0.594, 0.621] | 0.563 [0.531, 0.596] | 36.42 [32.53, 40.30] | 10 |
| no_grl | 0.590 [0.557, 0.623] | 0.501 [0.450, 0.552] | 42.80 [36.15, 49.45] | 10 |
| no_pretrain | 0.602 [0.589, 0.616] | 0.541 [0.495, 0.586] | 46.55 [41.09, 52.00] | 10 |
| no_simclr | 0.594 [0.574, 0.613] | 0.478 [0.396, 0.560] | 38.69 [33.39, 43.98] | 10 |
| no_weibull | 0.540 [0.516, 0.563] | 0.415 [0.368, 0.463] | 40.45 [33.89, 47.02] | 10 |
| no_xgb | 0.615 [0.598, 0.632] | 0.574 [0.535, 0.613] | 42.87 [36.42, 49.32] | 10 |
| simclr_only | 0.565 [0.535, 0.594] | 0.542 [0.495, 0.588] | 35.72 [31.70, 39.74] | 10 |
| source_only_lstm | 0.360 [0.293, 0.427] | 0.284 [0.270, 0.298] | 72.28 [66.91, 77.65] | 10 |
| source_only_transformer | 0.573 [0.517, 0.630] | 0.492 [0.426, 0.558] | 45.96 [41.78, 50.14] | 10 |
| source_only_xgboost | 0.325 [0.325, 0.325] | 0.310 [0.310, 0.310] | 54.46 [54.46, 54.46] | 10 |
| source_pretrained_transformer | 0.551 [0.518, 0.584] | 0.550 [0.522, 0.578] | 34.30 [32.52, 36.08] | 10 |

## 3W target

| Variant | AUPRC | F1 | RUL RMSE (cycles, CMAPSS only) | seeds |
|---|---|---|---|---|
| full_nadip | 0.294 [0.222, 0.366] | 0.280 [0.178, 0.383] | n/a | 10 |
| grl_only | 0.178 [0.148, 0.207] | 0.060 [-0.031, 0.152] | n/a | 10 |
| grl_weibull | 0.238 [0.165, 0.311] | 0.038 [-0.048, 0.124] | n/a | 10 |
| no_3w_espset | 0.316 [0.201, 0.430] | 0.000 [0.000, 0.000] | n/a | 10 |
| no_grl | 0.296 [0.234, 0.357] | 0.282 [0.209, 0.355] | n/a | 10 |
| no_pretrain | 0.266 [0.241, 0.292] | 0.266 [0.212, 0.320] | n/a | 10 |
| no_simclr | 0.344 [0.294, 0.394] | 0.252 [0.154, 0.350] | n/a | 10 |
| no_weibull | 0.263 [0.216, 0.309] | 0.274 [0.213, 0.334] | n/a | 10 |
| no_xgb | 0.174 [0.153, 0.195] | 0.000 [0.000, 0.000] | n/a | 10 |
| simclr_only | 0.165 [0.156, 0.175] | 0.028 [-0.034, 0.091] | n/a | 10 |
| source_only_lstm | 0.204 [0.144, 0.264] | 0.084 [-0.046, 0.215] | n/a | 10 |
| source_only_transformer | 0.171 [0.161, 0.181] | 0.000 [0.000, 0.000] | n/a | 10 |
| source_only_xgboost | 0.226 [0.226, 0.226] | 0.297 [0.297, 0.297] | n/a | 10 |
| source_pretrained_transformer | 0.182 [0.160, 0.204] | 0.049 [-0.027, 0.126] | n/a | 10 |

## Single-factor paired contrasts

Positive favours the first-named variant (RMSE sign reversed). Holm correction is applied over the single-factor family, per scope and metric.

### Simulated target domain (held-out test)

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| grl_only − source_pretrained_transformer | AUPRC | -0.028 [-0.076, +0.019] | 0.2060 | 1.0000 | -0.43 | 10 |
| grl_only − source_pretrained_transformer | F1 | -0.024 [-0.072, +0.023] | 0.2737 | 1.0000 | -0.37 | 10 |
| grl_only − source_pretrained_transformer | RUL RMSE | -0.98 [-4.47, +2.51] | 0.5421 | 1.0000 | -0.20 | 10 |
| full_nadip − no_grl | AUPRC | +0.010 [-0.017, +0.036] | 0.4264 | 1.0000 | +0.26 | 10 |
| full_nadip − no_grl | F1 | +0.003 [-0.044, +0.050] | 0.9037 | 1.0000 | +0.04 | 10 |
| full_nadip − no_grl | RUL RMSE | +2.40 [-5.71, +10.52] | 0.5193 | 1.0000 | +0.21 | 10 |
| source_pretrained_transformer − source_only_transformer | AUPRC | +0.001 [-0.029, +0.032] | 0.9187 | 1.0000 | +0.03 | 10 |
| source_pretrained_transformer − source_only_transformer | F1 | +0.008 [-0.029, +0.044] | 0.6524 | 1.0000 | +0.15 | 10 |
| source_pretrained_transformer − source_only_transformer | RUL RMSE | +11.66 [+8.93, +14.39] | 0.0000 | 0.0000 | +3.05 | 10 |
| full_nadip − no_pretrain | AUPRC | +0.011 [-0.023, +0.046] | 0.4743 | 1.0000 | +0.24 | 10 |
| full_nadip − no_pretrain | F1 | -0.019 [-0.077, +0.039] | 0.4751 | 1.0000 | -0.24 | 10 |
| full_nadip − no_pretrain | RUL RMSE | +6.15 [-0.62, +12.93] | 0.0701 | 0.5606 | +0.65 | 10 |
| simclr_only − source_pretrained_transformer | AUPRC | -0.018 [-0.056, +0.020] | 0.3153 | 1.0000 | -0.34 | 10 |
| simclr_only − source_pretrained_transformer | F1 | -0.036 [-0.075, +0.003] | 0.0659 | 0.5274 | -0.66 | 10 |
| simclr_only − source_pretrained_transformer | RUL RMSE | -1.42 [-4.52, +1.68] | 0.3277 | 1.0000 | -0.33 | 10 |
| full_nadip − no_simclr | AUPRC | -0.002 [-0.037, +0.033] | 0.9169 | 1.0000 | -0.03 | 10 |
| full_nadip − no_simclr | F1 | +0.018 [-0.032, +0.067] | 0.4461 | 1.0000 | +0.25 | 10 |
| full_nadip − no_simclr | RUL RMSE | -1.71 [-5.35, +1.94] | 0.3164 | 1.0000 | -0.34 | 10 |
| full_nadip − no_3w_espset | AUPRC | +0.035 [+0.003, +0.067] | 0.0367 | 0.2570 | +0.78 | 10 |
| full_nadip − no_3w_espset | F1 | +0.002 [-0.043, +0.047] | 0.9363 | 1.0000 | +0.03 | 10 |
| full_nadip − no_3w_espset | RUL RMSE | -3.98 [-9.27, +1.31] | 0.1229 | 0.7375 | -0.54 | 10 |
| grl_weibull − grl_only | AUPRC | +0.074 [+0.030, +0.118] | 0.0044 | 0.0350 | +1.19 | 10 |
| grl_weibull − grl_only | F1 | +0.061 [+0.006, +0.115] | 0.0329 | 0.2964 | +0.80 | 10 |
| grl_weibull − grl_only | RUL RMSE | -5.64 [-12.47, +1.20] | 0.0948 | 0.6638 | -0.59 | 10 |
| full_nadip − no_weibull | AUPRC | +0.062 [+0.031, +0.094] | 0.0016 | 0.0146 | +1.40 | 10 |
| full_nadip − no_weibull | F1 | +0.066 [+0.015, +0.116] | 0.0162 | 0.1619 | +0.93 | 10 |
| full_nadip − no_weibull | RUL RMSE | +0.06 [-4.41, +4.52] | 0.9783 | 1.0000 | +0.01 | 10 |
| full_nadip − no_xgb | AUPRC | +0.041 [+0.025, +0.057] | 0.0003 | 0.0028 | +1.82 | 10 |
| full_nadip − no_xgb | F1 | +0.031 [-0.039, +0.102] | 0.3406 | 1.0000 | +0.32 | 10 |
| full_nadip − no_xgb | RUL RMSE | +2.47 [+1.48, +3.46] | 0.0003 | 0.0029 | +1.78 | 10 |

### All held-out test rows

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| grl_only − source_pretrained_transformer | AUPRC | -0.023 [-0.061, +0.015] | 0.2001 | 1.0000 | -0.44 | 10 |
| grl_only − source_pretrained_transformer | F1 | -0.007 [-0.031, +0.018] | 0.5534 | 1.0000 | -0.19 | 10 |
| grl_only − source_pretrained_transformer | RUL RMSE | -0.76 [-2.84, +1.32] | 0.4297 | 1.0000 | -0.26 | 10 |
| full_nadip − no_grl | AUPRC | +0.010 [-0.027, +0.046] | 0.5600 | 1.0000 | +0.19 | 10 |
| full_nadip − no_grl | F1 | +0.001 [-0.041, +0.042] | 0.9703 | 1.0000 | +0.01 | 10 |
| full_nadip − no_grl | RUL RMSE | +1.56 [-3.77, +6.89] | 0.5242 | 1.0000 | +0.21 | 10 |
| source_pretrained_transformer − source_only_transformer | AUPRC | +0.005 [-0.021, +0.032] | 0.6608 | 1.0000 | +0.14 | 10 |
| source_pretrained_transformer − source_only_transformer | F1 | -0.011 [-0.043, +0.022] | 0.4687 | 1.0000 | -0.24 | 10 |
| source_pretrained_transformer − source_only_transformer | RUL RMSE | +6.67 [+4.86, +8.48] | 0.0000 | 0.0001 | +2.63 | 10 |
| full_nadip − no_pretrain | AUPRC | -0.013 [-0.055, +0.028] | 0.4939 | 1.0000 | -0.23 | 10 |
| full_nadip − no_pretrain | F1 | -0.025 [-0.081, +0.030] | 0.3308 | 1.0000 | -0.33 | 10 |
| full_nadip − no_pretrain | RUL RMSE | +3.73 [-0.75, +8.21] | 0.0925 | 0.6475 | +0.60 | 10 |
| simclr_only − source_pretrained_transformer | AUPRC | -0.009 [-0.045, +0.027] | 0.5872 | 1.0000 | -0.18 | 10 |
| simclr_only − source_pretrained_transformer | F1 | -0.017 [-0.048, +0.015] | 0.2620 | 1.0000 | -0.38 | 10 |
| simclr_only − source_pretrained_transformer | RUL RMSE | -0.78 [-2.62, +1.06] | 0.3642 | 1.0000 | -0.30 | 10 |
| full_nadip − no_simclr | AUPRC | -0.003 [-0.038, +0.032] | 0.8638 | 1.0000 | -0.06 | 10 |
| full_nadip − no_simclr | F1 | +0.016 [-0.027, +0.059] | 0.4198 | 1.0000 | +0.27 | 10 |
| full_nadip − no_simclr | RUL RMSE | -1.01 [-3.41, +1.40] | 0.3694 | 1.0000 | -0.30 | 10 |
| full_nadip − no_3w_espset | AUPRC | +0.037 [-0.000, +0.074] | 0.0515 | 0.3607 | +0.71 | 10 |
| full_nadip − no_3w_espset | F1 | +0.002 [-0.036, +0.040] | 0.8982 | 1.0000 | +0.04 | 10 |
| full_nadip − no_3w_espset | RUL RMSE | -2.39 [-5.76, +0.99] | 0.1439 | 0.8634 | -0.51 | 10 |
| grl_weibull − grl_only | AUPRC | +0.072 [+0.036, +0.109] | 0.0016 | 0.0143 | +1.41 | 10 |
| grl_weibull − grl_only | F1 | +0.054 [+0.007, +0.102] | 0.0286 | 0.2862 | +0.82 | 10 |
| grl_weibull − grl_only | RUL RMSE | -4.16 [-8.17, -0.14] | 0.0438 | 0.3504 | -0.74 | 10 |
| full_nadip − no_weibull | AUPRC | +0.051 [+0.018, +0.084] | 0.0072 | 0.0575 | +1.09 | 10 |
| full_nadip − no_weibull | F1 | +0.053 [+0.004, +0.102] | 0.0364 | 0.3280 | +0.78 | 10 |
| full_nadip − no_weibull | RUL RMSE | -0.11 [-2.91, +2.69] | 0.9318 | 1.0000 | -0.03 | 10 |
| full_nadip − no_xgb | AUPRC | +0.084 [+0.069, +0.099] | 0.0000 | 0.0000 | +4.04 | 10 |
| full_nadip − no_xgb | F1 | +0.050 [-0.002, +0.102] | 0.0575 | 0.4603 | +0.69 | 10 |
| full_nadip − no_xgb | RUL RMSE | +3.36 [+2.69, +4.03] | 0.0000 | 0.0000 | +3.57 | 10 |

### Source domain (held-out test)

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| grl_only − source_pretrained_transformer | AUPRC | -0.029 [-0.062, +0.005] | 0.0880 | 0.4401 | -0.60 | 10 |
| grl_only − source_pretrained_transformer | F1 | +0.009 [-0.004, +0.022] | 0.1357 | 0.8140 | +0.52 | 10 |
| grl_only − source_pretrained_transformer | RUL RMSE | -0.37 [-0.89, +0.16] | 0.1462 | 0.4846 | -0.50 | 10 |
| full_nadip − no_grl | AUPRC | +0.003 [-0.017, +0.023] | 0.7327 | 1.0000 | +0.11 | 10 |
| full_nadip − no_grl | F1 | -0.000 [-0.027, +0.026] | 0.9880 | 1.0000 | -0.00 | 10 |
| full_nadip − no_grl | RUL RMSE | +0.05 [-0.21, +0.31] | 0.6668 | 0.6668 | +0.14 | 10 |
| source_pretrained_transformer − source_only_transformer | AUPRC | -0.071 [-0.087, -0.055] | 0.0000 | 0.0000 | -3.14 | 10 |
| source_pretrained_transformer − source_only_transformer | F1 | -0.080 [-0.110, -0.050] | 0.0002 | 0.0017 | -1.92 | 10 |
| source_pretrained_transformer − source_only_transformer | RUL RMSE | -1.94 [-2.28, -1.60] | 0.0000 | 0.0000 | -4.09 | 10 |
| full_nadip − no_pretrain | AUPRC | -0.001 [-0.026, +0.024] | 0.9200 | 1.0000 | -0.03 | 10 |
| full_nadip − no_pretrain | F1 | -0.013 [-0.048, +0.021] | 0.4062 | 1.0000 | -0.28 | 10 |
| full_nadip − no_pretrain | RUL RMSE | -0.86 [-1.16, -0.56] | 0.0001 | 0.0009 | -2.07 | 10 |
| simclr_only − source_pretrained_transformer | AUPRC | -0.007 [-0.047, +0.033] | 0.7148 | 1.0000 | -0.12 | 10 |
| simclr_only − source_pretrained_transformer | F1 | +0.005 [-0.031, +0.041] | 0.7418 | 1.0000 | +0.11 | 10 |
| simclr_only − source_pretrained_transformer | RUL RMSE | +0.34 [-0.28, +0.96] | 0.2421 | 0.4846 | +0.40 | 10 |
| full_nadip − no_simclr | AUPRC | -0.012 [-0.039, +0.015] | 0.3252 | 1.0000 | -0.33 | 10 |
| full_nadip − no_simclr | F1 | -0.004 [-0.028, +0.020] | 0.7070 | 1.0000 | -0.12 | 10 |
| full_nadip − no_simclr | RUL RMSE | +0.36 [+0.17, +0.56] | 0.0022 | 0.0151 | +1.34 | 10 |
| full_nadip − no_3w_espset | AUPRC | +0.071 [+0.044, +0.097] | 0.0002 | 0.0016 | +1.90 | 10 |
| full_nadip − no_3w_espset | F1 | +0.034 [+0.004, +0.063] | 0.0291 | 0.2324 | +0.82 | 10 |
| full_nadip − no_3w_espset | RUL RMSE | +0.64 [+0.18, +1.10] | 0.0123 | 0.0735 | +0.99 | 10 |
| grl_weibull − grl_only | AUPRC | +0.070 [+0.034, +0.107] | 0.0018 | 0.0125 | +1.38 | 10 |
| grl_weibull − grl_only | F1 | +0.046 [+0.006, +0.086] | 0.0301 | 0.2324 | +0.81 | 10 |
| grl_weibull − grl_only | RUL RMSE | -1.58 [-2.85, -0.30] | 0.0209 | 0.1047 | -0.88 | 10 |
| full_nadip − no_weibull | AUPRC | +0.037 [+0.008, +0.066] | 0.0169 | 0.1011 | +0.93 | 10 |
| full_nadip − no_weibull | F1 | +0.016 [-0.011, +0.043] | 0.2121 | 1.0000 | +0.42 | 10 |
| full_nadip − no_weibull | RUL RMSE | -0.37 [-0.87, +0.12] | 0.1211 | 0.4846 | -0.54 | 10 |
| full_nadip − no_xgb | AUPRC | +0.192 [+0.173, +0.211] | 0.0000 | 0.0000 | +7.11 | 10 |
| full_nadip − no_xgb | F1 | +0.128 [+0.099, +0.157] | 0.0000 | 0.0000 | +3.16 | 10 |
| full_nadip − no_xgb | RUL RMSE | +5.02 [+4.39, +5.65] | 0.0000 | 0.0000 | +5.71 | 10 |

### CMAPSS target

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| grl_only − source_pretrained_transformer | AUPRC | +0.000 [-0.022, +0.022] | 0.9793 | 1.0000 | +0.01 | 10 |
| grl_only − source_pretrained_transformer | F1 | -0.027 [-0.083, +0.030] | 0.3158 | 1.0000 | -0.34 | 10 |
| grl_only − source_pretrained_transformer | RUL RMSE | -0.98 [-4.47, +2.51] | 0.5421 | 1.0000 | -0.20 | 10 |
| full_nadip − no_grl | AUPRC | +0.011 [-0.021, +0.044] | 0.4627 | 1.0000 | +0.24 | 10 |
| full_nadip − no_grl | F1 | -0.004 [-0.068, +0.061] | 0.9037 | 1.0000 | -0.04 | 10 |
| full_nadip − no_grl | RUL RMSE | +2.40 [-5.71, +10.52] | 0.5193 | 1.0000 | +0.21 | 10 |
| source_pretrained_transformer − source_only_transformer | AUPRC | -0.023 [-0.067, +0.022] | 0.2828 | 1.0000 | -0.36 | 10 |
| source_pretrained_transformer − source_only_transformer | F1 | +0.057 [+0.009, +0.106] | 0.0261 | 0.1784 | +0.84 | 10 |
| source_pretrained_transformer − source_only_transformer | RUL RMSE | +11.66 [+8.93, +14.39] | 0.0000 | 0.0000 | +3.05 | 10 |
| full_nadip − no_pretrain | AUPRC | -0.002 [-0.015, +0.011] | 0.7805 | 1.0000 | -0.09 | 10 |
| full_nadip − no_pretrain | F1 | -0.043 [-0.112, +0.025] | 0.1862 | 0.9308 | -0.45 | 10 |
| full_nadip − no_pretrain | RUL RMSE | +6.15 [-0.62, +12.93] | 0.0701 | 0.5606 | +0.65 | 10 |
| simclr_only − source_pretrained_transformer | AUPRC | +0.014 [-0.005, +0.032] | 0.1259 | 0.8815 | +0.53 | 10 |
| simclr_only − source_pretrained_transformer | F1 | -0.008 [-0.040, +0.023] | 0.5731 | 1.0000 | -0.18 | 10 |
| simclr_only − source_pretrained_transformer | RUL RMSE | -1.42 [-4.52, +1.68] | 0.3277 | 1.0000 | -0.33 | 10 |
| full_nadip − no_simclr | AUPRC | +0.007 [-0.013, +0.027] | 0.4572 | 1.0000 | +0.25 | 10 |
| full_nadip − no_simclr | F1 | +0.019 [-0.049, +0.087] | 0.5348 | 1.0000 | +0.20 | 10 |
| full_nadip − no_simclr | RUL RMSE | -1.71 [-5.35, +1.94] | 0.3164 | 1.0000 | -0.34 | 10 |
| full_nadip − no_3w_espset | AUPRC | -0.007 [-0.020, +0.006] | 0.2420 | 1.0000 | -0.40 | 10 |
| full_nadip − no_3w_espset | F1 | -0.066 [-0.120, -0.012] | 0.0223 | 0.1784 | -0.87 | 10 |
| full_nadip − no_3w_espset | RUL RMSE | -3.98 [-9.27, +1.31] | 0.1229 | 0.7375 | -0.54 | 10 |
| grl_weibull − grl_only | AUPRC | +0.043 [+0.028, +0.057] | 0.0001 | 0.0009 | +2.10 | 10 |
| grl_weibull − grl_only | F1 | +0.059 [+0.015, +0.102] | 0.0141 | 0.1271 | +0.96 | 10 |
| grl_weibull − grl_only | RUL RMSE | -5.64 [-12.47, +1.20] | 0.0948 | 0.6638 | -0.59 | 10 |
| full_nadip − no_weibull | AUPRC | +0.061 [+0.038, +0.084] | 0.0002 | 0.0019 | +1.89 | 10 |
| full_nadip − no_weibull | F1 | +0.082 [+0.032, +0.132] | 0.0049 | 0.0489 | +1.17 | 10 |
| full_nadip − no_weibull | RUL RMSE | +0.06 [-4.41, +4.52] | 0.9783 | 1.0000 | +0.01 | 10 |
| full_nadip − no_xgb | AUPRC | -0.014 [-0.032, +0.004] | 0.1063 | 0.8506 | -0.57 | 10 |
| full_nadip − no_xgb | F1 | -0.076 [-0.141, -0.012] | 0.0250 | 0.1784 | -0.85 | 10 |
| full_nadip − no_xgb | RUL RMSE | +2.47 [+1.48, +3.46] | 0.0003 | 0.0029 | +1.78 | 10 |

### 3W target

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| grl_only − source_pretrained_transformer | AUPRC | -0.005 [-0.028, +0.019] | 0.6775 | 1.0000 | -0.14 | 10 |
| grl_only − source_pretrained_transformer | F1 | +0.011 [-0.077, +0.100] | 0.7817 | 1.0000 | +0.09 | 10 |
| full_nadip − no_grl | AUPRC | -0.002 [-0.069, +0.066] | 0.9527 | 1.0000 | -0.02 | 10 |
| full_nadip − no_grl | F1 | -0.002 [-0.128, +0.124] | 0.9756 | 1.0000 | -0.01 | 10 |
| source_pretrained_transformer − source_only_transformer | AUPRC | +0.011 [-0.010, +0.031] | 0.2725 | 1.0000 | +0.37 | 10 |
| source_pretrained_transformer − source_only_transformer | F1 | +0.049 [-0.027, +0.126] | 0.1796 | 1.0000 | +0.46 | 10 |
| full_nadip − no_pretrain | AUPRC | +0.028 [-0.052, +0.107] | 0.4522 | 1.0000 | +0.25 | 10 |
| full_nadip − no_pretrain | F1 | +0.014 [-0.124, +0.153] | 0.8214 | 1.0000 | +0.07 | 10 |
| simclr_only − source_pretrained_transformer | AUPRC | -0.017 [-0.037, +0.003] | 0.0890 | 0.7121 | -0.60 | 10 |
| simclr_only − source_pretrained_transformer | F1 | -0.021 [-0.094, +0.052] | 0.5329 | 1.0000 | -0.21 | 10 |
| full_nadip − no_simclr | AUPRC | -0.050 [-0.134, +0.033] | 0.2078 | 1.0000 | -0.43 | 10 |
| full_nadip − no_simclr | F1 | +0.028 [-0.090, +0.147] | 0.6040 | 1.0000 | +0.17 | 10 |
| full_nadip − no_3w_espset | AUPRC | -0.022 [-0.162, +0.119] | 0.7355 | 1.0000 | -0.11 | 10 |
| full_nadip − no_3w_espset | F1 | +0.280 [+0.178, +0.383] | 0.0002 | 0.0016 | +1.95 | 10 |
| grl_weibull − grl_only | AUPRC | +0.060 [-0.005, +0.126] | 0.0653 | 0.5880 | +0.66 | 10 |
| grl_weibull − grl_only | F1 | -0.022 [-0.158, +0.113] | 0.7190 | 1.0000 | -0.12 | 10 |
| full_nadip − no_weibull | AUPRC | +0.031 [-0.052, +0.114] | 0.4152 | 1.0000 | +0.27 | 10 |
| full_nadip − no_weibull | F1 | +0.007 [-0.118, +0.131] | 0.9054 | 1.0000 | +0.04 | 10 |
| full_nadip − no_xgb | AUPRC | +0.120 [+0.053, +0.186] | 0.0028 | 0.0278 | +1.29 | 10 |
| full_nadip − no_xgb | F1 | +0.280 [+0.178, +0.383] | 0.0002 | 0.0016 | +1.95 | 10 |

## Whole-framework contrasts (several factors differ: descriptive, not component attribution)

Positive favours the first-named variant (RMSE sign reversed). 

### Simulated target domain (held-out test)

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| full_nadip − source_only_lstm | AUPRC | +0.214 [+0.173, +0.254] | 0.0000 | — | +3.75 | 10 |
| full_nadip − source_only_lstm | F1 | +0.187 [+0.146, +0.228] | 0.0000 | — | +3.28 | 10 |
| full_nadip − source_only_lstm | RUL RMSE | +31.88 [+24.58, +39.19] | 0.0000 | — | +3.12 | 10 |
| full_nadip − source_only_transformer | AUPRC | +0.065 [+0.015, +0.115] | 0.0168 | — | +0.93 | 10 |
| full_nadip − source_only_transformer | F1 | +0.050 [-0.013, +0.113] | 0.1083 | — | +0.56 | 10 |
| full_nadip − source_only_transformer | RUL RMSE | +5.56 [-0.61, +11.73] | 0.0718 | — | +0.64 | 10 |
| full_nadip − source_only_xgboost | AUPRC | +0.196 [+0.163, +0.228] | 0.0000 | — | +4.31 | 10 |
| full_nadip − source_only_xgboost | F1 | +0.137 [+0.092, +0.183] | 0.0001 | — | +2.16 | 10 |
| full_nadip − source_only_xgboost | RUL RMSE | +14.06 [+7.87, +20.25] | 0.0006 | — | +1.63 | 10 |

### All held-out test rows

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| full_nadip − source_only_lstm | AUPRC | +0.312 [+0.276, +0.347] | 0.0000 | — | +6.32 | 10 |
| full_nadip − source_only_lstm | F1 | +0.190 [+0.153, +0.227] | 0.0000 | — | +3.66 | 10 |
| full_nadip − source_only_lstm | RUL RMSE | +21.79 [+16.91, +26.67] | 0.0000 | — | +3.19 | 10 |
| full_nadip − source_only_transformer | AUPRC | +0.121 [+0.066, +0.175] | 0.0007 | — | +1.58 | 10 |
| full_nadip − source_only_transformer | F1 | +0.069 [+0.016, +0.121] | 0.0162 | — | +0.93 | 10 |
| full_nadip − source_only_transformer | RUL RMSE | +4.06 [+0.07, +8.05] | 0.0470 | — | +0.73 | 10 |
| full_nadip − source_only_xgboost | AUPRC | +0.147 [+0.108, +0.185] | 0.0000 | — | +2.72 | 10 |
| full_nadip − source_only_xgboost | F1 | +0.123 [+0.082, +0.163] | 0.0001 | — | +2.16 | 10 |
| full_nadip − source_only_xgboost | RUL RMSE | +8.69 [+4.77, +12.61] | 0.0007 | — | +1.59 | 10 |

### Source domain (held-out test)

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| full_nadip − source_only_lstm | AUPRC | +0.189 [+0.128, +0.249] | 0.0001 | — | +2.22 | 10 |
| full_nadip − source_only_lstm | F1 | +0.074 [+0.018, +0.131] | 0.0158 | — | +0.94 | 10 |
| full_nadip − source_only_lstm | RUL RMSE | +0.25 [-0.76, +1.25] | 0.5919 | — | +0.18 | 10 |
| full_nadip − source_only_transformer | AUPRC | +0.153 [+0.117, +0.189] | 0.0000 | — | +3.03 | 10 |
| full_nadip − source_only_transformer | F1 | +0.094 [+0.067, +0.120] | 0.0000 | — | +2.53 | 10 |
| full_nadip − source_only_transformer | RUL RMSE | +1.64 [+1.23, +2.04] | 0.0000 | — | +2.92 | 10 |
| full_nadip − source_only_xgboost | AUPRC | +0.006 [-0.017, +0.028] | 0.5749 | — | +0.18 | 10 |
| full_nadip − source_only_xgboost | F1 | +0.001 [-0.019, +0.022] | 0.8882 | — | +0.05 | 10 |
| full_nadip − source_only_xgboost | RUL RMSE | -2.26 [-2.74, -1.78] | 0.0000 | — | -3.39 | 10 |

### CMAPSS target

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| full_nadip − source_only_lstm | AUPRC | +0.241 [+0.177, +0.305] | 0.0000 | — | +2.68 | 10 |
| full_nadip − source_only_lstm | F1 | +0.213 [+0.173, +0.254] | 0.0000 | — | +3.76 | 10 |
| full_nadip − source_only_lstm | RUL RMSE | +31.88 [+24.58, +39.19] | 0.0000 | — | +3.12 | 10 |
| full_nadip − source_only_transformer | AUPRC | +0.027 [-0.025, +0.079] | 0.2644 | — | +0.38 | 10 |
| full_nadip − source_only_transformer | F1 | +0.005 [-0.082, +0.092] | 0.8964 | — | +0.04 | 10 |
| full_nadip − source_only_transformer | RUL RMSE | +5.56 [-0.61, +11.73] | 0.0718 | — | +0.64 | 10 |
| full_nadip − source_only_xgboost | AUPRC | +0.276 [+0.264, +0.287] | 0.0000 | — | +17.35 | 10 |
| full_nadip − source_only_xgboost | F1 | +0.187 [+0.141, +0.234] | 0.0000 | — | +2.86 | 10 |
| full_nadip − source_only_xgboost | RUL RMSE | +14.06 [+7.87, +20.25] | 0.0006 | — | +1.63 | 10 |

### 3W target

| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |
|---|---|---|---|---|---|---|
| full_nadip − source_only_lstm | AUPRC | +0.090 [-0.002, +0.182] | 0.0552 | — | +0.70 | 10 |
| full_nadip − source_only_lstm | F1 | +0.196 [+0.013, +0.379] | 0.0381 | — | +0.77 | 10 |
| full_nadip − source_only_transformer | AUPRC | +0.122 [+0.049, +0.196] | 0.0044 | — | +1.19 | 10 |
| full_nadip − source_only_transformer | F1 | +0.280 [+0.178, +0.383] | 0.0002 | — | +1.95 | 10 |
| full_nadip − source_only_xgboost | AUPRC | +0.068 [-0.004, +0.140] | 0.0616 | — | +0.67 | 10 |
| full_nadip − source_only_xgboost | F1 | -0.017 [-0.119, +0.086] | 0.7206 | — | -0.12 | 10 |

## What each contrast changes

- `full_nadip − source_only_lstm`: model family and all framework components
- `full_nadip − source_only_transformer`: all framework components at once
- `full_nadip − source_only_xgboost`: model family and all framework components
- `grl_only − source_pretrained_transformer`: domain-adversarial alignment (brings unlabelled target rows into stage 3)
- `full_nadip − no_grl`: domain-adversarial alignment (binary and dataset discriminators behind the GRL)
- `source_pretrained_transformer − source_only_transformer`: stage-1 source self-supervised pretraining (including the early lower-layer freeze it enables)
- `full_nadip − no_pretrain`: stage-1 source self-supervised pretraining (including the early lower-layer freeze it enables)
- `simclr_only − source_pretrained_transformer`: SimCLR on unlabelled target rows
- `full_nadip − no_simclr`: SimCLR: stage-2 pretraining and the stage-3 contrastive term
- `full_nadip − no_3w_espset`: 3W training and target rows (CMAPSS-only training; ESPset is not in this corpus)
- `grl_weibull − grl_only`: Weibull-PH head
- `full_nadip − no_weibull`: Weibull-PH: survival loss, stage-4 fit and Weibull RUL read-out (linear head instead)
- `full_nadip − no_xgb`: stage-5 XGBoost ensemble
