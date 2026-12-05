### ESPset frequency-domain fault diagnosis: leave-one-pump-out

5737 spectra, 11 pumps (each held out once; validation pumps only choose the threshold / early-stop the CNNs). Pooled over all held-out spectra. Frequency-domain result, not a time series; do not compare it with the time-series results as if it were the same test.

Class counts: {'normal': 4801, 'Misalignment': 70, 'Rubbing': 290, 'Unbalance': 576}. Fault prevalence (AUPRC of a no-skill model): 0.163. Accuracy of always predicting the commonest class: 0.837. Excluded labels: ['Faulty sensor'].
Pumps containing each fault class: {'normal': 11, 'Misalignment': 2, 'Rubbing': 7, 'Unbalance': 11}.

| Model | AUPRC [95% cluster-bootstrap CI over pumps] | F1 (fault vs normal) | Accuracy | Macro-F1 |
|---|---|---|---|---|
| features_xgb | 0.862 [0.801, 0.917] | 0.821 | 0.929 | 0.709 |
| spectrum_xgb | 0.729 [0.612, 0.877] | 0.749 | 0.898 | 0.552 |
| spectrum_cnn | 0.284 [0.246, 0.351] | 0.340 | 0.617 | 0.264 |
| spectrum_cnn_specnorm | 0.336 [0.232, 0.574] | 0.425 | 0.596 | 0.357 |

Per-class one-vs-rest (precision / recall / F1, support):

| Model | normal | Misalignment | Rubbing | Unbalance |
|---|---|---|---|---|
| features_xgb | 0.95 / 0.98 / 0.96 (n=4801) | 0.66 / 0.56 / 0.60 (n=70) | 0.47 / 0.28 / 0.35 (n=290) | 0.92 / 0.92 / 0.92 (n=576) |
| spectrum_xgb | 0.93 / 0.96 / 0.95 (n=4801) | 0.29 / 0.06 / 0.10 (n=70) | 0.41 / 0.34 / 0.37 (n=290) | 0.84 / 0.75 / 0.79 (n=576) |
| spectrum_cnn | 0.88 / 0.70 / 0.78 (n=4801) | 0.00 / 0.00 / 0.00 (n=70) | 0.08 / 0.24 / 0.13 (n=290) | 0.12 / 0.21 / 0.15 (n=576) |
| spectrum_cnn_specnorm | 0.94 / 0.58 / 0.72 (n=4801) | 0.00 / 0.00 / 0.00 (n=70) | 0.20 / 0.78 / 0.32 (n=290) | 0.27 / 0.70 / 0.39 (n=576) |

Per-pump AUPRC (test pump held out):

| Pump | features_xgb | spectrum_xgb | spectrum_cnn | spectrum_cnn_specnorm |
|---|---|---|---|---|
| 0 | 0.980 | 0.902 | 0.377 | 0.280 |
| 1 | 0.794 | 0.695 | 0.302 | 0.555 |
| 2 | 0.952 | 0.904 | 0.384 | 0.587 |
| 3 | 0.856 | 0.849 | 0.509 | 0.619 |
| 4 | 0.800 | 0.528 | 0.264 | 0.331 |
| 5 | 0.960 | 0.961 | 0.539 | 0.766 |
| 6 | 0.899 | 0.877 | 0.401 | 0.800 |
| 7 | 0.883 | 0.960 | 0.167 | 0.308 |
| 8 | 0.991 | 0.980 | 0.230 | 0.348 |
| 9 | 0.865 | 0.792 | 0.375 | 0.462 |
| 10 | 0.581 | 0.678 | 0.224 | 0.155 |

Paired comparisons (per-pump AUPRC, n = number of pumps; plus cluster-bootstrap CI of the pooled difference):

* spectrum_xgb_vs_features_xgb: mean_diff=-0.0395, t=-1.337, p=0.2108, d_z=-0.40; pooled diff 95% CI [-0.213, -0.022]
* spectrum_cnn_vs_features_xgb: mean_diff=-0.5265, t=-13.208, p=1.18e-07, d_z=-3.98; pooled diff 95% CI [-0.631, -0.510]
* spectrum_cnn_specnorm_vs_features_xgb: mean_diff=-0.3957, t=-6.803, p=4.726e-05, d_z=-2.05; pooled diff 95% CI [-0.617, -0.311]
* spectrum_cnn_specnorm_vs_spectrum_cnn: mean_diff=0.1308, t=3.069, p=0.01187, d_z=0.93; pooled diff 95% CI [-0.052, 0.235]

Spectra per pump and class (a class held by few pumps is judged on those pumps only):

| Pump | normal | Misalignment | Rubbing | Unbalance |
|---|---|---|---|---|
| 0 | 201 | 0 | 0 | 51 |
| 1 | 644 | 0 | 46 | 34 |
| 2 | 277 | 0 | 12 | 1 |
| 3 | 347 | 0 | 56 | 6 |
| 4 | 578 | 52 | 7 | 103 |
| 5 | 614 | 0 | 79 | 58 |
| 6 | 272 | 0 | 0 | 102 |
| 7 | 612 | 0 | 0 | 72 |
| 8 | 309 | 0 | 0 | 69 |
| 9 | 308 | 18 | 22 | 73 |
| 10 | 639 | 0 | 68 | 7 |

Predicted-class share on held-out data (a model that predicts almost one class is not learning):

* features_xgb: normal 0.86, Misalignment 0.01, Rubbing 0.03, Unbalance 0.10
* spectrum_xgb: normal 0.87, Misalignment 0.00, Rubbing 0.04, Unbalance 0.09
* spectrum_cnn: normal 0.66, Misalignment 0.02, Rubbing 0.14, Unbalance 0.18
* spectrum_cnn_specnorm: normal 0.52, Misalignment 0.03, Rubbing 0.20, Unbalance 0.26