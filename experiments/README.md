# Experiment outputs (never overwritten; add new versioned directories)

| Directory | Content | Scale |
|---|---|---|
| 20261205_reduced_cpu_ablation_v1 | manifest, 140 per-seed records, test predictions, aggregate, seed completion | reduced |
| 20261205_reduced_group_bootstrap_v1 | test-group resampling of paired contrasts | reduced |
| 20261205_objective1_diagnostics_v1 | input and representation shift, prevalence, missingness | reduced |
| 20261205_window_variability_v1 | within-window variation check | corpus only |
| 20261205_reduced_report_v1 | generated tables (md/json) and figures | reduced |
| 20261205_ai4i_static_v1 | static AI4I benchmark, 10 seeds | separate |
| 20261205_full_scale_cost_estimate | CPU planning estimate, not a result | n/a |

Verify any directory with `cd <dir> && sha256sum -c SHA256SUMS`. No directory contains a full-scale result.
