# Objective (d): validate robustness and generalisability under Nigerian operational conditions

The reviewer's concern is that (d) is only partly met unless the evidence includes independently sourced Nigerian
operational data. This repository now separates the three kinds of evidence and states what each one allows you to say.

| Evidence | Command | What it shows | What it does NOT show |
|---|---|---|---|
| Severity sweep | `python scripts/run_robustness.py --seeds 10` | AUPRC of the trained model on held-out clean source windows re-perturbed by each Table 3.9a stressor (and all together) at 0, 0.5, 1, 2, 3 × nominal magnitude; retention vs clean; paired comparison with the source-only transformer | Behaviour on real Nigerian data |
| Unseen stressors | `python scripts/run_robustness.py --seeds 3 --protocol loso` | Train on a corpus built without one stressor, test on it: does alignment transfer beyond the perturbations it saw? | Behaviour on real Nigerian data |
| Field validation | set `field_validation.*` in the config, then run the sweep command | Zero-shot AUPRC on your own independent data, threshold fixed from source validation, CI resampling whole assets, plus MMD of the field data to the clean source vs to the simulated Nigerian target | Anything if the data is not independent or has fewer than `min_assets` assets |

`report.md` states the evidence level (`none`, `simulated_only`, `independent_field_validation`) computed from what was
actually run. Use its `permitted_wording` in the dissertation. Without field data it says that field generalisability
is **not** claimed.

## What counts as independent field data
Data from Nigerian assets (any sensor, any operator) that you obtained separately from CMAPSS, AI4I and 3W and that
was not used to choose any setting in this repository. Even a small set is useful as a held-out test: a handful of
assets with at least some failure or intervention events. Put it in a CSV:

    asset_id,timestamp,whp,flowline_t,gas_lift,failure[,rul]

`failure` is 0/1 with the same meaning as in the analogue dataset (within the failure/intervention horizon).
Then set, for example:

    field_validation:
      path: data/raw/field/field.csv
      analog_dataset: w3                       # layout and normaliser the data is mapped onto
      channel_map: {whp: P-TPT, flowline_t: T-TPT, gas_lift: QGL}
      min_assets: 5
      provenance: {site: "...", operator: "...", period: "...", independent: true}

Unmapped analogue channels are set to the source mean (no information, not a fabricated value). The model is not
fitted or tuned on this file.

## Honest limits
* The 3W data is real operational data from oil wells, but Brazilian. It is the closest real evidence in the study and
  should be described as such, not as Nigerian.
* Severity values above 1 are harsher than the dissertation's nominal conditions; they test headroom, not realism.
* The `loso` comparison uses different random splits for each corpus, so it compares retention, not raw AUPRC.
* If no field data exists, state (d) as "validated under physics-informed simulated Nigerian conditions" and name field
  validation as future work. Do not write "validated on Nigerian operational data".
