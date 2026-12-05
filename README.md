# NADiSSP-Corpus: NADIP (Nigerian-Adapted Domain-Invariant Prognostics)

Code for the dissertation's methodology (Chapters 3-4). **Nothing in this repository hard-codes a result.**
Every number in a table is produced by running the pipeline; `docs/ALIGNMENT.md` maps each dissertation
section/table to the code that implements it and lists where the document disagrees with itself.

## Current research and execution status (5 December 2026)

The repository is in an evidence-consolidation and deployment-validation phase. The results below are
the current recorded results, not a claim that every dissertation objective or validation gate is complete.

### Completed and recorded

- **Corpus integrity:** the candidate corpus contains 24,000 windows (10,000 source; 14,000 target),
  with 50-step windows and 41 input slots. The reconstructed corpus/config fingerprint was checked
  against the recorded expected fingerprint and matched.
- **Target-parent audit:** all 14,000 target rows were checked; 7,351 unique source-parent rows were
  identified, with parent indices and dataset/group/split consistency checks passing.
- **Objective 1 input-space diagnostic:** the composite MMD diagnostic is 0.4101081572. It is one
  fixed-corpus descriptive measurement, not a multi-seed estimate. The separately reported
  stressor-seed sensitivity contains seven seed-dependent summaries. The reported MMD reduction
  from 0.3123 to 0.2538 is 18.7%.
- **Three-seed held-out evaluation:** the current exploratory full-NADIP target results are AUPRC
  0.464 (SD 0.078), F1 0.483 (SD 0.031), and CMAPSS-only RUL RMSE 38.53 (SD 5.73).
  Source-only comparison results are AUPRC 0.430, F1 0.406, and RUL RMSE 43.57.
  The paired three-seed confidence intervals include zero for all three comparisons; these results
  do not establish a statistically reliable improvement.
- **Implementation safeguards:** CPU benchmark and deployment-simulation outputs can be directed
  to isolated output directories. Existing files are not overwritten unless the explicit
  `--overwrite-output` flag is supplied.

### Still in progress / limitations

- The protocol configures ten seeds, but only three completed evaluation seeds are currently
  recorded. Treat the results as exploratory; the ten-seed evaluation is not complete.
- Paired group-bootstrap confidence intervals for model differences remain outstanding. Existing
  marginal/cluster summaries are not a substitute for a paired group-bootstrap comparison.
- The three-seed NADIP-versus-source-only comparison changes multiple components; it is not a
  component-isolating causal ablation.
- Objective 4 deployment simulation, host CPU latency/memory measurement, and ONNX export/parity
  still require successful execution and archived outputs on the target host. ONNX export covers
  the neural component, not the complete XGBoost-plus-neural pipeline.
- Historical checkpoint files do not all have provenance sidecars. A matching reconstructed
  corpus/config fingerprint does not independently prove the exact Git commit that produced every
  historical weight file.
- The Nigerian target domain is benchmark-derived and stressor-simulated. No ethics-approved,
  operator-supplied Nigerian facility telemetry has yet established external field validity.
  Simulated robustness is not field validation.
- The economic model remains a scenario analysis; zero default deployment CAPEX/OPEX and assumed
  incident-reduction efficacy must not be presented as measured commercial savings.

### Next reproducible deployment check

After pulling the current `main` branch and confirming the configured checkpoint files exist, run
the following from the repository root. This uses existing checkpoints; it does not train a model.
The dated output directory keeps this run separate from prior results and refuses accidental overwrite.

```bash
python scripts/deployment_sim.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --output-dir results/objective4_deployment_final_20261205 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

Expected report: `results/objective4_deployment_final_20261205/deployment.json`.
If the required checkpoint is absent, stop and record the missing artifact; do not silently retrain
or substitute a different checkpoint. If the output already exists, choose a new dated directory
rather than overwriting it.

## What the pipeline does

| Stage | Code | Dissertation |
|---|---|---|
| Stage 1 hybrid masked reconstruction + SimCLR pretraining on source TRAIN windows | `src/training/runner.py` | New explicit transfer-learning stage |
| Load CMAPSS FD001-4 and 3W 2.0.0 into the temporal corpus (AI4I and ESPset are separate modality experiments) | `src/data/loaders.py` | §3.4, Table 3.6b |
| Unified 41-slot channel vector, per-dataset blocks | `src/data/schema.py` | §3.4 |
| Stratified sampling (min cell 30; 3W >= 70% real), group-wise splits (3W uses multi-label whole-group coverage repair for event classes and real/simulated provenance represented by at least three independent groups) | `src/data/sampling.py`, `corpus.py` | Tables 3.8, 3.13 |
| Five time-series stressors (humidity, dropout, corrosion, sampling, wave), applied by sensor role | `src/data/augmentation.py` | §3.4.3 |
| Stage 2 target-domain SimCLR (NT-Xent, tau 0.5, physics-informed views) | `src/training/runner.py` | §3.10 |
| Stage 3 joint binary source/target GRL + dataset-level heterogeneous adversarial alignment | `src/training/runner.py` | §3.10 |
| Stage 4 Weibull-modulated proportional-hazards head | `src/models/nadip.py` | eq. 6 |
| Stage 5 XGBoost ensemble on frozen embeddings + interpretable features | `src/training/runner.py` | §3.10 |
| 12 variants / ablations, 10 seeds, paired t, Cohen's d_z, 95% CI | `src/training/variants.py`, `src/evaluation/stats.py` | Tables 4.3-4.4 |
| MMD, Sinkhorn W1, per-channel W1, permutation test, discriminator, t-SNE silhouette | `src/evaluation/diagnostics.py` | §4.2 |
| TreeSHAP (native XGBoost `pred_contribs`) | `src/evaluation/explain.py` | §4.6 |
| Monte-Carlo economics | `src/evaluation/economic.py` | Table 4.9a |
| Packet loss, outage drift + buffered EWC, ONNX parity/INT8/latency | `src/evaluation/deployment.py` | §4.8-4.10 |
| FastAPI service, edge-cache fallback, feedback buffer; Docker | `src/serving/app.py`, `Dockerfile` | Table 3.15b |

Key protocol rules, all enforced by tests: splits are by **group (unit/well/series), never by window**; the
normaliser is fitted on clean source *train* windows only; 30% of target labels are kept and 70% stripped;
stressors are applied only to sensors whose role matches the stressor. When a configured target quota exceeds
its source count, target views are sampled with replacement and retain their exact source-parent mapping. These
are repeated augmented views, not extra independent assets; the audit reports parent reuse. The 8–20% training
failure-prevalence gate is calculated on source-training rows only, matching the source-only task loss.

**Target-domain interpretation.** The Nigerian target domain in the default experiment is generated by applying the configured stressors to held-out benchmark windows. It is a reproducible *simulation of selected Nigerian-relevant conditions*, not telemetry collected from Nigerian facilities and not independent local field validation. The clean source window and all of its augmented target views remain in the same group-level split to prevent a unit from crossing train/validation/test boundaries. Objective 1's per-stressor metrics are generated with controlled single-stressor counterfactuals on the same clean source windows; observed stressor co-occurrence in the mixed target corpus is reported separately. These are simulated perturbation effects, not causal estimates from field observations.

**RUL target provenance.** CMAPSS provides run-to-failure cycle histories and official test RUL values, so it is the current validated RUL source. 3W is used for event classification only. AI4I is a static tabular product-instance dataset and is deliberately excluded from temporal windows; it is evaluated separately with a tabular classifier. ESPset is frequency-domain fault data and is also evaluated separately. Neither AI4I nor 3W nor ESPset supplies RUL ground truth. Consequently, report RUL RMSE with its valid-CMAPSS sample count. The Weibull likelihood uses a persisted binary survival indicator: known residual-life targets at or below the configured RUL cap are observed events (1), while targets above the cap are right-censored at the cap (0). Rows without RUL are excluded. The three-class event_class health/stratification label is never used as a survival indicator. The primary F1 operating threshold is calibrated on source-validation rows only. A secondary sensitivity result calibrates on the retained target-validation labels (30% by default); it is reported separately and is not the primary label-free target evaluation.


## Methodology audit

See [docs/METHODOLOGY_AUDIT.md](docs/METHODOLOGY_AUDIT.md) for the corrected dataset boundaries, survival semantics, group-split rules, missing-data handling and validation-threshold protocol.

## Data layout

Datasets are not redistributed. Put them under `data/raw/` (or pass `--raw-dir`):

```
data/raw/CMAPSS/{train,test,RUL}_FD00{1..4}.txt
data/raw/AI4I/ai4i2020.csv
data/raw/3W/dataset/<class>/{WELL-*,SIMULATED_*,DRAWN_*}.parquet     # petrobras/3W v2.0.0; DRAWN_* are skipped
```

`python scripts/download_datasets.py` fetches what is scriptable (3W sparse clone) and says where to put the rest;
`--verify` prints SHA-256 sums so a run can be tied to exact files.

**AI4I 2020 is a separate tabular benchmark.** Each row describes one product instance, not a time-ordered history. Run `python scripts/ai4i_experiment.py` to train/evaluate a stratified XGBoost classifier with a validation-selected F1 threshold and a bootstrap interval on the held-out test instances. UDI, Product ID and the TWF/HDF/PWF/OSF/RNF failure-mode columns are excluded from predictors to prevent identifier or label leakage. AI4I provides machine-failure classification labels, not RUL, and its results are not described as temporal NADiP domain adaptation. The draft's sabotage stressor was assigned only to AI4I; it is therefore not counted among the five temporal stressors until a separate static-row corruption protocol is specified and evaluated.

**ESPset is frequency-domain data.** NINFA-UFES/ESPset publishes `spectrum.csv` (6,032 vibration spectra x
12,103 frequency bins, 1X at column 3003) and `features.csv` (`esp_id`, `label`, summary features). There is no time
axis and no pressure/current/temperature channel, so it is **not** part of the default time-series corpus
(`data.datasets` omits it). Put both files in `data/raw/ESPset/`. Label names are not assumed: set
`espset.normal_labels` to the label(s) meaning "no fault"; loading stops and lists the labels if none match.
What the real files look like (checked against a user's copy): `features.csv` is `;`-separated with columns
`id;esp_id;label;median(8,13);rms(98,102);median(98,102);peak1x;peak2x;a;b` (6,032 rows, 11 pumps `esp_id` 0-10,
labels Normal 4,801 / Unbalance 576 / Faulty sensor 295 / Rubbing 290 / Misalignment 70); `spectrum.csv` is `;`-separated
with **no header** (reading it with defaults silently drops the first spectrum and gives 6,031 rows). Row *i* of one
file is taken to describe row *i* of the other (`id` equals the row index); the loader checks the row counts match.
Row order within a pump is **not** a timeline, so no RUL or time-to-failure is derived from ESPset.
This rule also applies to legacy ESPset-like CSVs: fault labels are classification targets only and
`has_rul` remains false for every ESPset unit.
Decisions for you: "Faulty sensor" is a measurement fault, not a pump fault; drop it with
`espset.exclude_labels: ["Faulty sensor"]` if you want pump faults only (it is kept by default and reported as a class).
With only 11 pumps, group-wise splits have wide variance: read the spread across the repeated splits, not one number.

Two opt-in uses, which the paper must describe as what they are:

1. **Separate spectral experiment** (`python scripts/espset_experiment.py`, also run by `run_all.py` when the files
   exist). Fault-vs-normal and fault-class diagnosis with (a) `features.csv` + XGBoost, (b) the pooled spectrum +
   XGBoost, (c) a 1-D CNN over the spectrum with per-bin standardisation and (d) the same CNN with per-spectrum
   standardisation (removes each pump's overall amplitude level). Default protocol is **leave-one-pump-out** (11 folds,
   every pump held out once; a few other pumps choose the threshold / early-stop; nothing from a test pump is seen in
   training). Held-out predictions are pooled; confidence intervals come from a *cluster bootstrap over pumps*
   (spectra of one pump are not independent); models are compared with a paired test on per-pump AUPRC. The report
   (`results/espset/lopo/tables.md`) also gives per-class precision/recall/F1, per-pump AUPRC, the CNN training
   curves (in `fold_pump*.json`) and the share of predictions per class, so a model that predicts one class is
   visible. `--protocol repeated` gives the older repeated random group-wise splits. Report it in its own table, as a
   frequency-domain result. With the real label counts, Misalignment exists in only two pumps (4 and 9), so its
   per-class numbers rest on two pumps and must be reported with that caveat.
2. **Unified-model frequency sweep** (`data.datasets: [cmapss, w3, espset]` and `espset.mode: bands`). Each
   spectrum becomes 50 frequency bands (mean and max log-amplitude in two vibration channels). The steps are
   frequency bands, not time. The corpus builder detects this modality and forces the actual ESPset target count
   to zero, even if a positive target count is requested; it also records `input_axis=frequency` and applies no
   time-domain stressors. ESPset therefore contributes source-domain fault-classification windows only in this
   opt-in path; it does **not** provide an ESPset target domain for GRL/SimCLR adaptation, and it has no RUL.
   Describe it as a "frequency-sweep input", never as a time series or as evidence of cross-domain adaptation
   into ESPset. A dedicated spectral adaptation pathway remains future work.

The `no_3w_espset` ablation removes 3W (and ESPset when present) from training; state which datasets were present.

**3W notes (checked against the real v2.0.0 files).** Classes are 0 (normal), 1-9 (events) and 101-109
(transients). Only the seven Table 3.6b sensors are used. Several are mostly absent in real wells
(P-JUS-CKGL ~37% coverage, QGL ~28%); interior gaps are forward-filled, leading gaps are zero-initialised, and fully missing channels become 0. Some event
types have almost no real series (e.g. class 5: 11 real vs 439 simulated), so the 70%-real floor cannot hold in
every cell. The achieved fraction is written to `corpus_meta.json` (`real_fraction_source`) and should be reported from each actual build.
Rows whose `class` is `<NA>` are unlabelled: they break the sequence into contiguous labelled segments, and no window crosses an unlabelled interval.

## Running

```bash
pip install -r requirements.txt
python scripts/prepare_corpus.py --set paths.processed_dir=data/processed_candidate_v2  # preserve existing processed corpus
python scripts/audit_corpus.py --processed-dir data/processed_candidate_v2  # integrity/leakage audit
python scripts/ai4i_experiment.py           # separate AI4I static-tabular benchmark
python scripts/run_ablation.py --seeds 10 --set paths.processed_dir=data/processed_candidate_v2  # all variants x 10 seeds
python scripts/evaluate.py --set paths.processed_dir=data/processed_candidate_v2  # diagnostics, SHAP, statistics
python scripts/run_economics.py             # mean target AUPRC + seed-uncertainty scenarios
python scripts/deployment_sim.py --set paths.processed_dir=data/processed_candidate_v2  # target-only packet loss, outage, ONNX, host latency
python scripts/make_figures.py
python scripts/run_all.py --set paths.processed_dir=data/processed_candidate_v2 --seeds 10  # build, audit, experiments; preserves old corpus
python scripts/run_all.py --config configs/smoke.yaml --raw-dir <fixtures>   # plumbing check only
python -m pytest -q tests                   # complete synthetic-fixture regression suite
```

Config lives in `configs/nadip.yaml` (every value is commented with its section/table); override with
`--set a.b=c`. Resumable: each stage checkpoints and `--force` recomputes.

## Measured vs projected

* **Measured by this code when run:** input/embedding divergence, AUPRC/F1/RMSE, target-domain ablations, SHAP,
  forward-fill/zero-fill packet-loss sensitivity, simulated outage recovery, ONNX parity, and latency *on the host that runs it*.
* **Projected, not measured:** latency on the Table 4.10 edge devices (Jetson, Raspberry Pi etc.) and anything
  involving a live Nigerian facility. The economic model is a simulation whose incident reduction is
  `efficacy (0.70) x measured AUPRC`; deployment capex/opex default to 0 until you set them.
* **Data and artifact availability:** raw benchmark data are excluded and automated tests use synthetic
  fixtures. Research outputs are generated under the configured local `results/` directories; do not assume
  every local result or checkpoint is committed. Archive the exact configuration, seed list, checkpoint
  provenance, and generated report alongside any result cited in the dissertation. ESPset remains a separate
  frequency-domain experiment and must be reported from its own archived fold-level and summary outputs.

## Where the document disagrees with itself

Explicit choices are listed in `docs/ALIGNMENT.md`. The objective-by-objective evidence gate is in `docs/OBJECTIVE_COMPLETION_MATRIX.md`. The two that affect reported numbers:

1. **Table 4.9b cannot be reproduced from Table 4.9a.** Using 4.9a's own parameters, a reactive 5-year TCO
   comes to about $108M and the NPV of the intervention to about $189M (about $156M for a 40% incident
   reduction), against the $456M TCO / $892M NPV / ">$550M" quoted. The code reports what the model gives.
2. **Kinetics-400 is not used.** It is a human-action video dataset and no compatible checkpoint matches this temporal sensor Transformer. The primary transfer-learning path is self-supervised industrial time-series pretraining on source-domain TRAIN windows only. The `no_pretrain` ablation removes this source-pretraining stage while retaining the downstream target-adaptation stages; it is not a model with no learning before supervised fine-tuning. See [docs/INDUSTRIAL_PRETRAINING_PROTOCOL.md](docs/INDUSTRIAL_PRETRAINING_PROTOCOL.md).

`dissertation_updates/*.txt` are earlier drafts of dissertation text and still contain the unreproducible
figures ($892M NPV, AUPRC 0.54 to 0.85, "first published"); they were not edited and should be revised
once the full run exists.
