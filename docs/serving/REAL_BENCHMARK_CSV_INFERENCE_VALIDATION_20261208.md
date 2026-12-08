# Live NADiP inference validation with benchmark sensor windows

**Validation date:** 8 December 2026  
**Checkpoint:** committed seed-42 `full_nadip` checkpoint  
**Runtime:** native full NADiP — Transformer + Weibull + stage-five XGBoost  
**Environment:** GitHub Codespaces, FastAPI backend and React/Vite frontend  
**Validation type:** software integration and serving-path verification; not a model-performance or field-validation study

## Purpose

Verify that the trained checkpoint can be exported, that genuine benchmark sensor windows can be passed through the application, and that the frontend/API return predictions using the full native ensemble.

## Checkpoint export

`python scripts/export_serving_model.py` completed successfully. The exporter produced the native model bundle and optional neural-only ONNX graph. Reported ONNX parity differences were:

- RUL maximum absolute difference: `5.340576171875e-05`
- fault-probability maximum absolute difference: `7.450580596923828e-08`

The manifest identified the native runtime as including XGBoost. The ONNX graph remains neural-only and does not include XGBoost.

## Benchmark sensor windows

The repository's canonical data loaders exported the following raw sensor windows from local benchmark data. No values or labels were generated for this test.

| Input file | Dataset/source | Provenance | Window | Channels |
|---|---|---|---:|---:|
| `cmapss_FD004-test-25.csv` | NASA CMAPSS FD004 test history | Benchmark | 50 rows | 21 |
| `w3_real_WELL-00001.csv` | Petrobras 3W, WELL-00001 | Real 3W record | 50 rows | 7 |

The canonical 3W loader applies its documented causal forward-fill handling before the window is exported. These data are not Nigerian operator telemetry.

## Live API and frontend results

Both files were uploaded through the browser interface with the corresponding dataset profile selected. Both predictions were returned by fresh live API inference, with the full ensemble explicitly reported as included.

| Output | CMAPSS FD004 | Petrobras 3W |
|---|---:|---:|
| Rows/channels accepted | 50 × 21 | 50 × 7 |
| Data quality | OK | OK |
| Missing readings | 0.0% | 0.0% |
| Ensemble fault probability | 0.6093846559524536 (60.9%) | 0.17739346623420715 (17.7%) |
| Neural-only fault probability | 0.7279223799705505 (72.7%) | 0.019862765446305275 (1.9%) |
| Estimated RUL | 26.0624 cycles | Not available |
| Alert label shown | Red / high model-estimated risk | Green / lower model-estimated risk |
| Prediction source | Live API inference | Live API inference |
| XGBoost stage | Included | Included |

The API smoke test independently returned the same results and confirmed `runtime=full`, `xgboost_ensemble_included=true`, correct dataset schemas, and fresh cloud inference.

## What this validates

1. The committed seed-42 checkpoint can be exported for serving without retraining.
2. The full native Transformer–Weibull–XGBoost runtime loads successfully.
3. The application accepts two supported benchmark schemas with different channel counts.
4. The frontend dataset selector, CSV validation, upload, inference request and output rendering work for both tested profiles.
5. RUL is returned for CMAPSS and correctly absent for 3W, which has no supported RUL ground truth in this serving configuration.
6. The interface exposes the model scope and research limitations.

## Interpretation and limitations

These tests validate checkpoint export, software integration, schema handling and the live inference path. They do **not** validate predictive accuracy against known outcomes, calibration, failure detection sensitivity, maintenance benefit, cross-site generalisation or causal superiority. The displayed fault probabilities and alert tiers are model outputs, not observed failure labels or maintenance decisions. The two scores must not be compared as if they were a controlled performance comparison because they come from different datasets and asset histories.

Petrobras 3W is a Brazilian offshore benchmark, and CMAPSS is a NASA benchmark. Neither is Nigerian operator telemetry. No independent Nigerian field validation, intended edge-device validation, security qualification or production certification is claimed. The application remains a research prototype; qualified engineering review is required before any operational action.

## Reproduction

From the repository root, with the required benchmark data available locally:

```bash
python scripts/export_serving_model.py
PYTHONPATH=. python scripts/export_benchmark_sensor_windows.py \
  --raw-dir data/raw --model-dir models \
  --output-dir /tmp/nadip_serving_windows
```

Start the full API in one terminal:

```bash
NADIP_RUNTIME=full NADIP_RUN_DIR=models \
uvicorn --factory src.serving.app:create_app --host 0.0.0.0 --port 8000
```

Then run the automated API smoke test in another terminal:

```bash
PYTHONPATH=. python scripts/smoke_test_serving_csvs.py \
  --api http://127.0.0.1:8000 \
  --csv-dir /tmp/nadip_serving_windows
```

For the browser test, start the Vite frontend with `VITE_API_URL` set to the reachable API base URL, allow the exact frontend origin in `NADIP_CORS_ORIGINS`, upload each CSV with its matching profile, and run inference.

## Evidence status

**Completed:** one checkpoint export; two benchmark-window exports; two automated live API predictions; two browser-upload/live-inference tests.

**Not established:** full-scale corrected-v7/v7c confirmatory performance, independent predictive validation, Nigerian operator-field performance, edge deployment readiness or production safety.
