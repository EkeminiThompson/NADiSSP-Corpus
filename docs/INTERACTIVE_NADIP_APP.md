# NADiP interactive inference application

This repository includes a React + TypeScript + Ant Design frontend and a FastAPI backend that can serve the **full trained NADiP model**, including the transformer-Weibull neural component and the stage-five XGBoost ensemble.

## Architecture

- `web/`: React + TypeScript + Vite + Ant Design interface.
- `src/serving/app.py`: FastAPI service exposing `/health`, `/schema`, `/model-info`, `/predict` and `/feedback`.
- `scripts/export_serving_model.py`: packages a provenance-bearing trained checkpoint directory for inference.
- `models/`: local runtime bundle, ignored by Git and mounted read-only into the API container.

The full runtime applies causal forward fill, source-fitted IQR clipping, source-fitted z-score normalisation and dataset-specific channel mapping before running the trained neural model and XGBoost ensemble. The frontend reads the exact dataset channel schema and sequence length from the API.

## 1. Export the trained checkpoint bundle

The repository includes a provenance-bearing seed-42 `full_nadip` run:

```text
checkpoints/nadip_mac_cpu_multiseed/full_nadip/seed42/8feca1f4694f1847/
```

From the repository root, run:

```bash
python scripts/export_serving_model.py
```

This creates the local `models/` bundle:

- `run_metadata.json` — exact run configuration and fitted corpus metadata.
- `stage4_weibull.pt` — trained neural model checkpoint.
- `stage5_xgb.joblib` — trained XGBoost ensemble.
- `corpus_meta.json` — fitted preprocessing metadata.
- `nadip.onnx` — optional transformer-Weibull neural-only ONNX graph.
- `model_manifest.json` — source run, SHA-256 hashes and ONNX numerical-parity results.

The exporter validates the run identity, loads the neural and XGBoost stages, verifies the ONNX numerical parity, and copies the complete runtime bundle. It does not retrain the model and does not need raw or processed data.

For another checkpoint, pass its exact run directory and seed:

```bash
python scripts/export_serving_model.py \
  --run-dir checkpoints/nadip_mac_cpu_multiseed/full_nadip/seed43/<config-id> \
  --seed 43
```

The selected run directory must contain `run_metadata.json`, `stage4_weibull.pt` and `stage5_xgb.joblib`.

## 2. Run the full backend locally

Install the serving dependencies:

```bash
pip install -r requirements-serve.txt
```

Start the full PyTorch + XGBoost runtime:

```bash
NADIP_RUNTIME=full \
NADIP_RUN_DIR=models \
NADIP_CORS_ORIGINS=http://localhost:5173 \
uvicorn --factory src.serving.app:create_app --host 0.0.0.0 --port 8000
```

API documentation: `http://localhost:8000/docs`.

The optional lightweight ONNX path can be started with:

```bash
NADIP_RUNTIME=onnx \
NADIP_MODEL=models/nadip.onnx \
NADIP_META=models/corpus_meta.json \
uvicorn --factory src.serving.app:create_app --host 0.0.0.0 --port 8000
```

The ONNX path serves the transformer-Weibull neural component only. It does not include stage-five XGBoost. The API reports the active runtime and model scope in `/health` and `/model-info`.

## 3. Run the frontend

In another terminal:

```bash
cd web
cp .env.example .env
# Set VITE_API_URL to the reachable FastAPI base URL.
npm install
npm run dev
```

Open `http://localhost:5173`.

The frontend reads `VITE_API_URL` directly and does not use a Vite proxy. The API must allow the frontend's exact origin through `NADIP_CORS_ORIGINS`.

## 4. Use the application

1. Confirm the API status shows **CONNECTED**.
2. Select a dataset present in the trained checkpoint metadata.
3. Enter an asset identifier.
4. Download the blank CSV template or upload a CSV with one column for every required sensor channel.
5. Provide at least the model's configured number of rows (50 for the committed seed-42 run). If more rows are provided, the latest 50 are used. Rows must already be ordered chronologically from oldest to newest; the app preserves file order and does not sort timestamps.
6. Select **Run NADiP inference**.
7. Review the ensemble fault probability, neural-only probability, data-quality status, alert tier and RUL where the dataset has RUL labels.

Column order is flexible; names must match the schema returned by `GET /schema` (case-insensitive). A timestamp column may be included and is ignored. Empty cells are sent as null and processed by the backend's causal forward-fill pipeline. Malformed windows are rejected, and a mostly missing window is marked unknown rather than healthy.


## 4.1 Export and test real benchmark sensor windows

The committed seed-42 serving checkpoint is fitted for CMAPSS and 3W temporal windows. AI4I is a separate static tabular task, and ESPset is a separate frequency-domain task; neither is accepted by this temporal serving checkpoint.

After exporting the model and confirming that the corresponding benchmark files are present under `data/raw/CMAPSS` and/or `data/raw/3W`, create local CSV windows:

```bash
python scripts/export_benchmark_sensor_windows.py \
  --raw-dir data/raw \
  --model-dir models \
  --output-dir /tmp/nadip_serving_windows
```

The exporter uses the repository's canonical dataset loaders, prefers CMAPSS test histories when available and prefers real 3W wells before simulated benchmark instances. It writes only the sensor channels (no target labels). The 3W loader applies its documented causal sensor-gap forward fill before export. The manifest records which dataset/unit and provenance were selected. If one benchmark is unavailable, the other can still be exported.

With the full API running, verify the CSVs against the native neural-plus-XGBoost ensemble:

```bash
python scripts/smoke_test_serving_csvs.py \
  --api http://127.0.0.1:8000 \
  --csv-dir /tmp/nadip_serving_windows
```

The smoke test checks API health, fitted dataset/schema compatibility, the full-runtime/XGBoost flag, a fresh prediction, and valid ensemble and neural fault probabilities. It does not treat a prediction as a ground-truth performance evaluation.

## 5. Docker Compose

After exporting the model bundle:

```bash
docker compose up --build
```

- Frontend: `http://localhost:4173`
- Full NADiP API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

The Compose service uses the full runtime and mounts `./models` read-only. For deployment, set `VITE_API_URL` at frontend build time to the public HTTPS API URL, and set `NADIP_CORS_ORIGINS` to the exact public frontend origin. Do not expose the API over plain HTTP on a public network.

## 6. Model scope and research boundaries

The default Docker/local runtime loads both the trained stage-four transformer-Weibull checkpoint and stage-five XGBoost ensemble. The optional ONNX graph is a neural-component-only alternative and is clearly labelled as such.

This is a research prototype, not a certified industrial safety system. Nigerian target conditions in the research corpus are benchmark-derived simulations, not Nigerian operator telemetry. No independent Nigerian operator field validation is claimed. Outputs are not autonomous maintenance instructions; qualified engineering review is required before operational action.

## 7. Feedback endpoint

`POST /feedback` appends a maintenance outcome to a JSONL buffer. This is a data-capture endpoint only: the service does not retrain online, update model weights, or automatically treat feedback as verified ground truth. The sample service has no built-in user authentication, tenant isolation or rate limiting. Keep it on localhost, a VPN or a trusted private network until an authentication gateway, TLS termination, request limits, audit logging and feedback-store retention controls are configured. Do not expose it as an unauthenticated public API or use it as an operational safety control.


## 8. Reproduce the real benchmark-window serving test

The committed seed-42 full checkpoint can be tested without retraining. From the repository root, export genuine local benchmark windows using the canonical loaders (the script imports repository modules, so set `PYTHONPATH=.`):

```bash
python scripts/export_serving_model.py
PYTHONPATH=. python scripts/export_benchmark_sensor_windows.py \
  --raw-dir data/raw --model-dir models \
  --output-dir /tmp/nadip_serving_windows
```

Start the full API as described above, then run:

```bash
PYTHONPATH=. python scripts/smoke_test_serving_csvs.py \
  --api http://127.0.0.1:8000 \
  --csv-dir /tmp/nadip_serving_windows
```

The validation completed on 8 December 2026 for CMAPSS FD004 (50 × 21) and Petrobras 3W WELL-00001 (50 × 7), using the native Transformer–Weibull–XGBoost runtime. See [the complete validation record](serving/REAL_BENCHMARK_CSV_INFERENCE_VALIDATION_20261208.md). The test validates serving integration, not predictive accuracy or Nigerian field performance.
