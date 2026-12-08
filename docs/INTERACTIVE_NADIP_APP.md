# NADiP interactive inference application

This repository now includes a React/TypeScript frontend and a FastAPI backend for inference with a trained NADiP checkpoint.

## Architecture

- `web/`: React + TypeScript + Vite + Ant Design application.
- `src/serving/app.py`: FastAPI service exposing `/health`, `/schema`, `/model-info`, `/predict` and `/feedback`.
- `scripts/export_serving_model.py`: exports a checkpoint directory into the runtime bundle.
- `models/`: local runtime artefacts (`nadip.onnx`, `corpus_meta.json`, `model_manifest.json`). This directory is ignored by Git and should be mounted read-only into the API container.

The API applies causal forward fill, the source-fitted IQR clipping and z-score normalisers, and dataset-specific channel mapping before ONNX inference. The frontend reads the exact dataset channel schema from the API. CSV column order is flexible, but every required channel must be present.

## 1. Export the committed trained checkpoint

The repository includes a provenance-bearing seed-42 `full_nadip` checkpoint at:

```text
checkpoints/nadip_mac_cpu_multiseed/full_nadip/seed42/8feca1f4694f1847/
```

Export it:

```bash
python scripts/export_serving_model.py
```

This writes three local files to `models/`:

- `nadip.onnx` — inference graph.
- `corpus_meta.json` — fitted normalisers and dataset metadata from the exact checkpoint run.
- `model_manifest.json` — checkpoint provenance, SHA-256 hashes and ONNX numerical-parity results.

For another committed seed, pass its exact run directory and matching seed, for example:

```bash
python scripts/export_serving_model.py \
  --run-dir checkpoints/nadip_mac_cpu_multiseed/full_nadip/seed43/<config-id> \
  --seed 43
```

The script requires `run_metadata.json`, `stage4_weibull.pt` and `stage5_xgb.joblib` in the selected run directory. It verifies the run identity, loads the trained neural checkpoint and XGBoost artefact, exports the ONNX graph, and rejects the export if numerical parity exceeds the tested tolerances. No retraining is performed. It does not need raw or processed data because the run metadata carries the fitted preprocessing metadata.

## 2. Run the backend

Local Python:

```bash
pip install -r requirements-serve.txt
NADIP_MODEL=models/nadip.onnx \
NADIP_META=models/corpus_meta.json \
NADIP_CORS_ORIGINS=http://localhost:5173 \
uvicorn --factory src.serving.app:create_app --host 0.0.0.0 --port 8000
```

API documentation: `http://localhost:8000/docs`.

## 3. Run the frontend

In another terminal:

```bash
cd web
cp .env.example .env
# Edit .env if the API is not at http://localhost:8000.
npm install
npm run dev
```

Open `http://localhost:5173`.

The frontend uses `VITE_API_URL` directly; it does not rely on a Vite proxy. The backend must allow the frontend's exact origin through `NADIP_CORS_ORIGINS`.

## 4. Use the application

1. Confirm the API status shows **CONNECTED**.
2. Select a dataset that appears in the API's fitted corpus metadata.
3. Enter an asset identifier.
4. Download the blank CSV template or upload a CSV with one column per required channel.
5. Provide at least the configured number of rows (50 for the committed seed-42 run). If more rows are provided, the latest 50 are used.
6. Select **Run NADiP inference**.
7. Review fault probability, data quality, alert tier and RUL where that dataset has RUL labels.

Blank CSV cells are treated as missing values. The API rejects malformed windows and does not label a mostly missing window as healthy.

## 5. Docker Compose

After exporting the model bundle:

```bash
docker compose up --build
```

- Frontend: `http://localhost:4173`
- API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

For a deployed frontend, set `VITE_API_URL` at frontend build time to the public HTTPS URL of the API. Set `NADIP_CORS_ORIGINS` to the exact public frontend origin. Do not expose the API over plain HTTP on a public network.

## 6. Important model-scope limitation

The committed full NADiP run contains the stage-5 XGBoost artefact, and the exporter loads it to verify the checkpoint package. However, the current ONNX graph exports the **transformer + Weibull neural component only**. It does not embed or execute the XGBoost ensemble. The API and UI disclose this explicitly. Do not report these predictions as full-ensemble NADiP inference.

The model is a research prototype. Its benchmark-derived Nigerian target conditions are not operator telemetry; no independent Nigerian operator field validation is claimed. Outputs are not certified safety controls or autonomous maintenance instructions. Human engineering review is required before any operational action.

## 7. Feedback endpoint

`POST /feedback` appends a maintenance outcome to a JSONL buffer. This is a data-capture endpoint only: the service does not retrain online, update model weights, or automatically treat feedback as verified ground truth. Protect the API and feedback store before exposing them beyond a trusted research environment.
