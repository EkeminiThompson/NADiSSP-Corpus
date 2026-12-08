# NADiP Web application

React + TypeScript + Vite + Ant Design frontend for the FastAPI inference service.

## Run locally

```bash
cd web
cp .env.example .env
# Set VITE_API_URL to the reachable FastAPI base URL.
npm install
npm run dev
```

The frontend reads `VITE_API_URL` directly. It does not use a Vite development proxy.

## Input format

Upload a CSV with one column for each channel returned by `GET /schema`. Column order is flexible; names must match the selected dataset's channel names (case-insensitive). A timestamp column may be included and is ignored. The application uses the latest model window (normally 50 rows). Empty cells are sent as null and processed by the backend's training-matched forward-fill, clipping and normalisation.

Use **Download blank CSV template** to obtain a file with the exact channel headers and required number of rows.

## Model-output scope

The current ONNX serving artifact contains the transformer + Weibull neural component. The stage-5 XGBoost ensemble is not embedded in the ONNX artifact. The UI explicitly displays this boundary and does not present the endpoint as full-ensemble NADiP inference.

The interface is a research prototype, not a certified industrial safety system or field-validated maintenance decision tool.
