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

Upload a CSV with one column for each channel returned by `GET /schema`. Column order is flexible; names must match the selected dataset's channel names (case-insensitive). A timestamp column may be included and is ignored. The application uses the latest model window (50 rows for the committed checkpoint). Rows must be ordered chronologically from oldest to newest; the app preserves file order and does not sort by timestamps. Empty cells are sent as null and handled by the backend's causal forward-fill, fitted IQR clipping and z-score normalisation.

Use **Download blank CSV template** to obtain a file with the exact channel headers and required number of rows.

## Inference modes

The default application deployment uses the **full NADiP runtime**, loading both stage-four transformer-Weibull weights and the stage-five XGBoost ensemble. The API reports this mode in `/model-info`; the UI displays ensemble and neural-only fault probabilities separately.

The optional ONNX runtime contains only the transformer-Weibull neural component. It does not include stage-five XGBoost and is labelled accordingly in the UI.

This is a research prototype, not a certified industrial safety system or a field-validated maintenance decision tool.
