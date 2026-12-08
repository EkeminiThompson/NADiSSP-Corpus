import { useEffect, useMemo, useState } from "react";
import {
  Alert, Button, Card, Col, Descriptions, Divider, Empty, Progress, Row,
  Select, Space, Spin, Statistic, Tag, Typography, Upload, message
} from "antd";
import {
  ApiOutlined, CheckCircleOutlined, CloudUploadOutlined, DownloadOutlined,
  ExperimentOutlined, FileExcelOutlined, ReloadOutlined, WarningOutlined
} from "@ant-design/icons";
import Papa from "papaparse";

const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

type DatasetSchema = { id: string; label: string; channels: string[]; has_rul: boolean };
type ApiSchema = { window: number; datasets: DatasetSchema[] };
type ModelInfo = {
  name: string; version: string; model_file: string; model_scope: string;
  xgboost_ensemble_included: boolean; preprocessing: string; window: number;
  datasets: string[]; research_status: string; field_validated_in_nigeria: boolean;
};
type Prediction = {
  rul_cycles: number | null; rul_available: boolean; fault_probability: number; neural_fault_probability?: number | null;
  alert: "green" | "amber" | "red" | "unknown"; source: string;
  missing_fraction: number; data_quality: "ok" | "degraded" | "insufficient";
  age_hours?: number; model_scope: string; xgboost_ensemble_included: boolean;
};
type SensorWindow = Array<Array<number | null>>;

const alertMeta = {
  green: { label: "LOWER MODEL-ESTIMATED RISK", color: "success", description: "The model's estimated fault probability is below its configured alert threshold." },
  amber: { label: "ELEVATED MODEL-ESTIMATED RISK", color: "warning", description: "The model indicates a condition that warrants engineering review." },
  red: { label: "HIGH MODEL-ESTIMATED RISK", color: "error", description: "The model's configured alert criteria have been reached. Prioritise engineering assessment." },
  unknown: { label: "INSUFFICIENT DATA", color: "default", description: "The uploaded sensor window is too incomplete to issue a meaningful alert." }
} as const;

function downloadTemplate(dataset: DatasetSchema, windowSize: number) {
  const csv = [dataset.channels.join(","), ...Array.from({ length: windowSize }, () => dataset.channels.map(() => "").join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `nadip_${dataset.id}_${windowSize}_row_template.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [schema, setSchema] = useState<ApiSchema | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [loading, setLoading] = useState(true);
  const [datasetId, setDatasetId] = useState("");
  const [assetId, setAssetId] = useState("ASSET-001");
  const [sensorWindow, setSensorWindow] = useState<SensorWindow | null>(null);
  const [fileName, setFileName] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [offline, setOffline] = useState(false);
  const [error, setError] = useState("");

  const dataset = useMemo(() => schema?.datasets.find((item) => item.id === datasetId) ?? null, [schema, datasetId]);

  async function loadService() {
    setLoading(true);
    try {
      const [healthResponse, schemaResponse, modelResponse] = await Promise.all([
        fetch(`${API_BASE}/health`), fetch(`${API_BASE}/schema`), fetch(`${API_BASE}/model-info`)
      ]);
      if (!healthResponse.ok || !schemaResponse.ok || !modelResponse.ok) throw new Error("The API did not return a healthy model response.");
      const [health, nextSchema, nextModel] = await Promise.all([
        healthResponse.json(), schemaResponse.json(), modelResponse.json()
      ]);
      setSchema(nextSchema);
      setModel(nextModel);
      setApiOnline(health.status === "ok");
      setDatasetId((current) => nextSchema.datasets.some((item: DatasetSchema) => item.id === current)
        ? current : nextSchema.datasets[0]?.id ?? "");
      setError("");
    } catch (err) {
      setApiOnline(false);
      setError(err instanceof Error ? err.message : "Could not connect to the NADiP API.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { void loadService(); }, []);

  function handleCsv(file: File) {
    if (!dataset || !schema) return false;
    setError("");
    setPrediction(null);
    Papa.parse<Record<string, string>>(file, {
      header: true,
      skipEmptyLines: true,
      complete: (result) => {
        if (result.errors.length) {
          setError(`CSV parsing error: ${result.errors[0].message}`);
          return;
        }
        const headers = result.meta.fields ?? [];
        const normalized = new Map(headers.map((header) => [header.trim().toLowerCase(), header]));
        const missing = dataset.channels.filter((channel) => !normalized.has(channel.toLowerCase()));
        if (missing.length) {
          setError(`CSV is missing required channel columns: ${missing.join(", ")}`);
          return;
        }
        if (result.data.length < schema.window) {
          setError(`This model requires ${schema.window} observations. The file contains only ${result.data.length} data rows.`);
          return;
        }
        const selectedRows = result.data.slice(-schema.window);
        const parsed: SensorWindow = [];
        for (let rowIndex = 0; rowIndex < selectedRows.length; rowIndex++) {
          const row = selectedRows[rowIndex];
          const values: Array<number | null> = [];
          for (const channel of dataset.channels) {
            const sourceKey = normalized.get(channel.toLowerCase())!;
            const raw = (row[sourceKey] ?? "").trim();
            if (raw === "") {
              values.push(null);
            } else {
              const value = Number(raw);
              if (!Number.isFinite(value)) {
                setError(`Invalid numeric value in row ${result.data.length - schema.window + rowIndex + 2}, channel ${channel}.`);
                return;
              }
              values.push(value);
            }
          }
          parsed.push(values);
        }
        setSensorWindow(parsed);
        setFileName(file.name);
        message.success(`Loaded the latest ${schema.window} observations from ${file.name}.`);
      }
    });
    return false;
  }

  async function runPrediction() {
    if (!dataset || !sensorWindow) {
      setError("Upload a valid sensor CSV before requesting a prediction.");
      return;
    }
    if (!assetId.trim()) {
      setError("Enter an asset identifier.");
      return;
    }
    setPredicting(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ asset_id: assetId.trim(), dataset: dataset.id, window: sensorWindow, offline })
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || `Prediction failed (HTTP ${response.status}).`);
      setPrediction(body);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setPredicting(false);
    }
  }

  const risk = prediction ? alertMeta[prediction.alert] : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark">N</div>
          <div><div className="brand-name">NADiP</div><div className="brand-subtitle">INDUSTRIAL PROGNOSTICS</div></div>
        </div>
        <Space size="middle">
          <Tag color={apiOnline ? "success" : "error"} icon={apiOnline ? <CheckCircleOutlined /> : <WarningOutlined />}>
            API {apiOnline ? "CONNECTED" : "OFFLINE"}
          </Tag>
          <Button icon={<ReloadOutlined />} onClick={() => void loadService()} loading={loading}>Refresh</Button>
        </Space>
      </header>

      <main className="main-content">
        <section className="hero">
          <div>
            <Typography.Text className="eyebrow">RESEARCH MODEL · INFERENCE WORKSPACE</Typography.Text>
            <Typography.Title level={1}>Predictive maintenance, <span>grounded in sensor data.</span></Typography.Title>
            <Typography.Paragraph className="hero-copy">
              Upload a multivariate sensor window and run the trained NADiP model, including the stage-five XGBoost ensemble when full runtime is enabled.
              The service applies the checkpoint-matched preprocessing and, in full mode, combines the transformer-Weibull model with the trained XGBoost ensemble.
            </Typography.Paragraph>
            <Space wrap>
              <Tag color="blue">Transfer learning</Tag><Tag color="purple">Domain adaptation</Tag><Tag color="cyan">RUL + fault risk</Tag>
            </Space>
          </div>
          <div className="hero-side">
            <div className="hero-side-icon"><ExperimentOutlined /></div>
            <div className="hero-side-label">MODEL STATUS</div>
            <div className="hero-side-value">{loading ? "Checking…" : apiOnline ? "Ready for inference" : "Service unavailable"}</div>
            <div className="hero-side-note">{model?.model_file ?? "Waiting for model artefact"}</div>
          </div>
        </section>

        {error && <Alert type="error" showIcon message="Action required" description={error} closable onClose={() => setError("")} className="notice" />}
        {!apiOnline && !loading && <Alert type="warning" showIcon message="Inference API is not connected" description={<>Start the backend after exporting the trained checkpoint. API URL: <code>{API_BASE}</code></>} className="notice" />}

        <Row gutter={[20, 20]} align="top">
          <Col xs={24} lg={10}>
            <Card className="workspace-card" bordered={false}>
              <div className="section-kicker">01 / INPUT</div>
              <Typography.Title level={3}>Asset sensor window</Typography.Title>
              <Typography.Paragraph type="secondary">Select the benchmark schema and upload a CSV containing the sensor channels in the required order-independent column format.</Typography.Paragraph>
              <label className="field-label">ASSET IDENTIFIER</label>
              <input className="text-input" value={assetId} onChange={(event) => setAssetId(event.target.value)} placeholder="e.g. ESP-UNIT-04" />
              <label className="field-label">DATASET / SENSOR PROFILE</label>
              <Select
                className="dataset-select"
                value={datasetId || undefined}
                onChange={(value) => { setDatasetId(value); setSensorWindow(null); setFileName(""); setPrediction(null); }}
                options={schema?.datasets.map((item) => ({ value: item.id, label: item.label })) ?? []}
                placeholder="Waiting for API schema"
                disabled={!schema}
              />
              {dataset && <div className="schema-panel">
                <div className="schema-stats"><span>{dataset.channels.length} channels</span><span>{schema?.window} time steps</span><span>{dataset.has_rul ? "RUL available" : "Fault risk only"}</span></div>
                <div className="channel-list">{dataset.channels.map((channel) => <Tag key={channel}>{channel}</Tag>)}</div>
              </div>}
              <div className="upload-panel">
                <div className="upload-icon"><FileExcelOutlined /></div>
                <Typography.Text strong>{fileName || "Upload sensor CSV"}</Typography.Text>
                <Typography.Text type="secondary" className="upload-hint">CSV only · latest {schema?.window ?? 50} rows · oldest to newest</Typography.Text>
                <Upload accept=".csv,text/csv" maxCount={1} showUploadList={false} beforeUpload={handleCsv}>
                  <Button icon={<CloudUploadOutlined />} type="primary" disabled={!dataset}>Choose CSV file</Button>
                </Upload>
                {dataset && schema && <Button type="link" icon={<DownloadOutlined />} onClick={() => downloadTemplate(dataset, schema.window)}>Download blank CSV template</Button>}
                {sensorWindow && <Tag color="success" icon={<CheckCircleOutlined />}>Validated · {sensorWindow.length} × {dataset?.channels.length}</Tag>}
              </div>
              <div className="mode-row">
                <div><Typography.Text strong>Simulate network outage</Typography.Text><div className="small-muted">Use a recent cached prediction for this asset.</div></div>
                <input type="checkbox" checked={offline} onChange={(event) => setOffline(event.target.checked)} />
              </div>
              <Button block size="large" type="primary" icon={<ExperimentOutlined />} onClick={() => void runPrediction()}
                loading={predicting} disabled={!apiOnline || !sensorWindow || !dataset} className="run-button">
                Run NADiP inference
              </Button>
              <Typography.Paragraph className="fine-print">The input must contain numeric sensor readings. Empty cells are treated as missing and handled by the trained preprocessing pipeline.</Typography.Paragraph>
            </Card>
          </Col>

          <Col xs={24} lg={14}>
            <Card className="results-card" bordered={false}>
              <div className="section-kicker">02 / MODEL OUTPUT</div>
              <Typography.Title level={3}>Condition assessment</Typography.Title>
              {!prediction && !predicting && <div className="empty-state"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="No prediction yet"><Typography.Text type="secondary">Upload a sensor window and run inference to see model outputs.</Typography.Text></Empty></div>}
              {predicting && <div className="empty-state"><Spin size="large" /><Typography.Text type="secondary">Running the trained model…</Typography.Text></div>}
              {prediction && risk && <div className="result-content">
                <div className="risk-banner">
                  <div><Tag color={risk.color}>{risk.label}</Tag><Typography.Paragraph>{risk.description}</Typography.Paragraph></div>
                  <div className="risk-indicator"><Progress type="circle" percent={Math.round(prediction.fault_probability * 100)} size={104}
                    strokeColor={prediction.alert === "red" ? "#dc4446" : prediction.alert === "amber" ? "#d89614" : prediction.alert === "green" ? "#299764" : "#9299a3"}
                    format={(percent) => <span className="risk-percent">{percent}%</span>} /><span>FAULT PROBABILITY</span></div>
                </div>
                <Row gutter={[12, 12]} className="metric-row">
                  <Col xs={12}><div className="metric-tile"><Statistic title="Estimated RUL" value={prediction.rul_available && prediction.rul_cycles !== null ? prediction.rul_cycles : "—"} precision={prediction.rul_available ? 1 : undefined} suffix={prediction.rul_available ? "cycles" : ""} /></div></Col>
                  <Col xs={12}><div className="metric-tile"><Statistic title="Missing readings" value={prediction.missing_fraction * 100} precision={1} suffix="%" /></div></Col>
                  {prediction.xgboost_ensemble_included && prediction.neural_fault_probability != null && <Col xs={12}><div className="metric-tile"><Statistic title="Neural-only risk" value={prediction.neural_fault_probability * 100} precision={1} suffix="%" /></div></Col>}
                </Row>
                <Descriptions size="small" column={1} className="prediction-details">
                  <Descriptions.Item label="Asset">{assetId}</Descriptions.Item>
                  <Descriptions.Item label="Dataset">{dataset?.label}</Descriptions.Item>
                  <Descriptions.Item label="Data quality"><Tag color={prediction.data_quality === "ok" ? "success" : prediction.data_quality === "degraded" ? "warning" : "error"}>{prediction.data_quality.toUpperCase()}</Tag></Descriptions.Item>
                  <Descriptions.Item label="Prediction source"><Tag color={prediction.source === "cloud" ? "blue" : "purple"}>{prediction.source === "cloud" ? "LIVE API INFERENCE" : `CACHED · ${prediction.age_hours?.toFixed(1)} h old`}</Tag></Descriptions.Item>
                  <Descriptions.Item label="Model component">{prediction.xgboost_ensemble_included ? "Full NADiP ensemble · Transformer + Weibull + XGBoost" : "Transformer + Weibull neural component only"}</Descriptions.Item>
                </Descriptions>
                <Alert type="info" showIcon message="Interpretation boundary" description={prediction.xgboost_ensemble_included ? "Full checkpoint inference includes the stage-5 XGBoost ensemble. This remains a research prototype: it has not been independently validated with Nigerian operator telemetry and is not a certified maintenance control. Qualified engineering review is required." : "This ONNX inference path contains the transformer-Weibull neural component only; it does not include the stage-5 XGBoost ensemble. It is a research prototype, not an operator-validated maintenance instruction."} />
              </div>}
            </Card>
          </Col>
        </Row>

        <Row gutter={[20, 20]} className="lower-row">
          <Col xs={24} md={12}>
            <Card bordered={false} className="info-card">
              <Space><ApiOutlined className="info-icon" /><Typography.Title level={4}>Inference pipeline</Typography.Title></Space>
              <div className="pipeline-steps"><span>Raw CSV</span><b>→</b><span>Forward fill</span><b>→</b><span>IQR clipping</span><b>→</b><span>Z-score</span><b>→</b><span>Model</span></div>
              <Typography.Text type="secondary">Channel mapping and normalisation are loaded from the saved corpus metadata. The interface does not invent or simulate sensor readings.</Typography.Text>
            </Card>
          </Col>
          <Col xs={24} md={12}>
            <Card bordered={false} className="info-card">
              <Space><CheckCircleOutlined className="info-icon" /><Typography.Title level={4}>Research provenance</Typography.Title></Space>
              <Descriptions size="small" column={1}>
                <Descriptions.Item label="Model">{model?.name ?? "NADiP"}</Descriptions.Item>
                <Descriptions.Item label="Serving scope">{model?.xgboost_ensemble_included ? "Full NADiP ensemble" : model?.model_scope ?? "Not loaded"}</Descriptions.Item>
                <Descriptions.Item label="XGBoost stage">{model?.xgboost_ensemble_included ? "Included in full runtime" : "Not included in ONNX runtime"}</Descriptions.Item>
                <Descriptions.Item label="Nigerian field validation">{model?.field_validated_in_nigeria ? "Validated" : "Not claimed"}</Descriptions.Item>
              </Descriptions>
              <a href="https://github.com/EkeminiThompson/NADiSSP-Corpus" target="_blank" rel="noreferrer">Source repository ↗</a>
              <Divider />
              <Typography.Text type="secondary">Researcher: Ekemini Thompson · Nnamdi Azikiwe University · <a href="https://orcid.org/0009-0006-0072-3905" target="_blank" rel="noreferrer">ORCID</a></Typography.Text>
            </Card>
          </Col>
        </Row>
        <footer className="footer">NADiP · Nigerian-Adapted Domain-Invariant Prognostics <span>Research software prototype · Not a certified industrial safety system</span></footer>
      </main>
    </div>
  );
}