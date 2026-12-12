"use client";

import { useEffect, useRef, useState } from "react";
import {
  Activity, AlertCircle, ArrowDownToLine, ArrowUpRight, Brain, Check,
  CircleHelp, Cpu, FileImage, FileUp, Layers3, LoaderCircle, LockKeyhole, ScanLine,
  ShieldCheck, SlidersHorizontal, X,
} from "lucide-react";
import { preloadModel, runInference, type DicomPreview, type Prediction } from "@/lib/inference";

const SAMPLE_DICOMS = [
  { name: "Baseline phantom", detail: "Uniform synthetic pixel field", file: "synthetic-pattern-01.dcm" },
  { name: "Gradient phantom", detail: "Smooth synthetic intensity gradient", file: "synthetic-pattern-02.dcm" },
  { name: "Texture phantom", detail: "Synthetic texture pattern", file: "synthetic-pattern-03.dcm" },
] as const;

function formatSize(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function SlicePreview({ preview }: { preview: DicomPreview | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!preview || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const context = canvas.getContext("2d");
    if (!context) return;
    canvas.width = preview.width;
    canvas.height = preview.height;
    const image = context.createImageData(preview.width, preview.height);
    for (let i = 0; i < preview.pixels.length; i++) {
      const value = preview.pixels[i];
      image.data[i * 4] = value;
      image.data[i * 4 + 1] = value;
      image.data[i * 4 + 2] = value;
      image.data[i * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }, [preview]);
  return preview ? <canvas ref={canvasRef} className="slice-canvas" aria-label="DICOM preview, brain window" /> : null;
}

function FilePicker({
  id, title, description, accept, file, onFile, icon: Icon, disabled = false,
}: {
  id: string; title: string; description: string; accept: string; file: File | null;
  onFile: (file: File | null) => void; icon: typeof FileImage; disabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <div className={`file-picker ${file ? "file-picker--loaded" : ""}`}>
      <input id={id} ref={inputRef} type="file" accept={accept} className="sr-only" disabled={disabled} onChange={(event) => onFile(event.target.files?.[0] ?? null)} aria-label={title} />
      {file ? (
        <div className="selected-file">
          <span className="file-icon"><Icon size={19} /></span>
          <span className="file-copy"><strong>{file.name}</strong><small>{formatSize(file.size)}</small></span>
          <button type="button" className="icon-button remove-file" disabled={disabled} onClick={() => { onFile(null); if (inputRef.current) inputRef.current.value = ""; }} aria-label={`Remove ${file.name}`}><X size={16} /></button>
        </div>
      ) : (
        <button type="button" className="picker-trigger" disabled={disabled} onClick={() => inputRef.current?.click()}>
          <span className="upload-mark"><Icon size={20} /></span>
          <span className="picker-copy"><strong>{title}</strong><small>{description}</small></span>
          <span className="browse-link"><span className="browse-label">Browse</span><ArrowUpRight size={14} /></span>
        </button>
      )}
    </div>
  );
}

export function ModelWorkbench() {
  const [model, setModel] = useState<File | null>(null);
  const [scan, setScan] = useState<File | null>(null);
  const [normalize, setNormalize] = useState(true);
  const [loading, setLoading] = useState(false);
  const [modelLoading, setModelLoading] = useState(true);
  const [exampleLoading, setExampleLoading] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Prediction[] | null>(null);
  const [preview, setPreview] = useState<DicomPreview | null>(null);
  const [runInfo, setRunInfo] = useState<{ size: number; target: string; windows: readonly (readonly [number, number])[]; metadataDetected: boolean; normalizationApplied: boolean } | null>(null);
  const [activeTab, setActiveTab] = useState<"analysis" | "preprocessing">("analysis");

  useEffect(() => {
    let active = true;
    fetch("/models/best_model.onnx")
      .then((response) => {
        if (!response.ok) throw new Error("The included model could not be loaded.");
        return response.blob();
      })
      .then(async (blob) => {
        const includedModel = new File([blob], "best_model.onnx", { type: "application/octet-stream" });
        await preloadModel(includedModel);
        if (active) setModel(includedModel);
      })
      .catch((cause) => {
        if (active) setError(cause instanceof Error ? cause.message : "The included model could not be loaded.");
      })
      .finally(() => {
        if (active) setModelLoading(false);
      });
    return () => { active = false; };
  }, []);

  async function loadExample(fileName: string) {
    setExampleLoading(fileName);
    setError("");
    try {
      const response = await fetch(`/dicom-examples/${fileName}`);
      if (!response.ok) throw new Error("This synthetic DICOM example could not be loaded.");
      const file = new File([await response.blob()], fileName, { type: "application/dicom" });
      setScan(file);
      setResult(null);
      setPreview(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "This synthetic DICOM example could not be loaded.");
    } finally {
      setExampleLoading(null);
    }
  }

  async function analyze() {
    if (!model || !scan) return;
    setLoading(true);
    setError("");
    setResult(null);
    setPreview(null);
    try {
      const inference = await runInference(model, scan, normalize);
      setResult(inference.predictions);
      setPreview(inference.preview);
      setRunInfo({ size: inference.imageSize, target: inference.inferenceTarget, windows: inference.windows, metadataDetected: inference.metadataDetected, normalizationApplied: inference.normalizationApplied });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Inference could not be completed.");
    } finally {
      setLoading(false);
    }
  }

  function downloadResults() {
    if (!result) return;
    const payload = { file: scan?.name, model: model?.name, generatedAt: new Date().toISOString(), predictions: Object.fromEntries(result.map((row) => [row.key, row.probability])) };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${scan?.name.replace(/\.[^.]+$/, "") ?? "scan"}-predictions.json`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const anyProbability = result?.find((item) => item.key === "any")?.probability ?? 0;
  const predicted = result?.filter((item) => item.key !== "any" && item.probability >= 0.5) ?? [];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#workbench" aria-label="Cerebra home">
          <span className="brand-symbol"><Brain size={21} strokeWidth={1.8} /></span>
          <span><strong>cerebra</strong><small>MODEL WORKBENCH</small></span>
        </a>
        <div className="sidebar-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <a className="nav-item nav-item--active" href="#workbench" aria-label="Test a scan"><ScanLine size={18} /><span>Test a scan</span><span className="nav-dot" /></a>
          <a className="nav-item" href="#results" aria-label="Results"><Layers3 size={18} /><span>Results</span></a>
        </nav>
        <div className="sidebar-footer">
          <div className="privacy-note"><LockKeyhole size={16} /><span><strong>Private by design</strong><small>Files stay on this device</small></span></div>
          <div className="sidebar-version"><span>NOTEBOOK MODEL</span><strong>RSNA · 6 labels</strong></div>
        </div>
      </aside>

      <main className="main-column" id="workbench">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><span className="breadcrumb-slash">/</span><strong>Model testing</strong></div>
          <div className="topbar-status"><span className="status-dot" aria-hidden="true" /><span className="status-label" aria-hidden="true">READY TO TEST</span><span className="sr-only">Ready to test</span><span className="topbar-divider" /><a aria-label="About this workbench" className="help-button" href="#privacy"><CircleHelp size={17} /></a></div>
        </header>

        <div className="page-content">
          <section className="intro-row">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> RSNA INTRACRANIAL HEMORRHAGE</div>
              <h1>Test your model<span className="title-period">.</span></h1>
              <p className="intro-copy">Run a trained model against a single head CT slice. Inference stays local in your browser.</p>
            </div>
            <div className="model-chip"><span className="chip-icon"><Activity size={16} /></span><span><small>MODEL FORMAT</small><strong>Included ONNX · browser runtime</strong></span></div>
          </section>

          <div className="workbench-grid">
            <section className="panel input-panel" aria-labelledby="input-heading">
              <div className="panel-heading">
                <div className="section-index">01</div>
                <div><h2 id="input-heading">Set up a test</h2><p>Add the ONNX export and one DICOM slice</p></div>
              </div>
              <div className="field-block">
                <div className="field-heading"><label htmlFor="model-file">Trained model</label><span className="required-label">REQUIRED</span></div>
                <FilePicker id="model-file" disabled={loading || modelLoading} title={modelLoading ? "Preparing included model…" : "Choose another ONNX model"} description={modelLoading ? "Loading ONNX runtime" : "Replace the included model · .onnx"} accept=".onnx,application/octet-stream" file={model} onFile={(file) => { setModel(file); setResult(null); setPreview(null); setError(""); }} icon={Cpu} />
                <p className="field-hint">{modelLoading ? "Loading and initializing the trained ONNX model in your browser…" : model ? "Included ONNX model is initialized and ready. You can replace it with another .onnx file." : "Select an ONNX model to continue."}</p>
              </div>
              <div className="field-block scan-block">
                <div className="field-heading"><label htmlFor="scan-file">CT slice</label><span className="required-label">REQUIRED</span></div>
                <div className="example-list" aria-label="Synthetic DICOM examples">
                  {SAMPLE_DICOMS.map((sample) => (
                    <button key={sample.file} type="button" className={`example-option ${scan?.name === sample.file ? "example-option--selected" : ""}`} onClick={() => loadExample(sample.file)} disabled={loading || exampleLoading !== null} aria-pressed={scan?.name === sample.file}>
                      <span><strong>{sample.name}</strong><small>{sample.detail}</small></span>
                      <span className="example-action">{exampleLoading === sample.file ? "Loading…" : scan?.name === sample.file ? "Selected" : "Try"}</span>
                    </button>
                  ))}
                </div>
                <p className="example-disclaimer">Synthetic DICOM fixtures for testing the workflow only. They are not real CT scans and have no clinical meaning.</p>
                <FilePicker id="scan-file" disabled={loading || exampleLoading !== null} title="Choose DICOM slice" description="Single axial image · .dcm" accept=".dcm,application/dicom,application/octet-stream" file={scan} onFile={(file) => { setScan(file); setResult(null); setPreview(null); setError(""); }} icon={FileImage} />
                <p className="field-hint">Or upload one uncompressed, single-frame monochrome CT image.</p>
              </div>

              <div className="settings-panel">
                <div className="settings-title"><SlidersHorizontal size={16} /><span>Inference settings</span></div>
                <label className="setting-row" htmlFor="normalize">
                  <span><strong>ImageNet normalization</strong><small>On by default; turn off if the checkpoint was trained without it</small></span>
                  <span className={`switch ${normalize ? "switch--on" : ""}`} aria-hidden="true"><span /></span>
                  <input id="normalize" className="sr-only" type="checkbox" checked={normalize} onChange={(event) => { setNormalize(event.target.checked); setResult(null); setPreview(null); setError(""); }} />
                </label>
                <div className="windowing-row"><span>CT windowing</span><strong>Brain · Subdural · Bone</strong></div>
              </div>

              {error && <div className="error-message" role="alert"><AlertCircle size={17} /><span>{error}</span></div>}

              <button className="run-button" onClick={analyze} disabled={!model || !scan || loading}>
                {loading ? <><LoaderCircle className="spinner" size={18} /> Running local inference…</> : <><ScanLine size={18} /> Run analysis <ArrowDownToLine size={16} className="run-arrow" /></>}
              </button>
              <div className="local-note"><ShieldCheck size={15} /><span>Model and scan are processed locally. Nothing is uploaded.</span></div>
            </section>

            <section className="panel results-panel" id="results" aria-labelledby="results-heading">
              <div className="results-head">
                <div className="panel-heading results-panel-heading">
                  <div className="section-index">02</div>
                  <div><h2 id="results-heading">Analysis</h2><p>{result ? "Model output for this slice" : "Predictions will appear here"}</p></div>
                </div>
                {result && <button className="export-button" onClick={downloadResults}>Export <ArrowDownToLine size={14} /></button>}
              </div>
              {!result ? (
                <div className="empty-analysis">
                  <div className="empty-art"><div className="scan-ring scan-ring--outer" /><div className="scan-ring scan-ring--inner" /><div className="empty-brain"><Brain size={44} strokeWidth={1.1} /></div><span className="scan-cross scan-cross--one" /><span className="scan-cross scan-cross--two" /></div>
                  <strong>Ready when you are</strong>
                  <p>Choose a trained ONNX model and a DICOM slice to see the six class probabilities.</p>
                  <div className="result-labels">{["Epidural", "Intraparenchymal", "Intraventricular", "Subarachnoid", "Subdural", "Any"].map((label) => <span key={label}>{label}</span>)}</div>
                  <span className="demo-note"><LockKeyhole size={13} /> No sample or fabricated predictions</span>
                </div>
              ) : (
                <div className="analysis-content" role="tabpanel" id={activeTab === "analysis" ? "analysis-tabpanel" : "preprocessing-tabpanel"} aria-labelledby={activeTab === "analysis" ? "analysis-tab" : "preprocessing-tab"} aria-live="polite">
                  <div className="summary-score">
                    <div className="slice-frame"><SlicePreview preview={preview} /></div>
                    <div className="summary-copy"><span className="summary-label">ANY HEMORRHAGE</span><div className="summary-value">{(anyProbability * 100).toFixed(1)}<span>%</span></div><span className={`summary-verdict ${anyProbability >= 0.5 ? "summary-verdict--flagged" : ""}`}><span />{anyProbability >= 0.5 ? "Elevated model score" : "Below 0.50 threshold"}</span></div>
                  </div>
                  <div className="results-tabs" role="tablist" aria-label="Analysis details">
                    <button role="tab" id="analysis-tab" aria-controls="analysis-tabpanel" aria-selected={activeTab === "analysis"} className={activeTab === "analysis" ? "tab-active" : ""} onClick={() => setActiveTab("analysis")}>Class probabilities</button>
                    <button role="tab" id="preprocessing-tab" aria-controls="preprocessing-tabpanel" aria-selected={activeTab === "preprocessing"} className={activeTab === "preprocessing" ? "tab-active" : ""} onClick={() => setActiveTab("preprocessing")}>Preprocessing</button>
                  </div>
                  {activeTab === "analysis" ? (
                    <div className="probability-list">{result.map((item) => (
                      <div className="probability-row" key={item.key}>
                        <div className="probability-label"><span>{item.label}</span><strong>{(item.probability * 100).toFixed(1)}%</strong></div>
                        <div className="probability-track" role="progressbar" aria-label={`${item.label} probability`} aria-valuenow={Math.round(item.probability * 100)} aria-valuemin={0} aria-valuemax={100}><span style={{ width: `${item.probability * 100}%` }} /></div>
                      </div>
                    ))}</div>
                  ) : (
                    <div className="preprocessing-details"><div><span>Input tensor</span><strong>1 × 3 × {runInfo?.size} × {runInfo?.size}</strong></div><div><span>Window channels</span><strong>Brain {runInfo?.windows[0].join(" / ")} · Subdural {runInfo?.windows[1].join(" / ")} · Bone {runInfo?.windows[2].join(" / ")}</strong></div><div><span>Normalization</span><strong>{runInfo?.normalizationApplied ? "ImageNet mean / std" : "Disabled for this run"}</strong></div><div><span>Model metadata</span><strong>{runInfo?.metadataDetected ? "Embedded settings applied" : "Notebook defaults applied"}</strong></div><div><span>Execution</span><strong>{runInfo?.target}</strong></div></div>
                  )}
                  <div className="flag-summary"><span className="flag-icon"><Check size={15} /></span><span>{predicted.length ? <><strong>{predicted.map((item) => item.label).join(", ")}</strong> above the 0.50 reference threshold</> : "No subtype probability exceeds the 0.50 reference threshold"}</span></div>
                  <p className="result-disclaimer">Research prototype · not for clinical diagnosis or treatment decisions.</p>
                </div>
              )}
            </section>
          </div>

          <section className="pipeline-strip" aria-label="Model preprocessing pipeline">
            <div className="pipeline-title"><span>NOTEBOOK PIPELINE</span><strong>From pixels to probabilities</strong></div>
            <div className="pipeline-step"><span className="pipeline-icon"><FileUp size={17} /></span><span><small>INPUT</small><strong>DICOM slice</strong></span></div><span className="pipeline-connector" />
            <div className="pipeline-step"><span className="pipeline-icon"><Layers3 size={17} /></span><span><small>PREPROCESS</small><strong>3 CT windows</strong></span></div><span className="pipeline-connector" />
            <div className="pipeline-step"><span className="pipeline-icon"><Cpu size={17} /></span><span><small>INFERENCE</small><strong>ONNX model</strong></span></div><span className="pipeline-connector" />
            <div className="pipeline-step"><span className="pipeline-icon"><Activity size={17} /></span><span><small>OUTPUT</small><strong>6 probabilities</strong></span></div>
          </section>

          <footer className="page-footer" id="privacy"><span><strong>Research use only.</strong> This interface is not a medical device and has not been clinically validated.</span><a href="https://www.rsna.org/education/ai-resources-and-training/ai-image-challenge/rsna-intracranial-hemorrhage-detection-challenge" target="_blank" rel="noreferrer">About the RSNA challenge <ArrowUpRight size={13} /></a></footer>
        </div>
      </main>
    </div>
  );
}
