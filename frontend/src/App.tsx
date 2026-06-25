import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import { getJob, listModels, listResults, startBatch, validateModel, type BatchJob, type ModelArtifact, type PredictionResult } from "./api";
import { ModelSelector } from "./components/ModelSelector";
import { PathForm } from "./components/PathForm";
import { ProgressBar } from "./components/ProgressBar";
import { ResultViewer } from "./components/ResultViewer";

export function App() {
  const [models, setModels] = useState<ModelArtifact[]>([]);
  const [selected, setSelected] = useState<ModelArtifact | null>(null);
  const [customPath, setCustomPath] = useState("");
  const [preDir, setPreDir] = useState("data/sample/infer/A");
  const [postDir, setPostDir] = useState("data/sample/infer/B");
  const [outputDir, setOutputDir] = useState("outputs/inference");
  const [job, setJob] = useState<BatchJob | null>(null);
  const [results, setResults] = useState<PredictionResult[]>([]);
  const [index, setIndex] = useState(0);
  const [error, setError] = useState("");

  async function refreshModels() {
    const loaded = await listModels();
    setModels(loaded);
  }

  useEffect(() => {
    refreshModels().catch((err) => setError(String(err)));
  }, []);

  useEffect(() => {
    if (!job || ["completed", "completed_with_errors", "failed"].includes(job.status)) return;
    const timer = window.setInterval(async () => {
      const next = await getJob(job.job_id);
      setJob(next);
      if (["completed", "completed_with_errors", "failed"].includes(next.status)) {
        setResults(await listResults(next.job_id));
        setIndex(0);
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [job]);

  async function useCustomModel() {
    try {
      const model = await validateModel(customPath);
      setSelected(model);
      setError("");
    } catch (err) {
      setError(String(err));
    }
  }

  async function runPrediction() {
    if (!selected) {
      setError("请选择模型");
      return;
    }
    try {
      const next = await startBatch(selected, preDir, postDir, outputDir);
      setJob(next);
      setResults([]);
      setError("");
    } catch (err) {
      setError(String(err));
    }
  }

  return (
    <main className="app">
      <header className="topbar">
        <h1>DINOv2 遥感变化检测</h1>
      </header>
      <section className="controls">
        <ModelSelector models={models} selected={selected} customPath={customPath} onCustomPath={setCustomPath} onSelect={setSelected} onRefresh={refreshModels} onValidate={useCustomModel} />
        <PathForm preDir={preDir} postDir={postDir} outputDir={outputDir} onPreDir={setPreDir} onPostDir={setPostDir} onOutputDir={setOutputDir} onSubmit={runPrediction} disabled={!selected} />
        <ProgressBar job={job} />
      </section>
      {error ? <p role="alert">{error}</p> : null}
      <ResultViewer results={results} index={index} onIndex={setIndex} />
    </main>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
