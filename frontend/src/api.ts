export type ModelArtifact = {
  model_id: string;
  model_type: string;
  checkpoint_path: string;
  config_path?: string | null;
  display_name: string;
  is_custom: boolean;
};

export type BatchJob = {
  job_id: string;
  status: string;
  total_pairs: number;
  processed_pairs: number;
  failed_pairs: number;
  message?: string | null;
};

export type PredictionResult = {
  result_id: string;
  pre_image_path: string;
  post_image_path: string;
  mask_path?: string | null;
  overlay_path?: string | null;
  status: "completed" | "skipped" | "failed";
  error?: string | null;
};

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  return response.json() as Promise<T>;
}

export function fileUrl(path?: string | null): string {
  if (!path) return "";
  return `${API_BASE}/files/${path.replaceAll("\\", "/")}`;
}

export async function listModels(): Promise<ModelArtifact[]> {
  const data = await requestJson<{ models: ModelArtifact[] }>("/models");
  return data.models;
}

export async function validateModel(checkpoint_path: string): Promise<ModelArtifact> {
  const data = await requestJson<{ valid: boolean; model?: ModelArtifact; error?: string }>("/models/validate", {
    method: "POST",
    body: JSON.stringify({ checkpoint_path, model_type: "dinov2_siamese" }),
  });
  if (!data.valid || !data.model) throw new Error(data.error ?? "Invalid model");
  return data.model;
}

export async function startBatch(model: ModelArtifact, pre_dir: string, post_dir: string, output_dir: string): Promise<BatchJob> {
  return requestJson<BatchJob>("/predict/batch", {
    method: "POST",
    body: JSON.stringify({ model, pre_dir, post_dir, output_dir, device: "auto" }),
  });
}

export function getJob(jobId: string): Promise<BatchJob> {
  return requestJson<BatchJob>(`/predict/jobs/${jobId}`);
}

export async function listResults(jobId: string): Promise<PredictionResult[]> {
  const data = await requestJson<{ results: PredictionResult[] }>(`/predict/jobs/${jobId}/results`);
  return data.results;
}
