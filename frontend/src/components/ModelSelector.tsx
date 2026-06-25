import React from "react";
import { RefreshCw } from "lucide-react";
import type { ModelArtifact } from "../api";

type Props = {
  models: ModelArtifact[];
  selected: ModelArtifact | null;
  customPath: string;
  onCustomPath: (value: string) => void;
  onSelect: (model: ModelArtifact | null) => void;
  onRefresh: () => void;
  onValidate: () => void;
};

export function ModelSelector({ models, selected, customPath, onCustomPath, onSelect, onRefresh, onValidate }: Props) {
  return (
    <section>
      <div className="field">
        <label>模型</label>
        <select value={selected?.model_id ?? ""} onChange={(event) => onSelect(models.find((item) => item.model_id === event.target.value) ?? null)}>
          <option value="">选择已训练模型</option>
          {models.map((model) => (
            <option key={model.model_id} value={model.model_id}>
              {model.display_name}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>自定义模型路径</label>
        <input value={customPath} onChange={(event) => onCustomPath(event.target.value)} placeholder="outputs/training/.../best_model.pt" />
      </div>
      <div className="viewer-actions">
        <button type="button" onClick={onRefresh} title="刷新模型">
          <RefreshCw size={16} />
        </button>
        <button type="button" onClick={onValidate} disabled={!customPath}>
          使用自定义模型
        </button>
      </div>
    </section>
  );
}
