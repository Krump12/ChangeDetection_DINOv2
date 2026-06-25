import React from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { fileUrl, type PredictionResult } from "../api";

type Props = {
  results: PredictionResult[];
  index: number;
  onIndex: (index: number) => void;
};

export function ResultViewer({ results, index, onIndex }: Props) {
  const current = results[index];
  const completed = results.filter((item) => item.status === "completed").length;
  return (
    <section className="viewer">
      <div className="viewer-actions">
        <button type="button" onClick={() => onIndex(Math.max(0, index - 1))} disabled={index <= 0}>
          <ChevronLeft size={16} />
        </button>
        <span>
          {results.length ? `${index + 1}/${results.length} · completed ${completed}` : "暂无结果"}
        </span>
        <button type="button" onClick={() => onIndex(Math.min(results.length - 1, index + 1))} disabled={index >= results.length - 1}>
          <ChevronRight size={16} />
        </button>
      </div>
      {current ? (
        <div className="viewer-grid">
          <div className="panel">
            <h2>前时相影像</h2>
            <img src={fileUrl(current.pre_image_path)} alt="pre time" />
          </div>
          <div className="panel">
            <h2>变化轮廓</h2>
            <img src={fileUrl(current.overlay_path)} alt="change contour" />
          </div>
          <div className="panel">
            <h2>后时相影像</h2>
            <img src={fileUrl(current.post_image_path)} alt="post time" />
          </div>
        </div>
      ) : null}
    </section>
  );
}
