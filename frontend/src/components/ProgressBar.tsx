import React from "react";
import type { BatchJob } from "../api";

export function ProgressBar({ job }: { job: BatchJob | null }) {
  const total = job?.total_pairs ?? 0;
  const processed = job?.processed_pairs ?? 0;
  const percent = total > 0 ? Math.round((processed / total) * 100) : 0;
  return (
    <section>
      <div className="field">
        <label>进度</label>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${percent}%` }} />
        </div>
      </div>
      <p>{job ? `${job.status} · ${processed}/${total} · failed ${job.failed_pairs}` : "未开始"}</p>
    </section>
  );
}
