import React from "react";

type Props = {
  preDir: string;
  postDir: string;
  outputDir: string;
  onPreDir: (value: string) => void;
  onPostDir: (value: string) => void;
  onOutputDir: (value: string) => void;
  onSubmit: () => void;
  disabled: boolean;
};

export function PathForm({ preDir, postDir, outputDir, onPreDir, onPostDir, onOutputDir, onSubmit, disabled }: Props) {
  return (
    <section>
      <div className="field">
        <label>前时相目录</label>
        <input value={preDir} onChange={(event) => onPreDir(event.target.value)} />
      </div>
      <div className="field">
        <label>后时相目录</label>
        <input value={postDir} onChange={(event) => onPostDir(event.target.value)} />
      </div>
      <div className="field">
        <label>输出目录</label>
        <input value={outputDir} onChange={(event) => onOutputDir(event.target.value)} />
      </div>
      <button type="button" onClick={onSubmit} disabled={disabled}>
        批量预测
      </button>
    </section>
  );
}
