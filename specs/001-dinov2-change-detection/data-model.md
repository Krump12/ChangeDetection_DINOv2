# Data Model: 基于 DINOv2 的遥感变化检测与可视化系统

## DatasetSample

Represents one paired item.

- `id`: stable identifier, usually file stem
- `pre_image_path`:前时相影像路径
- `post_image_path`: 后时相影像路径
- `label_path`: optional label path for training/evaluation
- `width`, `height`: image dimensions after loading
- `status`: `ready`, `skipped`, or `failed`
- Validation: pre/post files must exist; training samples require label; dimensions must match or be transformable by configured preprocessing.

## TrainingRun

Represents one training execution.

- `run_id`: unique run identifier
- `config_path`: training configuration path
- `dataset_root`: dataset root
- `output_dir`: run output directory
- `best_model_path`: checkpoint selected by validation metric
- `final_model_path`: last checkpoint
- `log_path`: training log path
- `metrics_path`: test metrics path
- `device`: `cuda` or `cpu`
- `status`: `created`, `running`, `completed`, or `failed`

## ModelArtifact

Represents a loadable model.

- `model_id`: display identifier
- `model_type`: registry key such as `dinov2_siamese`
- `checkpoint_path`: model file path
- `config_path`: optional model/inference config path
- `display_name`: UI label
- `is_custom`: whether user supplied the path manually
- Validation: checkpoint path must exist before inference starts.

## BatchPredictionJob

Represents a directory-level inference request.

- `job_id`: unique job identifier
- `model`: selected model artifact
- `pre_dir`: 前时相目录
- `post_dir`: 后时相目录
- `output_dir`: result directory
- `total_pairs`: matched valid pairs count
- `processed_pairs`: completed pairs count
- `failed_pairs`: failed pairs count
- `status`: `queued`, `running`, `completed`, `completed_with_errors`, or `failed`
- `created_at`, `updated_at`: timestamps
- Relationship: owns many `PredictionResult` records.

## PredictionResult

Represents output for one image pair.

- `result_id`: stable identifier
- `job_id`: parent batch job
- `pre_image_path`: source pre image
- `post_image_path`: source post image
- `mask_path`: saved binary change mask
- `overlay_path`: saved contour overlay image
- `record_path`: saved per-item or aggregate record path
- `status`: `completed`, `skipped`, or `failed`
- `error`: optional failure reason

## VisualizationOverlay

Represents contour rendering settings and output.

- `mask_path`: source predicted mask
- `base_image_path`: image used for overlay
- `overlay_path`: output visualization
- `contour_color`: display color
- `contour_width`: line width
- `transparent_interior`: always true for accepted overlays
- Validation: overlay must not fill mask interiors.
