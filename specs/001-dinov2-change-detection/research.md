# Research: 基于 DINOv2 的遥感变化检测与可视化系统

## Decision: DINOv2 Siamese backbone with shared weights

**Rationale**: The feature requires pre/post temporal images to share backbone weights and use robust pretrained visual features. A Siamese encoder keeps feature extraction consistent across time while allowing a change head to learn differences between aligned feature maps.

**Alternatives considered**: Independent backbones were rejected because they add parameters and can learn inconsistent feature spaces. A traditional CNN-only baseline was rejected because it does not satisfy the DINOv2 requirement.

## Decision: Unified model registry and inference interface

**Rationale**: Batch prediction and Web workflows should call a stable interface regardless of the underlying model. The first registered model is DINOv2-based, with later adapters for ChangeFormer, BIT, SNUNet, and TinyCD.

**Alternatives considered**: Direct imports from prediction code were rejected because they would couple each new model to API and CLI changes.

## Decision: Local filesystem artifacts and JSON records

**Rationale**: The user workflow is directory-based. Local masks, overlays, logs, checkpoints, and JSON/JSONL records are transparent, easy to inspect, and suitable for desktop/server use.

**Alternatives considered**: Database storage was rejected for v1 because authentication, multi-user management, and cloud storage are out of scope.

## Decision: Contour-only overlay generated from predicted masks

**Rationale**: The user explicitly requires preserving original remote sensing details. Extracting contours from binary masks and compositing only boundary lines satisfies this while keeping masks available as separate artifacts.

**Alternatives considered**: Solid mask alpha overlays were rejected because they obscure ground details and violate acceptance criteria.

## Decision: FastAPI backend with React frontend

**Rationale**: FastAPI supports typed request/response contracts, background job tracking, and simple file-serving routes. React provides a responsive result browser with model selection, progress display, and previous/next controls.

**Alternatives considered**: A notebook-only workflow was rejected because it cannot provide the requested browser system. A desktop GUI was rejected because browser access is required.
