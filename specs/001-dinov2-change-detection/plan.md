# Implementation Plan: 基于 DINOv2 的遥感变化检测与可视化系统

**Branch**: `001-dinov2-change-detection` | **Date**: 2026-06-15 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `/specs/001-dinov2-change-detection/spec.md`

## Summary

Build a modular remote sensing change detection system that trains a DINOv2-based Siamese model, performs directory-level batch inference, saves masks and contour overlays, and exposes a browser UI for model selection, path entry, progress tracking, and result browsing. The architecture separates model registry, training, inference, visualization, job records, API, and frontend modules so additional change detection models can be added later through a unified interface.

## Technical Context

**Language/Version**: Python 3.11 for backend/model code; TypeScript for frontend  
**Primary Dependencies**: PyTorch, torchvision, timm or torch hub DINOv2 loader, OpenCV, NumPy, Pillow, PyYAML, FastAPI, Uvicorn, Pydantic, React, Vite  
**Storage**: Local filesystem for datasets, checkpoints, masks, overlays, logs, and JSONL/JSON job records  
**Testing**: pytest for backend unit/integration tests; Vitest/React Testing Library for frontend smoke tests  
**Target Platform**: Local workstation or server with optional CUDA GPU and browser access  
**Project Type**: Web application with ML training and inference backend  
**Performance Goals**: Batch inference should process valid pairs sequentially with visible progress; GPU path should avoid unnecessary CPU transfers; contour rendering should complete per image after mask generation  
**Constraints**: Must run on CPU when GPU is unavailable; mixed precision is optional and enabled by config; large image handling must use tiled or resized inference configuration rather than assuming all images fit GPU memory  
**Scale/Scope**: First version targets local directory batches from small validation sets through production folders; multi-user authentication and cloud storage are out of scope

## Constitution Check

The repository constitution still contains template placeholders and does not define enforceable gates. This plan applies practical project gates instead:

- Modular boundaries for model, data, training, inference, visualization, API, and frontend.
- Configuration-driven execution for training and inference.
- Tests for critical non-UI logic: pairing, registry, contour extraction, record writing, and API validation.
- No solid-mask visualization path for accepted result overlays.

## Project Structure

### Documentation (this feature)

```text
specs/001-dinov2-change-detection/
|-- spec.md
|-- plan.md
|-- research.md
|-- data-model.md
|-- quickstart.md
|-- contracts/
|   `-- api.yaml
|-- checklists/
|   `-- requirements.md
`-- tasks.md
```

### Source Code (repository root)

```text
backend/
|-- configs/
|   |-- train.yaml
|   `-- infer.yaml
|-- src/
|   |-- api/
|   |   |-- app.py
|   |   |-- routes_models.py
|   |   |-- routes_predict.py
|   |   `-- schemas.py
|   |-- change_detection/
|   |   |-- data/
|   |   |   |-- dataset.py
|   |   |   `-- pairing.py
|   |   |-- engine/
|   |   |   |-- metrics.py
|   |   |   |-- trainer.py
|   |   |   `-- predictor.py
|   |   |-- models/
|   |   |   |-- base.py
|   |   |   |-- registry.py
|   |   |   `-- dinov2_siamese.py
|   |   |-- visualization/
|   |   |   |-- contours.py
|   |   |   `-- overlays.py
|   |   |-- jobs/
|   |   |   |-- store.py
|   |   |   `-- records.py
|   |   `-- config.py
|   `-- cli/
|       |-- train.py
|       `-- batch_predict.py
`-- tests/
    |-- contract/
    |-- integration/
    `-- unit/

frontend/
|-- package.json
|-- index.html
|-- src/
|   |-- App.tsx
|   |-- api.ts
|   |-- components/
|   |   |-- ModelSelector.tsx
|   |   |-- PathForm.tsx
|   |   |-- ProgressBar.tsx
|   |   `-- ResultViewer.tsx
|   `-- styles.css
`-- tests/
```

**Structure Decision**: Use a backend/frontend split. Backend owns ML execution, filesystem access, persistence, and API contracts. Frontend owns browser workflow and result browsing only.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Backend/frontend split | The feature requires model training/inference plus browser access | A single script cannot satisfy model switching, progress display, and result browsing |
| Model registry abstraction | Future ChangeFormer, BIT, SNUNet, and TinyCD are explicit extension targets | Hard-coding DINOv2 into batch prediction would make later models invasive |
