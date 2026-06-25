# Quickstart: 基于 DINOv2 的遥感变化检测与可视化系统

## 1. Prepare data

Create paired directories with identical filenames:

```text
data/sample/
|-- A/
|   `-- area_001.png
|-- B/
|   `-- area_001.png
`-- label/
    `-- area_001.png
```

## 2. Configure training

Edit `backend/configs/train.yaml` with dataset paths, output directory, device, epochs, batch size, mixed precision, and model registry key `dinov2_siamese`.

## 3. Train and evaluate

```bash
python backend/src/cli/train.py --config backend/configs/train.yaml
```

Expected outputs:

- Best checkpoint
- Final checkpoint
- Training log
- Test metrics

## 4. Configure batch inference

Edit `backend/configs/infer.yaml` or use the Web form to choose:

- Model checkpoint
- Pre-change image directory
- Post-change image directory
- Output directory
- Device mode

## 5. Run batch prediction from CLI

```bash
python backend/src/cli/batch_predict.py --config backend/configs/infer.yaml
```

Expected outputs for each valid pair:

- Binary change mask
- Contour-only overlay image
- Inference record

## 6. Run the Web system

```bash
uvicorn backend.src.api.app:app --reload
cd frontend
npm install
npm run dev
```

Open the frontend URL, select a model, enter directories, start prediction, watch progress, and browse pre image, contour result, and post image side by side.

## 7. Acceptance checks

- Verify the overlay uses contours only and does not fill the changed region.
- Verify skipped unmatched files are present in inference records.
- Verify switching model path in the UI affects the next prediction without service restart.
- Run `pytest backend/tests` to validate pairing, registry, contour overlay, API contract, and batch prediction behavior.
- Run `npm test` from `frontend/` to validate the browser smoke tests.

## Current validation notes

- 2026-06-24: `python -m pytest backend/tests -q` passed with 8 tests.
- 2026-06-24: `python -m compileall backend/src -q` passed.
- 2026-06-24: `npm.cmd test` passed from `frontend/`.
- 2026-06-24: `npm.cmd run build` passed from `frontend/`.
- Full training quickstart was not executed because this checkout does not include `data/sample/...` paired training/validation/test images.
- Strict pretrained DINOv2 training also requires local availability of the configured pretrained weights or network/cache access for `timm`.
