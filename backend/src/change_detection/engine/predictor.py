from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from backend.src.api.schemas import BatchPredictionRequest, PredictionResult
from backend.src.change_detection.config import ensure_dir, select_device
from backend.src.change_detection.data.dataset import load_rgb_tensor
from backend.src.change_detection.data.pairing import discover_pairs
from backend.src.change_detection.jobs.records import append_jsonl, write_json
from backend.src.change_detection.models.registry import registry
from backend.src.change_detection.visualization.overlays import save_contour_overlay


ResultCallback = Callable[[PredictionResult], None]


def load_model(model_type: str, checkpoint_path: Optional[str], device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device) if checkpoint_path and Path(checkpoint_path).exists() else None
    model_config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    if checkpoint is None:
        model_config = {"pretrained": False}
    model = registry.create(model_type, **model_config).to(device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    return model


def predict_pair(
    model: torch.nn.Module,
    pre_path: Union[str, Path],
    post_path: Union[str, Path],
    device: torch.device,
    image_size: int,
    threshold: float,
) -> np.ndarray:
    pre = load_rgb_tensor(pre_path, image_size).unsqueeze(0).to(device)
    post = load_rgb_tensor(post_path, image_size).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(pre, post)
        probs = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
    original_size = Image.open(pre_path).size
    mask = (probs >= threshold).astype("uint8") * 255
    return np.asarray(Image.fromarray(mask).resize(original_size, Image.NEAREST))


def run_batch_prediction(
    request: BatchPredictionRequest,
    image_size: int = 256,
    job_id: Optional[str] = None,
    on_result: Optional[ResultCallback] = None,
) -> List[PredictionResult]:
    output_dir = ensure_dir(request.output_dir)
    masks_dir = ensure_dir(output_dir / "masks")
    overlays_dir = ensure_dir(output_dir / "overlays")
    records_path = output_dir / "records.jsonl"
    device = select_device(request.device)
    model = load_model(request.model.model_type, request.model.checkpoint_path, device)
    pairs, skipped = discover_pairs(request.pre_dir, request.post_dir)
    results: List[PredictionResult] = []

    for skipped_pair in skipped:
        result = PredictionResult(
            result_id=skipped_pair.name,
            pre_image_path=str(skipped_pair.pre_path or ""),
            post_image_path=str(skipped_pair.post_path or ""),
            status="skipped",
            error=skipped_pair.reason,
        )
        append_jsonl(records_path, result.model_dump())
        results.append(result)
        if on_result:
            on_result(result)

    for pair in pairs:
        stem = Path(pair.name).stem
        mask_path = masks_dir / f"{stem}_mask.png"
        overlay_path = overlays_dir / f"{stem}_overlay.png"
        try:
            mask = predict_pair(model, pair.pre_path, pair.post_path, device, image_size, request.contour.threshold)
            Image.fromarray(mask).save(mask_path)
            save_contour_overlay(
                pair.post_path,
                mask,
                overlay_path,
                contour_color=request.contour.contour_color,
                contour_width=request.contour.contour_width,
                threshold=127,
                transparent_interior=request.contour.transparent_interior,
            )
            result = PredictionResult(
                result_id=stem,
                pre_image_path=str(pair.pre_path),
                post_image_path=str(pair.post_path),
                mask_path=str(mask_path),
                overlay_path=str(overlay_path),
                status="completed",
            )
        except Exception as exc:
            result = PredictionResult(
                result_id=stem,
                pre_image_path=str(pair.pre_path),
                post_image_path=str(pair.post_path),
                status="failed",
                error=str(exc),
            )
        append_jsonl(records_path, result.model_dump())
        results.append(result)
        if on_result:
            on_result(result)

    write_json(output_dir / "summary.json", {"job_id": job_id, "results": [item.model_dump() for item in results]})
    return results


def batch_from_config(config: Dict[str, object]) -> List[PredictionResult]:
    model_config = dict(config.get("model", {}))
    input_config = dict(config.get("input", {}))
    output_config = dict(config.get("output", {}))
    inference_config = dict(config.get("inference", {}))
    visualization = dict(config.get("visualization", {}))
    from backend.src.api.schemas import ContourSettings, ModelArtifact

    request = BatchPredictionRequest(
        model=ModelArtifact(
            model_id=Path(str(model_config.get("checkpoint_path", "custom"))).stem,
            model_type=str(model_config.get("type", "dinov2_siamese")),
            checkpoint_path=str(model_config.get("checkpoint_path", "")),
            config_path=str(model_config.get("config_path", "")),
            display_name=str(model_config.get("type", "dinov2_siamese")),
            is_custom=True,
        ),
        pre_dir=str(input_config["pre_dir"]),
        post_dir=str(input_config["post_dir"]),
        output_dir=str(output_config["output_dir"]),
        device=str(inference_config.get("device", "auto")),
        contour=ContourSettings(
            contour_color=tuple(visualization.get("contour_color", [255, 0, 0])),
            contour_width=int(visualization.get("contour_width", 2)),
            threshold=float(visualization.get("threshold", inference_config.get("threshold", 0.5))),
            transparent_interior=True,
        ),
    )
    return run_batch_prediction(request, image_size=int(inference_config.get("image_size", 256)))
