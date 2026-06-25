from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from backend.src.api.schemas import (
    CustomModelRequest,
    CustomModelValidationResponse,
    ModelArtifact,
    ModelListResponse,
)

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    checkpoints = sorted(Path("outputs/training").glob("**/*.pt"))
    models = [
        ModelArtifact(
            model_id=path.stem,
            model_type="dinov2_siamese",
            checkpoint_path=str(path),
            display_name=path.stem,
            is_custom=False,
        )
        for path in checkpoints
    ]
    return ModelListResponse(models=models)


@router.post("/validate", response_model=CustomModelValidationResponse)
def validate_model(request: CustomModelRequest) -> CustomModelValidationResponse:
    checkpoint = Path(request.checkpoint_path)
    if not checkpoint.exists() or not checkpoint.is_file():
        return CustomModelValidationResponse(valid=False, error=f"Model file not found: {checkpoint}")
    return CustomModelValidationResponse(
        valid=True,
        model=ModelArtifact(
            model_id=checkpoint.stem,
            model_type=request.model_type,
            checkpoint_path=str(checkpoint),
            display_name=checkpoint.name,
            is_custom=True,
        ),
    )
