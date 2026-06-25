from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    completed_with_errors = "completed_with_errors"
    failed = "failed"


class ModelArtifact(BaseModel):
    model_id: str
    model_type: str = "dinov2_siamese"
    checkpoint_path: str
    config_path: Optional[str] = None
    display_name: str
    is_custom: bool = False


class ModelListResponse(BaseModel):
    models: List[ModelArtifact]


class CustomModelRequest(BaseModel):
    checkpoint_path: str
    model_type: str = "dinov2_siamese"


class CustomModelValidationResponse(BaseModel):
    valid: bool
    model: Optional[ModelArtifact] = None
    error: Optional[str] = None


class ContourSettings(BaseModel):
    contour_color: Tuple[int, int, int] = Field(default=(255, 0, 0))
    contour_width: int = Field(default=2, ge=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    transparent_interior: Literal[True] = True


class BatchPredictionRequest(BaseModel):
    model: ModelArtifact
    pre_dir: str
    post_dir: str
    output_dir: str
    device: Literal["auto", "cuda", "cpu"] = "auto"
    contour: ContourSettings = Field(default_factory=ContourSettings)


class BatchPredictionJob(BaseModel):
    job_id: str
    status: JobStatus
    total_pairs: int = 0
    processed_pairs: int = 0
    failed_pairs: int = 0
    message: Optional[str] = None


class PredictionResult(BaseModel):
    result_id: str
    pre_image_path: str
    post_image_path: str
    mask_path: Optional[str] = None
    overlay_path: Optional[str] = None
    status: Literal["completed", "skipped", "failed"]
    error: Optional[str] = None


class PredictionResultsResponse(BaseModel):
    results: List[PredictionResult]
