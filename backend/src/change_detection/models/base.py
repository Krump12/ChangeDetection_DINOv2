from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import torch
from torch import nn


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    model_type: str
    checkpoint_path: Optional[Path] = None
    config_path: Optional[Path] = None
    display_name: Optional[str] = None


class ChangeDetectionModel(nn.Module):
    model_type = "base"

    def predict_logits(self, pre_image: torch.Tensor, post_image: torch.Tensor) -> torch.Tensor:
        return self.forward(pre_image, post_image)


class ModelFactory(Protocol):
    def __call__(self, **kwargs: object) -> ChangeDetectionModel:
        ...
