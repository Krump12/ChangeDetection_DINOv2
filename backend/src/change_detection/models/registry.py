from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Union

from .base import ChangeDetectionModel

Factory = Callable[..., ChangeDetectionModel]


@dataclass(frozen=True)
class RegisteredModel:
    model_type: str
    factory: Factory
    description: str


class ModelRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, RegisteredModel] = {}

    def register(self, model_type: str, factory: Factory, description: str = "") -> None:
        if not model_type:
            raise ValueError("model_type is required")
        self._factories[model_type] = RegisteredModel(model_type, factory, description)

    def create(self, model_type: str, **kwargs: object) -> ChangeDetectionModel:
        if model_type not in self._factories:
            available = ", ".join(sorted(self._factories)) or "none"
            raise KeyError(f"Unknown model_type '{model_type}'. Available: {available}")
        return self._factories[model_type].factory(**kwargs)

    def list_types(self) -> List[str]:
        return sorted(self._factories)


registry = ModelRegistry()


def register_model(model_type: str, description: str = "") -> Callable[[Factory], Factory]:
    def decorator(factory: Factory) -> Factory:
        registry.register(model_type, factory, description)
        return factory

    return decorator


def validate_checkpoint(path: Union[str, Path]) -> Path:
    checkpoint = Path(path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint is not a file: {checkpoint}")
    return checkpoint


def extension_notes() -> Dict[str, str]:
    return {
        "ChangeFormer": "Add an adapter that implements ChangeDetectionModel and register it with model_type='changeformer'.",
        "BIT": "Add a BIT factory with the same predict_logits(pre, post) contract.",
        "SNUNet": "Wrap SNUNet checkpoint loading behind the registry without changing predictor or API code.",
        "TinyCD": "Expose TinyCD as another registry key that returns pixel-level logits.",
    }
