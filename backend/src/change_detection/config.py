from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import yaml


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data


def ensure_dir(path: Union[str, Path]) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def select_device(requested: str = "auto") -> torch.device:
    normalized = (requested or "auto").lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(normalized)


def resolve_path(path: Union[str, Path], base: Optional[Union[str, Path]] = None) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute() and base is not None:
        resolved = Path(base) / resolved
    return resolved
