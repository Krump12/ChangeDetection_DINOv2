from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import math

import torch
from torch import nn
import torch.nn.functional as F

from .base import ChangeDetectionModel
from .registry import register_model


class _FallbackBackbone(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = channels

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


def _read_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install safetensors to load .safetensors DINOv2 weights") from exc
        checkpoint: Any = load_file(str(path), device="cpu")
    else:
        checkpoint = torch.load(path, map_location="cpu")

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "teacher"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint format: {checkpoint_path}")

    return {str(key): value for key, value in checkpoint.items() if torch.is_tensor(value)}


def _load_local_dinov2_weights(model: nn.Module, checkpoint_path: str) -> None:
    state_dict = _read_checkpoint_state_dict(checkpoint_path)
    model_state = model.state_dict()
    model_keys = model_state.keys()
    expects_wrapped_keys = any(key.startswith("model.") for key in model_keys)
    has_wrapped_keys = any(key.startswith("model.") for key in state_dict)

    if expects_wrapped_keys and not has_wrapped_keys:
        state_dict = {f"model.{key}": value for key, value in state_dict.items()}

    adapted_state_dict: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key not in model_state:
            continue
        target = model_state[key]
        if target.shape == value.shape:
            adapted_state_dict[key] = value
        elif key.endswith("pos_embed") and value.ndim == 3 and target.ndim == 3:
            adapted_state_dict[key] = _resize_pos_embed(value, target)

    state_dict = adapted_state_dict
    model.load_state_dict(state_dict, strict=False)
    if len(state_dict) <= 0:
        raise RuntimeError(
            "No DINOv2 backbone weights were loaded. Check that model.pretrained_path matches "
            "vit_small_patch14_dinov2.lvd142m."
        )


def _resize_pos_embed(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    source_tokens = source.shape[1]
    target_tokens = target.shape[1]
    channels = source.shape[2]

    for extra_tokens in (1, 0, 2, 3, 4, 5, 6, 7, 8):
        source_grid_tokens = source_tokens - extra_tokens
        target_grid_tokens = target_tokens - extra_tokens
        source_size = int(math.sqrt(source_grid_tokens))
        target_size = int(math.sqrt(target_grid_tokens))
        if source_size * source_size == source_grid_tokens and target_size * target_size == target_grid_tokens:
            extra = source[:, :extra_tokens] if extra_tokens else source[:, :0]
            grid = source[:, extra_tokens:].reshape(1, source_size, source_size, channels).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(target_size, target_size), mode="bicubic", align_corners=False)
            grid = grid.permute(0, 2, 3, 1).reshape(1, target_grid_tokens, channels)
            resized = torch.cat([extra, grid], dim=1)
            return resized.to(dtype=target.dtype)

    raise RuntimeError(f"Cannot resize positional embedding from {tuple(source.shape)} to {tuple(target.shape)}")


class DINOv2Siamese(ChangeDetectionModel):
    model_type = "dinov2_siamese"

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        feature_channels: int = 64,
        pretrained_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.backbone = self._build_backbone(
            pretrained=pretrained,
            feature_channels=feature_channels,
            pretrained_path=pretrained_path,
        )
        out_channels = getattr(self.backbone, "out_channels", feature_channels)
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        self.change_head = nn.Sequential(
            nn.Conv2d(out_channels * 4, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

    def _build_backbone(self, pretrained: bool, feature_channels: int, pretrained_path: Optional[str]) -> nn.Module:
        if not pretrained and not pretrained_path:
            return _FallbackBackbone(feature_channels)

        try:
            import timm

            checkpoint_path = str(Path(pretrained_path)) if pretrained_path else ""
            if checkpoint_path and not Path(checkpoint_path).is_file():
                raise FileNotFoundError(f"DINOv2 pretrained_path does not exist: {checkpoint_path}")

            model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=pretrained and not checkpoint_path,
                features_only=True,
                img_size=256,
            )
            if checkpoint_path:
                _load_local_dinov2_weights(model, checkpoint_path)
            channels = model.feature_info.channels()[-1]

            class TimmBackbone(nn.Module):
                out_channels = channels

                def __init__(self, timm_model: nn.Module) -> None:
                    super().__init__()
                    self.timm_model = timm_model

                def forward(self, image: torch.Tensor) -> torch.Tensor:
                    features = self.timm_model(image)[-1]
                    if features.ndim == 3:
                        side = int(features.shape[1] ** 0.5)
                        features = features.transpose(1, 2).reshape(image.shape[0], -1, side, side)
                    return F.interpolate(features, size=image.shape[-2:], mode="bilinear", align_corners=False)

            return TimmBackbone(model)
        except Exception as exc:
            if pretrained_path:
                raise RuntimeError(f"Failed to load local DINOv2 weights from {pretrained_path}") from exc
            if pretrained:
                raise RuntimeError("Failed to load pretrained DINOv2 weights. Set model.pretrained_path to a local checkpoint or set model.pretrained=false.") from exc
        return _FallbackBackbone(feature_channels)

    def forward(self, pre_image: torch.Tensor, post_image: torch.Tensor) -> torch.Tensor:
        pre_features = self.backbone(pre_image)
        post_features = self.backbone(post_image)
        delta = torch.abs(post_features - pre_features)
        fused = torch.cat([pre_features, post_features, delta, pre_features * post_features], dim=1)
        logits = self.change_head(fused)
        return F.interpolate(logits, size=pre_image.shape[-2:], mode="bilinear", align_corners=False)


@register_model("dinov2_siamese", "DINOv2 Siamese shared-backbone change detector")
def create_dinov2_siamese(**kwargs: object) -> DINOv2Siamese:
    pretrained_path = str(kwargs.get("pretrained_path") or "").strip() or None
    return DINOv2Siamese(
        pretrained=bool(kwargs.get("pretrained", True)),
        freeze_backbone=bool(kwargs.get("freeze_backbone", False)),
        pretrained_path=pretrained_path,
    )
