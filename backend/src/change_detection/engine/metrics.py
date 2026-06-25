from __future__ import annotations

from typing import Dict

import torch


def binary_metrics(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = probs >= threshold
    target = labels.bool()
    if target.ndim == 3:
        target = target.unsqueeze(1)

    tp = (preds & target).sum().float()
    fp = (preds & ~target).sum().float()
    fn = (~preds & target).sum().float()
    tn = (~preds & ~target).sum().float()
    eps = torch.tensor(1e-7, device=logits.device)

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    pred_positive_rate = preds.float().mean()
    target_positive_rate = target.float().mean()

    return {
        "iou": float(iou.detach().cpu()),
        "f1": float(f1.detach().cpu()),
        "precision": float(precision.detach().cpu()),
        "recall": float(recall.detach().cpu()),
        "accuracy": float(accuracy.detach().cpu()),
        "pred_positive_rate": float(pred_positive_rate.detach().cpu()),
        "target_positive_rate": float(target_positive_rate.detach().cpu()),
    }
