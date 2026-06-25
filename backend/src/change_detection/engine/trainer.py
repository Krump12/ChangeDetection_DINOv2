from __future__ import annotations

import json
from pathlib import Path
from contextlib import nullcontext
from typing import Dict

import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.src.change_detection.config import ensure_dir, select_device
from backend.src.change_detection.data.dataset import ChangeDetectionDataset
from backend.src.change_detection.engine.metrics import binary_metrics
from backend.src.change_detection.models.registry import registry


def _loader(split_config: Dict[str, str], image_size: int, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    if not split_config.get("label_dir"):
        raise ValueError("Training, validation, and test splits must define label_dir for supervised training")
    dataset = ChangeDetectionDataset(
        split_config["pre_dir"],
        split_config["post_dir"],
        split_config["label_dir"],
        image_size=image_size,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in loader:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            labels = batch["label"].to(device)
            logits = model(pre, post)
            metrics = binary_metrics(logits, labels, threshold)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
            count += 1
    return {key: value / max(count, 1) for key, value in totals.items()}


def _print_progress(epoch: int, epochs: int, batch_index: int, total_batches: int, loss: float) -> None:
    width = 30
    progress = batch_index / max(total_batches, 1)
    filled = int(width * progress)
    bar = "=" * filled + "." * (width - filled)
    end = "\n" if batch_index == total_batches else "\r"
    print(
        f"epoch {epoch}/{epochs} [{bar}] {batch_index}/{total_batches} "
        f"{progress * 100:5.1f}% loss={loss:.6f}",
        end=end,
        flush=True,
    )


def train_from_config(config: Dict[str, object]) -> Dict[str, object]:
    model_config = dict(config.get("model", {}))
    data_config = dict(config.get("data", {}))
    training_config = dict(config.get("training", {}))
    outputs = dict(config.get("outputs", {}))

    run_dir = ensure_dir(outputs.get("run_dir", "outputs/training"))
    log_path = Path(outputs.get("log_path", run_dir / "train.log"))
    metrics_path = Path(outputs.get("metrics_path", run_dir / "test_metrics.json"))
    best_model_path = Path(outputs.get("best_model_path", run_dir / "best_model.pt"))
    final_model_path = Path(outputs.get("final_model_path", run_dir / "final_model.pt"))
    for path in [log_path, metrics_path, best_model_path, final_model_path]:
        path.parent.mkdir(parents=True, exist_ok=True)

    device = select_device(str(training_config.get("device", "auto")))
    image_size = int(data_config.get("image_size", 256))
    batch_size = int(training_config.get("batch_size", 2))
    num_workers = int(training_config.get("num_workers", 0))
    threshold = float(model_config.get("threshold", 0.5))
    model_type = str(model_config.get("type", "dinov2_siamese"))
    model = registry.create(model_type, **model_config).to(device)

    train_loader = _loader(dict(data_config["train"]), image_size, batch_size, num_workers, shuffle=True)
    val_loader = _loader(dict(data_config["val"]), image_size, batch_size, num_workers, shuffle=False)
    test_loader = _loader(dict(data_config["test"]), image_size, batch_size, num_workers, shuffle=False)

    max_grad_norm = float(training_config.get("max_grad_norm", 1.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config.get("learning_rate", 1e-4)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = bool(training_config.get("mixed_precision", False)) and device.type == "cuda"
    log_interval = int(training_config.get("log_interval", 10))
    if hasattr(torch, "amp"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_iou = -1.0
    epochs = int(training_config.get("epochs", 1))

    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_batches = len(train_loader)
            for batch_index, batch in enumerate(train_loader, start=1):
                pre = batch["pre"].to(device)
                post = batch["post"].to(device)
                labels = batch["label"].to(device)
                optimizer.zero_grad(set_to_none=True)
                if hasattr(torch, "amp"):
                    autocast_context = torch.amp.autocast("cuda", enabled=use_amp)
                else:
                    autocast_context = torch.cuda.amp.autocast(enabled=use_amp) if use_amp else nullcontext()
                with autocast_context:
                    logits = model(pre, post)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError(
                            f"Non-finite logits at epoch {epoch}, batch {batch_index}. "
                            "Try lowering learning_rate or disabling mixed_precision."
                        )
                    loss = loss_fn(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch {epoch}, batch {batch_index}. "
                        "Try learning_rate <= 1e-4, mixed_precision=false, or freeze_backbone=true."
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach().cpu())
                if batch_index == 1 or batch_index == total_batches or batch_index % log_interval == 0:
                    batch_loss = float(loss.detach().cpu())
                    _print_progress(epoch, epochs, batch_index, total_batches, batch_loss)
            val_metrics = _evaluate(model, val_loader, device, threshold)
            epoch_record = {
                "type": "epoch",
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": total_loss / max(total_batches, 1),
                "val": val_metrics,
            }
            log.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")
            log.flush()
            print(f"epoch {epoch}/{epochs} val={json.dumps(val_metrics, ensure_ascii=False)}", flush=True)
            if val_metrics.get("iou", 0.0) > best_iou:
                best_iou = val_metrics.get("iou", 0.0)
                torch.save({"model_type": model_type, "state_dict": model.state_dict(), "config": model_config}, best_model_path)

    torch.save({"model_type": model_type, "state_dict": model.state_dict(), "config": model_config}, final_model_path)
    test_metrics = _evaluate(model, test_loader, device, threshold)
    metrics_path.write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "test_metrics": test_metrics,
    }
