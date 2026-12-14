"""Device selection, weighted training, early stopping, and resumable checkpoints."""

import math
import platform
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.evaluation import classification_logits, evaluate, move_batch
from src.preprocessing import TrainingAssets


def select_device(requested: str = "auto") -> torch.device:
    """Prefer CUDA, then Apple MPS, then CPU."""
    availability = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return torch.device(next(name for name, available in availability.items() if available))
    if not availability.get(requested, False):
        raise ValueError(f"Device {requested!r} is unavailable. Use auto or an available backend.")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    """Set the RNG seeds before model initialization and at each epoch boundary."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int
    learning_rate: float
    patience: int = 2
    gradient_accumulation_steps: int = 1
    mixed_precision: bool = False
    class_weighting: bool = False
    warmup_ratio: float = 0.0
    seed: int = 42
    max_grad_norm: float | None = None

    @classmethod
    def from_config(cls, config: dict, model_name: str) -> "TrainingSettings":
        shared = config["training"]
        model = config["models"][model_name]
        return cls(
            epochs=model["epochs"], learning_rate=model["learning_rate"],
            patience=shared["patience"],
            gradient_accumulation_steps=shared["gradient_accumulation_steps"],
            mixed_precision=shared["mixed_precision"],
            class_weighting=model.get("class_weighting", shared["class_weighting"]),
            warmup_ratio=model.get("warmup_ratio", 0.0), seed=config["seed"],
            max_grad_norm=model.get("max_grad_norm", shared.get("max_grad_norm")),
        )

    def __post_init__(self) -> None:
        if min(self.epochs, self.patience, self.gradient_accumulation_steps) < 1:
            raise ValueError("Epochs, patience, and accumulation steps must be positive.")
        if self.learning_rate <= 0 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("Use a positive learning rate and a warmup ratio in [0, 1).")
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be finite and positive.")


def save_checkpoint(path: Path, state: dict) -> None:
    """Replace a checkpoint only after the new file has been written successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    weights: torch.Tensor | None,
    device: torch.device,
    num_labels: int,
    accumulation_steps: int,
    max_grad_norm: float | None = None,
    step_counter: list[int] | None = None,
) -> tuple[float, float]:
    """Accumulate a weighted loss numerator and divide gradients by total weight."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_total, epoch_weight, window_weight = 0.0, 0.0, 0.0
    correct, seen = 0, 0
    for step, batch in enumerate(loader, start=1):
        features, labels = move_batch(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = classification_logits(model, features, num_labels)
            loss = functional.cross_entropy(logits.float(), labels, weight=weights, reduction="sum")
        scaler.scale(loss).backward()
        weight = float(labels.numel()) if weights is None else weights[labels].sum().item()
        window_weight += weight
        epoch_weight += weight
        loss_total += loss.detach().item()
        seen += labels.numel()
        correct += logits.detach().argmax(dim=-1).eq(labels).sum().item()

        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(window_weight)
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                if scheduler is not None:
                    scheduler.step()
                if step_counter is not None:
                    step_counter[0] += 1
            optimizer.zero_grad(set_to_none=True)
            window_weight = 0.0

    return loss_total / epoch_weight, correct / seen


@dataclass(frozen=True)
class CheckpointWeights:
    """Weight serialization policy for a model with independently recoverable base weights."""

    save: Callable[[nn.Module], dict[str, torch.Tensor]]
    load: Callable[[nn.Module, dict[str, torch.Tensor]], None]


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    assets: TrainingAssets,
    settings: TrainingSettings,
    checkpoint_dir: Path,
    device: torch.device,
    *,
    resume: bool = False,
    checkpoint_metadata: dict | None = None,
    checkpoint_weights: CheckpointWeights | None = None,
) -> list[dict]:
    """Fit and restore the highest validation macro F1 checkpoint.

    Resume at the next epoch using the same run settings, data and device.
    Instantiate a fresh model seeded with seed_everything before the initial call.
    """
    weights_io = checkpoint_weights or CheckpointWeights(
        lambda module: module.state_dict(),
        lambda module, state: module.load_state_dict(state),
    )
    if not len(train_loader) or not len(validation_loader) or train_loader.generator is None:
        raise ValueError("Use nonempty partitions and a training loader with a seeded generator.")
    if settings.mixed_precision and device.type != "cuda":
        raise ValueError("Mixed precision is supported on CUDA. Use float32 on MPS and CPU.")
    model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
    )
    total_steps = math.ceil(len(train_loader) / settings.gradient_accumulation_steps) * settings.epochs
    scheduler = None
    if settings.warmup_ratio:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, min(total_steps - 1, math.ceil(total_steps * settings.warmup_ratio)), total_steps
        )
    scaler = torch.amp.GradScaler("cuda", enabled=settings.mixed_precision)
    weights = assets.class_weights().to(device) if settings.class_weighting else None
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best.pt"
    saved_settings = asdict(settings)
    if settings.max_grad_norm is None:
        saved_settings.pop("max_grad_norm")
    run_config = {
        "settings": saved_settings,
        "assets": asdict(assets),
        "device": str(device),
        "batch_size": train_loader.batch_size,
        "train_batches": len(train_loader),
    }
    if checkpoint_metadata is not None:
        run_config["metadata"] = checkpoint_metadata
    def publish_best(epoch: int, score: float, model_state: dict) -> None:
        save_checkpoint(best_path, {
            "epoch": epoch, "model": model_state, "assets": asdict(assets),
            "validation_macro_f1": score, "metadata": checkpoint_metadata,
        })

    history = []
    step_counter = [0]
    best_f1, stale_epochs, start_epoch = -math.inf, 0, 0
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True, mmap=True)
        if state["run_config"] != run_config:
            raise ValueError("Checkpoint settings or training assets differ from this run.")
        weights_io.load(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        train_loader.generator.set_state(state["loader_rng"])
        history = state["history"]
        best_f1, stale_epochs = state["best_f1"], state["stale_epochs"]
        start_epoch = state["epoch"]
        # Legacy checkpoints cannot recover exact FP16 skipped steps without a scheduler.
        previous_steps = state.get("global_step")
        if previous_steps is None:
            previous_steps = (state["scheduler"]["last_epoch"] if state["scheduler"] is not None
                              else None if settings.mixed_precision else
                              start_epoch * math.ceil(len(train_loader) / settings.gradient_accumulation_steps))
        step_counter = [previous_steps] if previous_steps is not None else None
        # last.pt is committed first. It can recreate an interrupted best.pt publication.
        if stale_epochs == 0:
            saved_best = (torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
                          if best_path.is_file() else {})
            if saved_best.get("epoch") != start_epoch:
                publish_best(start_epoch, best_f1, state["model"])
            del saved_best
        del state
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"Choose a new directory or resume the run in {checkpoint_dir}.")

    hardware = {
        "host": platform.node(), "machine": platform.machine(), "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
    }
    for epoch in range(start_epoch + 1, settings.epochs + 1):
        if stale_epochs >= settings.patience:
            break
        seed_everything(settings.seed + epoch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        train_loss, train_accuracy = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, weights, device,
            assets.num_labels, settings.gradient_accumulation_steps, settings.max_grad_norm, step_counter,
        )
        validation = evaluate(model, validation_loader, device, assets.num_labels)
        metrics = {
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "validation": asdict(validation), "hardware": hardware,
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        metrics["epoch_seconds"] = perf_counter() - started
        history.append(metrics)
        improved = validation.macro_f1 > best_f1
        if improved:
            best_f1, stale_epochs = validation.macro_f1, 0
        else:
            stale_epochs += 1
        model_state = weights_io.save(model)
        save_checkpoint(last_path, {
            "epoch": epoch, "model": model_state, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(), "loader_rng": train_loader.generator.get_state(),
            "history": history, "best_f1": best_f1, "stale_epochs": stale_epochs,
            "run_config": run_config,
            "global_step": step_counter[0] if step_counter is not None else None,
        })
        if improved:
            publish_best(epoch, best_f1, model_state)

    best = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    weights_io.load(model, best["model"])
    return history
