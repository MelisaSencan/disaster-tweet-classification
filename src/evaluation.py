"""Shared unweighted validation metrics for checkpoint selection."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class Scores:
    loss: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float


def move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    features = {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }
    labels = features.pop("labels")
    return features, labels


def classification_logits(
    model: nn.Module, features: dict[str, torch.Tensor], num_labels: int
) -> torch.Tensor:
    """Support scratch modules returning tensors and Hugging Face model outputs."""
    output = model(**features)
    logits = output if isinstance(output, torch.Tensor) else output.logits
    if logits.shape != (features["input_ids"].size(0), num_labels):
        raise ValueError(f"Expected batch logits with {num_labels} classes, got {logits.shape}")
    return logits


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, num_labels: int
) -> Scores:
    """Average unweighted loss over original validation rows and score all class IDs."""
    model.eval()
    loss_total = 0.0
    targets, predictions = [], []
    for batch in loader:
        features, labels = move_batch(batch, device)
        logits = classification_logits(model, features, num_labels).float()
        loss_total += functional.cross_entropy(logits, labels, reduction="sum").item()
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    if not targets:
        raise ValueError("Evaluation requires a nonempty partition.")
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=list(range(num_labels)), average="macro", zero_division=0
    )
    return Scores(
        loss_total / len(targets), float(accuracy_score(targets, predictions)),
        float(precision), float(recall), float(f1),
    )
