"""Holdout metrics using canonical class order and probability-based OvR curves."""

import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve

from src.evaluation import classification_logits, move_batch


@torch.inference_mode()
def predict_batches(model, loader, device, num_labels: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, probabilities = [], []
    for batch in loader:
        features, labels = move_batch(batch, device)
        logits = classification_logits(model, features, num_labels)
        targets.append(labels.cpu().numpy())
        probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
    if not targets:
        raise ValueError("The evaluation split is empty.")
    return np.concatenate(targets), np.concatenate(probabilities)


def score_predictions(targets: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> dict:
    targets, probabilities = np.asarray(targets), np.asarray(probabilities)
    count = len(labels)
    if (count < 2 or len(set(labels)) != count or targets.ndim != 1 or not len(targets)
            or targets.dtype.kind not in "iu" or (targets < 0).any() or (targets >= count).any()
            or probabilities.shape != (len(targets), count)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Expected nonempty class IDs and finite normalized probabilities for every class.")
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=np.arange(count), zero_division=0
    )
    matrix = confusion_matrix(targets, predictions, labels=np.arange(count))
    scale = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, scale, out=np.zeros_like(matrix, dtype=float), where=scale > 0)
    one_hot = targets[:, None] == np.arange(count)
    curves = {}
    for index, label in enumerate(labels):
        binary = one_hot[:, index]
        if binary.any() and not binary.all():
            fpr, tpr, _ = roc_curve(binary, probabilities[:, index])
            curves[label] = {"auc": float(auc(fpr, tpr)), "fpr": fpr.tolist(), "tpr": tpr.tolist()}
        else:
            curves[label] = None
    valid = [curve for curve in curves.values() if curve is not None]
    fpr, tpr, _ = roc_curve(one_hot.ravel(), probabilities.ravel())
    micro = {"auc": float(auc(fpr, tpr)), "fpr": fpr.tolist(), "tpr": tpr.tolist()}
    off_diagonal = sorted(
        ((int(matrix[i, j]), labels[i], labels[j]) for i, j in zip(*np.nonzero(matrix)) if i != j),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    per_class = {
        label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s),
                "roc_auc": curves[label]["auc"] if curves[label] else None}
        for label, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
    return {
        "accuracy": float(np.mean(targets == predictions)),
        **{f"macro_{name}": float(values.mean())
           for name, values in zip(("precision", "recall", "f1"), (precision, recall, f1))},
        **{f"weighted_{name}": float(np.average(values, weights=support))
           for name, values in zip(("precision", "recall", "f1"), (precision, recall, f1))},
        "roc_auc_macro": float(np.mean([curve["auc"] for curve in valid])) if valid else None,
        "roc_auc_micro": micro["auc"],
        "roc_valid_classes": len(valid),
        "roc": {"per_class": curves, "micro": micro},
        "confusion_matrix": matrix.tolist(), "normalized_confusion_matrix": normalized.tolist(),
        "per_class": per_class,
        "most_confused": [
            {"count": errors, "true_label": actual, "predicted_label": predicted}
            for errors, actual, predicted in off_diagonal[:10]
        ],
        "least_supported": [
            {"label": label, **per_class[label]}
            for label in sorted(labels, key=lambda label: (per_class[label]["support"], label))[:3]
        ],
    }
