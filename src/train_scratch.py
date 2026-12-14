"""Run scratch model smoke tests or explicitly requested holdout experiments."""

import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from sklearn.model_selection import train_test_split

from src.data_loader import LABEL_COLUMN, load_humaid
from src.dataset import make_loader, prepare_collator
from src.models.scratch import build_scratch_model
from src.preprocessing import clean_splits
from src.training import TrainingSettings, fit, seed_everything, select_device


def stratified_sample(rows: Dataset, size: int, seed: int) -> Dataset:
    """Take a reproducible small sample with approximately the original class proportions."""
    labels = rows[LABEL_COLUMN]
    indices, _ = train_test_split(
        range(len(rows)), train_size=size, random_state=seed, stratify=labels
    )
    sample = rows.select(sorted(indices))
    if set(sample.unique(LABEL_COLUMN)) != set(labels):
        raise ValueError("Increase the smoke sample size to retain every class.")
    return sample


def run_scratch(
    model_name: str,
    config_path: Path,
    *,
    run_id: str,
    smoke: bool = True,
    offline: bool = False,
    resume: bool = False,
    requested_device: str | None = None,
    fp16: bool | None = None,
) -> tuple[Path, Path]:
    """Train via the shared loop and keep smoke runs outside experiment directories."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("run_id must start with a letter or number and use only letters, numbers, _ or -.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    device = select_device(requested_device or config["training"]["device"])
    model_config = config["models"][model_name]
    settings = TrainingSettings.from_config(config, model_name)
    if fp16 is not None:
        settings = replace(settings, mixed_precision=fp16)
    splits, _ = clean_splits(load_humaid(config_path, offline=offline))
    train, validation = splits["train"], splits["validation"]
    if smoke:
        smoke_config = model_config["smoke_test"]
        train = stratified_sample(train, smoke_config["train_samples"], settings.seed)
        validation = stratified_sample(validation, smoke_config["validation_samples"], settings.seed)
        settings = replace(settings, epochs=smoke_config["epochs"])

    collator = prepare_collator(train, config, model_name)
    assets = collator.assets
    vocabulary = assets.vocabulary
    assert vocabulary is not None
    seed_everything(settings.seed)
    model, architecture = build_scratch_model(model_name, model_config, assets)
    batch_size = model_config["batch_size"]
    train_loader = make_loader(train, collator, batch_size=batch_size, training=True,
                               seed=settings.seed, device=device)
    validation_loader = make_loader(validation, collator, batch_size=batch_size, device=device)
    run_kind = "smoke" if smoke else "experiments"
    relative = Path(run_kind) / model_name / run_id
    checkpoint_dir = Path(config["paths"]["checkpoints"]) / relative
    metadata = {
        "model": model_name,
        "run_kind": run_kind,
        "architecture": architecture,
        "max_length": collator.max_length,
        "dataset_revision": config["dataset"]["revision"],
        "train_rows": len(train),
        "validation_rows": len(validation),
    }
    print(f"{type(model).__name__} {run_kind} on {device} with {len(train):,} train and "
          f"{len(validation):,} validation rows.", flush=True)
    history = fit(
        model, train_loader, validation_loader, assets, settings, checkpoint_dir, device,
        resume=resume, checkpoint_metadata=metadata,
    )
    best_path = checkpoint_dir / "best.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    report = {
        **metadata,
        "settings": asdict(settings),
        "device": str(device), "batch_size": batch_size,
        "torch_version": str(torch.__version__),
        "vocabulary_size": len(vocabulary),
        "num_labels": assets.num_labels,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "best_epoch": best["epoch"],
        "history": history,
    }
    output = Path(config["paths"]["results"]) / relative / "history.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return best_path, output


def main(model_name: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--full", action="store_true", help="Use the full train and validation splits.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    checkpoint, history = run_scratch(
        model_name, args.config, run_id=args.run_id, smoke=not args.full, offline=args.offline,
        resume=args.resume, requested_device=args.device,
    )
    print(f"Best checkpoint: {checkpoint}\nTraining history: {history}")

