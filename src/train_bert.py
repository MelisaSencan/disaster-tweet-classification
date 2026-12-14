"""Run BERT Full Fine-Tuning on a smoke sample or on the clean holdout splits."""

import argparse
import json
import random
import re
from functools import partial
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.data_loader import LABEL_COLUMN, load_humaid
from src.dataset import make_loader, prepare_collator
from src.models.bert import build_bert_classifier
from src.models.bert_lora import ADAPTER_WEIGHTS, apply_bert_lora, frozen_fingerprint, lora_training_probes
from src.preprocessing import clean_splits
from src.training import TrainingSettings, fit, seed_everything, select_device


def sample_label_coverage(rows: Dataset, per_label: int, seed: int) -> Dataset:
    """Sample each label for a tiny functional test, preserving source row order."""
    if per_label < 1:
        raise ValueError("The smoke sample must include at least one row per label.")
    groups = defaultdict(list)
    for index, label in enumerate(rows[LABEL_COLUMN]):
        groups[label].append(index)
    rng = random.Random(seed)
    if any(len(indices) < per_label for indices in groups.values()):
        raise ValueError("The smoke sample exceeds the number of rows in a class.")
    selected = [index for label in sorted(groups) for index in rng.sample(groups[label], per_label)]
    return rows.select(sorted(selected))


def bert_partitions(
    config_path: Path, model_config: dict, seed: int, *, smoke: bool, offline: bool
) -> tuple[Dataset, Dataset]:
    """Use the common clean split protocol for both BERT adaptation experiments."""
    splits, _ = clean_splits(load_humaid(config_path, offline=offline))
    train, validation = splits["train"], splits["validation"]
    if smoke:
        limits = model_config["smoke_test"]
        train = sample_label_coverage(train, limits["train_per_label"], seed)
        validation = sample_label_coverage(validation, limits["validation_per_label"], seed)
    return train, validation


def run_bert(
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
    """Fine-tune the pinned pretrained BERT using the shared train and validation loop."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("run_id must start with a letter or digit and contain only letters, digits, _ or -.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if model_name not in {"bert_full", "bert_lora"}:
        raise ValueError(f"Unknown BERT variant: {model_name!r}")
    lora = model_name == "bert_lora"
    model_config = config["models"][model_name]
    settings = TrainingSettings.from_config(config, model_name)
    if fp16 is not None:
        settings = replace(settings, mixed_precision=fp16)
    device = select_device(requested_device or config["training"]["device"])
    if settings.mixed_precision and device.type != "cuda":
        raise ValueError("FP16 smoke and full training require CUDA.")
    run_kind = "smoke" if smoke else "experiments"
    relative = Path(run_kind) / model_name / run_id
    checkpoint_dir = Path(config["paths"]["checkpoints"]) / relative
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"No completed epoch checkpoint at {last_path}.")
    if not resume and (best_path.exists() or last_path.exists()):
        raise FileExistsError(f"Choose a new run ID or resume {checkpoint_dir}.")

    train, validation = bert_partitions(
        config_path, model_config, settings.seed, smoke=smoke, offline=offline,
    )
    batch_size = model_config["batch_size"]
    if smoke:
        limits = model_config["smoke_test"]
        settings = replace(
            settings, epochs=limits["epochs"],
            gradient_accumulation_steps=limits["gradient_accumulation_steps"],
        )
        batch_size = limits["batch_size"]
        model_config["max_length"] = limits["max_length"]

    collator = prepare_collator(train, config, model_name, local_files_only=offline)
    assets = collator.assets
    seed_everything(settings.seed)
    tokenizer = collator.bert_tokenizer
    assert tokenizer is not None
    model = build_bert_classifier(
        model_config["pretrained_model"], assets, revision=model_config["pretrained_revision"],
        local_files_only=offline,
    )
    full_trainable = sum(parameter.numel() for parameter in model.parameters())
    if lora:
        model = apply_bert_lora(model, model_config, model_config["pretrained_revision"])
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    # Track actual updates in the encoder and head in tiny runs. Avoid copying the whole model.
    probe_parameters = {}
    if smoke and lora:
        probe_parameters = lora_training_probes(model)
    elif smoke:
        probe_parameters = {
            "encoder": model.bert.encoder.layer[0].attention.self.query.weight,
            "classification_head": model.classifier.weight,
        }
    frozen_before = frozen_fingerprint(model) if smoke and lora else None
    before = {name: parameter.detach().cpu().clone() for name, parameter in probe_parameters.items()}

    train_loader = make_loader(
        train, collator, batch_size=batch_size, training=True, seed=settings.seed, device=device,
    )
    validation_loader = make_loader(validation, collator, batch_size=batch_size, device=device)
    metadata = {
        "model": model_name,
        "run_kind": run_kind,
        "architecture": model.config.to_dict(),
        "max_length": collator.max_length,
        "pretrained_model": model_config["pretrained_model"],
        "pretrained_revision": model_config["pretrained_revision"],
        "dataset_revision": config["dataset"]["revision"],
        "train_rows": len(train),
        "validation_rows": len(validation),
    }
    if lora:
        metadata["lora"] = {key: model_config[key] for key in ("rank", "alpha", "dropout", "target_modules")}
    print(f"{model_name} {run_kind} on {device} with {len(train):,} train and "
          f"{len(validation):,} validation rows; FP16={settings.mixed_precision}.", flush=True)
    history = fit(
        model, train_loader, validation_loader, assets, settings, checkpoint_dir, device,
        resume=resume, checkpoint_metadata=metadata,
        checkpoint_weights=ADAPTER_WEIGHTS if lora else None,
    )
    updates = {
        name: not torch.equal(before[name], parameter.detach().cpu())
        for name, parameter in probe_parameters.items()
    }
    if smoke and not all(updates.values()):
        raise RuntimeError(f"The smoke run did not update all probed parameters: {updates}")
    frozen_unchanged = None
    if frozen_before is not None:
        frozen_unchanged = frozen_before == frozen_fingerprint(model)
        if not frozen_unchanged:
            raise RuntimeError("Frozen BERT weights changed during the LoRA smoke run.")
    adapter_dir = checkpoint_dir / "adapter"
    checkpoint_bytes = {"best": best_path.stat().st_size, "resume": last_path.stat().st_size}
    if lora:
        model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
        checkpoint_bytes["adapter_weights"] = (adapter_dir / "adapter_model.safetensors").stat().st_size
        checkpoint_bytes["adapter_config"] = (adapter_dir / "adapter_config.json").stat().st_size
    best = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    peaks = [entry["cuda_peak_allocated_bytes"] for entry in history
             if "cuda_peak_allocated_bytes" in entry]
    report = {
        **metadata,
        "settings": asdict(settings),
        "batch_size": batch_size,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "num_labels": assets.num_labels,
        "label_to_id": assets.label_to_id,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_percent": 100 * trainable / total,
        "full_finetuning_trainable_parameters": full_trainable,
        "trainable_reduction_vs_full_percent": 100 * (1 - trainable / full_trainable),
        "checkpoint_bytes": checkpoint_bytes,
        "smoke_frozen_weights_unchanged": frozen_unchanged,
        "training_and_validation_seconds": sum(row["epoch_seconds"] for row in history),
        "cuda_peak_allocated_bytes": max(peaks, default=None),
        "smoke_parameter_updates": updates if smoke else None,
        "best_epoch": best["epoch"],
        "history": history,
    }
    output = Path(config["paths"]["results"]) / relative / "history.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return best_path, output


run_bert_full = partial(run_bert, "bert_full")
run_bert_lora = partial(run_bert, "bert_lora")


def main(model_name: str = "bert_full") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--full", action="store_true", help="Use the full train and validation splits.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    checkpoint, history = run_bert(
        model_name, args.config, run_id=args.run_id, smoke=not args.full, offline=args.offline,
        resume=args.resume, requested_device=args.device, fp16=args.fp16,
    )
    print(f"Best checkpoint: {checkpoint}\nTraining history: {history}")


if __name__ == "__main__":
    main()
