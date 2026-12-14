"""Run independent, resumable cross-validation folds for the four classifiers."""

import argparse
import gc
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.benchmark_metrics import predict_batches, score_predictions
from src.benchmark_plots import NAMES
from src.cv_splits import build_plan, plan_digest, write_json_atomic
from src.data_loader import load_humaid
from src.dataset import make_loader, prepare_collator
from src.models.bert import build_bert_classifier
from src.models.bert_lora import ADAPTER_WEIGHTS, apply_bert_lora
from src.models.scratch import build_scratch_model
from src.preprocessing import clean_splits
from src.training import TrainingSettings, fit, seed_everything, select_device

SCORE_KEYS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")


def prepare_protocol(
    config_path: Path, protocol_id: str, *, smoke: bool = True, offline: bool = False,
) -> tuple[dict, Dataset, dict, Path, Path]:
    """Build or verify one manifest shared by every model and notebook session."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", protocol_id):
        raise ValueError("Use a simple protocol ID with letters, digits, underscores or hyphens.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cleaned, _ = clean_splits(load_humaid(config_path, offline=offline))
    train = cleaned["train"]
    plan = build_plan(train, config, smoke=smoke)
    relative = Path("cross_validation") / plan["kind"] / protocol_id
    output = Path(config["paths"]["results"]) / relative
    checkpoints = Path(config["paths"]["checkpoints"]) / relative
    manifest = output / "fold_indices.json"
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("Saved CV plan differs from the current dataset or stratification settings.")
    else:
        write_json_atomic(manifest, plan)
    return config, train, plan, output, checkpoints


def fold_settings(config: dict, model_name: str, fold_number: int, smoke: bool, fp16: bool | None):
    """Use the same per-fold seed across models and smoke limits across architectures."""
    model_config = config["models"][model_name]
    settings = TrainingSettings.from_config(config, model_name)
    settings = replace(settings, seed=config["seed"] + fold_number)
    max_length = model_config.get("max_length", config["training"]["max_length"])
    batch_size = model_config["batch_size"]
    if fp16 is not None:
        settings = replace(settings, mixed_precision=fp16)
    if smoke:
        limits = config["cross_validation"]["smoke_test"]
        settings = replace(settings, epochs=limits["epochs"])
        batch_size, max_length = limits["batch_size"], limits["max_length"]
    effective_config = {**config, "models": {**config["models"],
                        model_name: {**model_config, "max_length": max_length}}}
    return effective_config, settings, batch_size, max_length


def train_fold(
    config: dict, rows: Dataset, fold: dict, context: dict, directory: Path,
    device: torch.device, *, offline: bool,
) -> dict:
    """Fit on fold train, select on internal validation, then score the outer holdout."""
    name = context["model"]
    settings = TrainingSettings(**context["settings"])
    train = rows.select(fold["train"])
    internal = rows.select(fold["internal_validation"])
    collator = prepare_collator(train, config, name, local_files_only=offline)
    assets = collator.assets
    seed_everything(settings.seed)
    model_config = config["models"][name]
    weight_policy = None
    if name.startswith("bert_"):
        model = build_bert_classifier(
            model_config["pretrained_model"], assets, revision=model_config["pretrained_revision"],
            local_files_only=offline,
        )
        if name == "bert_lora":
            model = apply_bert_lora(model, model_config, model_config["pretrained_revision"])
            weight_policy = ADAPTER_WEIGHTS
        architecture = model.config.to_dict()
    else:
        model, architecture = build_scratch_model(name, model_config, assets)

    if collator.bert_tokenizer is not None and context["keep_best_checkpoint"]:
        collator.bert_tokenizer.save_pretrained(directory / "tokenizer")
    metadata = {**context, "architecture": architecture}
    if name == "bert_lora":
        metadata["lora"] = {key: model_config[key] for key in ("rank", "alpha", "dropout", "target_modules")}
    batch_size = context["batch_size"]
    history = fit(
        model,
        make_loader(train, collator, batch_size=batch_size, training=True, seed=settings.seed, device=device),
        make_loader(internal, collator, batch_size=batch_size, device=device),
        assets, settings, directory, device, resume=(directory / "last.pt").is_file(),
        checkpoint_metadata=metadata, checkpoint_weights=weight_policy,
    )
    heldout_loader = make_loader(rows.select(fold["heldout"]), collator, batch_size=batch_size, device=device)
    targets, probabilities = predict_batches(model, heldout_loader, device, assets.num_labels)
    labels = sorted(assets.label_to_id, key=assets.label_to_id.__getitem__)
    metrics = score_predictions(targets, probabilities, labels)
    peaks = [epoch["cuda_peak_allocated_bytes"] for epoch in history if "cuda_peak_allocated_bytes" in epoch]
    selected = max(history, key=lambda epoch: epoch["validation"]["macro_f1"])
    return {
        "context": context, "status": "completed", "epochs_completed": len(history),
        "best_epoch": selected["epoch"], "internal_validation_macro_f1": selected["validation"]["macro_f1"],
        "metrics": {key: metrics[key] for key in SCORE_KEYS},
        "per_class": metrics["per_class"], "label_to_id": assets.label_to_id,
        "training_label_counts": assets.label_counts, "class_counts": fold["class_counts"],
        "training_and_validation_seconds": sum(epoch["epoch_seconds"] for epoch in history),
        "cuda_peak_allocated_bytes": max(peaks, default=None),
        "epoch_hardware": [epoch.get("hardware") for epoch in history],
    }


def cleanup_checkpoints(directory: Path, keep_best: bool) -> None:
    """Remove owned fold checkpoints after the completed metrics have been committed."""
    (directory / "last.pt").unlink(missing_ok=True)
    if not keep_best:
        (directory / "best.pt").unlink(missing_ok=True)


def run_cv(
    config_path: Path, protocol_id: str, model_name: str, fold_numbers: list[int], *,
    smoke: bool = True, offline: bool = False, requested_device: str = "auto", fp16: bool | None = None,
) -> list[Path]:
    if model_name not in NAMES or not fold_numbers or not set(fold_numbers) <= set(range(1, 6)):
        raise ValueError("Choose a supported model and fold numbers between 1 and 5.")
    config, rows, plan, output, checkpoints = prepare_protocol(
        config_path, protocol_id, smoke=smoke, offline=offline,
    )
    device = select_device(requested_device)
    digest = plan_digest(plan)
    keep_best = config["cross_validation"]["keep_best_checkpoint"]
    paths = []
    for number in dict.fromkeys(fold_numbers):
        directory = checkpoints / model_name / f"fold_{number:02d}"
        path = output / model_name / f"fold_{number:02d}.json"
        effective, settings, batch, length = fold_settings(config, model_name, number, smoke, fp16)
        if settings.mixed_precision and device.type != "cuda":
            raise ValueError("CV FP16 requires CUDA.")
        context = {
            "model": model_name, "fold": number, "kind": plan["kind"], "plan_digest": digest,
            "dataset_revision": plan["dataset_revision"], "settings": asdict(settings),
            "model_config": effective["models"][model_name], "device": str(device),
            "batch_size": batch, "max_length": length, "keep_best_checkpoint": keep_best,
        }
        if not model_name.startswith("bert_"):
            minimum = effective["training"]["vocabulary_min_frequency"]
            if minimum != 2:
                context["vocabulary_min_frequency"] = minimum
        base_config = effective["models"][model_name]
        if model_name.startswith("bert_"):
            context.update({key: base_config[key] for key in ("pretrained_model", "pretrained_revision")})
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["status"] != "completed" or saved["context"] != context:
                raise ValueError(f"Saved fold context differs: {path}. Choose a new protocol ID.")
            cleanup_checkpoints(directory, keep_best)
            print(f"Using completed {model_name} fold {number}.", flush=True)
        else:
            print(f"{plan['kind']} · {model_name} · fold {number} · {device}", flush=True)
            try:
                result = train_fold(effective, rows, plan["folds"][number - 1], context, directory,
                                    device, offline=offline)
                write_json_atomic(path, result)
                cleanup_checkpoints(directory, keep_best)
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--id", required=True)
    parser.add_argument("--model", choices=list(NAMES))
    parser.add_argument("--fold", type=int, nargs="+", default=[1])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.plan_only or args.report:
        _, _, plan, output, _ = prepare_protocol(args.config, args.id, smoke=not args.full, offline=args.offline)
        if args.report:
            from src.cv_reporting import report_cv
            print(report_cv(output, plan))
        else:
            print(output / "fold_indices.json")
    else:
        if args.model is None:
            parser.error("--model is required when running folds")
        for path in run_cv(args.config, args.id, args.model, args.fold, smoke=not args.full,
                           offline=args.offline, requested_device=args.device, fp16=args.fp16):
            print(path)


if __name__ == "__main__":
    main()
