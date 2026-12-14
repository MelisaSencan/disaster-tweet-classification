"""Evaluate completed experiment checkpoints on the common cleaned test split."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import torch
import yaml
from huggingface_hub import hf_hub_download

from src.benchmark_metrics import predict_batches, score_predictions
from src.benchmark_plots import NAMES, render_figures
from src.data_loader import TEXT_COLUMN, load_humaid
from src.dataset import make_loader
from src.inference import load_bert_full, load_bert_lora, load_scratch
from src.preprocessing import clean_splits, fit_training_assets
from src.training import select_device

SCORES = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision",
          "weighted_recall", "weighted_f1", "roc_auc_macro", "roc_auc_micro")
RESOURCES = ("total_parameters", "trainable_parameters", "epochs_completed", "comparable_seconds",
             "comparable_cuda_peak_bytes", "best_checkpoint_bytes", "resume_checkpoint_bytes",
             "adapter_bytes", "deployment_bytes")
CONFIDENCE_NOTE = "Confidence is the maximum softmax probability and is not calibrated reliability."


def write_csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resource_profile(report: dict) -> tuple | None:
    hardware = [epoch.get("hardware") for epoch in report["history"]]
    if not hardware or not hardware[0] or any(item != hardware[0] for item in hardware):
        return None
    settings = report["settings"]
    return (
        hardware[0], report.get("batch_size"), report["max_length"],
        settings["gradient_accumulation_steps"], settings["mixed_precision"],
        settings["seed"], settings["epochs"], settings["patience"],
    )


def write_reports(output: Path, results: dict, labels: list[str], *, synthetic: bool = False) -> None:
    """Export shareable results, with no input text or row-level predictions."""
    output.mkdir(parents=True, exist_ok=True)
    kind = "synthetic_test" if synthetic else "final_test"
    rows = []
    classes = []
    for name, entry in results.items():
        rows.append({"run_kind": kind, "model": name,
                     **{key: entry["metrics"][key] for key in SCORES},
                     **{key: entry["resources"].get(key) for key in RESOURCES}})
        classes.extend({"run_kind": kind, "model": name, "label": label, **stats}
                       for label, stats in entry["metrics"]["per_class"].items())
    write_csv(output / "benchmark.csv", ["run_kind", "model", *SCORES, *RESOURCES], rows)
    write_csv(output / "per_class.csv", ["run_kind", "model", "label", "precision", "recall", "f1",
                                       "support", "roc_auc"], classes)
    (output / "benchmark.json").write_text(
        json.dumps({"run_kind": kind, "labels": labels, "primary_metric": "macro_f1",
                    "confidence_note": CONFIDENCE_NOTE, "models": results},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    tables = [
        ("Holdout classification performance", SCORES,
         ["Acc.", "M-P", "M-R", "M-F1", "W-P", "W-R", "W-F1", "OvR M-AUC", "OvR $\\mu$-AUC"]),
        ("Model resources", RESOURCES,
         ["Total params (M)", "Trainable (M)", "Epochs", "Time (s)", "Peak (MiB)",
          "Best (MiB)", "Resume (MiB)", "Adapter (MiB)", "Deploy (MiB)"]),
    ]
    units = dict.fromkeys(("comparable_cuda_peak_bytes", "best_checkpoint_bytes",
                           "resume_checkpoint_bytes", "adapter_bytes", "deployment_bytes"), 2**20)
    units.update(total_parameters=1e6, trainable_parameters=1e6)
    latex = ["% Requires the booktabs and graphicx packages."]
    for caption, keys, headers in tables:
        caption = f"Synthetic test data. {caption}" if synthetic else caption
        latex.extend([
            r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
            r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "r" * len(keys) + "}",
            r"\toprule", " & ".join(["Model", *headers]) + r" \\", r"\midrule",
        ])
        for row in rows:
            cells = [NAMES[row["model"]]]
            for key in keys:
                value = row[key]
                cells.append("--" if value is None else f"{value / units.get(key, 1):.3f}")
            latex.append(" & ".join(cells) + r" \\")
        latex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (output / "benchmark.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    render_figures(output / "figures", results, labels, synthetic=synthetic)


def verify_checkpoint(best: dict, report: dict, expected: dict, mapping: dict[str, int]) -> None:
    metadata = best.get("metadata") or {}
    if any(metadata.get(key) != value or report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a completed full experiment on the pinned clean splits: {expected['model']}")
    if best.get("assets", {}).get("label_to_id") != mapping:
        raise ValueError(f"Checkpoint class order differs from the canonical training mapping: {expected['model']}")
    history = report.get("history") or []
    if not history or any(not math.isfinite(row["validation"]["macro_f1"]) for row in history):
        raise ValueError("Missing or invalid validation history.")
    peak = max(history, key=lambda row: row["validation"]["macro_f1"])
    settings = report["settings"]
    if len(history) < settings["epochs"] and history[-1]["epoch"] - peak["epoch"] < settings["patience"]:
        raise ValueError("Training history is incomplete. Resume training before final evaluation.")
    if (best["epoch"] != peak["epoch"] or report["best_epoch"] != peak["epoch"]
            or not math.isclose(best["validation_macro_f1"], peak["validation"]["macro_f1"])):
        raise ValueError("Best checkpoint does not match validation Macro F1 selection history.")
    if expected["model"].startswith("bert"):
        architecture = metadata["architecture"]
        if architecture["label2id"] != mapping or architecture["id2label"] != {
            index: label for label, index in mapping.items()
        }:
            raise ValueError("BERT model configuration and checkpoint label mappings differ.")


def evaluate_benchmark(
    config_path: Path, run_ids: dict[str, str], benchmark_id: str, *,
    requested_device: str = "auto", batch_size: int = 32, offline: bool = False,
    private_errors: bool = False,
) -> Path:
    if set(run_ids) != set(NAMES):
        raise ValueError("Supply one completed experiment run ID for each of the four models.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value)
           for value in [benchmark_id, *run_ids.values()]):
        raise ValueError("Run identifiers must contain only letters, digits, underscores or hyphens.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    result_root = Path(config["paths"]["results"])
    output = result_root / "benchmarks" / benchmark_id
    if output.exists():
        raise FileExistsError(f"Choose a new benchmark ID: {output}.")
    candidates = {}
    for name in NAMES:
        relative = Path("experiments") / name / run_ids[name]
        checkpoint = Path(config["paths"]["checkpoints"]) / relative / "best.pt"
        history_path = result_root / relative / "history.json"
        if (not checkpoint.is_file() or not checkpoint.with_name("last.pt").is_file()
                or not history_path.is_file()):
            raise FileNotFoundError(f"Completed experiment artifacts required: {checkpoint} and {history_path}")
        if name == "bert_lora" and not (checkpoint.parent / "adapter" / "adapter_model.safetensors").is_file():
            raise FileNotFoundError("The completed LoRA run requires its native PEFT adapter export.")
        candidates[name] = checkpoint, json.loads(history_path.read_text(encoding="utf-8"))

    splits, _ = clean_splits(load_humaid(config_path, offline=offline))
    assets = fit_training_assets(splits["train"], build_vocabulary=False)
    ordered = sorted(assets.label_to_id, key=assets.label_to_id.__getitem__)
    for name, (checkpoint, report) in candidates.items():
        best = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        expected = {"model": name, "run_kind": "experiments", "dataset_revision": config["dataset"]["revision"],
                    "train_rows": len(splits["train"]), "validation_rows": len(splits["validation"])}
        if name.startswith("bert"):
            expected.update({key: config["models"][name][key]
                             for key in ("pretrained_model", "pretrained_revision")})
        verify_checkpoint(best, report, expected, assets.label_to_id)
        del best

    profiles = [resource_profile(report) for _, report in candidates.values()]
    comparable = profiles[0] is not None and all(profile == profiles[0] for profile in profiles)
    device = select_device(requested_device)
    results = {}
    for name, (checkpoint, report) in candidates.items():
        if name == "bert_lora":
            model, collator = load_bert_lora(checkpoint, device, local_files_only=offline)
        elif name == "bert_full":
            model, collator = load_bert_full(checkpoint, device)
        else:
            model, collator = load_scratch(name, checkpoint, device)
        test = splits["test"]
        loader = make_loader(test, collator, batch_size=batch_size, device=device)
        targets, probabilities = predict_batches(model, loader, device, assets.num_labels)
        del model, loader
        metrics = score_predictions(targets, probabilities, ordered)
        if private_errors:
            private = result_root / "private" / "benchmarks" / benchmark_id
            private.mkdir(parents=True, exist_ok=True)
            predicted = probabilities.argmax(axis=1)
            errors = [
                {"row_index": int(i), TEXT_COLUMN: test[int(i)][TEXT_COLUMN], "true_label": ordered[targets[i]],
                 "predicted_label": ordered[predicted[i]], "confidence": float(probabilities[i, predicted[i]])}
                for i in (targets != predicted).nonzero()[0]
            ]
            (private / f"{name}_errors.json").write_text(
                json.dumps({"confidence_note": CONFIDENCE_NOTE, "errors": errors}, ensure_ascii=False,
                           allow_nan=False, indent=2) + "\n", encoding="utf-8",
            )
        history = report["history"]
        length = sum(row["epoch_seconds"] for row in history)
        peaks = [row["cuda_peak_allocated_bytes"] for row in history if "cuda_peak_allocated_bytes" in row]
        tokenizer_bytes = sum(path.stat().st_size for path in (checkpoint.parent / "tokenizer").glob("*")
                              if path.is_file())
        adapter_bytes = None
        deployment = checkpoint.stat().st_size + tokenizer_bytes
        if name == "bert_lora":
            adapter = checkpoint.parent / "adapter"
            adapter_bytes = (adapter / "adapter_model.safetensors").stat().st_size
            base_files = [
                Path(hf_hub_download(report["pretrained_model"], filename, revision=report["pretrained_revision"],
                                     local_files_only=offline))
                for filename in ("model.safetensors", "config.json")
            ]
            deployment += sum(path.stat().st_size for path in base_files)
        results[name] = {
            "run_id": run_ids[name], "best_epoch": report["best_epoch"], "test_rows": len(test),
            "dataset_revision": config["dataset"]["revision"], "metrics": metrics,
            "history": [{key: value for key, value in epoch.items() if key != "hardware"} for epoch in history],
            "resources": {
                "runtime_comparable": comparable,
                "training_device": report["device"],
                "observed_seconds": length, "observed_cuda_peak_bytes": max(peaks, default=None),
                "comparable_seconds": length if comparable else None,
                "comparable_cuda_peak_bytes": max(peaks, default=None) if comparable else None,
                "total_parameters": report["total_parameters"], "trainable_parameters": report["trainable_parameters"],
                "epochs_completed": len(history), "best_checkpoint_bytes": checkpoint.stat().st_size,
                "resume_checkpoint_bytes": (checkpoint.parent / "last.pt").stat().st_size,
                "adapter_bytes": adapter_bytes, "deployment_bytes": deployment,
            },
        }
    write_reports(output, results, ordered)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for model in NAMES:
        parser.add_argument(f"--{model.replace('_', '-')}", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--private-errors", action="store_true")
    args = parser.parse_args()
    print(evaluate_benchmark(args.config, {model: getattr(args, model) for model in NAMES},
                             args.id, requested_device=args.device, batch_size=args.batch_size,
                             offline=args.offline, private_errors=args.private_errors))


if __name__ == "__main__":
    main()
