"""Compare matched BERT run reports without mixing smoke and experiment results."""

import argparse
import json
from pathlib import Path


def compare_bert(full: dict, lora: dict) -> dict:
    """Summarize efficiency only after checking the shared run protocol."""
    if (full["model"], lora["model"]) != ("bert_full", "bert_lora"):
        raise ValueError("Supply Full Fine-Tuning and LoRA histories in that order.")
    common = (
        "run_kind", "dataset_revision", "pretrained_model", "pretrained_revision", "label_to_id",
        "train_rows", "validation_rows", "max_length", "batch_size", "device", "torch_version",
    )
    differences = [key for key in common if full[key] != lora[key]]
    differences.extend(
        key for key in full["settings"]
        if key != "learning_rate" and full["settings"][key] != lora["settings"].get(key)
    )
    if full.get("cuda_device_name") != lora.get("cuda_device_name"):
        differences.append("cuda_device_name")
    if differences:
        raise ValueError(f"Run conditions differ: {', '.join(differences)}.")
    return {
        "run_kind": full["run_kind"],
        "device": full["device"],
        "cuda_device_name": full.get("cuda_device_name"),
        "trainable_reduction_percent": 100 * (1 - lora["trainable_parameters"] / full["trainable_parameters"]),
        "models": {
            run["model"]: {
                "learning_rate": run["settings"]["learning_rate"],
                "total_parameters": run["total_parameters"],
                "trainable_parameters": run["trainable_parameters"],
                "frozen_parameters": run["frozen_parameters"],
                "trainable_percent": run["trainable_percent"],
                "epochs_completed": len(run["history"]),
                "training_and_validation_seconds": run["training_and_validation_seconds"],
                "cuda_peak_allocated_bytes": run["cuda_peak_allocated_bytes"],
                "checkpoint_bytes": run["checkpoint_bytes"],
            }
            for run in (full, lora)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_history", type=Path)
    parser.add_argument("lora_history", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    full, lora = [json.loads(path.read_text(encoding="utf-8"))
                  for path in (args.full_history, args.lora_history)]
    result = json.dumps(compare_bert(full, lora), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
