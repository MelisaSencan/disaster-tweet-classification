"""Read public aggregate artifacts. Raw tweet examples are excluded."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import yaml

from backend.config import Settings

ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def project_config(settings: Settings) -> dict:
    return yaml.safe_load((settings.root / "configs/config.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def histogram(paths: tuple[Path, ...]) -> list[dict]:
    if not all(path.is_file() for path in paths):
        return []
    from pyarrow.parquet import ParquetFile
    counts: Counter = Counter()
    for path in paths:
        for batch in ParquetFile(path).iter_batches(columns=["tweet_text"]):
            counts.update(min(len(text.split()) // 5 * 5, 95)
                          for text in batch.column(0).to_pylist() if text and text.strip())
    return [{"range": f"{i}–{i+4}" if i < 95 else "95+", "count": counts[i]}
            for i in range(0, 100, 5)]


def dataset_overview(settings: Settings, *, with_histogram: bool = False) -> dict:
    eda = read_json(settings.root / "results/eda/summary.json")
    prep = read_json(settings.root / "results/preprocessing/summary.json")
    config = project_config(settings)
    clean = {name: row["after"] for name, row in prep.get("splits", {}).items()}
    data = {
        "name": config["dataset"]["id"], "source": "https://huggingface.co/datasets/QCRI/HumAID-all",
        "original_total": eda.get("total_rows"), "cleaned_total": sum(clean.values()) if clean else None,
        "original_splits": eda.get("split_rows", {}), "cleaned_splits": clean,
        "removed_duplicates": sum(row["within_split"] + row["cross_split"]
                                  for row in prep.get("splits", {}).values()) if clean else None,
        "labels": list(prep.get("label_to_id", {})) or eda.get("labels", []),
        "distribution": eda.get("label_distribution", {}), "imbalance": eda.get("imbalance", {}),
        "lengths": eda.get("lengths", {}).get("overall", {}),
        "folds": config["cross_validation"]["n_splits"],
    }
    if with_histogram:
        release = config["dataset"]
        root = settings.root / config["paths"]["data"] / "humaid" / release["revision"]
        data["histogram"] = histogram(tuple(root / path for path in release["files"].values()))
    return data


def architectures(settings: Settings) -> dict:
    config = project_config(settings)
    prep = read_json(settings.root / "results/preprocessing/summary.json")
    vocab, labels = prep.get("vocabulary_size"), prep.get("num_labels")
    result = {}
    for model_id, model in config["models"].items():
        dimensions = {key: model[key] for key in (
            "embedding_dim", "hidden_dim", "num_layers", "filters_per_kernel", "kernel_sizes",
            "dropout", "rank", "alpha", "target_modules",
        ) if key in model}
        dimensions.update(max_length=model.get("max_length", config["training"]["max_length"]), classes=labels)
        total = trainable = None
        if model_id in ("textcnn", "bilstm") and vocab and labels:
            embed = model["embedding_dim"]
            if model_id == "textcnn":
                filters, kernels = model["filters_per_kernel"], model["kernel_sizes"]
                total = vocab * embed + sum(filters * (embed * size + 1) for size in kernels)
                total += labels * (filters * len(kernels) + 1)
            else:
                hidden, depth = model["hidden_dim"], model["num_layers"]
                total = vocab * embed + 8 * hidden * (embed + hidden + 2)
                total += (depth - 1) * 8 * hidden * (3 * hidden + 2) + labels * (2 * hidden + 1)
            trainable = total
        elif model_id.startswith("bert_"):
            run = settings.runs.get(model_id, "")
            meta = (read_json(settings.root / "results/experiments" / model_id / run / "history.json")
                    if isinstance(run, str) and ID_PATTERN.fullmatch(run) and not settings.development else {})
            if settings.development:
                run = "phase6_cpu" if model_id == "bert_full" else "phase7_cpu"
                meta = read_json(settings.root / "results/smoke" / model_id / run / "history.json")
            architecture = meta.get("architecture", {})
            dimensions.update({key: architecture[key] for key in
                               ("hidden_size", "num_hidden_layers", "num_attention_heads") if key in architecture})
            lora_matches = model_id == "bert_full" or all(
                meta.get("lora", {}).get(key) == model[key] for key in ("rank", "alpha", "dropout", "target_modules")
            )
            if meta.get("num_labels") == labels and lora_matches:
                total, trainable = meta.get("total_parameters"), meta.get("trainable_parameters")
        result[model_id] = {**dimensions, "total_parameters": total, "trainable_parameters": trainable}
    return result


def report_file(settings: Settings, kind: str) -> tuple[Path | None, dict]:
    if kind == "benchmark":
        directory, selected, filename = settings.root / "results/benchmarks", settings.benchmark_id, "benchmark.json"
        field, expected = "run_kind", "final_test"
    else:
        directory, selected = settings.root / "results/cross_validation/experiments", settings.cv_id
        filename, field, expected = "report/summary.json", "kind", "experiments"
    if selected and not ID_PATTERN.fullmatch(selected):
        return None, {}
    candidates = [directory / selected] if selected else sorted(directory.glob("*"), reverse=True)
    for candidate in candidates:
        path = candidate / filename
        if not path.resolve().is_relative_to(directory.resolve()):
            continue
        data = read_json(path)
        if data.get(field) == expected:
            if kind == "benchmark":
                latency_path = path.parent / "latency.json"
                if latency_path.resolve().is_relative_to(path.parent.resolve()):
                    latency = read_json(latency_path)
                    if latency:
                        data["latency"] = latency
            if kind == "cross-validation":
                data = {key: data[key] for key in ("kind", "primary_metric", "completed_folds", "summary", "fold_records")
                        if key in data}
                data["fold_records"] = {
                    model: [{"fold": item["context"]["fold"], **item["metrics"]} for item in folds]
                    for model, folds in data.get("fold_records", {}).items()
                }
            return path, data
    return None, {}


def figure_files(path: Path | None) -> list[str]:
    if path is None:
        return []
    folder = path.parent / "figures"
    return sorted(file.name for file in folder.glob("*")
                  if file.suffix in {".png", ".pdf"} and re.fullmatch(r"[a-z0-9_]+", file.stem)
                  and file.is_file() and file.resolve().is_relative_to(folder.resolve()))
