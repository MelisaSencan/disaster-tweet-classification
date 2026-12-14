"""Preparation, audit, and artifact transfer for the hosted Colab workflow."""
import argparse
import json
import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import yaml

MODELS = ("textcnn", "bilstm", "bert_full", "bert_lora")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def checked_id(value: str) -> str:
    if not ID.fullmatch(value):
        raise ValueError("Use a run ID containing only letters, digits, underscores and hyphens.")
    return value


def verify_data(config: Path, *, offline: bool = False) -> dict:
    from src.data_loader import LABEL_COLUMN, TEXT_COLUMN, load_humaid
    from src.preprocessing import clean_splits, fit_training_assets, normalize_text

    cleaned, _ = clean_splits(load_humaid(config, offline=offline))
    counts = {key: len(rows) for key, rows in cleaned.items()}
    if counts != {"train": 53527, "validation": 7792, "test": 15159}:
        raise ValueError(f"Pinned clean split counts differ: {counts}")
    mapping = fit_training_assets(cleaned["train"], build_vocabulary=False).label_to_id
    seen = set()
    for rows in cleaned.values():
        keys = {normalize_text(text).casefold() for text in rows[TEXT_COLUMN]}
        if len(keys) != len(rows) or keys & seen or set(rows.unique(LABEL_COLUMN)) != set(mapping):
            raise ValueError("Duplicate normalized text, split overlap, or label coverage mismatch.")
        seen.update(keys)
    return {"splits": counts, "total": sum(counts.values()), "label_to_id": mapping}


def runtime_check(config: Path, model: str, *, full: bool, fp16: bool, cv_mode: bool = False) -> dict:
    import torch

    settings = yaml.safe_load(config.read_text())
    spec = settings["models"][model]
    batch = spec["batch_size"]
    length = spec.get("max_length", settings["training"]["max_length"])
    if not full:
        smoke = settings["cross_validation"]["smoke_test"] if cv_mode else spec["smoke_test"]
        batch = smoke.get("batch_size", batch)
        length = smoke.get("max_length", length)
    if not isinstance(batch, int) or batch < 1 or not isinstance(length, int) or length < 1:
        raise ValueError("Batch size and sequence length must be positive integers.")
    if model.startswith("bert_") and not 2 <= length <= 512:
        raise ValueError("BERT requires 2–512 tokens including special tokens.")
    info = {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "batch_size": batch, "max_length": length, "fp16": fp16}
    if not torch.cuda.is_available():
        if full or fp16:
            raise RuntimeError("Select a CUDA GPU runtime before running full training or FP16.")
        return {**info, "device": "cpu"}
    free, total = torch.cuda.mem_get_info()
    info.update(device="cuda", gpu=torch.cuda.get_device_name(0), available_gib=round(free / 2**30, 2),
                total_gib=round(total / 2**30, 2))
    # Baseline memory guard; the matched pilot checks the actual training workload.
    floor_gib = 4 if model == "bert_full" else 2 if model == "bert_lora" else 1
    if free < floor_gib * 2**30:
        raise RuntimeError(f"Less than {floor_gib} GiB free for {model}. Release GPU memory and retry.")
    if fp16:
        x = torch.randn(32, 32, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.float16):
            y = x @ x
        scaler = torch.amp.GradScaler("cuda")
        scaler.scale(y.float().mean()).backward()
        torch.cuda.synchronize()
        if y.dtype != torch.float16 or x.grad is None or not x.grad.isfinite().all().item():
            raise RuntimeError("CUDA FP16 forward/backward preflight failed.")
    return info


def holdout_state(results: Path, checkpoints: Path, model: str, run: str, smoke: bool) -> str:
    relative = Path("smoke" if smoke else "experiments") / model / checked_id(run)
    best = checkpoints / relative / "best.pt"
    last = checkpoints / relative / "last.pt"
    history = results / relative / "history.json"
    if best.is_file() and history.is_file():
        return "completed"
    if last.is_file():
        return "resumable"
    return "incomplete" if best.exists() or history.exists() else "not_started"


def workflow_manifest(config: Path, runs: dict, protocol: str, *, smoke: bool) -> dict:
    settings = yaml.safe_load(config.read_text())
    paths = settings["paths"]
    results, checkpoints = Path(paths["results"]), Path(paths["checkpoints"])
    kind = "smoke" if smoke else "experiments"
    relative = Path("cross_validation") / kind / checked_id(protocol)
    folds = {}
    for model in MODELS:
        folds[model] = {}
        for index in range(1, 6):
            fold = f"fold_{index:02d}"
            record = results / relative / model / f"{fold}.json"
            last = checkpoints / relative / model / fold / "last.pt"
            status = json.loads(record.read_text()).get("status") if record.is_file() else None
            folds[model][index] = "completed" if status == "completed" else "resumable" if last.is_file() else "not_started"
    manifest = {
        "kind": kind, "holdout": {key: {"run_id": runs[key], "status": holdout_state(
            results, checkpoints, key, runs[key], smoke)} for key in MODELS},
        "cv_protocol_id": protocol, "folds": folds,
    }
    from src.cv_splits import write_json_atomic
    write_json_atomic(results / "colab" / kind / f"{protocol}_manifest.json", manifest)
    return manifest


def _add(archive: ZipFile, root: Path, path: Path) -> None:
    if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()):
        archive.write(path, path.relative_to(root), compress_type=ZIP_STORED if path.suffix == ".pt" else ZIP_DEFLATED)


def source_package(root: Path, output: Path) -> None:
    with ZipFile(output, "x") as archive:
        for filename in ("README.md", "requirements.txt", ".gitignore"):
            _add(archive, root, root / filename)
        for name, suffixes in (
            ("src", {".py"}), ("configs", {".yaml"}), ("notebooks", {".ipynb"}),
            ("results/eda", {".png", ".pdf"}), ("docs", {".md"}),
        ):
            for item in sorted((root / name).rglob("*")):
                if item.suffix in suffixes and not any(part.startswith(".") for part in item.relative_to(root).parts):
                    _add(archive, root, item)
        for name in ("results/eda/summary.json", "results/preprocessing/summary.json"):
            _add(archive, root, root / name)


def export_package(config: Path, runs: dict, benchmark_id: str, protocol: str, output: Path) -> None:
    import torch

    paths = yaml.safe_load(config.read_text())["paths"]
    root = Path.cwd()
    benchmark = root / paths["results"] / "benchmarks" / checked_id(benchmark_id)
    cv = root / paths["results"] / "cross_validation/experiments" / checked_id(protocol) / "report"
    bench = json.loads((benchmark / "benchmark.json").read_text())
    if bench["run_kind"] != "final_test" or set(bench["models"]) != set(MODELS):
        raise ValueError("A completed four-model final-test benchmark is required.")
    files, sidecars = [], {}
    for model in MODELS:
        relative = Path("experiments") / model / checked_id(runs[model])
        directory = root / paths["checkpoints"] / relative
        best = directory / "best.pt"
        if bench["models"][model]["run_id"] != runs[model]:
            raise ValueError(f"Benchmark run does not match {model}.")
        state = torch.load(best, map_location="cpu", mmap=True, weights_only=True)
        if state["metadata"]["run_kind"] != "experiments" or state["metadata"]["model"] != model:
            raise ValueError(f"Invalid experiment checkpoint for {model}.")
        sidecars[(directory / "inference_assets.json").relative_to(root)] = state["assets"]
        files += [best, root / paths["results"] / relative / "history.json"]
        for name in ("tokenizer", "adapter"):
            files += [item for item in (directory / name).glob("*")
                      if item.suffix in {".json", ".txt", ".safetensors"}]
        if model.startswith("bert") and not (directory / "tokenizer/tokenizer_config.json").is_file():
            raise FileNotFoundError(f"Tokenizer missing for {model}.")
        del state
    reports = [benchmark]
    if (cv / "summary.json").is_file():
        if json.loads((cv / "summary.json").read_text()).get("kind") != "experiments":
            raise ValueError("Unexpected CV report type.")
        reports.append(cv)
    for directory in reports:
        files += [item for item in directory.glob("*") if item.suffix in {".csv", ".json", ".tex"}]
        files += [item for item in (directory / "figures").glob("*") if item.suffix in {".png", ".pdf"}]
    with ZipFile(output, "x") as archive:
        for path in files:
            _add(archive, root, path)
        for path, values in sidecars.items():
            archive.writestr(path.as_posix(), json.dumps(values, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source_package(Path.cwd(), args.output)


def inference_latency(config: Path, runs: dict, destination: Path, *, loading_device: str = "cuda") -> dict:
    """Fixed synthetic inputs, same device, and separate load/first/warm measurements."""
    import csv
    import gc
    from statistics import mean, median
    from time import perf_counter

    import torch
    from src.cv_splits import write_json_atomic
    from src.inference import load_bert_full, load_bert_lora, load_scratch, predict_bert, predict_scratch
    from src.training import select_device

    device = select_device(loading_device)
    benchmark = json.loads((destination / "benchmark.json").read_text())
    if benchmark["run_kind"] != "final_test" or any(
        benchmark["models"][key]["run_id"] != runs[key] for key in MODELS
    ):
        raise ValueError("Latency requires the matching completed benchmark.")
    from huggingface_hub import snapshot_download
    lora = yaml.safe_load(config.read_text())["models"]["bert_lora"]
    snapshot_download(repo_id=lora["pretrained_model"], revision=lora["pretrained_revision"],
                      allow_patterns=["config.json", "model.safetensors"])
    examples = ["Floodwater closed the north bridge.", "A local shelter needs water, blankets and volunteers.",
                "Residents near Oak Valley should follow the evacuation route to the civic center."]
    root = Path(yaml.safe_load(config.read_text())["paths"]["checkpoints"])
    rows = []
    for name in MODELS:
        path = root / "experiments" / name / checked_id(runs[name]) / "best.pt"
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if state["metadata"]["run_kind"] != "experiments" or state["metadata"]["model"] != name:
            raise ValueError(f"Checkpoint is not an experiment for {name}.")
        del state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        start = perf_counter()
        if name == "bert_full":
            model, collator = load_bert_full(path, device)
        elif name == "bert_lora":
            model, collator = load_bert_lora(path, device, local_files_only=True)
        else:
            model, collator = load_scratch(name, path, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        load_ms = (perf_counter() - start) * 1000
        predict = predict_bert if name.startswith("bert_") else predict_scratch

        def time_call(text: str) -> float:
            start = perf_counter()
            predict(text, model, collator)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return (perf_counter() - start) * 1000

        first = time_call(examples[0])
        for _ in range(5):
            for text in examples:
                time_call(text)
        samples = [time_call(text) for _ in range(20) for text in examples]
        rows.append({"model": name, "load_ms": load_ms, "first_ms": first,
                     "warm_mean_ms": mean(samples), "warm_median_ms": median(samples), "samples": len(samples)})
        del model, collator
    report = {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "precision": "float32", "batch_size": 1, "warmup_per_input": 5,
              "synthetic_inputs": len(examples), "models": rows}
    write_json_atomic(destination / "latency.json", report)
    with (destination / "latency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report
