"""Measure real local development checkpoints without training."""
import argparse
import json
import statistics
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from backend.config import MODEL_NAMES, Settings
from backend.models import ModelService
from src import inference

TEXT = "Floodwaters have blocked the main bridge. Please use the northern route."


def elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    service = ModelService(Settings(development=True, device="cpu"))
    report = {"mode": "development", "device": "cpu", "torch": str(torch.__version__),
              "torch_threads": torch.get_num_threads(), "warmup_runs": 5, "measured_runs": 20,
              "scope": "Tokenization, forward pass, softmax and transfer to CPU. Loading and HTTP excluded.",
              "models": {}}
    for model in MODEL_NAMES:
        phases = {}
        with ExitStack() as stack:
            for function, phase in (
                ("load_bert_tokenizer", "tokenizer_load_ms"),
                ("build_bert_classifier", "pretrained_base_load_ms"),
                ("apply_bert_lora", "lora_setup_ms"),
                ("load_adapter_state", "adapter_state_load_ms"),
            ):
                original = getattr(inference, function)
                def measure(*positional, fn=original, key=phase, **named):
                    start = perf_counter()
                    result = fn(*positional, **named)
                    phases[key] = elapsed(start)
                    return result
                stack.enter_context(patch.object(inference, function, measure))

            loader = service._load
            def measure_load(*positional):
                start = perf_counter()
                result = loader(*positional)
                phases["total_load_path_ms"] = elapsed(start)
                return result

            start = perf_counter()
            with patch.object(service, "_load", measure_load):
                first = service.predict(model, TEXT)
            cold_total = elapsed(start)
        cached = service.loaded
        assert cached is not None
        for _ in range(5):
            service.predict(model, TEXT)
        timings = [service.predict(model, TEXT).inference_ms for _ in range(20)]
        assert service.loaded is cached
        report["models"][model] = {
            **phases, "cold_request_ms": cold_total, "first_inference_ms": first.inference_ms,
            "warm_median_ms": statistics.median(timings), "warm_mean_ms": statistics.mean(timings),
            "warm_samples_ms": timings, "same_cached_model_after_repeats": True,
        }

    # Reproduce two consecutive comparisons with the single-model cache policy.
    report["sequential_passes_ms"] = [
        {model: service.predict(model, TEXT).inference_ms for model in MODEL_NAMES} for _ in range(2)
    ]
    content = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
