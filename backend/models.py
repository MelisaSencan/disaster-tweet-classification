"""Single-model lazy cache and sequential inference service."""
import gc
import pickle
from threading import RLock
from time import perf_counter

from backend.analytics import ID_PATTERN, architectures, dataset_overview, project_config
from backend.config import MODEL_NAMES, SMOKE_RUNS, Settings
from backend.schemas import ModelInfo, Prediction


def synchronize(device):
    """Wait for queued accelerator work at the inference timing boundaries."""
    if device.type in {"mps", "cuda"}:
        import torch
        if device.type == "mps":
            torch.mps.synchronize()
        else:
            torch.cuda.synchronize(device)


class Unavailable(RuntimeError):
    pass


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = RLock()
        self.loaded = None

    def checkpoint(self, model_id):
        runs = SMOKE_RUNS | self.settings.runs if self.settings.development else self.settings.runs
        run = runs.get(model_id, "")
        if not isinstance(run, str) or not ID_PATTERN.fullmatch(run):
            return None
        config = project_config(self.settings)
        kind = "smoke" if self.settings.development else "experiments"
        root = self.settings.root / config["paths"]["checkpoints"] / kind
        path = root / model_id / run / "best.pt"
        return path if path.is_file() and path.resolve().is_relative_to(root.resolve()) else None

    def info(self, model_id):
        path = self.checkpoint(model_id)
        status = "Ready for inference" if path else "Checkpoint unavailable"
        if path and model_id.startswith("bert_") and not (path.parent / "tokenizer/tokenizer_config.json").is_file():
            status, path = "Tokenizer files unavailable", None
        if path and model_id == "bert_lora":
            from huggingface_hub import try_to_load_from_cache
            config = project_config(self.settings)["models"][model_id]
            cached = [try_to_load_from_cache(config["pretrained_model"], filename,
                                             revision=config["pretrained_revision"])
                      for filename in ("config.json", "model.safetensors")]
            if not all(isinstance(item, str) for item in cached):
                status, path = "Pinned BERT base unavailable in local cache", None
        dims = architectures(self.settings)[model_id]
        return ModelInfo(id=model_id, name=MODEL_NAMES[model_id], available=path is not None,
                         status=status, development=bool(path and self.settings.development),
                         total_parameters=dims["total_parameters"], trainable_parameters=dims["trainable_parameters"])

    def _load(self, model_id):
        import torch
        from src.inference import load_bert_full, load_bert_lora, load_scratch
        from src.training import select_device

        status = self.info(model_id)
        if not status.available:
            raise Unavailable(status.status)
        path = self.checkpoint(model_id)
        assert path is not None
        stamp = (path, path.stat().st_mtime_ns)
        if self.loaded and self.loaded[0] == stamp:
            return self.loaded[1:]
        self.loaded = None
        gc.collect()
        device = select_device(self.settings.device)
        if device.type == "mps":
            torch.mps.empty_cache()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        metadata = state.get("metadata") or {}
        expected = "smoke" if self.settings.development else "experiments"
        labels = dataset_overview(self.settings)["labels"]
        if (metadata.get("run_kind") != expected or metadata.get("model") != model_id
                or metadata.get("dataset_revision") != project_config(self.settings)["dataset"]["revision"]
                or (labels and state.get("assets", {}).get("label_to_id") != dict(zip(labels, range(len(labels)))))):
            raise Unavailable("Checkpoint provenance or class order does not match this deployment.")
        if model_id == "bert_lora":
            base = project_config(self.settings)["models"][model_id]
            if any(metadata.get(key) != base[key] for key in ("pretrained_model", "pretrained_revision")):
                raise Unavailable("Adapter does not match the pinned pretrained BERT base.")
        del state
        if model_id == "bert_full":
            model, collator = load_bert_full(path, device)
        elif model_id == "bert_lora":
            model, collator = load_bert_lora(path, device, local_files_only=True)
        else:
            model, collator = load_scratch(model_id, path, device)
        self.loaded = stamp, model, collator
        return model, collator

    def predict(self, model_id, text):
        with self.lock:
            try:
                model, collator = self._load(model_id)
                from src.inference import predict_bert, predict_scratch
                predict = predict_bert if model_id.startswith("bert_") else predict_scratch
                device = next(model.parameters()).device
                synchronize(device)
                start = perf_counter()
                result = predict(text, model, collator)
                synchronize(device)
                return Prediction(model_id=model_id, development=self.settings.development,
                                  inference_ms=(perf_counter() - start) * 1000, **result)
            except Unavailable:
                raise
            except (RuntimeError, ValueError, OSError, KeyError, TypeError, pickle.UnpicklingError) as exc:
                self.loaded = None
                raise Unavailable("The selected checkpoint could not be loaded or used on this device.") from exc
