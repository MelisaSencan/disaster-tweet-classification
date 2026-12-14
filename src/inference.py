"""Load scratch classifier checkpoints and classify English tweets."""

from functools import partial
from pathlib import Path

import torch
from peft import PeftModel
from transformers import PreTrainedModel

from src.dataset import TweetCollator, load_bert_tokenizer
from src.evaluation import classification_logits, move_batch
from src.models.bert import build_bert_classifier, restore_bert_classifier
from src.models.bert_lora import apply_bert_lora, load_adapter_state
from src.models.bilstm import BiLSTM
from src.models.scratch import build_scratch_model
from src.models.textcnn import TextCNN
from src.preprocessing import TrainingAssets


def load_scratch(
    name: str, checkpoint_path: Path, device: torch.device
) -> tuple[TextCNN | BiLSTM, TweetCollator]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata") or {}
    if metadata.get("model") != name:
        raise ValueError(f"Expected a {name} best checkpoint with architecture metadata.")
    assets = TrainingAssets(**checkpoint["assets"])
    model, _ = build_scratch_model(name, metadata["architecture"], assets)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, TweetCollator(assets, metadata["max_length"])


@torch.inference_mode()
def predict_scratch(
    text: str, model: TextCNN | BiLSTM, collator: TweetCollator
) -> dict[str, str | float | dict[str, float]]:
    if not text.strip():
        raise ValueError("Enter a tweet with at least one non-whitespace character.")
    device = model.embedding.weight.device
    batch = collator([(text, 0)])
    logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
    probabilities = logits.float().softmax(dim=-1)[0].cpu().tolist()
    scores = {label: probabilities[index] for label, index in collator.assets.label_to_id.items()}
    category = max(scores, key=scores.__getitem__)
    return {"category": category, "confidence": scores[category], "probabilities": scores}


load_textcnn = partial(load_scratch, "textcnn")
load_bilstm = partial(load_scratch, "bilstm")
predict_textcnn = predict_scratch
predict_bilstm = predict_scratch


def load_bert_full(
    checkpoint_path: Path, device: torch.device
) -> tuple[PreTrainedModel, TweetCollator]:
    """Recover BERT weights, label mappings, and the tokenizer from local artifacts."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    metadata = checkpoint.get("metadata") or {}
    if metadata.get("model") != "bert_full":
        raise ValueError("Expected a BERT Full Fine-Tuning best checkpoint.")
    assets = TrainingAssets(**checkpoint["assets"])
    model = restore_bert_classifier(metadata["architecture"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    tokenizer = load_bert_tokenizer(str(checkpoint_path.parent / "tokenizer"), local_files_only=True)
    return model, TweetCollator(assets, metadata["max_length"], tokenizer)


@torch.inference_mode()
def predict_bert(
    text: str, model: PreTrainedModel | PeftModel, collator: TweetCollator
) -> dict[str, str | float | dict[str, float]]:
    if not text.strip():
        raise ValueError("Enter a tweet with at least one non-whitespace character.")
    features, _ = move_batch(collator([(text, 0)]), model.device)
    logits = classification_logits(model, features, collator.assets.num_labels)
    probabilities = logits.float().softmax(dim=-1)[0].cpu().tolist()
    scores = {label: probabilities[index] for label, index in collator.assets.label_to_id.items()}
    category = max(scores, key=scores.__getitem__)
    return {"category": category, "confidence": scores[category], "probabilities": scores}


def load_bert_lora(
    checkpoint_path: Path, device: torch.device, *, local_files_only: bool = False,
) -> tuple[PeftModel, TweetCollator]:
    """Rebuild the pinned BERT base and attach the saved PEFT adapter and task head."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    metadata = checkpoint.get("metadata") or {}
    if metadata.get("model") != "bert_lora":
        raise ValueError("Expected a BERT LoRA best checkpoint.")
    assets = TrainingAssets(**checkpoint["assets"])
    base = build_bert_classifier(
        metadata["pretrained_model"], assets, revision=metadata["pretrained_revision"],
        local_files_only=local_files_only,
    )
    model = apply_bert_lora(base, metadata["lora"], metadata["pretrained_revision"])
    load_adapter_state(model, checkpoint["model"])
    model.requires_grad_(False).to(device).eval()
    tokenizer = load_bert_tokenizer(str(checkpoint_path.parent / "tokenizer"), local_files_only=True)
    return model, TweetCollator(assets, metadata["max_length"], tokenizer)
