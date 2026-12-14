"""Verify the BERT adapter to the shared training and checkpoint interfaces."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset
from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

from src.dataset import TweetCollator, load_bert_tokenizer, make_loader
from src.inference import load_bert_full, predict_bert
from src.models.bert import build_bert_classifier
from src.preprocessing import fit_training_assets
from src.train_bert import sample_label_coverage
from src.training import TrainingSettings, fit, seed_everything


@pytest.mark.parametrize("device_name", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is unavailable"
    )),
])
def test_full_finetuning_and_offline_checkpoint(tmp_path: Path, device_name: str) -> None:
    """Use a small local pretrained-format fixture for repeatable offline tests."""
    device = torch.device(device_name)
    seed_everything(42)
    pretrained = tmp_path / "base"
    pretrained.mkdir()
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alert", "safe", "flood", "!"]
    vocab_path = pretrained / "vocab.txt"
    vocab_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_path)).save_pretrained(pretrained)
    base = BertForMaskedLM(BertConfig(
        vocab_size=len(tokens), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=32,
    ))
    base.save_pretrained(pretrained)

    train = Dataset.from_dict({
        "tweet_text": ["flood alert!", "safe", "flood flood", "alert", "safe safe", "alert alert"],
        "class_label": ["a", "b", "a", "c", "b", "c"],
    })
    validation = Dataset.from_dict({
        "tweet_text": ["flood!", "safe!", "alert!"], "class_label": ["a", "b", "c"],
    })
    assets = fit_training_assets(train, build_vocabulary=False)
    encoder_weight = base.bert.encoder.layer[0].attention.self.query.weight
    model = build_bert_classifier(str(pretrained), assets, local_files_only=True).to(device)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert model.config.num_labels == 3
    assert model.config.label2id == assets.label_to_id
    assert model.config.id2label == {0: "a", 1: "b", 2: "c"}
    query = model.bert.encoder.layer[0].attention.self.query.weight
    torch.testing.assert_close(query.detach().cpu(), encoder_weight.detach())

    tokenizer = load_bert_tokenizer(str(pretrained), local_files_only=True)
    collator = TweetCollator(assets, max_length=8, bert_tokenizer=tokenizer)
    batch = collator([("safe!", 1), ("flood " * 20, 0)])
    assert batch["attention_mask"].sum(dim=1).tolist() == [4, 8]
    assert batch["input_ids"][1, -1] == tokenizer.sep_token_id
    labels = batch.pop("labels").to(device)
    features = {key: value.to(device) for key, value in batch.items()}
    logits = model(**features).logits
    assert logits.shape == (2, 3)
    torch.nn.functional.cross_entropy(logits, labels).backward()
    assert query.grad is not None and query.grad.isfinite().all() and query.grad.any()
    assert model.classifier.weight.grad is not None and model.classifier.weight.grad.any()

    checkpoint_dir = tmp_path / "run"
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
    previous_query = query.detach().clone()
    previous_head = model.classifier.weight.detach().clone()
    metadata = {"model": "bert_full", "architecture": model.config.to_dict(), "max_length": 8}
    settings = TrainingSettings(
        epochs=1, learning_rate=0.001, class_weighting=True, warmup_ratio=0.1,
        max_grad_norm=1.0, mixed_precision=device_name == "cuda",
    )
    history = fit(
        model, make_loader(train, collator, batch_size=2, training=True, device=device),
        make_loader(validation, collator, batch_size=2, device=device),
        assets, settings, checkpoint_dir, device, checkpoint_metadata=metadata,
    )
    assert len(history) == 1
    assert not torch.equal(query, previous_query)
    assert not torch.equal(model.classifier.weight, previous_head)
    state = torch.load(checkpoint_dir / "last.pt", weights_only=True, map_location="cpu")
    assert state["scheduler"]["last_epoch"] > 0
    if device_name == "cuda":
        assert history[0]["cuda_peak_allocated_bytes"] > 0
    restored, restored_collator = load_bert_full(checkpoint_dir / "best.pt", device)
    assert restored.config.label2id == model.config.label2id
    assert restored.config.id2label == model.config.id2label
    torch.testing.assert_close(restored(**features).logits, model.eval()(**features).logits)
    prediction = predict_bert("flood!", restored, restored_collator)
    assert set(prediction["probabilities"]) == set(assets.label_to_id)
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)


def test_smoke_sampler_covers_all_labels_reproducibly() -> None:
    rows = Dataset.from_dict({
        "tweet_text": [f"tweet {index}" for index in range(8)],
        "class_label": ["a", "a", "a", "a", "b", "b", "c", "c"],
    })
    sample = sample_label_coverage(rows, per_label=1, seed=42)
    assert sorted(sample["class_label"]) == ["a", "b", "c"]
    assert sample["tweet_text"] == sample_label_coverage(rows, per_label=1, seed=42)["tweet_text"]
