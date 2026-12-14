"""Exercise PEFT gradients, frozen weights, and both adapter checkpoint formats."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset
from peft import PeftModel
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.dataset import TweetCollator, make_loader
from src.inference import load_bert_lora, predict_bert
from src.models.bert import build_bert_classifier
from src.models.bert_lora import ADAPTER_WEIGHTS, apply_bert_lora, frozen_fingerprint
from src.preprocessing import fit_training_assets
from src.training import TrainingSettings, fit, seed_everything


@pytest.mark.parametrize("device_name", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
])
def test_lora_training_and_adapter_roundtrip(tmp_path: Path, device_name: str) -> None:
    device = torch.device(device_name)
    seed_everything(42)
    source = tmp_path / "base"
    source.mkdir()
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "safe", "flood"]
    vocab_file = source / "vocab.txt"
    vocab_file.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    pretrained = BertModel(BertConfig(
        vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=32,
    ))
    pretrained.save_pretrained(source)
    rows = Dataset.from_dict({
        "tweet_text": ["flood", "safe", "safe flood", "flood safe", "flood flood", "safe safe"],
        "class_label": ["a", "b", "a", "a", "a", "b"],
    })
    validation = Dataset.from_dict({
        "tweet_text": ["flood flood flood", "safe safe safe"], "class_label": ["a", "b"],
    })
    assets = fit_training_assets(rows, build_vocabulary=False)
    spec = {"rank": 2, "alpha": 4, "dropout": 0.1, "target_modules": ["query", "value"]}

    def fresh_base():
        return build_bert_classifier(str(source), assets, local_files_only=True)

    model = apply_bert_lora(fresh_base(), spec, None).to(device)
    frozen = frozen_fingerprint(model)
    query = model.get_base_model().bert.encoder.layer[0].attention.self.query
    torch.testing.assert_close(
        query.base_layer.weight.detach().cpu(),
        pretrained.encoder.layer[0].attention.self.query.weight.detach(),
    )
    collator = TweetCollator(assets, 8, tokenizer)
    batch = collator([("flood", 0), ("safe", 1)])
    targets = batch.pop("labels").to(device)
    features = {key: tensor.to(device) for key, tensor in batch.items()}
    logits = model(**features).logits
    assert logits.shape == (2, 2)
    torch.nn.functional.cross_entropy(logits, targets).backward()
    assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
    assert query.lora_B["default"].weight.grad.any()
    assert model.get_base_model().classifier.modules_to_save["default"].weight.grad.any()

    before = {name: value.detach().clone() for name, value in ADAPTER_WEIGHTS.save(model).items()}
    run = tmp_path / "run"
    tokenizer.save_pretrained(run / "tokenizer")
    metadata = {
        "model": "bert_lora", "lora": spec, "max_length": 8, "pretrained_model": str(source),
        "pretrained_revision": None, "architecture": model.config.to_dict(),
    }
    settings = TrainingSettings(
        epochs=1, learning_rate=0.01, warmup_ratio=0.1, class_weighting=True,
        max_grad_norm=1.0, mixed_precision=device_name == "cuda",
    )

    def train(current, resume=False):
        return fit(
            current, make_loader(rows, collator, batch_size=2, device=device, training=True),
            make_loader(validation, collator, batch_size=2, device=device),
            assets, settings, run, device, checkpoint_metadata=metadata,
            checkpoint_weights=ADAPTER_WEIGHTS, resume=resume,
        )

    history = train(model)
    assert frozen == frozen_fingerprint(model)
    adapter = ADAPTER_WEIGHTS.save(model)
    assert any(".lora_B." in name and not torch.equal(value, before[name]) for name, value in adapter.items())
    assert any(".classifier." in name and not torch.equal(value, before[name]) for name, value in adapter.items())
    for filename in ("best.pt", "last.pt"):
        state = torch.load(run / filename, map_location="cpu", weights_only=True)
        assert state["model"].keys() == adapter.keys()
        assert all(".lora_" in name or ".classifier." in name for name in state["model"])
    resumed = apply_bert_lora(fresh_base(), spec, None)
    assert history == train(resumed, resume=True)
    restored, restored_collator = load_bert_lora(run / "best.pt", device, local_files_only=True)

    native = run / "adapter"
    model.save_pretrained(native, save_embedding_layers=False)
    assert load_file(native / "adapter_model.safetensors").keys() == adapter.keys()
    independent = PeftModel.from_pretrained(fresh_base(), native).to(device).eval()
    expected = model.eval()(**features).logits
    for loaded in (resumed.eval(), restored, independent):
        torch.testing.assert_close(loaded(**features).logits, expected)
    prediction = predict_bert("flood!", restored, restored_collator)
    assert prediction["category"] in assets.label_to_id
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
