"""Verify TextCNN gradients, padding invariance, and checkpoint-backed inference."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as functional
from datasets import Dataset

from src.dataset import TweetCollator, make_loader
from src.inference import load_textcnn, predict_textcnn
from src.models.textcnn import TextCNN, TextCNNConfig
from src.preprocessing import PAD, fit_training_assets
from src.training import TrainingSettings, fit, seed_everything


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS is unavailable"
    )),
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is unavailable"
    )),
])
def test_padding_gradients_and_checkpoint(tmp_path: Path, device: str) -> None:
    target = torch.device(device)
    seed_everything(42)
    texts = [f"urgent flood warning for region{i} !" for i in range(10)]
    labels = [f"category_{i}" for i in range(10)]
    train = Dataset.from_dict({"tweet_text": texts + ["flood warning!"], "class_label": labels + [labels[0]]})
    validation = Dataset.from_dict({"tweet_text": [f"reports from region{i}" for i in range(10)],
                                    "class_label": labels})
    assets = fit_training_assets(train, build_vocabulary=True)
    vocabulary = assets.vocabulary
    assert vocabulary is not None
    config = TextCNNConfig(8, 4, (3, 4, 5), 0.2)
    model = TextCNN(len(vocabulary), assets.num_labels, vocabulary[PAD], config).to(target)
    model.eval()

    tokens = torch.tensor([[2, 3, 4, 5, 6], [2, 0, 0, 0, 0], [0, 0, 0, 0, 0]], device=target)
    mask = tokens.ne(0)
    padded_mask = functional.pad(mask, (0, 6), value=False)
    padded_ids = functional.pad(tokens, (0, 6), value=3)
    logits = model(tokens, mask)
    assert logits.shape == (3, 10)
    torch.testing.assert_close(model(padded_ids, padded_mask), logits)
    torch.testing.assert_close(model(tokens[1:2, :1], mask[1:2, :1]), logits[1:2])
    torch.testing.assert_close(logits[2], model.classifier.bias)

    loss = functional.cross_entropy(
        logits[:2], torch.tensor([0, 1], device=target), weight=assets.class_weights().to(target)
    )
    loss.backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all()
               for parameter in model.parameters())
    assert not model.embedding.weight.grad[vocabulary[PAD]].any()

    collator = TweetCollator(assets, 12)
    fit(
        model, make_loader(train, collator, batch_size=4, training=True, device=target),
        make_loader(validation, collator, batch_size=4, device=target), assets,
        TrainingSettings(epochs=1, learning_rate=0.001, class_weighting=True,
                         mixed_precision=device == "cuda"),
        tmp_path, target, checkpoint_metadata={
            "model": "textcnn", "architecture": asdict(config), "max_length": collator.max_length,
        },
    )
    best = tmp_path / "best.pt"
    assert (tmp_path / "last.pt").is_file()
    loaded, restored_collator = load_textcnn(best, target)
    assert not loaded.training
    assert restored_collator == collator
    torch.testing.assert_close(loaded(tokens, mask), model.eval()(tokens, mask))
    prediction = predict_textcnn("Urgent flood warning!", loaded, restored_collator)
    assert prediction["category"] in labels
    probabilities = prediction["probabilities"]
    assert set(probabilities) == set(labels)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert prediction["confidence"] == max(probabilities.values())
    with pytest.raises(ValueError, match="non-whitespace"):
        predict_textcnn("   ", loaded, restored_collator)


def test_classifier_and_parameter_count_follow_label_and_vocabulary_sizes() -> None:
    model = TextCNN(20, 3, 0, TextCNNConfig(8, 4, (3, 4, 5), 0.2))
    assert model(torch.ones((2, 5), dtype=torch.long), torch.ones((2, 5))).shape == (2, 3)
    expected = 20 * 8 + sum(4 * (8 * kernel + 1) for kernel in (3, 4, 5)) + 3 * (12 + 1)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == expected
