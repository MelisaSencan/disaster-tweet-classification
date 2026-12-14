"""Verify BiLSTM directional states, packed sequences, and checkpoint inference."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as functional
from datasets import Dataset

from src.dataset import TweetCollator, make_loader
from src.inference import load_bilstm, predict_bilstm
from src.models.bilstm import BiLSTM, BiLSTMConfig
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
def test_packing_gradients_and_checkpoint(tmp_path: Path, device: str) -> None:
    target = torch.device(device)
    seed_everything(42)
    labels = [f"category_{index}" for index in range(10)]
    train = Dataset.from_dict({
        "tweet_text": [f"flood warning in region{index}!" for index in range(10)] + ["flood!"],
        "class_label": labels + [labels[0]],
    })
    validation = Dataset.from_dict({
        "tweet_text": [f"warning in region{index}" for index in range(10)],
        "class_label": labels,
    })
    assets = fit_training_assets(train, build_vocabulary=True)
    vocabulary = assets.vocabulary
    assert vocabulary is not None
    config = BiLSTMConfig(8, 4, 2, 0.2)
    model = BiLSTM(len(vocabulary), assets.num_labels, vocabulary[PAD], config).to(target).eval()

    tokens = torch.tensor([[2, 0, 0, 0, 0], [2, 3, 4, 5, 6], [0, 0, 0, 0, 0]], device=target)
    mask = tokens.ne(0)
    logits = model(tokens, mask)
    assert logits.shape == (3, 10)
    extended_ids = functional.pad(tokens, (0, 6), value=3)
    extended_mask = functional.pad(mask, (0, 6), value=False)
    torch.testing.assert_close(model(extended_ids, extended_mask), logits, atol=1e-6, rtol=1e-5)
    for row, length in enumerate((1, 5)):
        sequence = model.embedding(tokens[row:row + 1, :length])
        outputs, _ = model.lstm(sequence)
        expected = torch.cat((outputs[:, -1, :config.hidden_dim],
                              outputs[:, 0, config.hidden_dim:]), dim=1)
        torch.testing.assert_close(model.classifier(expected)[0], logits[row], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logits[2], model.classifier.bias)

    loss = functional.cross_entropy(
        logits[:2], torch.tensor([0, 1], device=target), weight=assets.class_weights().to(target)
    )
    loss.backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all()
               for parameter in model.parameters())
    assert not model.embedding.weight.grad[vocabulary[PAD]].any()

    collator = TweetCollator(assets, 12)
    metadata = {"model": "bilstm", "architecture": asdict(config), "max_length": collator.max_length}
    fit(
        model, make_loader(train, collator, batch_size=4, training=True, device=target),
        make_loader(validation, collator, batch_size=4, device=target), assets,
        TrainingSettings(epochs=1, learning_rate=0.001, class_weighting=True,
                         mixed_precision=device == "cuda"),
        tmp_path, target, checkpoint_metadata=metadata,
    )
    assert (tmp_path / "last.pt").is_file()
    loaded, restored_collator = load_bilstm(tmp_path / "best.pt", target)
    assert not loaded.training
    assert restored_collator == collator
    torch.testing.assert_close(loaded(tokens, mask), model.eval()(tokens, mask))
    prediction = predict_bilstm("Urgent flood warning!", loaded, restored_collator)
    assert prediction["category"] in labels
    assert set(prediction["probabilities"]) == set(labels)
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    assert prediction["confidence"] == max(prediction["probabilities"].values())
    with pytest.raises(ValueError, match="non-whitespace"):
        predict_bilstm("   ", loaded, restored_collator)


def test_output_and_parameter_counts_follow_config() -> None:
    vocab, labels, embed, hidden, layers = 20, 3, 8, 4, 2
    model = BiLSTM(vocab, labels, 0, BiLSTMConfig(embed, hidden, layers, 0.2))
    tokens = torch.ones((2, 5), dtype=torch.long)
    assert model(tokens, tokens).shape == (2, labels)
    recurrent = 8 * hidden * (embed + hidden + 2)
    recurrent += (layers - 1) * 8 * hidden * (2 * hidden + hidden + 2)
    expected = vocab * embed + recurrent + labels * (2 * hidden + 1)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == expected
