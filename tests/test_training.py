"""Smoke-test weighted training, model selection, and checkpoint resume."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset
from torch import nn

from src.dataset import TweetCollator, make_loader
from src.preprocessing import fit_training_assets
from src.training import TrainingSettings, fit, seed_everything, select_device, train_epoch


class TinyClassifier(nn.Module):
    """Exercise the trainer without loading any of the experiment models."""

    def __init__(self, vocab_size: int, num_labels: int, interrupt_at: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 4, padding_idx=0)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(4, num_labels)
        self.interrupt_at = interrupt_at
        self.steps = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.steps += 1
            if self.steps == self.interrupt_at:
                raise RuntimeError("Simulated interruption")
        pooled = (self.embedding(input_ids) * attention_mask.unsqueeze(-1)).sum(dim=1)
        return self.head(self.dropout(pooled))


@pytest.mark.parametrize("device_name", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS is unavailable"
    )),
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is unavailable"
    )),
])
def test_fit_restores_best_and_resumes(tmp_path: Path, device_name: str) -> None:
    device = select_device(device_name)
    train = Dataset.from_dict({
        "tweet_text": ["flood alert", "flood now", "water rises", "warning issued", "stay safe"],
        "class_label": ["a", "a", "a", "b", "b"],
    })
    validation = Dataset.from_dict({
        "tweet_text": ["new flood alert", "stay safe tonight"],
        "class_label": ["a", "b"],
    })
    assets = fit_training_assets(train, build_vocabulary=True)
    collator = TweetCollator(assets, 5)
    settings = TrainingSettings(
        epochs=5, learning_rate=0.001, patience=1, gradient_accumulation_steps=2,
        class_weighting=True, warmup_ratio=0.1, mixed_precision=device_name == "cuda",
    )
    validation_loader = make_loader(validation, collator, batch_size=2, device=device)

    def train_loader():
        return make_loader(train, collator, batch_size=2, training=True, device=device)

    def classifier(interrupt_at: int = 0) -> TinyClassifier:
        seed_everything(settings.seed)
        return TinyClassifier(len(assets.vocabulary), assets.num_labels, interrupt_at)

    expected_model = classifier()
    expected = fit(expected_model, train_loader(), validation_loader, assets, settings,
                   tmp_path / "uninterrupted", device)
    assert len(expected) < settings.epochs

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        fit(classifier(interrupt_at=4), train_loader(), validation_loader, assets, settings,
            tmp_path / "resume", device)
    resumed = classifier()
    history = fit(resumed, train_loader(), validation_loader, assets, settings,
                  tmp_path / "resume", device, resume=True)
    assert len(history) == len(expected)
    for actual_epoch, expected_epoch in zip(history, expected):
        assert actual_epoch["validation"] == pytest.approx(expected_epoch["validation"])
    for actual, target in zip(resumed.parameters(), expected_model.parameters()):
        torch.testing.assert_close(actual, target)
    last = torch.load(tmp_path / "resume" / "last.pt", map_location="cpu", weights_only=True)
    assert 0 < last["global_step"] <= 2 * len(history)
    if device_name != "cuda":
        assert last["global_step"] == 2 * len(history)
    best = torch.load(tmp_path / "resume" / "best.pt", map_location="cpu", weights_only=True)
    assert best["validation_macro_f1"] == max(row["validation"]["macro_f1"] for row in history)
    for name, value in resumed.state_dict().items():
        torch.testing.assert_close(value.cpu(), best["model"][name].cpu())


def test_weighted_accumulation_matches_a_single_batch() -> None:
    device = torch.device("cpu")
    rows = Dataset.from_dict({
        "tweet_text": ["water", "flood", "evacuate"],
        "class_label": ["a", "a", "b"],
    })
    assets = fit_training_assets(rows, build_vocabulary=True)
    collator = TweetCollator(assets, 3)
    seed_everything(42)
    full_batch = TinyClassifier(len(assets.vocabulary), assets.num_labels)
    full_batch.dropout = nn.Identity()
    micro_batches = TinyClassifier(len(assets.vocabulary), assets.num_labels)
    micro_batches.dropout = nn.Identity()
    micro_batches.load_state_dict(full_batch.state_dict())

    for model, batch_size, steps in [(full_batch, 3, 1), (micro_batches, 2, 2)]:
        train_epoch(
            model, make_loader(rows, collator, batch_size=batch_size),
            torch.optim.SGD(model.parameters(), lr=0.01), None,
            torch.amp.GradScaler("cuda", enabled=False),
            assets.class_weights(), device, assets.num_labels, steps,
        )

    for full_parameter, accumulated_parameter in zip(full_batch.parameters(), micro_batches.parameters()):
        torch.testing.assert_close(full_parameter, accumulated_parameter)
