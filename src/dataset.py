"""Shared tweet dataset and batch encoding for scratch models and pretrained BERT."""

from dataclasses import dataclass

import torch
from datasets import Dataset
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.data_loader import LABEL_COLUMN, TEXT_COLUMN
from src.preprocessing import PAD, UNKNOWN, TrainingAssets, fit_training_assets, normalize_text, tokenize


class TweetDataset(TorchDataset):
    def __init__(self, rows: Dataset, assets: TrainingAssets) -> None:
        unknown = set(rows.unique(LABEL_COLUMN)) - assets.label_to_id.keys()
        if unknown:
            raise ValueError(f"Labels absent from this training partition: {sorted(unknown)}")
        self.rows = rows
        self.assets = assets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        row = self.rows[index]
        return row[TEXT_COLUMN], self.assets.label_to_id[row[LABEL_COLUMN]]


def load_bert_tokenizer(
    model_name: str, *, revision: str | None = None, local_files_only: bool = False
) -> PreTrainedTokenizerBase:
    """Load the original pretrained tokenizer with its fixed WordPiece vocabulary."""
    return AutoTokenizer.from_pretrained(
        model_name, revision=revision, local_files_only=local_files_only,
    )


@dataclass(frozen=True)
class TweetCollator:
    assets: TrainingAssets
    max_length: int
    bert_tokenizer: PreTrainedTokenizerBase | None = None

    def __post_init__(self) -> None:
        minimum = 2 if self.bert_tokenizer is not None else 1
        if self.max_length < minimum:
            raise ValueError(f"max_length must be at least {minimum}.")
        if self.bert_tokenizer is None and self.assets.vocabulary is None:
            raise ValueError("Scratch models require a fitted vocabulary.")

    def __call__(self, examples: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, labels = zip(*examples)
        if self.bert_tokenizer is not None:
            features = dict(self.bert_tokenizer(
                [normalize_text(text) for text in texts],
                padding="max_length", truncation=True, max_length=self.max_length,
                return_tensors="pt", return_attention_mask=True,
            ))
        else:
            vocabulary = self.assets.vocabulary
            assert vocabulary is not None
            ids = [
                [vocabulary.get(token, vocabulary[UNKNOWN]) for token in tokenize(text)[:self.max_length]]
                or [vocabulary[UNKNOWN]]
                for text in texts
            ]
            features = {
                "input_ids": torch.tensor(
                    [row + [vocabulary[PAD]] * (self.max_length - len(row)) for row in ids]
                ),
                "attention_mask": torch.tensor(
                    [[1] * len(row) + [0] * (self.max_length - len(row)) for row in ids]
                ),
            }
        features["labels"] = torch.tensor(labels, dtype=torch.long)
        return features


def make_loader(
    rows: Dataset,
    collator: TweetCollator,
    *,
    batch_size: int,
    training: bool = False,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> DataLoader:
    """Shuffle training only and use pinned memory for CUDA transfers."""
    return DataLoader(
        TweetDataset(rows, collator.assets),
        batch_size=batch_size,
        shuffle=training,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )


def prepare_collator(
    train: Dataset, config: dict, model_name: str, *, local_files_only: bool = False
) -> TweetCollator:
    """Build model inputs from the current training partition and shared settings."""
    model_config = config["models"][model_name]
    settings = config["training"]
    pretrained = model_config.get("pretrained_model")
    assets = fit_training_assets(
        train, build_vocabulary=pretrained is None,
        min_frequency=settings["vocabulary_min_frequency"],
    )
    tokenizer = (
        load_bert_tokenizer(
            pretrained, revision=model_config.get("pretrained_revision"),
            local_files_only=local_files_only,
        )
        if pretrained else None
    )
    return TweetCollator(assets, model_config.get("max_length", settings["max_length"]), tokenizer)
