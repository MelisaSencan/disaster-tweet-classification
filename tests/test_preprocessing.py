"""Tests for split isolation, train-only fit, and scratch model encoding."""

from itertools import combinations

import torch
from datasets import Dataset, DatasetDict
from sklearn.model_selection import StratifiedKFold

from src.dataset import TweetCollator, make_loader
from src.preprocessing import clean_splits, fit_training_assets, normalize_text, tokenize


def rows(texts: list, labels: list) -> Dataset:
    return Dataset.from_dict({"tweet_text": texts, "class_label": labels})


def test_cleaning_preserves_holdout_priority_and_quarantines_conflicts() -> None:
    original = DatasetDict({
        "train": rows(["Train A", "Train B", "ALERT @a!", "Common", "Conflict", " "],
                      ["a", "b", "a", "a", "a", "a"]),
        "validation": rows(["Alert @b!", "V only", "V only", "Common"],
                           ["a", "b", "b", "a"]),
        "test": rows(["Common", "Conflict", "TEST ONLY"], ["a", "b", "b"]),
    })
    clean, audit = clean_splits(original)
    assert clean["train"]["tweet_text"] == ["Train A", "Train B"]
    assert clean["validation"]["tweet_text"] == ["Alert @b!", "V only"]
    assert clean["test"]["tweet_text"] == ["Common", "TEST ONLY"]
    assert len(original["train"]) == 6
    assert audit["train"]["cross_split"] == 2
    assert audit["train"]["missing"] == 1
    assert audit["test"]["conflicting"] == 1
    assert audit["validation"]["within_split"] == 1
    keys = [{normalize_text(text).casefold() for text in part["tweet_text"]} for part in clean.values()]
    assert all(not left & right for left, right in combinations(keys, 2))


def test_weights_vocabulary_masks_and_truncation() -> None:
    train = rows(["Not #Flood 😢!", "not safe", "not now"], ["a", "a", "b"])
    heldout = rows(["secret", "not #Flood 😢! forever"], ["b", "a"])
    assets = fit_training_assets(train, build_vocabulary=True)
    assert assets.num_labels == 2
    assert "secret" not in assets.vocabulary
    assert tokenize("Don't #Flood 😢! @agency https://example.org?") == [
        "don't", "#flood", "😢", "!", "<user>", "<url>", "?",
    ]
    torch.testing.assert_close(assets.class_weights(), torch.tensor([0.75, 1.5]))
    batch = next(iter(make_loader(heldout, TweetCollator(assets, 3), batch_size=2)))
    assert batch["input_ids"][0].tolist() == [1, 0, 0]
    assert batch["attention_mask"].tolist() == [[1, 0, 0], [1, 1, 1]]
    assert batch["labels"].tolist() == [1, 0]


def test_each_of_five_folds_refits_assets_on_its_own_training_partition() -> None:
    development = rows([f"unique{i}" for i in range(15)], ["a"] * 9 + ["b"] * 6)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    observed_weights = set()
    for train_ids, heldout_ids in splitter.split(range(len(development)), development["class_label"]):
        train = development.select(train_ids.tolist())
        assets = fit_training_assets(train, build_vocabulary=True)
        assert {f"unique{i}" for i in heldout_ids}.isdisjoint(assets.vocabulary)
        assert sum(assets.label_counts.values()) == len(train)
        observed_weights.add(tuple(assets.class_weights().tolist()))
    assert len(observed_weights) > 1
