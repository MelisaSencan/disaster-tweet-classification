"""Prepare disjoint splits and fit preprocessing separately on each training partition."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict

from src.data_loader import LABEL_COLUMN, TEXT_COLUMN, load_humaid

URL = re.compile(r"https?://[^\s<>]+|www\.[^\s<>]+", re.IGNORECASE)
URL_PUNCTUATION = re.compile(r"[.,!?;:]+$")
MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
TOKEN = re.compile(r"<url>|<user>|[#]?[\w]+(?:['’][\w]+)*|[^\w\s]")
PAD = "<pad>"
UNKNOWN = "<unk>"
SPLIT_PRIORITY = ("test", "validation", "train")


def normalize_text(text: str) -> str:
    """Replace URLs and usernames and collapse whitespace without deleting tweet cues."""
    def replace_url(match: re.Match[str]) -> str:
        punctuation = URL_PUNCTUATION.search(match[0])
        return " <URL>" + (punctuation[0] if punctuation else "") + " "

    return " ".join(MENTION.sub(" <USER> ", URL.sub(replace_url, text)).split())


def tokenize(text: str) -> list[str]:
    """Keep hashtags, contractions, symbols (including emoji), and punctuation."""
    return TOKEN.findall(normalize_text(text).casefold())


def clean_splits(raw: DatasetDict) -> tuple[DatasetDict, dict]:
    """Keep one row per canonical text, prioritizing test, validation, and train."""
    if set(raw) != set(SPLIT_PRIORITY):
        raise ValueError(f"Expected train, validation, and test; got {list(raw)}")

    candidates = {}
    labels_by_text: dict[str, set[str]] = defaultdict(set)
    counts = {}
    for split, rows in raw.items():
        counts[split] = dict(before=len(rows), missing=0, conflicting=0,
                             within_split=0, cross_split=0)
        candidates[split] = []
        for index, row in enumerate(rows):
            text, label = row[TEXT_COLUMN], row[LABEL_COLUMN]
            if not text or not text.strip() or not label or not label.strip():
                counts[split]["missing"] += 1
                continue
            key = normalize_text(text).casefold()
            labels_by_text[key].add(label)
            candidates[split].append((index, key))

    selected = {}
    owners: dict[str, str] = {}
    for split in SPLIT_PRIORITY:
        indices = []
        for index, key in candidates[split]:
            owner = owners.get(key)
            if len(labels_by_text[key]) > 1:
                counts[split]["conflicting"] += 1
            elif owner == split:
                counts[split]["within_split"] += 1
            elif owner is not None:
                counts[split]["cross_split"] += 1
            else:
                owners[key] = split
                indices.append(index)
        selected[split] = raw[split].select(indices)
        counts[split]["after"] = len(indices)

    clean = DatasetDict({split: selected[split] for split in raw})
    train_labels = set(clean["train"][LABEL_COLUMN])
    for split in ("validation", "test"):
        unseen = set(clean[split][LABEL_COLUMN]) - train_labels
        if unseen:
            raise ValueError(f"{split} has labels absent from cleaned training data: {sorted(unseen)}")
    return clean, counts


@dataclass(frozen=True)
class TrainingAssets:
    """Training-only state used by a single holdout run or cross-validation fold."""

    label_to_id: dict[str, int]
    vocabulary: dict[str, int] | None
    label_counts: dict[str, int]

    @property
    def num_labels(self) -> int:
        return len(self.label_to_id)

    def model_label_config(self) -> dict:
        """Keyword arguments for a Transformers sequence classification head."""
        return {
            "num_labels": self.num_labels,
            "label2id": dict(self.label_to_id),
            "id2label": {index: label for label, index in self.label_to_id.items()},
        }

    def class_weights(self) -> torch.Tensor:
        """Return balanced weights in model output order, N / (K * n_class)."""
        size = sum(self.label_counts.values())
        return torch.tensor(
            [size / (self.num_labels * self.label_counts[label]) for label in self.label_to_id],
            dtype=torch.float32,
        )


def fit_training_assets(
    train: Dataset, *, build_vocabulary: bool, min_frequency: int = 1
) -> TrainingAssets:
    """Fit on the current training partition only; call again for each fold."""
    if not len(train) or min_frequency < 1:
        raise ValueError("Training must be nonempty and min_frequency must be positive.")
    counts = Counter(train[LABEL_COLUMN])
    labels = {label: index for index, label in enumerate(sorted(counts))}
    vocabulary = None
    if build_vocabulary:
        frequencies = Counter(token for text in train[TEXT_COLUMN] for token in tokenize(text))
        terms = sorted(frequencies, key=lambda token: (-frequencies[token], token))
        vocabulary = {PAD: 0, UNKNOWN: 1}
        for token in terms:
            if frequencies[token] >= min_frequency:
                vocabulary[token] = len(vocabulary)
    return TrainingAssets(labels, vocabulary, dict(counts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    splits, counts = clean_splits(load_humaid(args.config, offline=args.offline))
    assets = fit_training_assets(
        splits["train"], build_vocabulary=True,
        min_frequency=config["training"]["vocabulary_min_frequency"],
    )
    report = {
        "dataset": config["dataset"],
        "deduplication_priority": list(SPLIT_PRIORITY),
        "splits": counts,
        "num_labels": assets.num_labels,
        "label_to_id": assets.label_to_id,
        "training_label_counts": assets.label_counts,
        "training_class_weights": dict(zip(assets.label_to_id, assets.class_weights().tolist())),
        "class_weighting_enabled": config["training"]["class_weighting"],
        "vocabulary_size": len(assets.vocabulary),
    }
    output = Path(config["paths"]["results"]) / "preprocessing" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(f"Verified {assets.num_labels} training labels. Report saved to {output}.")


if __name__ == "__main__":
    main()
