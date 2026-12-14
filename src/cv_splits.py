"""Create and validate model-independent fold assignments on cleaned training rows."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data_loader import LABEL_COLUMN, TEXT_COLUMN
from src.preprocessing import normalize_text
from src.train_bert import sample_label_coverage


def write_json_atomic(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def data_digest(rows: Dataset) -> str:
    """Identify ordered training content without persisting any tweet text."""
    digest = hashlib.sha256()
    keys = set()
    for text, label in zip(rows[TEXT_COLUMN], rows[LABEL_COLUMN], strict=True):
        key = normalize_text(text).casefold()
        if key in keys:
            raise ValueError("Duplicate normalized text in cleaned training data.")
        keys.add(key)
        digest.update(json.dumps([text, label], ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def build_plan(rows: Dataset, config: dict, *, smoke: bool) -> dict:
    """Use cleaned-training row offsets for fitting, internal validation and scoring."""
    cv = config["cross_validation"]
    if cv["n_splits"] != 5 or cv["shuffle"] is not True:
        raise ValueError("The CV protocol requires five shuffled outer folds.")
    seed = config["seed"]
    labels = np.asarray(rows[LABEL_COLUMN])
    indices = np.arange(len(rows))
    if smoke:
        indexed = rows.add_column("clean_train_index", indices.tolist())
        sample = sample_label_coverage(indexed, cv["smoke_test"]["rows_per_label"], seed)
        indices = np.asarray(sample["clean_train_index"])
    if min(Counter(labels[indices]).values()) < 5:
        raise ValueError("Each class needs at least five development rows.")
    folds = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for number, (pool, heldout) in enumerate(splitter.split(indices, labels[indices]), start=1):
        pool = indices[pool]
        fit, validation = train_test_split(
            pool, test_size=cv["internal_validation_fraction"], stratify=labels[pool],
            random_state=seed + number,
        )
        parts = {"train": sorted(fit.tolist()), "internal_validation": sorted(validation.tolist()),
                 "heldout": indices[heldout].tolist()}
        distribution = {part: dict(Counter(labels[subset].tolist())) for part, subset in parts.items()}
        if any(set(counts) != set(labels) for counts in distribution.values()):
            raise ValueError(f"Fold {number} lost a class; increase the internal or smoke sample size.")
        folds.append({"fold": number, **parts, "class_counts": distribution})
    plan = {
        "kind": "smoke" if smoke else "experiments", "seed": seed, "dataset_revision": config["dataset"]["revision"],
        "source_split": "clean_train", "clean_train_rows": len(rows), "source_digest": data_digest(rows),
        "internal_validation_fraction": cv["internal_validation_fraction"],
        "development_indices": indices.tolist(), "folds": folds,
    }
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> None:
    """Enforce one out-of-fold assignment per development row and no within-fold overlap."""
    universe = set(plan["development_indices"])
    if (len(universe) != len(plan["development_indices"]) or not universe
            or min(universe) < 0 or max(universe) >= plan["clean_train_rows"]
            or [fold["fold"] for fold in plan["folds"]] != list(range(1, 6))):
        raise ValueError("Invalid development index list or fold numbering.")
    seen = set()
    for fold in plan["folds"]:
        train, internal, heldout = (set(fold[part]) for part in ("train", "internal_validation", "heldout"))
        if (not train or not internal or not heldout or train & internal or train & heldout
                or internal & heldout or (train | internal | heldout) != universe or seen & heldout
                or sum(len(fold[part]) for part in ("train", "internal_validation", "heldout")) != len(universe)):
            raise ValueError(f"Missing, repeated, or intersecting indices in fold {fold['fold']}.")
        seen.update(heldout)
    if seen != universe:
        raise ValueError("Each development row must appear in exactly one held-out fold.")


def plan_digest(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()
