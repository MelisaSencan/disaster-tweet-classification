"""Audit the original HumAID splits and export English-language EDA artifacts."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from datasets import DatasetDict

from src.data_loader import LABEL_COLUMN, TEXT_COLUMN, load_humaid

URL = re.compile(r"https?://[^\s<>]+|www\.[^\s<>]+", re.IGNORECASE)
URL_PUNCTUATION = re.compile(r"[.,!?;:]+$")
MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")


def normalized_text(text: pd.Series) -> pd.Series:
    """Approximate preprocessing collisions while retaining trailing URL punctuation."""
    def replace_url(match: re.Match[str]) -> str:
        punctuation = URL_PUNCTUATION.search(match[0])
        return "<URL>" + (punctuation[0] if punctuation else "")

    return (
        text.str.replace(URL, replace_url, regex=True)
        .str.replace(MENTION, "<USER>", regex=True)
        .str.split()
        .str.join(" ")
        .str.casefold()
    )


def missing_counts(values: pd.Series) -> dict[str, int]:
    """Count null, empty, and whitespace-only values as distinct groups."""
    return {
        "null": int(values.isna().sum()),
        "empty": int(values.eq("").sum()),
        "whitespace_only": int((values.ne("") & values.str.strip().eq("")).sum()),
    }


def duplicate_audit(frame: pd.DataFrame, keys: pd.Series) -> dict:
    """Count matching text groups, conflicting labels, and pairwise split overlaps."""
    valid = keys.notna() & keys.ne("")
    rows = frame.loc[valid, ["split", LABEL_COLUMN]].assign(key=keys[valid])
    group_sizes = rows.groupby("key").size()
    repeated = group_sizes[group_sizes.gt(1)]
    valid_labels = rows[LABEL_COLUMN].fillna("").str.strip().ne("")
    label_counts = rows[valid_labels].groupby("key")[LABEL_COLUMN].nunique()
    by_split = {
        split: group["key"].value_counts() for split, group in rows.groupby("split", sort=False)
    }
    pairwise = []
    for (split_a, counts_a), (split_b, counts_b) in combinations(by_split.items(), 2):
        shared = counts_a.index.intersection(counts_b.index)
        pairwise.append({
            "split_a": split_a,
            "split_b": split_b,
            "shared_text_groups": len(shared),
            "rows_in_a": int(counts_a.loc[shared].sum()),
            "rows_in_b": int(counts_b.loc[shared].sum()),
        })
    split_counts = rows.groupby("key")["split"].nunique()
    shared_keys = split_counts[split_counts.gt(1)].index
    return {
        "repeated_text_groups": len(repeated),
        "rows_in_repeated_groups": int(repeated.sum()),
        "excess_rows": int((repeated - 1).sum()),
        "conflicting_label_groups": int(label_counts.gt(1).sum()),
        "within_split_excess_rows": {
            split: int((counts - 1).sum()) for split, counts in by_split.items()
        },
        "cross_split_text_groups": len(shared_keys),
        "cross_split_rows": int(rows["key"].isin(shared_keys).sum()),
        "pairwise_split_overlap": pairwise,
    }


def audit(splits: DatasetDict, seed: int) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """Summarize coverage, label balance, text lengths, and data quality."""
    frame = pd.concat(
        [rows.to_pandas().assign(split=split) for split, rows in splits.items()],
        ignore_index=True,
    )
    text = frame[TEXT_COLUMN].astype("string")
    labels = frame[LABEL_COLUMN].astype("string")
    valid_text = text.fillna("").str.strip().ne("")
    valid_label = labels.fillna("").str.strip().ne("")
    classes = sorted(labels[valid_label].unique().tolist())
    counts = (
        pd.crosstab(labels[valid_label], frame.loc[valid_label, "split"])
        .reindex(index=classes, columns=list(splits), fill_value=0)
    )
    totals = counts.sum(axis=1).sort_values(ascending=False)
    if totals.empty:
        raise ValueError("The dataset has no observed class labels.")

    lengths = pd.DataFrame({
        "characters": text[valid_text].str.len().astype(int),
        "whitespace_tokens": text[valid_text].str.split().str.len().astype(int),
        "split": frame.loc[valid_text, "split"],
    })
    length_stats = {}
    for name, group in [("overall", lengths), *lengths.groupby("split", sort=False)]:
        stats = group.drop(columns="split").describe(percentiles=[0.5, 0.9, 0.95, 0.99])
        length_stats[name] = stats.round(3).astype(object).where(stats.notna(), None).to_dict()

    examples = {}
    eligible = frame[valid_text & valid_label].drop_duplicates([LABEL_COLUMN, TEXT_COLUMN])
    for label, group in eligible.groupby(LABEL_COLUMN, sort=True):
        sample = group.sample(n=min(3, len(group)), random_state=seed)
        examples[label] = sample[["split", TEXT_COLUMN]].to_dict("records")

    report = {
        "total_rows": len(frame),
        "split_rows": {split: len(rows) for split, rows in splits.items()},
        "schema": {split: rows.features.to_dict() for split, rows in splits.items()},
        "label_count": len(classes),
        "labels": classes,
        "label_distribution": {
            label: {
                "count": int(total),
                "percent_of_labeled_rows": round(100 * total / totals.sum(), 4),
                "split_counts": {split: int(counts.loc[label, split]) for split in splits},
            }
            for label, total in totals.items()
        },
        "imbalance": {
            "largest_class": totals.idxmax(),
            "smallest_class": totals.idxmin(),
            "largest_to_smallest_ratio": round(float(totals.max() / totals.min()), 3),
        },
        "missing": {
            name: {column: missing_counts(group[column].astype("string"))
                   for column in (TEXT_COLUMN, LABEL_COLUMN)}
            for name, group in [("overall", frame), *frame.groupby("split", sort=False)]
        },
        "duplicates": {
            "exact": duplicate_audit(frame, text.where(valid_text)),
            "normalized": duplicate_audit(frame, normalized_text(text.where(valid_text))),
        },
        "lengths": length_stats,
    }
    return report, examples, counts.loc[totals.index], lengths


def save_figures(counts: pd.DataFrame, lengths: pd.DataFrame, report: dict, output: Path) -> None:
    """Save five report-ready figures as PNG and PDF."""
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    colors = ["#216869", "#4a74a8", "#c37537"]
    totals = counts.sum(axis=1)
    labels = totals.index.str.replace("_", " ").str.capitalize()

    def save(figure: plt.Figure, name: str) -> None:
        for extension in ("png", "pdf"):
            figure.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    for name, values, title, axis_label, fmt in [
        ("class_distribution", totals, "Class distribution", "Tweet count", "{:,.0f}"),
        ("class_percentages", totals / totals.sum() * 100, "Class percentage distribution",
         "Share of labeled tweets (%)", "{:.2f}%"),
    ]:
        figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
        bars = axis.barh(labels, values, color=colors[0])
        axis.invert_yaxis()
        axis.set(xlabel=axis_label, title=title, xlim=(0, values.max() * 1.18))
        axis.bar_label(bars, labels=[fmt.format(value) for value in values], padding=4)
        save(figure, name)

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, column, name in zip(
        axes, ("characters", "whitespace_tokens"), ("Characters per tweet", "Whitespace tokens per tweet")
    ):
        axis.hist(lengths[column], bins=45, color=colors[1])
        axis.set(xlabel=name, ylabel="Tweet count", yscale="log")
    figure.suptitle("Tweet length distribution")
    save(figure, "tweet_length_histogram")

    figure, axis = plt.subplots(figsize=(6, 3.8), layout="constrained")
    split_counts = report["split_rows"]
    bars = axis.bar([name.title() for name in split_counts], split_counts.values(), color=colors)
    axis.bar_label(bars, labels=[f"{value:,}" for value in split_counts.values()], padding=4)
    axis.set(title="Dataset split distribution", ylabel="Tweet count",
             ylim=(0, max(split_counts.values()) * 1.15))
    save(figure, "split_distribution")

    figure, axis = plt.subplots(figsize=(9, 6), layout="constrained")
    counts.rename(index=dict(zip(counts.index, labels)), columns=str.title).plot.barh(
        ax=axis, color=colors, width=0.8
    )
    axis.invert_yaxis()
    axis.set(xlabel="Tweet count", ylabel=None, title="Class distribution by split")
    save(figure, "class_distribution_by_split")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    splits = load_humaid(args.config, offline=args.offline)
    report, examples, counts, lengths = audit(splits, config["seed"])
    report["dataset"] = config["dataset"]
    report["sampling_seed"] = config["seed"]
    output = Path(config["paths"]["results"]) / "eda"
    save_figures(counts, lengths, report, output / "figures")
    for name, artifact in [("summary", report), ("category_examples", examples)]:
        (output / f"{name}.json").write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(f"Audited {report['total_rows']:,} rows and {report['label_count']} labels. "
          f"Results saved to {output}.")


if __name__ == "__main__":
    main()
