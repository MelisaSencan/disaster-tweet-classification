"""Exercise missing values and cross-split duplicate counts on a small fixture."""

from datasets import Dataset, DatasetDict

from src.eda import audit


def test_audit_distinguishes_exact_and_normalized_overlap() -> None:
    splits = DatasetDict({
        "train": Dataset.from_dict({
            "tweet_text": ["Alert @agency!", "Alert @agency!", " ", None],
            "class_label": ["notice", "notice", "notice", ""],
        }),
        "test": Dataset.from_dict({
            "tweet_text": ["ALERT @other!", "Alert @agency!", "News"],
            "class_label": ["notice", "other", "other"],
        }),
    })

    report, examples, counts, lengths = audit(splits, seed=42)

    assert report["total_rows"] == 7
    assert report["labels"] == ["notice", "other"]
    assert report["missing"]["overall"]["tweet_text"] == {
        "null": 1, "empty": 0, "whitespace_only": 1,
    }
    assert report["missing"]["overall"]["class_label"]["empty"] == 1
    exact = report["duplicates"]["exact"]
    assert exact["excess_rows"] == 2
    assert exact["conflicting_label_groups"] == 1
    assert exact["pairwise_split_overlap"][0]["rows_in_b"] == 1
    normalized = report["duplicates"]["normalized"]
    assert normalized["excess_rows"] == 3
    assert normalized["pairwise_split_overlap"][0]["rows_in_b"] == 2
    assert counts.to_numpy().sum() == 6
    assert len(lengths) == 5
    assert set(examples) == {"notice", "other"}
