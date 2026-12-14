"""Synthetic evaluation and report fixtures, never benchmark data."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.benchmark import evaluate_benchmark, verify_checkpoint, write_reports
from src.benchmark_metrics import score_predictions
from src.benchmark_plots import NAMES


def test_controlled_scores_and_roc() -> None:
    targets = np.array([0, 0, 1, 2])
    probabilities = np.array([[.8,.1,.1], [.35,.55,.1], [.1,.7,.2], [.1,.55,.35]])
    result = score_predictions(targets, probabilities, ["a", "b", "c"])
    assert result["accuracy"] == .5
    assert result["macro_f1"] == pytest.approx((2/3 + .5) / 3)
    assert result["weighted_f1"] == pytest.approx((2 * 2/3 + .5) / 4)
    assert result["roc_auc_macro"] == pytest.approx(roc_auc_score(targets, probabilities, multi_class="ovr"))
    assert result["confusion_matrix"] == [[1,1,0], [0,1,0], [0,1,0]]
    assert result["least_supported"][0]["support"] == 1
    assert result["most_confused"][0] == {"count": 1, "true_label": "a", "predicted_label": "b"}


def test_missing_classes_and_invalid_input() -> None:
    result = score_predictions(np.array([0, 0]), np.array([[.7,.2,.1], [.4,.5,.1]]), ["a","b","c"])
    assert result["roc_auc_macro"] is None
    assert result["roc_valid_classes"] == 0
    assert result["per_class"]["b"]["support"] == 0
    assert result["normalized_confusion_matrix"][1] == [0, 0, 0]
    with pytest.raises(ValueError, match="normalized"):
        score_predictions(np.array([0]), np.array([[1., 1.]]), ["a","b"])


def test_full_benchmark_preflight_rejects_smoke_checkpoints() -> None:
    with pytest.raises(FileNotFoundError, match="Completed experiment artifacts"):
        evaluate_benchmark(Path("configs/config.yaml"), {name: "phase8_missing_smoke" for name in NAMES},
                           "phase8_should_not_exist")
    with pytest.raises(ValueError, match="completed full experiment"):
        verify_checkpoint({"metadata": {"run_kind": "smoke"}}, {},
                          {"run_kind": "experiments", "model": "textcnn"}, {"a": 0})


def test_synthetic_reports_and_all_figures(tmp_path: Path) -> None:
    labels = ["sample_a", "sample_b", "sample_c"]
    metrics = score_predictions(np.array([0,1,2]), np.eye(3), labels)
    entry = {"metrics": metrics, "resources": {"total_parameters": 12, "trainable_parameters": 12},
             "history": [{"epoch": 1, "train_loss": 1., "train_accuracy": .5,
                          "validation": {"loss": .8, "accuracy": .75, "macro_f1": .7}}]}
    output = tmp_path / "synthetic_test"
    write_reports(output, {name: entry for name in NAMES}, labels, synthetic=True)
    assert json.loads((output / "benchmark.json").read_text())["run_kind"] == "synthetic_test"
    assert "synthetic_test" in (output / "benchmark.csv").read_text()
    assert "Synthetic test data" in (output / "benchmark.tex").read_text()
    assert (output / "per_class.csv").read_text().count("\n") == 13
    pngs = list((output / "figures").glob("*.png"))
    assert len(pngs) == 28
    for path in pngs:
        with Image.open(path) as image:
            assert image.info["dpi"][0] == pytest.approx(300, abs=.1)
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
