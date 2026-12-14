"""Check the experiment scope and split protocol in the initial configuration."""

from pathlib import Path

import yaml


def test_experiment_config() -> None:
    """Keep the configured experiments aligned with the course brief."""
    config_path = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["dataset"]["id"] == "QCRI/HumAID-all"
    assert set(config["models"]) == {"textcnn", "bilstm", "bert_full", "bert_lora"}
    assert config["training"]["selection_metric"] == "macro_f1"
    assert config["cross_validation"]["n_splits"] == 5
    assert config["cross_validation"]["shuffle"] is True
    assert config["models"]["bert_full"]["pretrained_model"] == (
        config["models"]["bert_lora"]["pretrained_model"]
    )

    for setting in ("pretrained_revision", "max_length", "smoke_test", "class_weighting"):
        assert config["models"]["bert_full"][setting] == config["models"]["bert_lora"][setting]
