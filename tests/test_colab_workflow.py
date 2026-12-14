"""Colab packaging and prerequisite checks without launching full experiments."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from src.colab_workflow import MODELS, export_package, holdout_state, runtime_check, source_package, workflow_manifest


def test_source_archive_and_notebook_cells(tmp_path):
    root = Path.cwd()
    target = tmp_path / "source.zip"
    source_package(root, target)
    with ZipFile(target) as archive:
        names = archive.namelist()
        assert not any(name.startswith(("data/", "checkpoints/", "frontend/")) for name in names)
        assert "results/eda/category_examples.json" not in names
        notebooks = [n for n in names if n.startswith("notebooks/colab/")]
        assert len(notebooks) == 9
        assert "notebooks/colab/08_live_demo.ipynb" in notebooks
        for name in notebooks:
            for cell in json.loads(archive.read(name))["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), name, "exec")
                    assert not cell["outputs"]


def test_full_and_fp16_are_blocked_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = Path("configs/config.yaml")
    assert runtime_check(config, "textcnn", full=False, fp16=False)["device"] == "cpu"
    for full, fp16 in [(True, False), (False, True)]:
        with pytest.raises(RuntimeError, match="CUDA"):
            runtime_check(config, "bert_full", full=full, fp16=fp16)


def test_manifest_and_inference_export(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("paths:\n  results: results\n  checkpoints: checkpoints\n")
    monkeypatch.chdir(tmp_path)
    results = Path("results")
    checkpoints = Path("checkpoints")
    runs = dict.fromkeys(MODELS, "test")
    benchmark = results / "benchmarks/test"
    benchmark.mkdir(parents=True)
    (benchmark / "benchmark.json").write_text(json.dumps({
        "run_kind": "final_test", "models": {key: {"run_id": "test"} for key in MODELS},
    }))
    for model in MODELS:
        folder = checkpoints / "experiments" / model / "test"
        folder.mkdir(parents=True)
        assert holdout_state(results, checkpoints, model, "test", False) == "not_started"
        torch.save({}, folder / "last.pt")
        assert holdout_state(results, checkpoints, model, "test", False) == "resumable"
        torch.save({"metadata": {"run_kind": "experiments", "model": model},
                    "assets": {"label_to_id": {"category": 0}}}, folder / "best.pt")
        history = results / "experiments" / model / "test/history.json"
        history.parent.mkdir(parents=True)
        history.write_text("{}")
        assert holdout_state(results, checkpoints, model, "test", False) == "completed"
        if model.startswith("bert"):
            (folder / "tokenizer").mkdir()
            (folder / "tokenizer/tokenizer_config.json").write_text("{}")
    cv = results / "cross_validation/experiments/test/textcnn"
    cv.mkdir(parents=True)
    (cv / "fold_01.json").write_text('{"status":"completed"}')
    manifest = workflow_manifest(config, runs, "test", smoke=False)
    assert manifest["folds"]["textcnn"][1] == "completed"
    assert manifest["folds"]["textcnn"][2] == "not_started"
    assert manifest["holdout"]["bert_full"]["status"] == "completed"
    export_package(config, runs, "test", "test", Path("export.zip"))
    with ZipFile("export.zip") as archive:
        assert sum(name.endswith("/best.pt") for name in archive.namelist()) == 4
        assert sum(name.endswith("/inference_assets.json") for name in archive.namelist()) == 4
        assert not any(name.endswith("/last.pt") for name in archive.namelist())
