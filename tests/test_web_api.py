"""CrisisLens API contracts, provenance, privacy, and real smoke inference."""
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import ROOT, Settings
from backend.main import create_app


def test_production_refuses_unavailable_models_and_smoke_results():
    client = TestClient(create_app(Settings(development=False, runs={})))
    assert client.get("/api/health").json()["mode"] == "production"
    assert len(client.get("/api/models").json()) == 4
    assert not any(item["available"] for item in client.get("/api/models").json())
    assert client.post("/api/predict", json={"model_id": "textcnn", "text": "Flood alert"}).status_code == 503
    assert client.post("/api/predict", json={"model_id": "textcnn", "text": " "}).status_code == 422
    oversized = "PRIVATE-" * 50
    response = client.post("/api/compare", json={"text": oversized})
    assert response.status_code == 422 and oversized not in response.text
    assert client.get("/api/models/unknown").status_code == 422
    assert client.get("/api/figures/benchmark/summary.json").status_code == 404
    assert client.get("/docs").status_code == 200


def test_aggregate_files_and_smoke_isolation(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    shutil.copyfile(ROOT / "configs/config.yaml", tmp_path / "configs/config.yaml")
    paths = {
        "results/benchmarks/mock/benchmark.json": {"run_kind": "smoke", "models": {}},
        "results/cross_validation/experiments/mock/report/summary.json": {"kind": "smoke"},
    }
    for name, value in paths.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    client = TestClient(create_app(Settings(root=tmp_path, benchmark_id="mock", cv_id="mock")))
    assert not client.get("/api/benchmark").json()["available"]
    assert not client.get("/api/cross-validation").json()["available"]
    for name, value in zip(paths, ({"run_kind": "final_test", "models": {}},
                                  {"kind": "experiments", "fold_records": {}}), strict=True):
        (tmp_path / name).write_text(json.dumps(value))
    assert client.get("/api/benchmark").json()["available"]
    assert client.get("/api/cross-validation").json()["available"]


def test_actual_dataset_metadata_and_development_checkpoint():
    client = TestClient(create_app(Settings(development=True)))
    dataset = client.get("/api/dataset/distribution").json()
    if dataset["original_total"] is None:
        pytest.skip("Local EDA artifacts are unavailable")
    assert dataset["original_total"] == 76484 and dataset["cleaned_total"] == 76478
    assert len(dataset["labels"]) == 10
    assert "tweet_text" not in dataset and "examples" not in dataset
    model = client.get("/api/models/textcnn").json()
    if not model["available"]:
        pytest.skip("Local smoke checkpoint is unavailable")
    reply = client.post("/api/predict", json={"model_id": "textcnn", "text": "The bridge is flooded."})
    assert reply.status_code == 200
    result = reply.json()
    assert result["development"]
    assert list(result["probabilities"]) == dataset["labels"]
    assert sum(result["probabilities"].values()) == pytest.approx(1)


def test_accelerator_timing_synchronizes_correct_device(monkeypatch):
    import torch
    from backend.models import synchronize

    calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(str(device)))
    for name in ("cpu", "mps", "cuda:1"):
        synchronize(torch.device(name))
    assert calls == ["mps", "cuda:1"]
