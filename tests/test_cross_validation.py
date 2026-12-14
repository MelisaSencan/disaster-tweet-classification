"""Exercise stratification, train-only fit, checkpoint recovery and reporting statistics."""

import json
from pathlib import Path

import pytest
import yaml
from datasets import Dataset, DatasetDict

import src.cross_validation as cv
import src.training as training
from src.cv_reporting import aggregates, summarize
from src.cv_splits import build_plan, validate_plan


def fixture_rows() -> Dataset:
    return Dataset.from_dict({
        "tweet_text": [f"token{i}" for i in range(45)],
        "class_label": ["a"] * 25 + ["b"] * 20,
    })


def fixture_config() -> dict:
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    config["cross_validation"]["internal_validation_fraction"] = .25
    return config


def test_shared_plan_is_stratified_and_disjoint() -> None:
    rows, config = fixture_rows(), fixture_config()
    plans = [build_plan(rows, config, smoke=False) for _ in config["models"]]
    assert all(plan == plans[0] for plan in plans)
    all_heldout = []
    for fold in plans[0]["folds"]:
        assert fold["class_counts"]["heldout"] == {"a": 5, "b": 4}
        fit, internal, heldout = (set(fold[key]) for key in ("train", "internal_validation", "heldout"))
        assert not (fit & internal or fit & heldout or internal & heldout)
        all_heldout.extend(heldout)
    assert sorted(all_heldout) == list(range(len(rows)))
    plans[0]["folds"][0]["train"].append(plans[0]["folds"][0]["heldout"][0])
    with pytest.raises(ValueError, match="indices"):
        validate_plan(plans[0])


def test_summary_requires_five_folds_and_reports_sample_sd() -> None:
    assert summarize([1, 2, 3, 4, 5]) == {"mean": 3, "std": pytest.approx(2.5 ** .5), "observed": 5}
    assert summarize([1, None, 3]) == {"mean": None, "std": None, "observed": 2}
    assert aggregates({"textcnn": [{}, {}, {}, {}]}) == {}


def test_fold_resume_recovers_unpublished_best_and_skips_completed(tmp_path, monkeypatch) -> None:
    config = fixture_config()
    config["paths"]["results"] = str(tmp_path / "results")
    config["paths"]["checkpoints"] = str(tmp_path / "checkpoints")
    config["models"]["textcnn"]["embedding_dim"] = 4
    config["models"]["textcnn"]["filters_per_kernel"] = 2
    config["training"]["vocabulary_min_frequency"] = 1
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml.safe_dump(config))
    holdout = Dataset.from_dict({"tweet_text": ["original validation"], "class_label": ["a"]})
    test = Dataset.from_dict({"tweet_text": ["original test"], "class_label": ["b"]})
    monkeypatch.setattr(cv, "load_humaid",
                        lambda *_args, **_kwargs: DatasetDict(train=fixture_rows(), validation=holdout, test=test))

    real_prepare = cv.prepare_collator
    seen = []
    def observe(rows, *args, **kwargs):
        collator = real_prepare(rows, *args, **kwargs)
        seen.append((set(rows["tweet_text"]), set(collator.assets.vocabulary)))
        return collator

    monkeypatch.setattr(cv, "prepare_collator", observe)
    original_save = training.save_checkpoint

    def interrupt(path, state):
        if path.name == "best.pt":
            raise RuntimeError("interrupted publication")
        original_save(path, state)

    monkeypatch.setattr(training, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="interrupted publication"):
        cv.run_cv(config_path, "fixture", "textcnn", [1], requested_device="cpu")
    directory = tmp_path / "checkpoints/cross_validation/smoke/fixture/textcnn/fold_01"
    assert (directory / "last.pt").is_file() and not (directory / "best.pt").is_file()
    monkeypatch.setattr(training, "save_checkpoint", original_save)
    path, = cv.run_cv(config_path, "fixture", "textcnn", [1], requested_device="cpu")
    record = json.loads(path.read_text())
    assert record["status"] == "completed" and record["epochs_completed"] == 1
    assert not list(directory.glob("*.pt"))
    plan = json.loads((path.parents[1] / "fold_indices.json").read_text())
    expected = {f"token{i}" for i in plan["folds"][0]["train"]}
    assert seen == [(expected, expected | {"<pad>", "<unk>"})] * 2
    monkeypatch.setattr(cv, "train_fold", lambda *_args, **_kwargs: pytest.fail("Completed fold retrained"))
    assert cv.run_cv(config_path, "fixture", "textcnn", [1], requested_device="cpu") == [path]
