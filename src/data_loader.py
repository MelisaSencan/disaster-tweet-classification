"""Download the pinned HumAID release and load its Parquet splits."""

import argparse
from pathlib import Path

import yaml
from datasets import DatasetDict, Value, load_dataset
from huggingface_hub import snapshot_download

TEXT_COLUMN = "tweet_text"
LABEL_COLUMN = "class_label"


def load_humaid(config_path: Path, *, offline: bool = False) -> DatasetDict:
    """Load all declared splits, keeping an offline copy under the data directory."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    data_root = Path(config["paths"]["data"])
    release_dir = data_root / "humaid" / dataset["revision"]
    files = {split: release_dir / filename for split, filename in dataset["files"].items()}

    if any(not path.is_file() for path in files.values()):
        if offline:
            raise FileNotFoundError(f"Incomplete HumAID download in {release_dir}")
        snapshot_download(
            repo_id=dataset["id"],
            repo_type="dataset",
            revision=dataset["revision"],
            allow_patterns=list(dataset["files"].values()),
            local_dir=release_dir,
        )

    splits = load_dataset(
        "parquet",
        data_files={split: str(path) for split, path in files.items()},
        cache_dir=str(data_root / "cache"),
    )
    for split, rows in splits.items():
        for column in (TEXT_COLUMN, LABEL_COLUMN):
            if rows.features.get(column) != Value("string"):
                raise ValueError(f"Expected a string column {column!r} in split {split!r}")
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for split, rows in load_humaid(args.config, offline=args.offline).items():
        print(f"{split}: {len(rows):,} rows; {rows.features}")


if __name__ == "__main__":
    main()
