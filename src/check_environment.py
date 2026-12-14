"""Verify that the project dependencies import and PyTorch can run a tensor operation."""

import platform
from importlib import import_module
from importlib.metadata import version

import torch

DEPENDENCIES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "datasets": "datasets",
    "transformers": "transformers",
    "peft": "peft",
    "accelerate": "accelerate",
    "PyYAML": "yaml",
    "pytest": "pytest",
}


def main() -> None:
    """Print package versions and check the CUDA or CPU execution path."""
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"torch=={version('torch')}")
    for package, module in DEPENDENCIES.items():
        import_module(module)
        print(f"{package}=={version(package)}")

    from peft import LoraConfig
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"Model APIs: {AutoTokenizer.__name__}, "
          f"{AutoModelForSequenceClassification.__name__}, {LoraConfig.__name__}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.tensor([1, 2], device=device).sum().item()
    if result != 3:
        raise RuntimeError(f"Unexpected PyTorch tensor result on {device}: {result}")
    print(f"PyTorch tensor check passed on {device}.")


if __name__ == "__main__":
    main()
