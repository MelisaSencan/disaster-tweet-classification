"""Local API settings and artifact locations."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAMES = {
    "textcnn": "TextCNN", "bilstm": "BiLSTM",
    "bert_full": "BERT Full Fine-Tuning", "bert_lora": "BERT LoRA",
}
FINAL_RUNS = {model: f"{model}_full_01" for model in MODEL_NAMES}
SMOKE_RUNS = {
    "textcnn": "phase4_cpu", "bilstm": "phase5_cpu",
    "bert_full": "phase6_cpu", "bert_lora": "phase7_cpu",
}
DEVELOPMENT_NOTICE = "Development model — smoke-test checkpoint. Predictions are not suitable for real-world use."


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    development: bool = field(default_factory=lambda: os.getenv("CRISISLENS_MODE") == "development")
    device: str = field(default_factory=lambda: os.getenv("CRISISLENS_DEVICE", "auto"))
    runs: dict[str, str] = field(default_factory=dict)
    origins: list[str] = field(default_factory=lambda: [
        origin.strip() for origin in os.getenv(
            "CRISISLENS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",") if origin.strip() and "*" not in origin
    ])
    benchmark_id: str | None = field(default_factory=lambda: os.getenv("CRISISLENS_BENCHMARK"))
    cv_id: str | None = field(default_factory=lambda: os.getenv("CRISISLENS_CV"))

    @classmethod
    def from_environment(cls):
        development = os.getenv("CRISISLENS_MODE") == "development"
        runs = os.getenv("CRISISLENS_RUNS")
        return cls(development=development,
                   runs=json.loads(runs) if runs is not None else ({} if development else FINAL_RUNS.copy()))
