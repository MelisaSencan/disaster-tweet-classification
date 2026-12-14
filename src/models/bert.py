"""Build and restore BERT sequence classifiers with the task's dynamic labels."""

from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForSequenceClassification, PreTrainedModel

from src.preprocessing import TrainingAssets


def build_bert_classifier(
    model_name: str,
    assets: TrainingAssets,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
) -> PreTrainedModel:
    """Load the pinned pretrained encoder with a fresh trainable task classifier."""
    source = model_name
    if not Path(model_name).is_dir():
        source = snapshot_download(
            repo_id=model_name, revision=revision, local_files_only=local_files_only,
            allow_patterns=["config.json", "model.safetensors"],
        )
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, use_safetensors=True, **assets.model_label_config(),
    )
    model.config._name_or_path = model_name
    model.requires_grad_(True)
    return model


def restore_bert_classifier(config: dict) -> PreTrainedModel:
    """Construct a BERT classifier from checkpoint configuration without network access."""
    fields = dict(config)
    model_type = fields.pop("model_type")
    architecture = AutoConfig.for_model(model_type, **fields)
    return AutoModelForSequenceClassification.from_config(architecture)
