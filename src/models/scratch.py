"""Construct a scratch classifier using its configuration or checkpoint metadata."""

from dataclasses import asdict, fields

from src.models.bilstm import BiLSTM, BiLSTMConfig
from src.models.textcnn import TextCNN, TextCNNConfig
from src.preprocessing import PAD, TrainingAssets


def build_scratch_model(
    name: str, settings: dict, assets: TrainingAssets
) -> tuple[TextCNN | BiLSTM, dict]:
    vocabulary = assets.vocabulary
    if vocabulary is None:
        raise ValueError("Scratch models require a fitted vocabulary.")

    if name == "textcnn":
        model_type, config_type = TextCNN, TextCNNConfig
    elif name == "bilstm":
        model_type, config_type = BiLSTM, BiLSTMConfig
    else:
        raise ValueError(f"Unknown scratch model: {name!r}")

    parameters = {field.name: settings[field.name] for field in fields(config_type)}
    if name == "textcnn":
        parameters["kernel_sizes"] = tuple(parameters["kernel_sizes"])
    architecture = config_type(**parameters)
    model = model_type(len(vocabulary), assets.num_labels, vocabulary[PAD], architecture)
    return model, asdict(architecture)
