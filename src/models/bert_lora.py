"""PEFT LoRA for the original BERT sequence classifier."""

import hashlib

import torch
from peft import (
    LoraConfig, PeftModel, TaskType, get_peft_model,
    get_peft_model_state_dict, set_peft_model_state_dict,
)
from torch import nn
from transformers import PreTrainedModel

from src.training import CheckpointWeights


def apply_bert_lora(base: PreTrainedModel, settings: dict, revision: str | None) -> PeftModel:
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=settings["rank"], lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"], target_modules=settings["target_modules"],
        bias="none", modules_to_save=["classifier"],
    )
    model = get_peft_model(base, config, revision=revision)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not (any(".lora_" in name for name in trainable)
            and any(".classifier.modules_to_save." in name for name in trainable)
            and all(".lora_" in name or ".classifier.modules_to_save." in name for name in trainable)):
        raise RuntimeError("Expected only the LoRA matrices and active classifier to be trainable.")
    return model


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return LoRA and the active classifier weights in PEFT's state format."""
    return get_peft_model_state_dict(model, save_embedding_layers=False)


def load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    if state.keys() != adapter_state(model).keys():
        raise ValueError("Checkpoint keys do not match this LoRA adapter and classifier.")
    set_peft_model_state_dict(model, state)


ADAPTER_WEIGHTS = CheckpointWeights(adapter_state, load_adapter_state)


def frozen_fingerprint(model: nn.Module) -> str:
    """Hash all frozen tensors one at a time without retaining a duplicate encoder."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(memoryview(parameter.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def lora_training_probes(model: PeftModel) -> dict[str, torch.Tensor]:
    """Select one adapter projection and the active head for smoke update checks."""
    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    return {
        "lora": next(parameter for name, parameter in trainable if ".lora_B." in name),
        "classification_head": next(parameter for name, parameter in trainable
                                    if ".classifier.modules_to_save." in name and name.endswith(".weight")),
    }
