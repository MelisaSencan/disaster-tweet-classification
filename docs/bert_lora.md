# BERT LoRA with PEFT

The LoRA variant initializes from the same original BERT snapshot and tokenizer
as Full Fine-Tuning. It adds adapters to the query and value projections in
all 12 attention blocks. The original weights are frozen. PEFT uses
`TaskType.SEQ_CLS` and `modules_to_save=["classifier"]` to train and serialize
the active classification head alongside the LoRA tensors.

For a pretrained projection `W₀ ∈ R^(768×768)`, LoRA computes
`Wx = W₀x + (α/r)BAx`. During training, dropout is applied to the adapter
input. The low-rank matrices are `A ∈ R^(r×768)` and
`B ∈ R^(768×r)`. At rank 8, the update has at most rank 8 and uses 12,288
parameters per projection. PEFT initializes the B matrix to zero by default,
so the adapter initially contributes zero. The 24 projections contribute
294,912 parameters and the 10-label head adds 7,690. The attention and logit
shapes are the same as in [Full Fine-Tuning](bert_finetuning.md).
See [Hu et al.](https://arxiv.org/abs/2106.09685) and the
[PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora).

## Matched comparison protocol

- Use the pinned model and tokenizer revision in both configurations. Use the
  same cleaned split rows and seed, with untouched cleaned test rows reserved
  for evaluation after selection. Fit label mappings and class weights on train.
- Keep sequence limit, batch size, gradient accumulation, precision, epoch
  budget, warmup, clipping and early stopping patience aligned. Use the same
  runtime, software versions and GPU when comparing resource use. Record epochs
  completed because early stopping can end one run earlier.
- Use AdamW and weighted cross-entropy for both. Rank 8, alpha 16, adapter dropout
  0.1 and query/value targets are LoRA-specific. Learning rate is 2e-5 for Full
  Fine-Tuning and 2e-4 for LoRA, with separate selection on validation if tuned.
- Select by validation Macro F1 and apply the same evaluation metrics to the
  reserved holdout. Use a separate record for smoke tests.

Compare report files with `python -m src.compare_bert FULL_HISTORY LORA_HISTORY`.
It checks matching run conditions and reports parameter counts, epoch counts,
training-plus-validation duration, peak PyTorch-allocated CUDA memory, and
checkpoint byte sizes. Durations exclude loading and checkpoint I/O. CPU runs
record null for CUDA memory. Native PEFT adapter weights are measured separately
from the best checkpoint and resume checkpoint.

## Checkpoints and Colab

`best.pt` stores PEFT weights, the task head, label mapping and pinned base
metadata. `last.pt` additionally stores the optimizer, scheduler, scaler and
training state. Both store compact adapter weights only. `adapter/` contains
a native PEFT export for loading onto the same BERT sequence classifier with
the same label mapping. Keep `tokenizer/` alongside `best.pt` for project
inference. The base is loaded from the local Hugging Face cache or downloaded
from the pinned revision. Cache it before an offline inference session.

Open [05_bert_lora.ipynb](../notebooks/05_bert_lora.ipynb) in Colab. Select a GPU
runtime, mount Drive and set the project path. To verify FP16, enable the
optional CUDA smoke cell. To train on the full clean splits, set
`RUN_MODE = "full"` and use a fresh run ID. For resume, keep the original
run ID, precision, device and configuration and set `RESUME = True`.
Local smoke runs use exactly the Phase 6 sample and sequence limits.
