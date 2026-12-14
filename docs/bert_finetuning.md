# BERT Full Fine-Tuning

The experiment starts from [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
at commit `86b5e0934494bd15c9632b12f734a8a67f723594`. The pretrained masked-language
model head is replaced with a task-specific classification head. All parameters
in the resulting classifier, including its BERT encoder, are trainable. The
training partition supplies `label2id`, `id2label`, and the dynamic number of
output labels. The audited data currently has ten. Both mappings are stored in
the model configuration in the checkpoint.

## Architecture

The pretrained WordPiece tokenizer adds special tokens, truncates sequences to
the configured maximum and right-pads them. Attention uses the mask to exclude
padding keys. The shared normalization preserves hashtags, punctuation and
negation before tokenization. Characters outside BERT's vocabulary can still
map to the unknown token.

| Stage | Shape at default sequence length |
| --- | --- |
| Input IDs, attention mask, token type IDs | `[B, 128]` each |
| Token, position, and segment embeddings | `[B, 128, 768]` after summation |
| Query, key, and value per head | `[B, 12, 128, 64]` each |
| Conceptual attention scores | `[B, 12, 128, 128]` |
| Output of each of the 12 encoder blocks | `[B, 128, 768]` |
| Pooled first-token representation and dropout | `[B, 768]` |
| Linear classification logits | `[B, C]` |

Scaled dot-product attention computes `QKᵀ / sqrt(64)`, masks padding,
normalizes scores with softmax, and combines the value vectors. Optimized
kernels may avoid materializing the score tensor. Each encoder block also
uses a position-wise feed-forward network. The task head takes the pooled
representation of `[CLS]` and produces one logit per category.
See the [Transformers BERT documentation](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/bert).

The 10-label model has **109,489,930 parameters**, all trainable. The head has
`768 * 10 + 10 = 7,690` parameters. Token sequence length and batch size change
compute and memory usage while leaving the parameter count unchanged.

## Training and artifacts

The default experiment uses the same pinned HumAID train, validation, and
held-out test splits as the scratch models. The trainer applies AdamW, linear
warmup and decay, optional CUDA FP16 with gradient scaling, gradient
accumulation, and global norm clipping after unscaling and normalization.
Weighted cross-entropy draws its weights from training rows only. Validation
uses unweighted metrics. The best checkpoint and early stopping use validation
Macro F1. The test split remains outside training and model selection.

For a matched LoRA experiment, reuse the pinned model and tokenizer revision,
cleaned dataset partitions, label mapping, sequence limit, weighted-loss policy,
and validation protocol. `bert_partitions` can be called for either BERT
configuration. The LoRA learning rate remains separately configurable.

The report sums the measured time spent in training and validation epochs.
It excludes weight loading and checkpoint writes. CUDA runs additionally report
peak PyTorch memory allocated during training and validation, including resident
model and optimizer tensors when present. It excludes allocations outside
PyTorch. CPU runs leave the CUDA field null.

`best.pt` stores the weights and architecture configuration. `last.pt`
stores the latest completed epoch, model, optimizer, scheduler, scaler, and data
loader RNG for resume. The sibling `tokenizer/` directory is required for
offline checkpoint inference. Keep these artifacts together. Full-sized BERT
checkpoints can occupy over 1 GB per run, including optimizer state.

## Colab CUDA and FP16 smoke verification

1. Upload the project to Drive and open
   [04_bert_finetuning.ipynb](../notebooks/04_bert_finetuning.ipynb) in Colab.
2. Select a GPU runtime. Set the `PROJECT` directory, then run setup and
   run configuration.
3. In the optional CUDA and FP16 cell, set `RUN_CUDA_FP16_SMOKE = True`.
   Use a new `CUDA_SMOKE_ID` or resume that ID with `RESUME_CUDA_SMOKE = True`.
4. Run that cell. It requires CUDA, verifies that the encoder and head both
   changed, and checks that CUDA peak allocated memory was reported.

The smoke sample selects one training and one validation tweet per
observed label to exercise every output. It uses one epoch, batch size two,
two accumulation steps, and a 32-token limit to constrain resource use. These
small samples are for functional tests. Full training and validation keep the
original class proportions after data-quality exclusions. Smoke checkpoints
and histories are written under `smoke/bert_full/`; full experiments under
`experiments/bert_full/`.

For full training, set `RUN_MODE = "full"`, choose a new `RUN_ID`, and set
`USE_FP16 = True` if desired. For resume, keep the run ID, device, settings
and FP16 selection unchanged. The project directory is mounted on Drive to
keep checkpoint and tokenizer files across Colab restarts.
