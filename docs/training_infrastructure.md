# Preprocessing and Shared Training Infrastructure

## Split preparation

`clean_splits` returns row selections over the original Hugging Face datasets.
It excludes missing and blank text or labels. It matches duplicate keys after
normalizing URLs, mentions, whitespace, and case. If a duplicate key has
conflicting labels, the entire group is excluded. Otherwise the first row in
the highest-priority split wins. The priority is test, validation, then train.
No rows move between splits. The holdout distributions retain their observed
counts apart from the data-quality exclusions.

| Split | Before | After | Removed |
| --- | ---: | ---: | --- |
| Train | 53,531 | 53,527 | 4 copies shared with validation |
| Validation | 7,793 | 7,792 | 1 within-split copy |
| Test | 15,160 | 15,159 | 1 within-split copy |
| Total | 76,484 | 76,478 | 6 rows |

The split audit is based on exact and canonical text matching. Paraphrases and
semantic duplicates are outside this check. The original data files remain in
the local cache. The Hugging Face metadata specifies CC BY-NC-SA 4.0 and the
licensing section specifies CC BY-NC 4.0. The original QCRI terms page was
unavailable during Phase 2. See the [dataset card](https://huggingface.co/datasets/QCRI/HumAID-all)
and [QCRI terms page](https://crisisnlp.qcri.org/terms-of-use.html).

## Train-only fit and model inputs

1. Load and clean the pinned dataset before creating holdout or fold loaders.
2. Call `prepare_collator` with the current model name and only the rows used for
   gradient updates. For cross-validation, combine cleaned train and validation,
   create the held-out fold, and reserve any internal validation portion before
   fitting the collator. Build a fresh collator, loader, and model for each fold.
   Keep the cleaned test split outside this procedure.
3. Use `collator.assets.num_labels` to size the TextCNN or BiLSTM output layer.
   Pass `collator.assets.model_label_config()` to the BERT sequence classifier
   before full fine-tuning or attaching LoRA. The cleaned release currently has
   ten observed labels. Validation and test must use the training label mapping.
4. Create loaders with `make_loader`. Set `training=True` only for gradient-update
   rows. Both model families receive input IDs and attention masks, and BERT
   also receives its tokenizer's token type IDs.

The scratch tokenizer keeps hashtags, contractions, emoji and punctuation.
It normalizes URL and mention identifiers, collapses whitespace and case-folds
text. Scratch vocabulary uses training token frequency, with two reserved IDs
for padding and unknown tokens. Sequences are truncated and right-padded to the
shared maximum length. BERT uses the fixed pretrained WordPiece tokenizer
with its own special tokens. Text cues are retained at normalization time,
although characters outside the BERT vocabulary can map to its unknown token.

Optional weighted cross-entropy uses the balanced formula `N / (K * n_class)`,
where all counts come from the current gradient-training partition. Turn it on
with `training.class_weighting`. The default remains unweighted so the setting
can be evaluated on validation data. Gradient accumulation sums weighted
losses and divides gradients by the corresponding sum of example weights.
Validation uses unweighted loss and reports accuracy, macro precision,
macro recall, and macro F1.

## Training and resume

Use `select_device(config["training"]["device"])` and
`TrainingSettings.from_config(config, model_name)`. Automatic selection prefers
CUDA, then Apple MPS, then CPU. Optional FP16 autocast and gradient scaling
require CUDA. Run MPS and CPU in float32. Set seeds with `seed_everything`
before creating the model.

Call `fit` with a model, training and validation loaders, training assets,
settings, and a checkpoint directory dedicated to the run. Model forward must
accept the tokenizer features and return logits directly or in a `.logits`
attribute. The trainer uses AdamW, applies linear warmup and decay when warmup
is configured, records per-epoch losses, scores and times, and selects the
highest validation macro F1. A tie keeps the earlier checkpoint. The best
weights are restored when training ends.

`best.pt` contains the selected weights and label/vocabulary metadata.
`last.pt` contains the latest completed epoch, optimizer, scheduler, scaler,
loader RNG, and metrics. Use the same model architecture, data, device, and run
settings with `resume=True`. If interruption occurs within an epoch, that epoch
is rerun from the last completed checkpoint. Give concurrent runs unique
checkpoint directories. Full model training and fold benchmarking are deferred
to their experiment phases.

On the development Mac (macOS 14.6.1, Apple silicon), PyTorch 2.15.0
aborted on a standalone MPS linear layer. The Apple silicon requirement
pins PyTorch 2.8.0, which passed the training and resume smoke test on
MPS. The CUDA test runs when CUDA is available. For an explicit CPU run,
set `training.device: cpu` in the configuration.
