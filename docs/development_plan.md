# Development Plan

The proposal defines the research goal and three architecture families. The project brief adds LoRA as a fourth run configuration within the BERT family, requires stratified five-fold validation, and makes the Colab demo a deliverable alongside the web application. The proposal's 11-category count is a reference to verify against observed labels.

| Phase | Deliverables | Verification |
| --- | --- | --- |
| 1. Project setup | Dependency requirements, environment check, configuration, Git exclusions, and setup instructions. | Install in an isolated environment, run dependency consistency and import checks, and execute a small tensor operation. |
| 2. Dataset and EDA | Hugging Face loader, pinned dataset revision, observed split/schema/label audit, duplicate and missingness summaries, category examples, and publication figures. | Reconcile counts against loaded rows, verify the split names and labels, and record applicable usage terms. |
| 3. Preprocessing and training infrastructure | Shared split preparation, train-only preprocessing fit, configurable optimization, metrics, checkpoint and resume logic. | Assert split disjointness and verify the checkpoint round trip and resumed training on small runs. |
| 4. TextCNN | PyTorch model with three convolution widths, masked pooling, and a custom vocabulary. | Test forward shapes and padding behavior, then run a small training pass. |
| 5. BiLSTM | PyTorch model with packed sequences and bidirectional representations. | Test forward shapes and varying input lengths, then run a small training pass. |
| 6. BERT full fine-tuning | Pretrained tokenizer and sequence classifier, AdamW, scheduler, and warmup. | Verify attention masks, parameter updates, and best-checkpoint loading. |
| 7. BERT LoRA | PEFT attention adapters, trainable classifier head, parameter counts, and runtime/memory tracking. | Check frozen and trainable parameters and reload the adapter with the saved classifier. |
| 8. Evaluation and benchmark | Holdout metrics, probability-based OvR ROC, curves, confusion matrices, error examples, and published-benchmark comparison. | Check calculations on known inputs and generate reports from stored predictions. Document protocol differences. |
| 9. Five-fold cross-validation | Restartable stratified runs on train plus validation, independent internal validation, and fold tables and error bars. | Check split isolation, train-only fit in every fold, and reject partial or smoke runs in full-result aggregates. |
| 10. CrisisLens | React editorial application, FastAPI inference and comparison, performance analysis, and dataset explorer. | Verify checkpoint-backed predictions and empty states for missing artifacts. |
| 11. Colab notebooks | Eight notebooks sharing project modules and saving artifacts to Drive. | Test the notebook order and use saved checkpoints for live inference. |
| 12. Academic materials | Springer-compatible LaTeX scaffold, verified references, editable diagrams, pseudocode, presentation outline, and live demo script. | Check citations, figure sources, and report tables against the stored artifacts. Use a provisional format until the course template is known. |

## Experimental controls

- Audit raw text duplicates and preprocessing-induced duplicates across splits. Record exclusions before any training. Preserve the test set boundary during model selection and keep it outside cross-validation.
- Fit vocabularies and class weights on the corresponding training partition. Benchmark class weighting using validation evidence and preserve natural evaluation distributions.
- Select checkpoints by validation macro F1. Use fixed seeds and record dataset revisions, settings, devices, and installed versions. Keep fold-held-out data for scoring and reserve internal validation for early stopping.
- Use train-only smoke fixtures for development. Keep smoke artifacts separate from experiment results. Start long full-dataset training only after project owner approval.

## Initial hyperparameters

The scratch models start at 0.001 because their embeddings and classifiers are learned from scratch. Full BERT starts at 0.00002 to limit updates to pretrained weights. LoRA starts at 0.0002 because updates primarily target newly introduced adapter weights and the classifier. The 128-token limit and batch sizes are initial memory choices. Phase 2 will quantify truncation risk. Class weighting is a configurable experiment to assess after observing the training distribution.

## Dataset release notes for Phase 2

The current Hugging Face card lists 53,531 train, 7,793 dev, and 15,160 test rows. Older repository metadata calls the middle split validation. Inspect the splits returned by the pinned Hugging Face release and map the actual middle split to the internal validation role. Load the published data files with Hugging Face Datasets, then count distinct observed label values and audit their per-split coverage. The category list in the dataset description is not evidence that every label has observations.
