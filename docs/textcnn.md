# TextCNN Architecture and Verification

The model learns an embedding table from the training vocabulary and uses
parallel one-dimensional convolutions inspired by
[Kim's sentence classifier](https://aclanthology.org/D14-1181/).
The kernel widths 3, 4 and 5 search for local patterns over different token spans.
This implementation learns its embeddings from scratch.

| Stage | Tensor shape at the default maximum length |
| --- | --- |
| Token IDs and attention mask | `[B, 128]` each |
| Embedding | `[B, 128, 128]` (batch, token, embedding) |
| Transpose for Conv1D | `[B, 128, 128]` (batch, embedding channel, token) |
| Conv1D + ReLU, kernel 3 | `[B, 128, 126]` |
| Conv1D + ReLU, kernel 4 | `[B, 128, 125]` |
| Conv1D + ReLU, kernel 5 | `[B, 128, 124]` |
| Masked global max pooling | `[B, 128]` for each branch |
| Concatenation and dropout | `[B, 384]` |
| Fully connected layer | `[B, C]`, where `C` is the number of observed training labels |

The collator right-pads input sequences. Masked embeddings are zeroed
before convolution, and pooling excludes positions whose kernel window
crosses the padding boundary. If a tweet is shorter than a kernel, its
first window is zero-padded so that the branch can still use the available
tokens. A fully masked input contributes a zero pooled vector. This makes
the logits invariant to additional right padding in evaluation mode.

For vocabulary size `V`, embedding size `E`, filters per kernel `F`, kernel
widths `K`, and label count `C`, the parameter count is
`V*E + sum(F*(E*k+1) for k in K) + C*(F*len(K)+1)`.
The default cleaned training vocabulary has 22,597 entries, including
padding and unknown tokens. With 10 observed labels, this gives 3,093,258
total and 3,093,258 trainable parameters. The frozen padding row is part of
the trainable embedding tensor and receives zero gradient.

## Training and checkpoints

Model settings live in the `textcnn` section of `configs/config.yaml`.
TextCNN enables weighted cross-entropy with weights fitted on the active
training rows. AdamW, early stopping and checkpoint selection use the
shared trainer. Validation Macro F1 selects the checkpoint, and the
validation metrics use the natural class proportions. `best.pt` stores
weights, architecture settings, max sequence length, label IDs, and the
training vocabulary. Use `load_textcnn` and `predict_textcnn` for inference
without fitting a vocabulary or training the model again.

The smoke runner uses a reproducible stratified sample of 512 training and
256 validation tweets with two epochs. Smoke checkpoints and history live
under `checkpoints/smoke/textcnn/` and `results/smoke/textcnn/`. Use
`--resume` with the same run ID, device and config to continue a stopped run
from its last completed epoch. Full experiment artifacts are written under
the matching `experiments/textcnn/` directories.

## Google Colab

Open [the TextCNN notebook](../notebooks/02_textcnn_training.ipynb) in Colab.
Upload the project folder to Google Drive, set `PROJECT` in the first code
cell, and select a GPU runtime for full training. The default mode runs the
small smoke sample. Set `RUN_MODE = "full"` and choose a new `RUN_ID` when
ready for the full run. The notebook supports checkpoint resume, plots
loss and validation scores, and loads the best checkpoint for inference.
See the [Colab runtime FAQ](https://research.google.com/colaboratory/faq.html).
