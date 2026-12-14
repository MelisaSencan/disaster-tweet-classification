# BiLSTM Architecture and Verification

The BiLSTM reads the token sequence in both directions. It combines information
from the beginning and end of the tweet before predicting a humanitarian label.
It reuses the scratch tokenizer, vocabulary construction, dataset, loaders,
and trainer shared with TextCNN. The pinned data release, duplicate policy,
split rows, and smoke sample seed and sizes are identical for both models.

| Stage | Tensor shape with default settings |
| --- | --- |
| Input IDs and attention mask | `[B, 128]` each |
| Embedding | `[B, 128, 128]` |
| Packed sequence data | `[sum(lengths), 128]` for nonempty sequences |
| LSTM hidden state | `[2 * num_layers, B, 128]` |
| Final top-layer forward and backward state | `[B, 128]` each |
| Concatenation and dropout | `[B, 256]` |
| Fully connected layer | `[B, C]` where `C` is the observed training label count |

The attention mask defines the length of each right-padded input.
`pack_padded_sequence` excludes padded timesteps and handles unsorted batches.
The model takes `hidden[-2]` and `hidden[-1]`, the top-layer forward
and backward states in the original batch order. The backward state's final
timestep aligns with the first token in the original token order.
An all-padding row uses a placeholder during packing and contributes a zero
vector to the classifier. With more than one recurrent layer, dropout also
applies between recurrent layers. See the
[PyTorch LSTM documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
and [packing API](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html).

For vocabulary size `V`, embedding size `E`, hidden size `H`, label count
`C`, and recurrent-layer count `N`, the total parameter count is
`V*E + 8*H*(E+H+2) + (N-1)*8*H*(3*H+2) + C*(2*H+1)`.
The two bias vectors per direction are included. With the cleaned
training vocabulary of 22,597 entries and one recurrent layer, the
configured model has 3,159,178 total and 3,159,178 trainable parameters.

## Training and Colab

The `bilstm` section of `configs/config.yaml` controls embedding size,
hidden size, recurrent layer count, dropout, learning rate, batch size, and
epoch count. Weighted cross-entropy uses class weights from the current
training partition. The trainer saves `best.pt` by validation Macro F1
and `last.pt` for resuming from the last completed epoch. The checkpoint
contains the architecture, vocabulary, label mapping, and sequence limit.

Open [03_bilstm_training.ipynb](../notebooks/03_bilstm_training.ipynb) in
Colab and set the project folder in the Drive setup cell. The smoke mode
uses 512 training rows and 256 validation rows for two epochs. Set
`RUN_MODE = "full"` with a fresh run ID and select a GPU runtime to use the
complete clean train and validation splits. For resume, reuse the original
run ID, device, and config and set `RESUME = True`. The notebook loads
checkpoints for inference without rerunning training. Smoke runs live
under `smoke/bilstm/`, separate from full runs under `experiments/bilstm/`.

Packed forward and backward passes and the checkpoint round trip were
verified in float32 on CPU and Apple MPS with PyTorch 2.8.0. CUDA is
supported by the shared device selection and training loop. The CUDA
test requires a CUDA runtime.
