"""Bidirectional LSTM classifier for dynamically sized, right-padded text batches."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass(frozen=True)
class BiLSTMConfig:
    embedding_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float

    def __post_init__(self) -> None:
        if min(self.embedding_dim, self.hidden_dim, self.num_layers) < 1:
            raise ValueError("Embedding size, hidden size, and number of layers must be positive.")


class BiLSTM(nn.Module):
    """Classify each tweet using the top-layer state from both directions."""

    def __init__(
        self, vocab_size: int, num_labels: int, padding_idx: int, config: BiLSTMConfig
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            config.embedding_dim, config.hidden_dim, num_layers=config.num_layers,
            batch_first=True, bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(2 * config.hidden_dim, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pack valid prefixes and concatenate their final forward and backward states."""
        mask = attention_mask.bool()
        lengths = mask.sum(dim=1).cpu()
        embeddings = self.embedding(input_ids.masked_fill(~mask, self.embedding.padding_idx))
        # Packing requires positive lengths. Discard the placeholder state for empty rows.
        packed = pack_padded_sequence(
            embeddings, lengths.clamp_min(1), batch_first=True, enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        final_states = torch.cat((hidden[-2], hidden[-1]), dim=1)
        final_states = final_states.masked_fill(lengths.eq(0).to(input_ids.device).unsqueeze(1), 0)
        return self.classifier(self.dropout(final_states))
