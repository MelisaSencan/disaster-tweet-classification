"""TextCNN with masked temporal max pooling for right-padded tweets."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn


@dataclass(frozen=True)
class TextCNNConfig:
    embedding_dim: int
    filters_per_kernel: int
    kernel_sizes: tuple[int, ...]
    dropout: float

    def __post_init__(self) -> None:
        if not self.kernel_sizes or min(self.kernel_sizes) < 1:
            raise ValueError("TextCNN requires positive kernel sizes.")
        if min(self.embedding_dim, self.filters_per_kernel) < 1:
            raise ValueError("Embedding and filter sizes must be positive.")


class TextCNN(nn.Module):
    """Parallel Conv1D branches over different token spans."""

    def __init__(
        self, vocab_size: int, num_labels: int, padding_idx: int, config: TextCNNConfig
    ) -> None:
        super().__init__()
        self.kernel_sizes = config.kernel_sizes
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=padding_idx)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(config.embedding_dim, config.filters_per_kernel, kernel_size)
            for kernel_size in self.kernel_sizes
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(len(self.kernel_sizes) * config.filters_per_kernel, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return one logit vector per tweet from a batch of right-padded sequences."""
        mask = attention_mask.bool()
        lengths = mask.sum(dim=1)
        embeddings = self.embedding(input_ids).masked_fill(~mask.unsqueeze(-1), 0)
        channels = embeddings.transpose(1, 2)
        if channels.size(-1) < max(self.kernel_sizes):
            channels = functional.pad(channels, (0, max(self.kernel_sizes) - channels.size(-1)))

        pooled = []
        for kernel_size, convolution in zip(self.kernel_sizes, self.convolutions):
            activations = convolution(channels).relu()
            # A short tweet gets one window starting at its first token.
            valid_windows = (lengths - kernel_size + 1).clamp_min(1)
            positions = torch.arange(activations.size(-1), device=input_ids.device)
            valid = positions.unsqueeze(0) < valid_windows.unsqueeze(1)
            maximum = activations.masked_fill(~valid.unsqueeze(1), float("-inf")).amax(dim=-1)
            pooled.append(maximum.masked_fill(lengths.unsqueeze(1) == 0, 0))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))
