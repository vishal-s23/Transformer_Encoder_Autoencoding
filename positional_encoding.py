"""Sine-cosine positional encoding utilities."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Injects position information into token embeddings."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, position_offset : position_offset + seq_len]
        return self.dropout(x)

    def get_encoding(self, length: Optional[int] = None) -> torch.Tensor:
        """Expose cached encodings for visualization/debugging."""
        if length is None:
            return self.pe.squeeze(0)
        return self.pe.squeeze(0)[:length]
