import torch
import torch.nn as nn
from math import log

"""
Embedding utilities: positional and patch embeddings.

References:
- https://github.com/zclzcl0223/CMamba/blob/main/layers/Embed.py
"""

class PositionalEmbedding(nn.Module):
    """
    Classic sine/cosine positional embedding.
    Args:
        d_model (int): D
        max_len (int): maximum L supported
    Shape:
        Input:  x with shape (B, L, D) or (B, V, L, D) — we return the first L positions.
        Output: (1, L, D)  (to be broadcast & added to x)
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, D)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x can be (B, L, D) or (B, V, L, D); read L from dim -2
        L = x.shape[-2]
        return self.pe[:, :L, :]  # (1, L, D)


class PatchEmbedding(nn.Module):
    """
    ReparamModule, similar to https://arxiv.org/pdf/2211.14730
    """
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        # Embedding
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Patching
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # Embedding
        x = self.value_embedding(x) + self.position_embedding(x)

        return self.dropout(x)