import torch
import torch.nn as nn
import torch.nn.functional as F
from math import log
from typing import Optional, Tuple


class Decompose(nn.Module):
    """
    Decompose x into (seasonal, trend) with MA or Gaussian smoothing.
    GPU-optimized: single conv over flattened (B·V) batch; cached kernels.
    x: [B, V, T]  -> returns seasonal, trend: [B, V, T]
    """
    def __init__(self, kernel_size: int, kernel: str = "ma", sigma: Optional[float] = None):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.kernel_size = int(kernel_size)
        self.kernel = kernel.lower()
        self.sigma = sigma

        # Prebuild and cache kernel in fp32; cast at runtime to x.dtype
        K = self.kernel_size
        if K == 1:
            self.register_buffer("kernel1d", torch.ones(1, 1, 1))  # unused
        else:
            if self.kernel == "ma":
                k = torch.ones(K, dtype=torch.float32) / K
            elif self.kernel == "gaussian":
                # σ matched to MA smoothness; set your own if you prefer sharper/softer.
                sigma_eff = float(self.sigma) if self.sigma is not None else (min((K - 1) / (12.0**0.5), K / 4.0))
                center = (K - 1) / 2.0
                i = torch.arange(K, dtype=torch.float32)
                k = torch.exp(-0.5 * ((i - center) / sigma_eff) ** 2)
                k = k / k.sum().clamp_min(1e-12)
            else:
                raise ValueError("kernel must be 'ma' or 'gaussian'")
            self.register_buffer("kernel1d", k.view(1, 1, K))  # shape [1,1,K]

        # Precompute asymmetric padding to preserve length for any K
        self.p_left = (self.kernel_size - 1) // 2
        self.p_right = self.kernel_size - 1 - self.p_left

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, V, T]
        if x.ndim != 3:
            raise ValueError(f"Expected [B,V,T], got {tuple(x.shape)}")
        if self.kernel_size == 1:
            trend = x
            return x - trend, trend

        B, V, T = x.shape
        # Cast kernel to runtime dtype/device once
        w = self.kernel1d.to(dtype=x.dtype, device=x.device)  # [1,1,K]

        # Prepare [B*V, 1, T] without materializing V copies of weight
        x_flat = x.reshape(B * V, 1, T)  # [B*V, 1, T]

        # Replicate padding along time
        x_pad = F.pad(x_flat, (self.p_left, self.p_right), mode="replicate")  # [B*V,1,T+K-1]

        # Single shared conv for all channels (groups=1)
        trend_flat = F.conv1d(x_pad, w, bias=None, stride=1, padding=0, dilation=1)  # [B*V,1,T]

        # Restore shape
        trend = trend_flat.reshape(B, V, T)  # [B,V,T]
        seasonal = x - trend
        return seasonal, trend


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
    def __init__(self, d_model, patch_len, stride, padding, dropout, decompose, decomp_kernel_size):
        super(PatchEmbedding, self).__init__()
        # Decomposition
        self.use_decompose = decompose != "none"
        if self.use_decompose:
            self.decompose = Decompose(kernel_size=decomp_kernel_size, kernel=decompose)
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        # Embedding
        if self.use_decompose:
            self.seasonal_value_embedding = nn.Linear(patch_len, d_model, bias=False)
            self.trend_value_embedding = nn.Linear(patch_len, d_model, bias=False)
        else:
            self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.use_decompose:
            seasonal, trend = self.decompose(x)
            seasonal = self.padding_patch_layer(seasonal)
            trend = self.padding_patch_layer(trend)
            seasonal = seasonal.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            trend = trend.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            seasonal = self.seasonal_value_embedding(seasonal)
            trend = self.trend_value_embedding(trend)
            x = seasonal + trend
            if x.shape[-2] > 1:
                x += self.position_embedding(x)
        else:
            x = self.padding_patch_layer(x)
            x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            x = self.value_embedding(x)
            if x.shape[-2] > 1:
                x += self.position_embedding(x)
        return self.dropout(x)