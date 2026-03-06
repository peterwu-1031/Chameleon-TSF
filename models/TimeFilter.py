"""
TimeFilter (simple): Channel-independent MLP with Chameleon PatchEmbedding.
Patch embed -> per-token residual blocks (LN + proj + FFN) -> head.
Uses same data preprocessing and RevIN normalization as Chameleon; only the backbone differs.
"""
import torch
import torch.nn as nn
from math import ceil

from layers.embed import PatchEmbedding


class MLPBlock(nn.Module):
    """Per-token block: x + dropout(proj(LN(x))) + FFN(LN(x)). Matches Original TimeFilter (top_p=0) dropout on first residual branch."""
    def __init__(self, dim, d_ff, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(dropout)  # match Original: dropout on adj before graph_conv
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, dim),
        )

    def forward(self, x):
        x = x + self.proj_dropout(self.proj(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.revin = configs.revin
        self.norm_len = configs.norm_len
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.dim = configs.d_model
        self.patch_len = configs.patch_len
        self.patch_stride = getattr(configs, 'patch_stride', configs.patch_len)
        # Match Chameleon: d_ff = expand * d_model (GatedDeltaNet uses int(expand * d_model))
        self.d_ff = int(getattr(configs, 'expand', 1.0) * configs.d_model)
        self.e_layers = getattr(configs, 'e_layers', 3)

        # Same patch_num and padding as ChameleonEncoder
        patch_num = ceil((configs.seq_len - configs.patch_len) / self.patch_stride) + 1
        padding = configs.patch_len + self.patch_stride * (patch_num - 1) - configs.seq_len
        self.num_patches = patch_num

        # Chameleon PatchEmbedding (same as Chameleon)
        decompose = getattr(configs, 'decompose', 'none')
        decomp_kernel_size = getattr(configs, 'decomp_kernel_size', 25)
        enc_dropout = getattr(configs, 'enc_dropout', configs.dropout)
        embed_dropout = getattr(configs, 'embed_dropout', enc_dropout)
        self.patch_embed = PatchEmbedding(
            self.dim, self.patch_len, self.patch_stride, padding,
            embed_dropout, decompose, decomp_kernel_size
        )

        # Per-token MLP blocks (no cross-token mixing)
        self.blocks = nn.ModuleList([
            MLPBlock(self.dim, self.d_ff, enc_dropout)
            for _ in range(self.e_layers)
        ])

        # Head: per-variable [dim * num_patches] -> pred_len
        self.head = nn.Linear(self.dim * self.num_patches, self.pred_len)

    def forward(self, x):
        """
        x: [B, T, V]
        Returns: pred [B, pred_len, V]
        Same preprocessing and RevIN as Chameleon; only backbone differs.
        """
        # RevIN normalization (match Original StandardNorm: use population std, unbiased=False)
        if self.revin:
            with torch.no_grad():
                tail = x[:, -self.norm_len:, :]
                mean = tail.mean(dim=1, keepdim=True)
                std = torch.sqrt(torch.var(tail, dim=1, keepdim=True, unbiased=False) + 1e-6)
                std = std.clamp_min(1e-6)
                if self.training:
                    mean = mean + self.configs.revin_mean_jitter * torch.randn_like(mean)
                    std = std * torch.exp(self.configs.revin_std_jitter * torch.randn_like(std))
                    std = std.clamp_min(1e-6)
                x = (x - mean) / std

        x = x[:, :self.seq_len]
        B, T, V = x.shape
        n_vars = V

        # [B, T, V] -> [B, V, T] (same layout as Chameleon before patch_embed)
        x = x.transpose(1, 2)
        x = self.patch_embed(x)  # [B, V, num_patches, D]

        # [B, L, D] - process each token independently
        x = x.reshape(B, n_vars * self.num_patches, self.dim)
        for block in self.blocks:
            x = block(x)
        x = x.reshape(B, n_vars, self.num_patches, self.dim).flatten(start_dim=-2)
        x = self.head(x)  # [B, V, pred_len]
        x = x.permute(0, 2, 1)

        # RevIN de-normalization (same as Chameleon)
        if self.revin:
            x = x * std + mean

        return x
