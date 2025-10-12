"""
Chameleon model: patch-embed, encoder, and prediction head.

Sections:
- RMSNorm: Root Mean Square Layer Normalization
- ChameleonEncoder: stack of residual Mamba blocks + SiLU
- PredictionHead: flatten and linear projection to pred_len
- Model: patching, encoder, decoder, with simple instance normalization
"""
import torch
from torch import nn
from layers.embed import PatchEmbedding
from layers.mamba import Mamba2 as Mamba
from einops import rearrange
from math import ceil
import torch.nn.functional as F
from utils.tools import Decompose


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (no mean-centering).
    """
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ChameleonEncoder(nn.Module):
    """
    A stack of Mamba layers with pre-norm residual connections and SiLU.

    Args (from configs):
        n_layers (int): number of Mamba blocks
        d_model (int): token/feature dimension D
        expand (float): FFN expansion ratio
        d_state (int): Mamba state dimension (defaults to ceil(seq_len/patch_len))
        d_kernel (int): kernel/channel-mixing dimension (defaults to d_model)
        mixer (bool): enable channel mixing in the first block
        dropout (float)

    Shape:
        Input:  (B, L, V, D)
        Output: (B, L, V, D), optional covariance P from first block if requested
    """
    def __init__(self, configs):
        super().__init__()
        # Patching & Embedding
        patch_num = ceil((configs.seq_len - configs.patch_len) / configs.patch_stride) + 1
        padding = configs.patch_len + configs.patch_stride * (patch_num - 1) - configs.seq_len
        self.patch_embedding = PatchEmbedding(configs.d_model, configs.patch_len, configs.patch_stride, padding, configs.dropout)
        # Mamba Blocks
        self.layers = nn.ModuleList()
        for i in range(configs.n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm": RMSNorm(configs.d_model),
                        "mamba": Mamba(
                            d_model=configs.d_model,
                            d_ff=int(configs.expand * configs.d_model),
                            d_state=configs.d_state,
                            d_kernel=configs.d_kernel,
                            mixer=configs.mixer and i == 0,
                        ),
                        "drop": nn.Dropout(configs.dropout),
                    }
                )
            )

    def forward(self, x: torch.Tensor, require_P: bool = False):
        """
        Args:
            x: (B, L, V, D)
            require_P: if True, return terminal covariance P from first block (when mixer=True)
        Returns:
            y: (B, L, V, D)
            P: optional, else None
        """
        # Patching & Embedding
        x = self.patch_embedding(x)
        x = rearrange(x, 'b v l d -> b l v d')
        
        P = None
        # First block (optionally returns P)
        layer0 = self.layers[0]
        y0, P = layer0["mamba"](layer0["norm"](x), require_P=require_P)
        x = x + layer0["drop"](y0)

        # Remaining blocks
        for layer in self.layers[1:]:
            y, _ = layer["mamba"](layer["norm"](x))
            x = x + layer["drop"](y)

        x = F.silu(x)
        return x, P


class PredictionHead(nn.Module):
    def __init__(self, enc_dim, pred_len):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(enc_dim, pred_len)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        
        return x


class Model(nn.Module):

    def __init__(self, configs):
        super().__init__()
        # Reversible Instance Normalization (RevIN)
        self.revin = configs.revin
        self.norm_len = configs.norm_len
        # Encoder
        self.encoder = ChameleonEncoder(configs)
        # Decoder
        patch_num = ceil((configs.seq_len - configs.patch_len) / configs.patch_stride) + 1
        self.decoder = PredictionHead(configs.d_model * patch_num, configs.pred_len)

        # Decomposition
        decompose_mode = configs.decompose
        assert decompose_mode in ["none","ma", "gaussian"], "Decompose mode must be 'none', 'ma', or 'gaussian'"
        self.use_decompose = decompose_mode != "none"
        if self.use_decompose:
            self.decompose = Decompose(kernel_size=configs.decomp_kernel_size, kernel=decompose_mode)
            # Additional encoder/decoder for trend
            self.trend_enc = ChameleonEncoder(configs)
            self.trend_dec = PredictionHead(configs.d_model * patch_num, configs.pred_len)

    def forward(self, x):
        # Normalization
        if self.revin:
            tail = x[:, -self.norm_len:, :]
            mean = tail.mean(dim=1, keepdim=True).detach()
            var = tail.var(dim=1, keepdim=True, unbiased=False).detach()
            std = var.clamp_min(1e-6).sqrt()
            # if self.training:
            #     eps_mean = torch.randn_like(mean)
            #     eps_std = torch.randn_like(std)
            #     mean = mean + 0.01 * eps_mean
            #     std = std + 0.02 * eps_std
            x = (x - mean) / std

        x = rearrange(x, 'b l v -> b v l')

        # Decomposition
        if self.use_decompose:
            x, trend = self.decompose(x)  # residual, trend

        # Encoding
        x, _ = self.encoder(x)

        # Decoding
        x = rearrange(x, 'b l v d -> b v l d')
        x = self.decoder(x)
        x = rearrange(x, 'b v l -> b l v')

        # Combine trend
        if self.use_decompose:
            trend, _ = self.trend_enc(trend)
            trend = rearrange(trend, 'b l v d -> b v l d')
            trend = self.trend_dec(trend)
            trend = rearrange(trend, 'b v l -> b l v')
            x += trend

        # De-Normalization
        if self.revin:
            x = x * std + mean

        return x
