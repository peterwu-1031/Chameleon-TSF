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
from layers.gdnet import GatedDeltaNet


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
        self.patch_embedding = PatchEmbedding(configs.d_model, configs.patch_len, configs.patch_stride, padding, configs.dropout, configs.decompose, configs.decomp_kernel_size)
        # Mamba Blocks
        self.layers = nn.ModuleList()
        self.ffn = configs.mamba_ffn
        for i in range(configs.n_layers):
            layer = nn.ModuleDict(
                    {
                        "norm": RMSNorm(configs.d_model),
                        # "mamba": Mamba(
                        #     d_model=configs.d_model,
                        #     d_ff=int(configs.expand * configs.d_model),
                        #     steps=patch_num,
                        #     d_state=configs.d_state,
                        #     d_kernel=configs.d_kernel,
                        #     mixer=configs.mixer and i == 0,
                        # ),
                        "mamba": GatedDeltaNet(
                            d_model=configs.d_model,
                            d_ff=int(configs.expand * configs.d_model),
                            d_state=configs.d_state,
                            d_kernel=configs.d_kernel,
                            mixer=configs.mixer and i == 0,
                        ),
                        "drop": nn.Dropout(configs.dropout),
                    }
                )
            if self.ffn:
                layer["norm_ffn"] = RMSNorm(configs.d_model)
                layer["ffn"] = nn.Sequential(
                                nn.Linear(configs.d_model, configs.d_model),
                                nn.SiLU(),
                                nn.Linear(configs.d_model, configs.d_model),
                            )
                layer["drop_ffn"] = nn.Dropout(configs.dropout)
            self.layers.append(layer)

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
        x = rearrange(x, 'b l v -> b v l')
        x = self.patch_embedding(x)
        x = rearrange(x, 'b v l d -> b l v d')
        
        P = None
        # First block (optionally returns P)
        layer0 = self.layers[0]
        y0, P = layer0["mamba"](layer0["norm"](x), require_P=require_P)
        x = x + layer0["drop"](y0)
        if self.ffn:
            x = x + layer0["drop_ffn"](layer0["ffn"](layer0["norm_ffn"](x)))

        # Remaining blocks
        for layer in self.layers[1:]:
            y, _ = layer["mamba"](layer["norm"](x))
            x = x + layer["drop"](y)
            if self.ffn:
                x = x + layer["drop_ffn"](layer["ffn"](layer["norm_ffn"](x)))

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
        self.seq_len = configs.seq_len

    def forward(self, x):
        # Normalization
        if self.revin:
            with torch.no_grad():
                tail = x[:, -self.norm_len:, :]
                mean = tail.mean(dim=1, keepdim=True)
                std = tail.std(dim=1, keepdim=True)
                std = std.clamp_min(1e-6)
                if self.training:
                    mean = mean + 0.1 * torch.randn_like(mean)
                    std  = std * torch.exp(0.02 * torch.randn_like(std))
                    std = std.clamp_min(1e-6)
                x = (x - mean) / std

        # Encoding
        x, _ = self.encoder(x[:, :self.seq_len])

        # Decoding
        x = rearrange(x, 'b l v d -> b v l d')
        x = self.decoder(x)
        x = rearrange(x, 'b v l -> b l v')

        # De-Normalization
        if self.revin:
            x = x * std + mean

        return x
