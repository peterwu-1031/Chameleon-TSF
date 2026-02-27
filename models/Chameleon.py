"""
Chameleon model: patch-embed, encoder, and MLP decoder.

Sections:
- RMSNorm: Root Mean Square Layer Normalization
- ChameleonEncoder: stack of residual Mamba blocks
- Decoder: residual MLP with SiLU + linear projection to pred_len
- Model: patching, encoder, decoder, with simple instance normalization
"""
import torch
from torch import nn
from layers.embed import PatchEmbedding
from einops import rearrange
from math import ceil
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
        e_layers (int): number of Mamba blocks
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
        self.patch_embedding = PatchEmbedding(configs.d_model, configs.patch_len, configs.patch_stride, padding, configs.enc_dropout, configs.decompose, configs.decomp_kernel_size)
        # Mamba Blocks
        self.layers = nn.ModuleList()
        for i in range(configs.e_layers):
            layer = nn.ModuleDict(
                    {
                        "norm": RMSNorm(configs.d_model),
                        "ssm": GatedDeltaNet(
                            d_model=configs.d_model,
                            d_ff=int(configs.expand * configs.d_model),
                            d_state=configs.d_state,
                            d_kernel=configs.d_kernel,
                            mixer=configs.mixer and i == 0,
                            kernel_topk=getattr(configs, 'kernel_topk', 1.0),
                        ),
                        "drop": nn.Dropout(configs.enc_dropout),
                    }
                )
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
        if len(self.layers) > 0:
            # First block (optionally returns P)
            layer0 = self.layers[0]
            y0, P = layer0["ssm"](layer0["norm"](x), require_P=require_P)
            x = x + layer0["drop"](y0)

            # Remaining blocks
            for layer in self.layers[1:]:
                y, _ = layer["ssm"](layer["norm"](x))
                x = x + layer["drop"](y)

        return x, P


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if (not self.training) or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (torch.rand(shape, device=x.device) < keep).to(x.dtype)
        return x * mask / keep


class Decoder(nn.Module):
    def __init__(self, enc_dim, pred_len, d_layers, dropout, drop_path):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.layers = nn.ModuleList()
        self.drop_path = DropPath(drop_path)
        for _ in range(d_layers):
            layer = nn.Sequential(
                RMSNorm(enc_dim),
                nn.SiLU(),
                nn.Linear(enc_dim, enc_dim),
                nn.Dropout(dropout),
            )
            self.layers.append(layer)
        self.pred_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(enc_dim, pred_len),
        )

    def forward(self, x):
        x = self.flatten(x)

        for layer in self.layers:
            x = x + self.drop_path(layer(x))

        return self.pred_head(x)


class Model(nn.Module):

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        # Reversible Instance Normalization (RevIN)
        self.revin = configs.revin
        self.norm_len = configs.norm_len
        # Encoder
        self.encoder = ChameleonEncoder(configs)
        # Decoder
        patch_num = ceil((configs.seq_len - configs.patch_len) / configs.patch_stride) + 1
        self.decoder = Decoder(
            configs.d_model * patch_num,
            configs.pred_len,
            configs.d_layers,
            configs.dropout,
            drop_path=configs.drop_path,
        )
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
                    mean = mean + self.configs.revin_mean_jitter * torch.randn_like(mean)
                    std  = std * torch.exp(self.configs.revin_std_jitter * torch.randn_like(std))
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