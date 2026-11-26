"""
Chameleon model: patch-embed, encoder, and MLP decoder.

Sections:
- RMSNorm: Root Mean Square Layer Normalization
- ChameleonEncoder: residual GatedDeltaNet blocks with measurement updates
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
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        y = x_fp32 * rms
        y = y * self.weight.float()
        return y.to(x.dtype)


class FFN(nn.Module):
    def __init__(self, d_model, expand, dropout):
        super().__init__()
        hidden_dim = max(1, int(d_model * expand))
        self.block = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        return self.block(x)


class ChameleonEncoder(nn.Module):
    """
    GatedDeltaNet layers with measurement updates and pre-norm residuals.

    Args (from configs):
        e_layers (int): number of SSM blocks
        d_model (int): token/feature dimension D
        expand (float): FFN expansion ratio
        d_state (int): SSM state dimension (defaults to ceil(seq_len/patch_len))
        d_mixer (int): mixer/channel-mixing dimension (defaults to d_model)
        mixer (int): number of first encoder layers that use the spatial mixer (0 = off)
        dropout (float)

    Shape:
        Input:  (B, L, V, D)
        Output: (B, L, V, D)
    """
    def __init__(self, configs):
        super().__init__()
        # Patching & Embedding
        patch_num = ceil((configs.seq_len - configs.patch_len) / configs.patch_stride) + 1
        padding = configs.patch_len + configs.patch_stride * (patch_num - 1) - configs.seq_len
        self.patch_embedding = PatchEmbedding(configs.d_model, configs.patch_len, configs.patch_stride, padding, configs.embed_dropout, configs.decompose, configs.decomp_kernel_size)
        # Temporal GatedDeltaNet blocks
        self.layers = nn.ModuleList()
        self.use_ffn = configs.enc_ffn
        n_mixer = configs.mixer
        for i in range(configs.e_layers):
            common = dict(
                d_model=configs.d_model,
                d_state=configs.d_state,
                one_step=(patch_num == 1),
                mixer=(i < n_mixer),
                d_mixer=configs.d_mixer,
                mix_state_logit=float(getattr(configs, "mix_state_logit", -2.0)),
                gamma_logit=float(getattr(configs, "gamma_logit", -2.0)),
            )
            if i < n_mixer:
                common["num_variables"] = configs.n_series
            ssm = GatedDeltaNet(
                **common,
                scan_mode=configs.gdn_scan_mode,
                chunk_size=configs.gdn_chunk_size,
                num_patches=patch_num,
            )
            layer = nn.ModuleDict(
                {
                    "norm": RMSNorm(configs.d_model),
                    "ssm": ssm,
                    "drop": nn.Dropout(configs.enc_dropout),
                    "ffn": FFN(configs.d_model, configs.expand, configs.dropout) if self.use_ffn else None,
                }
            )
            self.layers.append(layer)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, L, V, D)
        Returns:
            y: (B, L, V, D)
        """
        # Patching & Embedding
        x = rearrange(x, 'b l v -> b v l')
        x = self.patch_embedding(x)
        x = rearrange(x, 'b v l d -> b l v d')

        for layer in self.layers:
            x = x + layer["drop"](layer["ssm"](layer["norm"](x)))
            if self.use_ffn:
                x = x + layer["ffn"](x)

        return x




class Decoder(nn.Module):
    def __init__(self, enc_dim, pred_len, d_layers, dropout):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.layers = nn.ModuleList()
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
            x = x + layer(x)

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
        )
        self.seq_len = configs.seq_len

    def forward(self, x):
        # Normalization
        if self.revin:
            with torch.no_grad():
                tail = x[:, -self.norm_len:, :]
                mean = tail.mean(dim=1, keepdim=True)
                std = tail.std(dim=1, keepdim=True).clamp_min(1e-6)
                if self.training:
                    mean = mean + self.configs.revin_mean_jitter * torch.randn_like(mean)
                    std  = std * torch.exp(self.configs.revin_std_jitter * torch.randn_like(std))
                    std = std.clamp_min(1e-6)
                x = (x - mean) / std

        # Encoding
        x = self.encoder(x[:, :self.seq_len])

        # Decoding
        x = rearrange(x, 'b l v d -> b v l d')
        x = self.decoder(x)
        x = rearrange(x, 'b v l -> b l v')

        # De-Normalization
        if self.revin:
            x = x * std + mean

        return x
