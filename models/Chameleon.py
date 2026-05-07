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
    A stack of Mamba layers with pre-norm residual connections and SiLU.

    Args (from configs):
        e_layers (int): number of Mamba blocks
        d_model (int): token/feature dimension D
        expand (float): FFN expansion ratio
        d_state (int): Mamba state dimension (defaults to ceil(seq_len/patch_len))
        d_mixer (int): mixer/channel-mixing dimension (defaults to d_model)
        mixer (bool): enable channel mixing in the first block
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
        # Mamba Blocks
        self.layers = nn.ModuleList()
        self.use_ffn = configs.enc_ffn
        for i in range(configs.e_layers):
            layer = nn.ModuleDict(
                    {
                        "norm": RMSNorm(configs.d_model),
                        "ssm": GatedDeltaNet(
                            d_model=configs.d_model,
                            d_state=configs.d_state,
                            one_step=(patch_num == 1),
                            mixer=(configs.mixer and i == 0),
                            d_mixer=configs.d_mixer,
                            mix_state_logit=configs.mix_state_logit,
                            gamma_logit=configs.gamma_logit,
                        ),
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
    def __init__(self, enc_dim, pred_len, d_layers, dropout, drop_path: float):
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
        x = self.encoder(x[:, :self.seq_len])

        # Decoding
        x = rearrange(x, 'b l v d -> b v l d')
        x = self.decoder(x)
        x = rearrange(x, 'b v l -> b l v')

        # De-Normalization
        if self.revin:
            x = x * std + mean

        return x