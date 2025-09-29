"""
Baseline SFNN model.

Sections:
- Architecture: token projection, optional mixer, optional layernorm
- Forward: optional RevIN-style normalization and residual stacks
"""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.de_mean = configs.de_mean
        self.mixer = configs.mixer
        self.layernorm = configs.layernorm
        self.norm_len = configs.norm_len

        self.dropout = nn.Dropout(configs.dropout)
        self.inp_proj = nn.Linear(configs.seq_len, configs.seq_len)
        self.layers1 = nn.ModuleList([nn.Linear(configs.seq_len, configs.seq_len) for _ in range(configs.n_layers)])

        if self.mixer:
            self.layers2 = nn.ModuleList([nn.Linear(configs.n_series, configs.n_series) for _ in range(configs.n_layers)])

        if self.layernorm:
            self.layer_norms = nn.ModuleList([nn.LayerNorm([configs.n_series, configs.seq_len]) for _ in range(configs.n_layers)])

        self.out_proj = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        if self.de_mean:
            mean = x[:, -self.norm_len:].mean(dim=1, keepdim=True)
            x = x - mean
        x = x.transpose(1, -1)
        x = self.inp_proj(x)
        for i, layer in enumerate(self.layers1):
            x = F.relu(layer(self.dropout(x))) + x
            if self.mixer:
                x = x.transpose(1, -1)
                x = F.selu(self.layers2[i](self.dropout(x))) + x
                x = x.transpose(1, -1)
            if self.layernorm:
                x = self.layer_norms[i](x)
        x = self.out_proj(x)
        x = x.transpose(1, -1)
        if self.de_mean:
            x = x + mean
        return x
