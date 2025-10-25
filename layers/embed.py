import torch
import torch.nn as nn
import torch.nn.functional as F
from math import log
from typing import Optional, Tuple


class Decompose(nn.Module):
    """
    Decompose x into (residual, trend) with MA or Gaussian smoothing.
    GPU-optimized: single conv over flattened (B·V) batch; cached kernels.
    x: [B, V, T]  -> returns residual, trend: [B, V, T]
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
        residual = x - trend
        return residual, trend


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
            self.resid_value_embedding = nn.Linear(patch_len, d_model, bias=False)
            self.trend_value_embedding = nn.Linear(patch_len, d_model, bias=False)
        else:
            self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.use_decompose:
            resid, trend = self.decompose(x)
            resid = self.padding_patch_layer(resid)
            trend = self.padding_patch_layer(trend)
            resid = resid.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            trend = trend.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            resid = self.resid_value_embedding(resid)
            trend = self.trend_value_embedding(trend)
            x = resid + trend
            x += self.position_embedding(x)
        else:
            x = self.padding_patch_layer(x)
            x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


# -----------------------
# MoE Patch Embedding
# -----------------------

# class MoEPatchEmbedding(nn.Module):
#     """
#     Per-sample routing, patch-wise experts.
#     Router runs once per batch sample (B) on the full sequence; the same experts embed all channels' patches.
#     If decomposition is enabled, routing uses residual and experts have dual heads (trend + resid).
#     """
#     def __init__(
#         self,
#         d_model: int,
#         seq_len: int,
#         patch_len: int,
#         stride: int,
#         padding: int,
#         dropout: float,
#         n_experts: int = 4,
#         top_k: int = 2,
#         gate_hidden: int = 128,
#         gate_temp: float = 1.0,
#         gate_noise_std: float = 0.0,
#         noise_mode: str = "learned",    # "fixed" | "learned" (set gate_noise_std=0.0 for no noise)
#         decompose: str = "none",        # "none" | "ma" | "gaussian"
#         decomp_kernel_size: int = 25,
#         large_E_threshold: int = 4,     # switch to bucketed path when E > this
#     ):
#         super().__init__()
#         assert 1 <= top_k <= n_experts
#         assert decompose in ["none", "ma", "gaussian"]
#         assert noise_mode in ["fixed", "learned"], f"noise_mode must be one of fixed|learned, got {noise_mode}"

#         self.seq_len = seq_len
#         self.patch_len, self.stride = patch_len, stride
#         self.n_experts, self.top_k = n_experts, top_k
#         self.gate_temp, self.gate_noise_std = gate_temp, gate_noise_std
#         self.noise_mode = noise_mode
#         self.d_model = d_model
#         self.use_decompose = decompose != "none"
#         self.large_E_threshold = large_E_threshold

#         if self.use_decompose:
#             self.decompose = Decompose(kernel_size=decomp_kernel_size, kernel=decompose)

#         self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

#         # Router (per-sample on full sequences)
#         self.mu_net = nn.Sequential(
#             nn.Linear(seq_len, gate_hidden),
#             nn.SiLU(),
#             nn.Dropout(dropout),
#             nn.Linear(gate_hidden, gate_hidden),
#         )
#         self.sigma_net = nn.Sequential(
#             nn.Linear(seq_len, gate_hidden),
#             nn.SiLU(),
#             nn.Dropout(dropout),
#             nn.Linear(gate_hidden, gate_hidden),
#         )
#         self.logit_proj = nn.Linear(gate_hidden, n_experts, bias=True)

#         # Experts (E, D, P)
#         scale = 1.0 / (patch_len ** 0.5)
#         if self.use_decompose:
#             self.W_trend = nn.Parameter(torch.randn(n_experts, d_model, patch_len) * scale)
#             self.W_resid = nn.Parameter(torch.randn(n_experts, d_model, patch_len) * scale)
#         else:
#             self.W = nn.Parameter(torch.randn(n_experts, d_model, patch_len) * scale)

#         self.position_embedding = PositionalEmbedding(d_model)
#         self.dropout = nn.Dropout(dropout)

#     # ---------- Routing (per-sample) ---------- #

#     def _compute_router(self, chan_features: torch.Tensor):
#         mu = self.mu_net(chan_features)
#         sigma = self.sigma_net(chan_features)

#         # Learnable noise (train-only)
#         if self.noise_mode == "learned" and self.training:
#             eps = torch.randn_like(mu)
#             z = mu + F.softplus(sigma) * eps
#         else:
#             z = mu

#         logits = self.logit_proj(z)

#         # Fixed additive noise (train-only)
#         if self.noise_mode == "fixed" and self.gate_noise_std > 0 and self.training:
#             logits = logits + self.gate_noise_std * torch.randn_like(logits)
#         topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
#         gates = F.softmax(topk_vals / max(self.gate_temp, 1e-6), dim=-1)
#         return topk_idx, gates, topk_vals

#     # ---------- Expert mixing (small-E fast path: gather, no Python loop) ---------- #

#     def _expert_mix_smallE(self, X: torch.Tensor, topk_idx: torch.Tensor, gates: torch.Tensor, W: torch.Tensor):
#         # Y_all: (T,E,D) = X (T,P) × W^T (E,P,D)
#         Y_all = torch.einsum('tp,edp->ted', X, W)
#         # Gather selected experts in one shot: (T,k,D)
#         T, k = topk_idx.shape
#         D = Y_all.size(-1)
#         idx = topk_idx.unsqueeze(-1).expand(T, k, D)
#         Y_sel = torch.gather(Y_all, 1, idx)
#         y = (Y_sel * gates.unsqueeze(-1)).sum(dim=1)  # (T,D)
#         return y

#     # ---------- Expert mixing (large-E bucketed sparse GEMMs) ---------- #

#     def _expert_mix_bucketed(self, X: torch.Tensor, topk_idx: torch.Tensor, gates: torch.Tensor, W: torch.Tensor):
#         T, k = topk_idx.shape
#         device = X.device
#         routes = topk_idx.reshape(-1)                 # (T*k,)
#         weights = gates.reshape(-1)                   # (T*k,)
#         tok_ids = torch.arange(T, device=device).repeat_interleave(k)

#         # sort by expert id → contiguous segments per expert
#         perm = torch.argsort(routes)
#         routes_s = routes[perm]
#         weights_s = weights[perm]
#         tok_s = tok_ids[perm]
#         X_s = X.index_select(0, tok_s)               # (T*k, P)

#         uniq, counts = torch.unique_consecutive(routes_s, return_counts=True)
#         y = X.new_zeros(T, W.size(1))
#         start = 0
#         for e, cnt in zip(uniq.tolist(), counts.tolist()):
#             seg = slice(start, start + cnt)
#             Xe = X_s[seg]                            # (Te, P)
#             Ye = F.linear(Xe, W[e])                  # (Te, D)
#             ge = weights_s[seg].unsqueeze(1)         # (Te, 1)
#             y.index_add_(0, tok_s[seg], ge * Ye)     # accumulate back to tokens
#             start += cnt
#         return y

#     # ---------- Lighter routing regularization (no full (T,E) scatter) ---------- #

#     def _routing_regularization(self, topk_idx: torch.Tensor, gates: torch.Tensor):
#         E = self.n_experts
#         T = topk_idx.size(0)
#         eps = 1e-8

#         # Fraction of assignments per expert (sums to 1)
#         counts = torch.bincount(topk_idx.reshape(-1), minlength=E).float()
#         frac_tokens = counts / (T * self.top_k + eps)

#         # Average gate mass per expert (sums to 1)
#         prob_mass = torch.zeros(E, device=gates.device, dtype=gates.dtype)
#         prob_mass.index_add_(0, topk_idx.reshape(-1), gates.reshape(-1))
#         prob_mass = prob_mass / (T + eps)

#         # Centered Switch-style load balance: 1 - (E * sum p_e * f_e)
#         lb_score = E * torch.sum(prob_mass * frac_tokens)
#         load_balance = (1.0 - lb_score).clamp_min(0.0)  # minimize this term

#         # Optional stabilizers
#         importance = F.mse_loss(prob_mass, prob_mass.new_full((E,), 1.0 / E))
#         token_entropy = -(gates.clamp_min(eps) * gates.clamp_min(eps).log()).sum(dim=-1).mean()
#         entropy = -token_entropy  # minimize to encourage higher entropy

#         return {
#             "load_balance": load_balance,
#             "importance": importance,
#             "entropy": entropy,
#         }

#     # ---------- Forward ---------- #

#     def forward(self, x: torch.Tensor):
#         """
#         x: (B, V, L=seq_len)
#         returns y: (B, V, Lp, D), aux: dict
#         """
#         B, V, L = x.shape
#         assert L == self.seq_len, f"Expected seq_len={self.seq_len}, got {L}"

#         if self.use_decompose:
#             resid, trend = self.decompose(x)
#             router_src = resid
#             embed_src = resid
#         else:
#             resid, trend = x, None
#             router_src = x
#             embed_src = x

#         # Per-sample router on full sequences: pool over channels
#         sample_feat = router_src.mean(dim=1)  # (B, L)
#         topk_idx_b, gates_b, _ = self._compute_router(sample_feat)

#         # Extract patches for expert application
#         pad = self.padding_patch_layer(embed_src)
#         patches = pad.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B,V,Lp,P)
#         Lp, P = patches.size(2), patches.size(3)

#         if self.use_decompose:
#             t_pad = self.padding_patch_layer(trend)
#             patches_trend = t_pad.unfold(dimension=-1, size=self.patch_len, step=self.stride)

#         # Broadcast per-sample routes to all channels and all patches
#         k = topk_idx_b.size(-1)
#         topk_idx = topk_idx_b.view(B, 1, 1, k).expand(B, V, Lp, k).reshape(B * V * Lp, k)
#         gates    = gates_b.view(B, 1, 1, k).expand(B, V, Lp, k).reshape(B * V * Lp, k)

#         # Expert mixture
#         T_tokens = B * V * Lp
#         use_bucketed = self.n_experts > self.large_E_threshold

#         if self.use_decompose:
#             Pt = patches_trend.contiguous().view(T_tokens, P)
#             Pr = patches.contiguous().view(T_tokens, P)
#             mix_fn = self._expert_mix_bucketed if use_bucketed else self._expert_mix_smallE
#             y_t = mix_fn(Pt, topk_idx, gates, self.W_trend)
#             y_r = mix_fn(Pr, topk_idx, gates, self.W_resid)
#             y_flat = y_t + y_r
#         else:
#             Pf = patches.contiguous().view(T_tokens, P)
#             mix_fn = self._expert_mix_bucketed if use_bucketed else self._expert_mix_smallE
#             y_flat = mix_fn(Pf, topk_idx, gates, self.W)

#         # Positional embedding (patch axis) + dropout
#         y = y_flat.view(B, V, Lp, self.d_model)
#         y = y + self.position_embedding(y)
#         y = self.dropout(y)

#         aux = self._routing_regularization(topk_idx_b, gates_b)
#         return y, aux