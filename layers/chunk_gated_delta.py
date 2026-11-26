"""
Chunkwise gated delta-rule scan (WY representation), returning full states.

Mirrors flash-linear-attention's `naive_chunk_gated_delta_rule`, but materializes
the recurrent state at every timestep so Chameleon's optional spatial mixer can
still consume S.

Equivalence with Chameleon's sequential scan (g = log α):
    S_t = α_t (I - β_t k_t k_t^T) S_{t-1} + β_t k_t v_t^T
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange

# Cap for auto chunk sizing (matches common FLA defaults).
DEFAULT_MAX_CHUNK_SIZE = 64


def resolve_gdn_chunk_size(
    num_patches: int,
    requested: int = 0,
    max_chunk: int = DEFAULT_MAX_CHUNK_SIZE,
) -> int:
    """
    Choose a WY chunk length for a given patch/token count L.

    Rules:
      - requested <= 0: auto. Use L when L <= max_chunk (no padding);
        otherwise use max_chunk.
      - requested > 0: honor the request but never exceed L, so short
        sequences are not padded up to 64 unnecessarily.
    """
    L = max(1, int(num_patches))
    max_chunk = max(1, int(max_chunk))
    if int(requested) <= 0:
        return L if L <= max_chunk else max_chunk
    return max(1, min(int(requested), L))


def chunk_gated_delta_states(
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 0,
    initial_state: torch.Tensor | None = None,
    max_chunk: int = DEFAULT_MAX_CHUNK_SIZE,
) -> torch.Tensor:
    """
    Args:
        k:     [B, L, H, K]
        v:     [B, L, H, V]
        alpha: [B, L, H] or [B, L, H, 1]
        beta:  [B, L, H] or [B, L, H, 1]
        chunk_size: WY chunk length; <=0 selects automatically from L
        initial_state: optional [B, H, K, V]
        max_chunk: upper bound used by auto sizing

    Returns:
        S: [B, L, H, K, V]
    """
    if alpha.ndim == 4:
        alpha = alpha.squeeze(-1)
    if beta.ndim == 4:
        beta = beta.squeeze(-1)

    B, L, H, K = k.shape
    chunk_size = resolve_gdn_chunk_size(L, requested=chunk_size, max_chunk=max_chunk)
    Vdim = v.shape[-1]
    out_dtype = k.dtype

    # FP32 for stable tril / cumsum / inverse (same as FLA naive reference).
    k32 = k.float().transpose(1, 2).contiguous()       # [B, H, L, K]
    v32 = v.float().transpose(1, 2).contiguous()       # [B, H, L, V]
    beta32 = beta.float().transpose(1, 2).contiguous()  # [B, H, L]
    alpha32 = alpha.float().clamp(min=1e-6, max=1.0).transpose(1, 2).contiguous()
    g = torch.log(alpha32)  # [B, H, L]

    pad_len = (chunk_size - (L % chunk_size)) % chunk_size
    if pad_len > 0:
        k32 = F.pad(k32, (0, 0, 0, pad_len))
        v32 = F.pad(v32, (0, 0, 0, pad_len))
        beta32 = F.pad(beta32, (0, pad_len))
        g = F.pad(g, (0, pad_len))

    T = k32.shape[-2]
    assert T % chunk_size == 0

    v32 = v32 * beta32[..., None]
    k_beta = k32 * beta32[..., None]

    mask_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=k.device),
        diagonal=0,
    )

    k32 = rearrange(k32, "b h (n c) d -> b h n c d", c=chunk_size)
    k_beta = rearrange(k_beta, "b h (n c) d -> b h n c d", c=chunk_size)
    v32 = rearrange(v32, "b h (n c) d -> b h n c d", c=chunk_size)
    g = rearrange(g, "b h (n c) -> b h n c", c=chunk_size)

    decay = g.cumsum(-1)  # [B, H, N, C]
    decay_exp = decay.exp()[..., None]
    L_mask = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().float().tril()

    # WY inverse (FLA naive reference), cloned to keep autograd safe.
    attn = -((k_beta @ k32.transpose(-1, -2)) * L_mask).masked_fill(mask_diag, 0)
    for i in range(1, chunk_size):
        left = attn[..., i, :i].clone()
        prev = attn[..., :i, :i].clone()
        upd = (left[..., None] * prev).sum(-2)
        attn = attn.clone()
        attn[..., i, :i] = left + upd
    attn = attn + torch.eye(chunk_size, dtype=torch.float32, device=k.device)

    v_wy = attn @ v32
    k_cumdecay = attn @ (k_beta * decay_exp)

    S0 = k32.new_zeros(B, H, K, Vdim)
    if initial_state is not None:
        S0 = initial_state.float()

    state_chunks = []
    n_chunks = T // chunk_size

    for i in range(n_chunks):
        k_i = k32[:, :, i]              # [B, H, C, K]
        decay_i = decay[:, :, i]        # [B, H, C]
        v_new = v_wy[:, :, i] - k_cumdecay[:, :, i] @ S0  # [B, H, C, V]

        # After WY, state is gated linear attention on (k, v_new):
        #   S_j = e^{d_j} * (S0 + sum_{t<=j} e^{-d_t} k_t ⊗ v_new_t)
        inv_decay = (-decay_i).exp()  # [B, H, C]
        k_scaled = k_i * inv_decay[..., None]
        # Outer products over the chunk, then causal cumsum over time.
        outs = torch.einsum("bhck,bhcv->bhckv", k_scaled, v_new)  # [B,H,C,K,V]
        G = outs.cumsum(dim=2)
        decay_exp_i = decay_i.exp()[..., None, None]  # [B,H,C,1,1]
        S_chunk = decay_exp_i * (S0.unsqueeze(2) + G)  # [B,H,C,K,V]
        state_chunks.append(S_chunk)
        S0 = S_chunk[:, :, -1]

    states = torch.cat(state_chunks, dim=2)[:, :, :L]  # [B, H, L, K, V]
    return states.transpose(1, 2).to(dtype=out_dtype)
