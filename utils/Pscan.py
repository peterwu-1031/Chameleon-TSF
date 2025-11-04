"""
Utility tools for training and acceleration.

Sections:
- Pscan_ewmul: Blelloch-style prefix scan for H_t = A_t * H_{t-1} + X_t
- Pscan_matewmul: Cross-series mixing K over V: H_t = K_t @ (A_t * H_{t-1}) + X_t
- Pscan_matmul: Per-series SxS mixer (no cross-series K): H_t = A_t @ H_{t-1} + X_t
- Pscan_matmatmul: With cross-series K and per-series A: H_t = K_t @ (A_t @ H_{t-1}) + X_t
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import ceil, log2


# ========= shared time-dimension helpers =========

def _npo2(L: int) -> int:
    """Next power of two ≥ L (minimum 1)."""
    return 1 << int(ceil(log2(max(L, 1))))

def _pad_lenpow2(X: torch.Tensor, time_dim: int = 1, pad_value: float = 0.0):
    """
    Pad `time_dim` to next power of two.
    Returns: (padded_tensor, original_L)
    """
    L = X.size(time_dim)
    L2 = _npo2(L)
    if L2 == L:
        return X.contiguous(), L
    X_tlast = X.transpose(time_dim, -1).contiguous()
    X_pad = F.pad(X_tlast, (0, L2 - L), value=pad_value).transpose(time_dim, -1).contiguous()
    return X_pad, L


# ======================================================================
# Pscan_ewmul
# ======================================================================

class Pscan_ewmul(nn.Module):
    """
    Parallel scan (Blelloch) for:
        H_t = A_t * H_{t-1} + X_t

    Shapes:
      A, X   : (B, L, D1, D2, M)
      H_init : (B, D1, D2, M)  (optional)
      return : (B, L, D1, D2, M)
    """

    @staticmethod
    def _pscan(A: torch.Tensor, X: torch.Tensor) -> None:
        """In-place forward Blelloch scan for elementwise recurrence."""
        B, L, D1, D2, _ = A.size()
        num = int(log2(L))
        Aa, Xa = A, X

        # Up-sweep
        for _ in range(max(num - 2, 0)):
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D1, D2, -1)
            Xa = Xa.view(B, T // 2, 2, D1, D2, -1)
            Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
            Aa[:, :, 1].mul_(Aa[:, :, 0])
            Aa, Xa = Aa[:, :, 1], Xa[:, :, 1]

        # Base cases (L==2 or 4)
        if Xa.size(1) == 4:
            Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 0]))
            Aa[:, 1].mul_(Aa[:, 0])
            Xa[:, 3].add_(Aa[:, 3].mul(Xa[:, 2] + Aa[:, 2].mul(Xa[:, 1])))
        elif Xa.size(1) == 2:
            Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 0]))
            return
        else:
            return

        # Down-sweep seed
        Aa = A[:, 2 ** (num - 2) - 1:L:2 ** (num - 2)]
        Xa = X[:, 2 ** (num - 2) - 1:L:2 ** (num - 2)]
        Xa[:, 2].add_(Aa[:, 2].mul(Xa[:, 1]))
        Aa[:, 2].mul_(Aa[:, 1])

        # Generic down-sweep
        for k in range(num - 3, -1, -1):
            Aa = A[:, 2 ** k - 1:L:2 ** k]
            Xa = X[:, 2 ** k - 1:L:2 ** k]
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D1, D2, -1)
            Xa = Xa.view(B, T // 2, 2, D1, D2, -1)
            Xa[:, 1:, 0].add_(Aa[:, 1:, 0].mul(Xa[:, :-1, 1]))
            Aa[:, 1:, 0].mul_(Aa[:, :-1, 1])

    @staticmethod
    def _pscan_rev(A: torch.Tensor, X: torch.Tensor) -> None:
        """In-place reverse Blelloch scan for suffix accumulation."""
        B, L, D1, D2, _ = A.size()
        num = int(log2(L))
        Aa, Xa = A, X

        # Up-sweep
        for _ in range(max(num - 2, 0)):
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D1, D2, -1)
            Xa = Xa.view(B, T // 2, 2, D1, D2, -1)
            Xa[:, :, 0].add_(Aa[:, :, 0].mul(Xa[:, :, 1]))
            Aa[:, :, 0].mul_(Aa[:, :, 1])
            Aa, Xa = Aa[:, :, 0], Xa[:, :, 0]

        # Base cases
        if Xa.size(1) == 4:
            Xa[:, 2].add_(Aa[:, 2].mul(Xa[:, 3]))
            Aa[:, 2].mul_(Aa[:, 3])
            Xa[:, 0].add_(Aa[:, 0].mul(Xa[:, 1] + Aa[:, 1].mul(Xa[:, 2])))
        elif Xa.size(1) == 2:
            Xa[:, 0].add_(Aa[:, 0].mul(Xa[:, 1]))
            return
        else:
            return

        # Down-sweep seed
        Aa = A[:, 0:L:2 ** (num - 2)]
        Xa = X[:, 0:L:2 ** (num - 2)]
        Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 2]))
        Aa[:, 1].mul_(Aa[:, 2])

        # Generic down-sweep
        for k in range(num - 3, -1, -1):
            Aa = A[:, 0:L:2 ** k]
            Xa = X[:, 0:L:2 ** k]
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D1, D2, -1)
            Xa = Xa.view(B, T // 2, 2, D1, D2, -1)
            Xa[:, :-1, 1].add_(Aa[:, :-1, 1].mul(Xa[:, 1:, 0]))
            Aa[:, :-1, 1].mul_(Aa[:, 1:, 0])

    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A_in: torch.Tensor, X_in: torch.Tensor, H_init: torch.Tensor | None = None):
            A, _ = _pad_lenpow2(A_in, time_dim=1)
            X, L = _pad_lenpow2(X_in, time_dim=1)

            has_H0 = (H_init is not None)
            if has_H0:
                X[:, 0].add_(A[:, 0] * H_init)

            Pscan_ewmul._pscan(A, X)

            ctx.save_for_backward(A_in, X)
            ctx.has_H0 = has_H0
            ctx.H0 = H_init.detach() if has_H0 else None
            return X[:, :L]

        @staticmethod
        def backward(ctx, grad_out_in: torch.Tensor):
            A_in, H = ctx.saved_tensors

            g, L = _pad_lenpow2(grad_out_in, time_dim=1)
            A_pad, _ = _pad_lenpow2(A_in, time_dim=1)

            A_shift = F.pad(A_pad[:, 1:].transpose(1, -1), (0, 1)).transpose(1, -1).contiguous()
            Pscan_ewmul._pscan_rev(A_shift, g)

            Q = torch.zeros_like(H)
            Q[:, 1:] = H[:, :-1] * g[:, 1:]

            if ctx.H0 is not None and ctx.needs_input_grad[0]:
                Q[:, 0] = ctx.H0 * g[:, 0]

            dH_init = (A_pad[:, 0] * g[:, 0]) if ctx.needs_input_grad[2] else None
            return Q[:, :L], g[:, :L], dH_init

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor | None = None) -> torch.Tensor:
        return Pscan_ewmul._Function.apply(A, X, H_init)


# ======================================================================
# Pscan_matewmul
# ======================================================================

class Pscan_matewmul(nn.Module):
    """
    Parallel scan with cross-series mixing:
        Let FS = D*S (feature axis). For each feature f, recurrence over V:
            h_t[f] = K_t @ ( a_t[f] ⊙ h_{t-1}[f] ) + x_t[f]
        where a_t[f] ∈ R^V are the per-series scalars from A.

    A, X   : (B, L, V, D, S)
    K      : (B, L, V, V)
    H_init : (B, V, D, S)  (optional)
    feature_chunk : (optional) int
    return : (B, L, V, D, S)
    """

    @staticmethod
    def _pscan_affine(M: torch.Tensor, Xv: torch.Tensor) -> torch.Tensor:
        """
        Forward Blelloch scan for H_t = M_t @ H_{t-1} + X_t
        M:  (Bf, L2, V, V)
        Xv: (Bf, L2, V)
        ->  (Bf, L2, V)
        """
        assert M.dim() == 4 and Xv.dim() == 3
        Bf, L2, V, V2 = M.shape
        assert V == V2 and Xv.shape == (Bf, L2, V)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        M = M.clone()
        num = int(log2(L2))
        M_comp, X_comp = M, Xv

        # Up-sweep
        for _ in range(max(num - 2, 0)):
            T = X_comp.size(1)
            M_comp = M_comp.reshape(Bf, T // 2, 2, V, V)
            X_comp = X_comp.reshape(Bf, T // 2, 2, V)
            right_X = X_comp[:, :, 1] + torch.matmul(M_comp[:, :, 1], X_comp[:, :, 0].unsqueeze(-1)).squeeze(-1)
            right_M = torch.matmul(M_comp[:, :, 1], M_comp[:, :, 0])
            X_comp, M_comp = right_X, right_M

        # Base cases (2/4)
        if X_comp.size(1) == 4:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            M1 = torch.matmul(M_comp[:, 1], M_comp[:, 0])
            X3_mid = X_comp[:, 2] + torch.matmul(M_comp[:, 2], X1.unsqueeze(-1)).squeeze(-1)
            X3 = X_comp[:, 3] + torch.matmul(M_comp[:, 3], X3_mid.unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1, X_comp[:, 2], X3], dim=1)
            M_comp = torch.stack([M_comp[:, 0], M1, M_comp[:, 2], M_comp[:, 3]], dim=1)
        elif X_comp.size(1) == 2:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1], dim=1)

        # Always have a well-defined X_full from here on
        X_full = X_comp if X_comp.size(1) == Xv.size(1) else Xv.clone()

        # Down-sweep seed
        if num >= 2:
            stride = 1 << (num - 2)
            X_full.zero_()
            X_full[:, stride - 1:L2:stride] = X_comp
            Ma2 = M[:, stride - 1:L2:stride]
            Xa2 = X_full[:, stride - 1:L2:stride]
            if Xa2.size(1) != 4:
                raise RuntimeError("Down-sweep expects first expanded blocks to have size 4.")
            Xa2[:, 2] = Xa2[:, 2] + torch.matmul(Ma2[:, 2], Xa2[:, 1].unsqueeze(-1)).squeeze(-1)
            Ma2[:, 2] = torch.matmul(Ma2[:, 2], Ma2[:, 1])

        # Generic down-sweep
        for k in range(num - 3, -1, -1):
            stride = 1 << k
            Ma_k = M[:, stride - 1:L2:stride]
            Xa_k = X_full[:, stride - 1:L2:stride]
            T = Xa_k.size(1)
            Ma_k = Ma_k.reshape(Bf, T // 2, 2, V, V)
            Xa_k = Xa_k.reshape(Bf, T // 2, 2, V)
            left_updates = torch.matmul(Ma_k[:, 1:, 0], Xa_k[:, :-1, 1].unsqueeze(-1)).squeeze(-1)
            Xa_k = Xa_k.clone(); Ma_k = Ma_k.clone()
            Xa_k[:, 1:, 0] = Xa_k[:, 1:, 0] + left_updates
            Ma_k[:, 1:, 0] = torch.matmul(Ma_k[:, 1:, 0], Ma_k[:, :-1, 1])
            X_full[:, stride - 1:L2:stride] = Xa_k.reshape(Bf, T, V)
            M[:, stride - 1:L2:stride]      = Ma_k.reshape(Bf, T, V, V)

        return X_full

    @staticmethod
    def _pscan_affine_reverse(M: torch.Tensor, G0: torch.Tensor) -> torch.Tensor:
        """Reverse (suffix) Blelloch scan."""
        assert M.dim() == 4 and G0.dim() == 3
        Bf, L2, V, V2 = M.shape
        assert V == V2 and G0.shape == (Bf, L2, V)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        R = torch.zeros_like(M);  R[:, :-1] = M[:, 1:].transpose(-1, -2)  # R_t = M_{t+1}^T
        Y = torch.zeros_like(G0); Y[:, :-1] = G0[:, 1:]

        S_rev = Pscan_matewmul._pscan_affine(torch.flip(R, dims=[1]), torch.flip(Y, dims=[1]))
        return torch.flip(S_rev, dims=[1])

    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A, X, K, H_init=None, feature_chunk: int | None = None):
            B, L, V, D, Sdim = A.shape
            assert X.shape == (B, L, V, D, Sdim)
            FS = D * Sdim

            # Pad to power-of-two in time
            A2, L_orig = _pad_lenpow2(A, time_dim=1)
            X2, _      = _pad_lenpow2(X, time_dim=1)
            K2, _      = _pad_lenpow2(K, time_dim=1)
            L2 = X2.size(1)

            a_flat = A2.reshape(B, L2, V, FS)  # (B,L2,V,FS)
            x_flat = X2.reshape(B, L2, V, FS)  # (B,L2,V,FS)
            K_col  = K2.unsqueeze(2)           # (B,L2,1,V,V)

            if feature_chunk is None or feature_chunk >= FS:
                a_cols = a_flat.transpose(2, 3).unsqueeze(-2)                       # (B,L2,FS,1,V)
                M      = (K_col * a_cols).reshape(B * FS, L2, V, V)                 # (Bf,L2,V,V)
                X_bf   = x_flat.transpose(2, 3).reshape(B * FS, L2, V)              # (Bf,L2,V)

                if H_init is not None:
                    H0_bf = H_init.reshape(B, V, FS).transpose(1, 2).reshape(B * FS, V)
                    X_bf[:, 0] = X_bf[:, 0] + torch.matmul(M[:, 0], H0_bf.unsqueeze(-1)).squeeze(-1)

                H_bf = Pscan_matewmul._pscan_affine(M, X_bf)                         # (Bf,L2,V)
            else:
                H_chunks = []
                for c0 in range(0, FS, feature_chunk):
                    c1 = min(FS, c0 + feature_chunk)
                    a_cols_c = a_flat[..., c0:c1].transpose(2, 3).unsqueeze(-2)     # (B,L2,cFS,1,V)
                    M_c = (K_col * a_cols_c).reshape(B * (c1 - c0), L2, V, V)
                    X_c = x_flat[..., c0:c1].transpose(2, 3).reshape(B * (c1 - c0), L2, V)
                    if H_init is not None:
                        H0_c = H_init.reshape(B, V, FS)[:, :, c0:c1]                # (B,V, cFS)
                        H0_c = H0_c.transpose(1, 2).reshape(B * (c1 - c0), V)
                        X_c[:, 0] = X_c[:, 0] + torch.matmul(M_c[:, 0], H0_c.unsqueeze(-1)).squeeze(-1)
                    H_c = Pscan_matewmul._pscan_affine(M_c, X_c)
                    H_chunks.append(H_c.reshape(B, (c1 - c0), L2, V))
                H_bf = torch.cat(H_chunks, dim=1).reshape(B, FS, L2, V).transpose(1, 2).reshape(B * FS, L2, V)

            # Save only what we need
            ctx.save_for_backward(A2, K2, H_bf)
            ctx.meta = (B, L_orig, L2, V, D, Sdim, FS, feature_chunk)

            # Restore shape and trim
            H_flat = H_bf.reshape(B, L2, V, FS)
            H = H_flat.reshape(B, L2, V, D, Sdim)
            return H[:, :L_orig]

        @staticmethod
        def backward(ctx, grad_out):
            A2, K2, H_bf = ctx.saved_tensors
            B, L_orig, L2, V, D, Sdim, FS, feature_chunk = ctx.meta

            # Pad grads if needed
            if grad_out.size(1) != L2:
                go, _ = _pad_lenpow2(grad_out, time_dim=1)
            else:
                go = grad_out

            grad0_bf = go.reshape(B, L2, V, D * Sdim).transpose(2, 3).reshape(B * (D * Sdim), L2, V)  # (Bf,L2,V)

            a_flat = A2.reshape(B, L2, V, FS)
            K_col  = K2.unsqueeze(2)

            dK = torch.zeros(B, L2, V, V, dtype=K2.dtype, device=K2.device)
            dA_flat = torch.zeros(B, L2, V, FS, dtype=A2.dtype, device=A2.device)
            dX_bf = torch.zeros_like(grad0_bf)
            need_H0 = ctx.needs_input_grad[3]

            if feature_chunk is None or feature_chunk >= FS:
                a_cols = a_flat.transpose(2, 3).unsqueeze(-2)                        # (B,L2,FS,1,V)
                M_bf  = (K_col * a_cols).reshape(B * FS, L2, V, V)

                Suf = Pscan_matewmul._pscan_affine_reverse(M_bf, grad0_bf)
                g_bf = grad0_bf + Suf
                dX_bf = g_bf

                h_prev = torch.cat([torch.zeros_like(H_bf[:, :1]), H_bf[:, :-1]], dim=1)
                dM_bf = g_bf.unsqueeze(-1) * h_prev.unsqueeze(-2)                    # (Bf,L2,V,V)

                dM_b  = dM_bf.reshape(B, FS, L2, V, V)
                a_b   = a_flat.transpose(2, 3).reshape(B, FS, L2, V)                 # (B,FS,L2,V)
                K_b   = K2.unsqueeze(2).expand(B, L2, FS, V, V).transpose(1, 2)      # (B,FS,L2,V,V)

                dK += (dM_b * a_b.unsqueeze(-2)).sum(dim=1)                           # sum over FS
                da  = (dM_b * K_b).sum(dim=-2)                                        # (B,FS,L2,V)
                dA_flat = da.permute(0, 2, 3, 1).contiguous()                         # (B,L2,V,FS)

                if need_H0:
                    g0 = g_bf[:, 0]; M0 = M_bf[:, 0]
                    dH0_bf = torch.matmul(M0.transpose(-1, -2), g0.unsqueeze(-1)).squeeze(-1)
                    dH_init = dH0_bf.reshape(B, FS, V).transpose(1, 2).reshape(B, V, D, Sdim)
                else:
                    dH_init = None
            else:
                H_view = H_bf.reshape(B, FS, L2, V)
                dX_view = dX_bf.reshape(B, FS, L2, V)
                if need_H0:
                    dH0_accum = torch.zeros(B, FS, V, dtype=A2.dtype, device=A2.device)

                for c0 in range(0, FS, feature_chunk):
                    c1 = min(FS, c0 + feature_chunk); cFS = c1 - c0
                    a_cols_c = a_flat[..., c0:c1].transpose(2, 3).unsqueeze(-2)      # (B,L2,cFS,1,V)
                    M_c = (K_col * a_cols_c).reshape(B * cFS, L2, V, V)

                    g0_c = grad0_bf.reshape(B, FS, L2, V)[:, c0:c1].reshape(B * cFS, L2, V)
                    S_c = Pscan_matewmul._pscan_affine_reverse(M_c, g0_c)
                    g_c = g0_c + S_c

                    dX_view[:, c0:c1] = g_c.reshape(B, cFS, L2, V)

                    H_chunk = H_view[:, c0:c1].reshape(B * cFS, L2, V)
                    h_prev_c = torch.cat([torch.zeros_like(H_chunk[:, :1]), H_chunk[:, :-1]], dim=1)
                    dM_c = g_c.unsqueeze(-1) * h_prev_c.unsqueeze(-2)                # (B*cFS,L2,V,V)

                    dM_c_b = dM_c.reshape(B, cFS, L2, V, V)
                    a_b_c  = a_flat[..., c0:c1].transpose(2, 3).reshape(B, cFS, L2, V)
                    K_b_c  = K2.unsqueeze(2).expand(B, L2, cFS, V, V).transpose(1, 2)

                    dK += (dM_c_b * a_b_c.unsqueeze(-2)).sum(dim=1)
                    dA_flat[..., c0:c1] = (dM_c_b * K_b_c).sum(dim=-2).permute(0, 2, 3, 1).contiguous()

                    if need_H0:
                        g0f = g_c[:, 0]; M0f = M_c[:, 0]
                        dH0_c = torch.matmul(M0f.transpose(-1, -2), g0f.unsqueeze(-1)).squeeze(-1)
                        dH0_accum[:, c0:c1] = dH0_c.reshape(B, cFS, V)

                dX_bf = dX_view.reshape(B * FS, L2, V)
                dH_init = dH0_accum.transpose(1, 2).reshape(B, V, D, Sdim) if need_H0 else None

            dX = dX_bf.reshape(B, FS, L2, V).transpose(1, 2).reshape(B, L2, V, D, Sdim)
            return dA_flat[:, :L_orig].reshape(B, L_orig, V, D, Sdim), dX[:, :L_orig], dK[:, :L_orig], dH_init, None

    def forward(self, A, X, K, H_init=None, feature_chunk: int | None = None):
        return Pscan_matewmul._Function.apply(A, X, K, H_init, feature_chunk)


# ======================================================================
# Pscan_matmul
# ======================================================================

class Pscan_matmul(nn.Module):
    """
    Parallel time scan (Blelloch) WITHOUT cross-series mixing:

        h_t = A_t @ h_{t-1} + X_t

    Shapes:
      A      : (B, L, V, S, S)      # per-series SxS mixer (no coupling across V)
      X      : (B, L, V, S, D)
      H_init : (B, V, S, D) optional
      return : (B, L, V, S, D)
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _pscan_affine(M: torch.Tensor, Xv: torch.Tensor) -> torch.Tensor:
        assert M.dim() == 4 and Xv.dim() == 3
        Bf, L2, N, N2 = M.shape
        assert N == N2 and Xv.shape == (Bf, L2, N)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        M = M.clone()
        num_steps = int(log2(L2))
        M_comp, X_comp = M, Xv

        # Up-sweep
        for _ in range(max(num_steps - 2, 0)):
            T = X_comp.size(1)
            M_comp = M_comp.reshape(Bf, T // 2, 2, N, N)
            X_comp = X_comp.reshape(Bf, T // 2, 2, N)
            right_X = X_comp[:, :, 1] + torch.matmul(M_comp[:, :, 1], X_comp[:, :, 0].unsqueeze(-1)).squeeze(-1)
            right_M = torch.matmul(M_comp[:, :, 1], M_comp[:, :, 0])
            X_comp, M_comp = right_X, right_M

        # Base cases
        if X_comp.size(1) == 4:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            M1 = torch.matmul(M_comp[:, 1], M_comp[:, 0])
            X3_mid = X_comp[:, 2] + torch.matmul(M_comp[:, 2], X1.unsqueeze(-1)).squeeze(-1)
            X3 = X_comp[:, 3] + torch.matmul(M_comp[:, 3], X3_mid.unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1, X_comp[:, 2], X3], dim=1)
            M_comp = torch.stack([M_comp[:, 0], M1, M_comp[:, 2], M_comp[:, 3]], dim=1)
        elif X_comp.size(1) == 2:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1], dim=1)

        # Always have a well-defined X_full from here on
        X_full = X_comp if X_comp.size(1) == Xv.size(1) else Xv.clone()

        # Down-sweep seed
        if num_steps >= 2:
            stride = 1 << (num_steps - 2)
            X_full.zero_()  # we’ll fill in the expanded blocks
            X_full[:, stride - 1:Xv.size(1):stride] = X_comp
            Ma2 = M[:, stride - 1:Xv.size(1):stride]
            Xa2 = X_full[:, stride - 1:Xv.size(1):stride]
            if Xa2.size(1) != 4:
                raise RuntimeError("Down-sweep expects size-4 aggregates in the first expanded blocks.")
            Xa2[:, 2] = Xa2[:, 2] + torch.matmul(Ma2[:, 2], Xa2[:, 1].unsqueeze(-1)).squeeze(-1)
            Ma2[:, 2] = torch.matmul(Ma2[:, 2], Ma2[:, 1])
        else:
            X_full = X_comp if X_comp.size(1) == Xv.size(1) else Xv

        # Generic down-sweep
        for k in range(num_steps - 3, -1, -1):
            stride = 1 << k
            Ma_k = M[:, stride - 1:Xv.size(1):stride]      # (Bf, T, N, N)
            Xa_k = X_full[:, stride - 1:Xv.size(1):stride]  # (Bf, T, N)

            T = Xa_k.size(1)
            Ma_k = Ma_k.reshape(Bf, T // 2, 2, N, N)
            Xa_k = Xa_k.reshape(Bf, T // 2, 2, N)

            left_updates = torch.matmul(Ma_k[:, 1:, 0], Xa_k[:, :-1, 1].unsqueeze(-1)).squeeze(-1)
            Xa_k = Xa_k.clone(); Ma_k = Ma_k.clone()
            Xa_k[:, 1:, 0] = Xa_k[:, 1:, 0] + left_updates
            Ma_k[:, 1:, 0] = torch.matmul(Ma_k[:, 1:, 0], Ma_k[:, :-1, 1])

            X_full[:, stride - 1:Xv.size(1):stride] = Xa_k.reshape(Bf, T, N)
            M[:, stride - 1:Xv.size(1):stride]      = Ma_k.reshape(Bf, T, N, N)

        return X_full

    @staticmethod
    def _pscan_affine_reverse(M: torch.Tensor, G0: torch.Tensor) -> torch.Tensor:
        """
        Reverse (suffix) Blelloch scan for adjoints:
          S_t = M_{t+1}^T @ S_{t+1} + G0_{t+1}, with S_{L-1} = 0

        M : (Bf, L2, N, N)
        G0: (Bf, L2, N)
        -> : (Bf, L2, N)
        """
        assert M.dim() == 4 and G0.dim() == 3
        Bf, L2, N, N2 = M.shape
        assert N == N2 and G0.shape == (Bf, L2, N)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        # Build a shifted-transposed transition for suffix accumulation
        R = torch.zeros_like(M)
        R[:, :-1] = M[:, 1:].transpose(-1, -2)

        Y = torch.zeros_like(G0)
        Y[:, :-1] = G0[:, 1:]

        R_rev = torch.flip(R, dims=[1])
        Y_rev = torch.flip(Y, dims=[1])
        S_rev = Pscan_matmul._pscan_affine(R_rev, Y_rev)
        return torch.flip(S_rev, dims=[1])

    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A, X, H_init=None):
            """
            A: (B, L, V, S, S)
            X: (B, L, V, S, D)
            H_init (optional): (B, V, S, D)
            return: (B, L, V, S, D)
            """
            # Shapes
            B, L, V, S, S2 = A.shape
            assert S == S2
            Bx, Lx, Vx, Sx, D = X.shape
            assert (B, L, V, S) == (Bx, Lx, Vx, Sx)

            # Pad time to power of two
            A2, L_orig = _pad_lenpow2(A, time_dim=1)
            X2, _      = _pad_lenpow2(X, time_dim=1)
            L2 = X2.size(1)

            # Fold (V, D) into batch (time scan with state size S)
            Bf = B * V * D
            M_bf = A2.unsqueeze(3).expand(B, L2, V, D, S, S).reshape(Bf, L2, S, S)
            X_bf = X2.permute(0, 2, 4, 1, 3).reshape(Bf, L2, S)

            # Inject initial state into x_0
            if H_init is not None:
                H0_bf = H_init.permute(0, 1, 3, 2).reshape(Bf, S)
                X_bf[:, 0] = X_bf[:, 0] + torch.matmul(M_bf[:, 0], H0_bf.unsqueeze(-1)).squeeze(-1)

            # Forward parallel scan over time
            H_bf = Pscan_matmul._pscan_affine(M_bf, X_bf)  # (Bf, L2, S)

            # Save for backward
            ctx.save_for_backward(A2, H_bf)
            ctx.meta = (B, L_orig, L2, V, S, D, Bf)

            # Restore shape and trim to original L
            H = H_bf.reshape(B, V, D, L2, S).permute(0, 3, 1, 4, 2).contiguous()  # (B,L2,V,S,D)
            return H[:, :L_orig]

        @staticmethod
        def backward(ctx, grad_out):
            A2, H_bf = ctx.saved_tensors
            B, L_orig, L2, V, S, D, Bf = ctx.meta

            # Pad grad_out on time if needed, then flatten
            if grad_out.size(1) != L2:
                go, _ = _pad_lenpow2(grad_out, time_dim=1)
            else:
                go = grad_out

            grad0_bf = go.permute(0, 2, 4, 1, 3).reshape(Bf, L2, S)  # (Bf, L2, S)

            # Rebuild transitions (broadcast A over D)
            M_bf = A2.unsqueeze(3).expand(B, L2, V, D, S, S).reshape(Bf, L2, S, S)

            # Reverse parallel scan: accumulate future contributions
            Suf_bf = Pscan_matmul._pscan_affine_reverse(M_bf, grad0_bf)  # (Bf, L2, S)
            g_bf = grad0_bf + Suf_bf                                   # total adjoint on h_t

            # dX_t = g_t
            dX_bf = g_bf

            # h_{t-1} with zero at t=0
            hprev_bf = torch.cat([torch.zeros_like(H_bf[:, :1]), H_bf[:, :-1]], dim=1)  # (Bf, L2, S)

            # dA_t = g_t ⊗ h_{t-1}^T
            dM_bf = g_bf.unsqueeze(-1) * hprev_bf.unsqueeze(-2)  # (Bf, L2, S, S)

            # A is shared across D -> sum grad over D
            dA = dM_bf.reshape(B, V, D, L2, S, S).sum(dim=2).permute(0, 2, 1, 3, 4).contiguous()

            # dH_init = A_0^T @ g_0 if requested
            dH_init = None
            if ctx.needs_input_grad[2]:
                g0 = g_bf[:, 0]
                A0T = M_bf[:, 0].transpose(-1, -2)
                dH0_bf = torch.matmul(A0T, g0.unsqueeze(-1)).squeeze(-1)
                dH_init = dH0_bf.reshape(B, V, D, S).permute(0, 1, 3, 2).contiguous()

            dX = dX_bf.reshape(B, V, D, L2, S).permute(0, 3, 1, 4, 2).contiguous()  # (B,L2,V,S,D)

            dA = dA[:, :L_orig]
            dX = dX[:, :L_orig]

            return dA, dX, dH_init

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor | None = None) -> torch.Tensor:
        return Pscan_matmul._Function.apply(A, X, H_init)


# ======================================================================
# Pscan_matmatmul
# ======================================================================

class Pscan_matmatmul(nn.Module):
    """
    Parallel time scan (Blelloch) for:
        h_t = (K_t ⊗ I_S) @ (A_t ⊗ I_D) @ h_{t-1} + x_t
    equivalently:
        H_t = reshape(K_t @ reshape(A_t @ H_{t-1}, [B,L,V,S*D]), [B,L,V,S,D]) + X_t

    Shapes:
      A : (B, L, V, S, S)     # per-series S×S mixer (applied before K)
      K : (B, L, V, V)        # cross-series mixer over V
      X : (B, L, V, S, D)
      H_init (optional): (B, V, S, D)
      return: (B, L, V, S, D)
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _pscan_affine(M: torch.Tensor, Xv: torch.Tensor) -> torch.Tensor:
        """
        Forward Blelloch scan for h_t = M_t @ h_{t-1} + x_t.

        M : (Bf, L2, N, N)
        Xv: (Bf, L2, N)
        -> : (Bf, L2, N)
        """
        assert M.dim() == 4 and Xv.dim() == 3
        Bf, L2, N, N2 = M.shape
        assert N == N2 and Xv.shape == (Bf, L2, N)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        M = M.clone()  # avoid side-effects
        num_steps = int(log2(L2))
        M_comp, X_comp = M, Xv

        # Up-sweep
        for _ in range(max(num_steps - 2, 0)):
            T = X_comp.size(1)
            M_comp = M_comp.reshape(Bf, T // 2, 2, N, N)
            X_comp = X_comp.reshape(Bf, T // 2, 2, N)

            right_X = X_comp[:, :, 1] + torch.matmul(M_comp[:, :, 1], X_comp[:, :, 0].unsqueeze(-1)).squeeze(-1)
            right_M = torch.matmul(M_comp[:, :, 1], M_comp[:, :, 0])

            X_comp, M_comp = right_X, right_M

        # Base cases (L2 == 2 or 4)
        if X_comp.size(1) == 4:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            M1 = torch.matmul(M_comp[:, 1], M_comp[:, 0])

            X3_mid = X_comp[:, 2] + torch.matmul(M_comp[:, 2], X1.unsqueeze(-1)).squeeze(-1)
            X3 = X_comp[:, 3] + torch.matmul(M_comp[:, 3], X3_mid.unsqueeze(-1)).squeeze(-1)

            X_comp = torch.stack([X_comp[:, 0], X1, X_comp[:, 2], X3], dim=1)
            M_comp = torch.stack([M_comp[:, 0], M1, M_comp[:, 2], M_comp[:, 3]], dim=1)
        elif X_comp.size(1) == 2:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1], dim=1)

        # Down-sweep seed
        if num_steps >= 2:
            stride = 1 << (num_steps - 2)
            X_full = torch.zeros_like(Xv)
            X_full[:, stride - 1:Xv.size(1):stride] = X_comp

            Ma2 = M[:, stride - 1:Xv.size(1):stride]
            Xa2 = X_full[:, stride - 1:Xv.size(1):stride]
            if Xa2.size(1) != 4:
                raise RuntimeError("Down-sweep expects 4-sized aggregates in the first expanded blocks.")

            Xa2[:, 2] = Xa2[:, 2] + torch.matmul(Ma2[:, 2], Xa2[:, 1].unsqueeze(-1)).squeeze(-1)
            Ma2[:, 2] = torch.matmul(Ma2[:, 2], Ma2[:, 1])
        else:
            X_full = X_comp if X_comp.size(1) == Xv.size(1) else Xv

        # Generic down-sweep
        for k in range(num_steps - 3, -1, -1):
            stride = 1 << k
            Ma_k = M[:, stride - 1:Xv.size(1):stride]      # (Bf, T, N, N)
            Xa_k = X_full[:, stride - 1:Xv.size(1):stride]  # (Bf, T, N)

            T = Xa_k.size(1)
            Ma_k = Ma_k.reshape(Bf, T // 2, 2, N, N)
            Xa_k = Xa_k.reshape(Bf, T // 2, 2, N)

            left_updates = torch.matmul(Ma_k[:, 1:, 0], Xa_k[:, :-1, 1].unsqueeze(-1)).squeeze(-1)
            Xa_k = Xa_k.clone(); Ma_k = Ma_k.clone()
            Xa_k[:, 1:, 0] = Xa_k[:, 1:, 0] + left_updates
            Ma_k[:, 1:, 0] = torch.matmul(Ma_k[:, 1:, 0], Ma_k[:, :-1, 1])

            X_full[:, stride - 1:Xv.size(1):stride] = Xa_k.reshape(Bf, T, N)
            M[:, stride - 1:Xv.size(1):stride]      = Ma_k.reshape(Bf, T, N, N)

        return X_full  # (Bf, L2, N)

    @staticmethod
    def _pscan_affine_reverse(M: torch.Tensor, G0: torch.Tensor) -> torch.Tensor:
        """
        Reverse (suffix) Blelloch scan:
          S_t = M_{t+1}^T @ S_{t+1} + G0_{t+1}, with S_{L-1} = 0
        """
        assert M.dim() == 4 and G0.dim() == 3
        Bf, L2, N, N2 = M.shape
        assert N == N2 and G0.shape == (Bf, L2, N)
        assert (L2 & (L2 - 1)) == 0 and L2 > 0

        R = torch.zeros_like(M)
        R[:, :-1] = M[:, 1:].transpose(-1, -2)
        Y = torch.zeros_like(G0)
        Y[:, :-1] = G0[:, 1:]

        R_rev = torch.flip(R, dims=[1])
        Y_rev = torch.flip(Y, dims=[1])
        S_rev = Pscan_matmatmul._pscan_affine(R_rev, Y_rev)
        return torch.flip(S_rev, dims=[1])

    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A, X, K, H_init=None):
            """
            A: (B, L, V, S, S)
            X: (B, L, V, S, D)
            K: (B, L, V, V)
            H_init (optional): (B, V, S, D)
            return: (B, L, V, S, D)
            """
            # Shapes
            B, L, V, S, S2 = A.shape
            assert S == S2, f"A must be square in last dims, got {S}x{S2}"
            Bx, Lx, Vx, Sx, D = X.shape
            Bk, Lk, Vk1, Vk2 = K.shape
            assert (B, L) == (Bx, Lx) == (Bk, Lk)
            assert V == Vx == Vk1 == Vk2 and S == Sx

            # Pad to power-of-two
            A2, L_orig = _pad_lenpow2(A, time_dim=1)
            X2, _      = _pad_lenpow2(X, time_dim=1)
            K2, _      = _pad_lenpow2(K, time_dim=1)
            L2 = X2.size(1)

            VS = V * S

            # Build full step matrices M_t (B, L2, VS, VS):
            # T[b,t,vo,vi,so,si] = K[b,t,vo,vi] * A[b,t,vi,so,si]
            T = (K2.unsqueeze(-1).unsqueeze(-1) * A2.unsqueeze(2))  # (B,L2,V,V,S,S)
            M_full = T.permute(0, 1, 2, 4, 3, 5).contiguous().view(B, L2, VS, VS)

            # Fold D into batch for scan
            X_bD = X2.permute(0, 4, 1, 2, 3).reshape(B * D, L2, VS)

            # Broadcast M over D (share across channels)
            M_bD = M_full.unsqueeze(1).expand(B, D, L2, VS, VS).reshape(B * D, L2, VS, VS)

            # Inject H_init into X[:,0]
            if H_init is not None:
                H0_bD = H_init.permute(0, 3, 1, 2).reshape(B * D, VS)  # (B*D, VS)
                X_bD[:, 0] = X_bD[:, 0] + torch.matmul(M_bD[:, 0], H0_bD.unsqueeze(-1)).squeeze(-1)

            # Forward parallel scan
            H_bD = Pscan_matmatmul._pscan_affine(M_bD, X_bD)  # (B*D, L2, VS)

            # Save for backward (drop X2; it's unused)
            ctx.save_for_backward(A2, K2, H_bD)
            ctx.meta = (B, L_orig, L2, V, S, D, VS)

            # Restore shapes
            H = H_bD.view(B, D, L2, V, S).permute(0, 2, 3, 4, 1).contiguous()  # (B,L2,V,S,D)
            return H[:, :L_orig]

        @staticmethod
        def backward(ctx, grad_out):
            A2, K2, H_bD = ctx.saved_tensors
            B, L_orig, L2, V, S, D, VS = ctx.meta

            # Pad grad_out if needed
            if grad_out.size(1) != L2:
                go, _ = _pad_lenpow2(grad_out, time_dim=1)
            else:
                go = grad_out  # (B,L2,V,S,D)

            # Flatten to scan space
            grad0_bD = go.permute(0, 4, 1, 2, 3).reshape(B * D, L2, VS)  # (B*D,L2,VS)

            # Rebuild M as in forward
            T = (K2.unsqueeze(-1).unsqueeze(-1) * A2.unsqueeze(2))  # (B,L2,V,V,S,S)
            M_full = T.permute(0, 1, 2, 4, 3, 5).contiguous().view(B, L2, VS, VS)
            M_bD = M_full.unsqueeze(1).expand(B, D, L2, VS, VS).reshape(B * D, L2, VS, VS)

            # Reverse parallel scan
            S_bD = Pscan_matmatmul._pscan_affine_reverse(M_bD, grad0_bD)  # (B*D,L2,VS)
            g_bD = grad0_bD + S_bD                                       # (B*D,L2,VS)
            dX_bD = g_bD

            # h_{t-1} (prepend zeros)
            h_prev = torch.cat([torch.zeros_like(H_bD[:, :1]), H_bD[:, :-1]], dim=1)  # (B*D,L2,VS)

            # dM_t = g_t ⊗ h_{t-1}^T
            dM_bD = g_bD.unsqueeze(-1) * h_prev.unsqueeze(-2)               # (B*D,L2,VS,VS)
            dM = dM_bD.view(B, D, L2, VS, VS).sum(dim=1)                    # (B,L2,VS,VS)

            # Unblock dM to (vo,vi,so,si)
            dM_blocks = dM.view(B, L2, V, S, V, S).permute(0, 1, 2, 4, 3, 5).contiguous()
            # dM_blocks: (B, L2, vo, vi, so, si)

            # dK[b,t,vo,vi] = sum_{so,si} dM_blocks[b,t,vo,vi,so,si] * A2[b,t,vi,so,si]
            dK = (dM_blocks * A2.unsqueeze(2)).sum(dim=(-1, -2))            # (B,L2,V,V)

            # dA[b,t,vi,so,si] = sum_{vo} K2[b,t,vo,vi] * dM_blocks[b,t,vo,vi,so,si]
            dA = (K2.unsqueeze(-1).unsqueeze(-1) * dM_blocks).sum(dim=2)    # (B,L2,V,S,S)

            # dH_init = M_0^T @ g_0  (sum over D folded earlier)
            dH_init = None
            if ctx.needs_input_grad[3]:
                g0 = g_bD[:, 0]                                              # (B*D,VS)
                M0 = M_bD[:, 0]                                              # (B*D,VS,VS)
                dH0_bD = torch.matmul(M0.transpose(-1, -2), g0.unsqueeze(-1)).squeeze(-1)  # (B*D,VS)
                dH_init = dH0_bD.view(B, D, V, S).permute(0, 2, 3, 1).contiguous()         # (B,V,S,D)

            # dX back to (B,L2,V,S,D)
            dX = dX_bD.view(B, D, L2, V, S).permute(0, 2, 3, 4, 1).contiguous()

            # Trim to original L
            dA = dA[:, :L_orig]
            dX = dX[:, :L_orig]
            dK = dK[:, :L_orig]

            return dA, dX, dK, dH_init

    def forward(self, A, X, K, H_init=None):
        return Pscan_matmatmul._Function.apply(A, X, K, H_init)