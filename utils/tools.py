"""
Utility tools for training and acceleration.

Sections:
- PScan: Blelloch-style prefix scan for H_t = A_t * H_{t-1} + X_t
- PScan_K: V-mixing scan with affine form H_t = K_t @ (A_t * H_{t-1}) + X_t
- RAdamW: Rectified Adam with decoupled weight decay (AdamW-style)
- EarlyStopping: validation-loss monitor that saves the best checkpoint
- Decompose: decompose a series into (residual, trend) via smoothing over time
- EMAStats: EMA-based mean and std for each variable in a sequence
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer
from math import ceil, log2, sqrt
from typing import Optional, Tuple


class PScan(nn.Module):
    """
    Parallel scan (Blelloch) for the recurrence:
        H_t = A_t * H_{t-1} + X_t
    reference: https://github.com/zclzcl0223/CMamba/blob/main/layers/Pscan.py
    Shapes:
      A, X : (B, L, D_1, D_2, M)
      H_init (optional): (B, D_1, D_2, M)
      return: (B, L, D_1, D_2, M)
    """

    @staticmethod
    def _npo2(length: int) -> int:
        """Next power of two >= length."""
        return 1 << int(ceil(log2(length)))

    @staticmethod
    def _pad_lenpow2(X: torch.Tensor) -> torch.Tensor:
        """Pad time dim=1 to next power of two (pads with zeros) and make contiguous."""
        len_npo2 = PScan._npo2(X.size(1))
        pad_tuple = (0, len_npo2 - X.size(1))
        return F.pad(X.transpose(1, -1), pad_tuple, "constant", 0).transpose(1, -1).contiguous()

    @staticmethod
    def _pscan(A: torch.Tensor, X: torch.Tensor) -> None:
        """In-place forward Blelloch scan."""
        B, L, D_1, D_2, _ = A.size()
        num_steps = int(log2(L))

        # Up sweep
        Aa = A
        Xa = X
        for _ in range(num_steps - 2):
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D_1, D_2, -1)
            Xa = Xa.view(B, T // 2, 2, D_1, D_2, -1)

            Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
            Aa[:, :, 1].mul_(Aa[:, :, 0])

            Aa = Aa[:, :, 1]
            Xa = Xa[:, :, 1]

        # Unfold last 2 steps
        if Xa.size(1) == 4:
            Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 0]))
            Aa[:, 1].mul_(Aa[:, 0])

            Xa[:, 3].add_(Aa[:, 3].mul(Xa[:, 2] + Aa[:, 2].mul(Xa[:, 1])))
        elif Xa.size(1) == 2:
            Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 0]))
            return
        else:
            return

        # Down sweep (unfold first 2 steps)
        Aa = A[:, 2 ** (num_steps - 2) - 1:L:2 ** (num_steps - 2)]
        Xa = X[:, 2 ** (num_steps - 2) - 1:L:2 ** (num_steps - 2)]
        Xa[:, 2].add_(Aa[:, 2].mul(Xa[:, 1]))
        Aa[:, 2].mul_(Aa[:, 1])

        for k in range(num_steps - 3, -1, -1):
            Aa = A[:, 2 ** k - 1:L:2 ** k]
            Xa = X[:, 2 ** k - 1:L:2 ** k]

            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D_1, D_2, -1)
            Xa = Xa.view(B, T // 2, 2, D_1, D_2, -1)

            Xa[:, 1:, 0].add_(Aa[:, 1:, 0].mul(Xa[:, :-1, 1]))
            Aa[:, 1:, 0].mul_(Aa[:, :-1, 1])

    @staticmethod
    def _pscan_rev(A: torch.Tensor, X: torch.Tensor) -> None:
        """In-place reverse Blelloch scan."""
        B, L, D_1, D_2, _ = A.size()
        num_steps = int(log2(L))

        # Up sweep
        Aa = A
        Xa = X
        for _ in range(num_steps - 2):
            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D_1, D_2, -1)
            Xa = Xa.view(B, T // 2, 2, D_1, D_2, -1)

            Xa[:, :, 0].add_(Aa[:, :, 0].mul(Xa[:, :, 1]))
            Aa[:, :, 0].mul_(Aa[:, :, 1])

            Aa = Aa[:, :, 0]
            Xa = Xa[:, :, 0]

        # Unfold last 2 steps
        if Xa.size(1) == 4:
            Xa[:, 2].add_(Aa[:, 2].mul(Xa[:, 3]))
            Aa[:, 2].mul_(Aa[:, 3])

            Xa[:, 0].add_(Aa[:, 0].mul(Xa[:, 1].add(Aa[:, 1].mul(Xa[:, 2]))))
        elif Xa.size(1) == 2:
            Xa[:, 0].add_(Aa[:, 0].mul(Xa[:, 1]))
            return
        else:
            return

        # Down sweep (unfold first 2 steps)
        Aa = A[:, 0:L:2 ** (num_steps - 2)]
        Xa = X[:, 0:L:2 ** (num_steps - 2)]
        Xa[:, 1].add_(Aa[:, 1].mul(Xa[:, 2]))
        Aa[:, 1].mul_(Aa[:, 2])

        for k in range(num_steps - 3, -1, -1):
            Aa = A[:, 0:L:2 ** k]
            Xa = X[:, 0:L:2 ** k]

            T = Xa.size(1)
            Aa = Aa.view(B, T // 2, 2, D_1, D_2, -1)
            Xa = Xa.view(B, T // 2, 2, D_1, D_2, -1)

            Xa[:, :-1, 1].add_(Aa[:, :-1, 1].mul(Xa[:, 1:, 0]))
            Aa[:, :-1, 1].mul_(Aa[:, 1:, 0])

    # ---------- autograd.Function ----------
    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A_in: torch.Tensor, X_in: torch.Tensor, H_init: torch.Tensor = None):
            L = X_in.size(1)
            if L == PScan._npo2(L):
                A = A_in.clone()
                X = X_in.clone()
            else:
                A = PScan._pad_lenpow2(A_in)
                X = PScan._pad_lenpow2(X_in)

            if H_init is not None:
                X[:, 0].add_(H_init)

            PScan._pscan(A, X)
            ctx.save_for_backward(A_in, X)
            return X[:, :L]

        @staticmethod
        def backward(ctx, grad_output_in: torch.Tensor):
            A_in, X = ctx.saved_tensors
            L = grad_output_in.size(1)

            if L == PScan._npo2(L):
                grad_output = grad_output_in.clone()
            else:
                grad_output = PScan._pad_lenpow2(grad_output_in)
                A_in = PScan._pad_lenpow2(A_in)

            # Shift A by one (pad on the right) for reverse scan; ensure contiguous
            A = F.pad(A_in[:, 1:].transpose(1, -1), (0, 1)).transpose(1, -1).contiguous()

            PScan._pscan_rev(A, grad_output)

            Q = torch.zeros_like(X)
            Q[:, 1:].add_(X[:, :-1] * grad_output[:, 1:])

            # Provide gradient for H_init (it was added into X[:,0] in forward)
            dH_init = grad_output[:, :L][:, 0] if ctx.needs_input_grad[2] else None

            return Q[:, :L], grad_output[:, :L], dH_init

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor = None) -> torch.Tensor:
        return PScan._Function.apply(A, X, H_init)


class PScan_K(nn.Module):
    """
    Parallel scan with V-mixing K for:
        H_t = K_t @ ((A_t * H_{t-1}).view(B,L,V,FS)).view(B,L,V,D,S) + X_t
    where FS = D * S.

    A, X : (B, L, V, D, S)
    K    : (B, L, V, V)
    H_init (optional): (B, V, D, S)
    return: (B, L, V, D, S)
    """

    @staticmethod
    def _npo2(L: int) -> int:
        return 1 << int(ceil(log2(max(L, 1))))

    @staticmethod
    def _pad_lenpow2(X: torch.Tensor):
        """Pad time dim=1 to next power of two; return (padded, original_L)."""
        L = X.size(1)
        L2 = PScan_K._npo2(L)
        if L2 == L:
            return X, L
        pad = (0, L2 - L)
        Xp = F.pad(X.transpose(1, -1), pad, value=0).transpose(1, -1).contiguous()
        return Xp, L

    @staticmethod
    def _pscan_affine(M: torch.Tensor, Xv: torch.Tensor) -> torch.Tensor:
        """
        Forward Blelloch scan for H_t = M_t @ H_{t-1} + X_t
        M:  (Bf, L2, V, V)
        Xv: (Bf, L2, V)
        -> H: (Bf, L2, V)
        """
        # --- sanity checks
        assert M.dim() == 4 and Xv.dim() == 3, f"M {M.shape} Xv {Xv.shape}"
        Bf, L2, V, V2 = M.shape
        assert V == V2, f"M last dims must be (V,V), got {V},{V2}"
        assert Xv.shape == (Bf, L2, V), f"Xv {Xv.shape} vs ({Bf},{L2},{V})"
        assert (L2 & (L2 - 1)) == 0 and L2 > 0, f"L2 must be power of two, got {L2}"

        num_steps = int(log2(L2))
        # Work buffers used during the up-sweep (compressed over time)
        M_comp, X_comp = M, Xv

        # ---- Up-sweep ----
        for _ in range(max(num_steps - 2, 0)):
            T = X_comp.size(1)
            M_comp = M_comp.reshape(Bf, T // 2, 2, V, V)
            X_comp = X_comp.reshape(Bf, T // 2, 2, V)

            right_X = X_comp[:, :, 1] + torch.matmul(M_comp[:, :, 1], X_comp[:, :, 0].unsqueeze(-1)).squeeze(-1)
            right_M = torch.matmul(M_comp[:, :, 1], M_comp[:, :, 0])

            X_comp, M_comp = right_X, right_M  # (Bf, T//2, V) / (Bf, T//2, V, V)

        # ---- Base cases (L2 == 2 or 4) ----
        if X_comp.size(1) == 4:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            M1 = torch.matmul(M_comp[:, 1], M_comp[:, 0])
            X3 = X_comp[:, 3] + torch.matmul(
                M_comp[:, 3],
                (X_comp[:, 2] + torch.matmul(M_comp[:, 2], X1.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)
            ).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1, X_comp[:, 2], X3], dim=1)
            M_comp = torch.stack([M_comp[:, 0], M1, M_comp[:, 2], M_comp[:, 3]], dim=1)
        elif X_comp.size(1) == 2:
            X1 = X_comp[:, 1] + torch.matmul(M_comp[:, 1], X_comp[:, 0].unsqueeze(-1)).squeeze(-1)
            X_comp = torch.stack([X_comp[:, 0], X1], dim=1)

        # ---- Down-sweep ----
        if num_steps >= 2:
            # Re-expand compressed length-4 aggregates back to full length
            stride = 1 << (num_steps - 2)  # e.g., L2=32 -> stride=8 -> slots 7,15,23,31
            Xa_full = torch.zeros_like(Xv)                  # (Bf, L2, V)
            Xa_full[:, stride - 1:L2:stride] = X_comp       # place aggregates
            X_full = Xa_full                                 # (Bf, L2, V)

            # First 4-block update (views on full-length M/X)
            Ma2 = M[:, stride - 1:L2:stride]                # (Bf, 4, V, V)
            Xa2 = X_full[:, stride - 1:L2:stride]           # (Bf, 4, V)
            N = Xa2.size(1)
            if N != 4:
                raise RuntimeError(
                    f"Down-sweep expects N==4 (got {N}). "
                    f"M.shape={M.shape}, X_full.shape={X_full.shape}, stride={stride}, L2={L2}"
                )

            Xa2_idx2 = Xa2[:, 2] + torch.matmul(Ma2[:, 2], Xa2[:, 1].unsqueeze(-1)).squeeze(-1)
            Ma2_idx2 = torch.matmul(Ma2[:, 2], Ma2[:, 1])
            Xa2[:, 2] = Xa2_idx2
            Ma2[:, 2] = Ma2_idx2
        else:
            # No down-sweep; X_full is just Xv (L2==1) or the 2/4-handled result
            X_full = X_comp if X_comp.size(1) == L2 else Xv

        # Continue generic down-sweep using FULL-LENGTH buffers (M and X_full)
        for k in range(num_steps - 3, -1, -1):
            stride = 1 << k
            Ma_k = M[:, stride - 1:L2:stride]               # (Bf, T, V, V)
            Xa_k = X_full[:, stride - 1:L2:stride]          # (Bf, T, V)

            T = Xa_k.size(1)
            Ma_k = Ma_k.reshape(Bf, T // 2, 2, V, V)
            Xa_k = Xa_k.reshape(Bf, T // 2, 2, V)

            left_updates = torch.matmul(Ma_k[:, 1:, 0], Xa_k[:, :-1, 1].unsqueeze(-1)).squeeze(-1)
            Xa_k = Xa_k.clone(); Ma_k = Ma_k.clone()
            Xa_k[:, 1:, 0] = Xa_k[:, 1:, 0] + left_updates
            Ma_k[:, 1:, 0] = torch.matmul(Ma_k[:, 1:, 0], Ma_k[:, :-1, 1])

            # Write back into the FULL-LENGTH buffers
            X_full[:, stride - 1:L2:stride] = Xa_k.reshape(Bf, T, V)
            M[:, stride - 1:L2:stride]      = Ma_k.reshape(Bf, T, V, V)

        return X_full  # (Bf, L2, V)

    @staticmethod
    def _pscan_affine_reverse(M: torch.Tensor, G0: torch.Tensor) -> torch.Tensor:
        """
        Reverse (suffix) Blelloch scan:
          S_t = M_{t+1}^T @ S_{t+1} + G0_{t+1}, with S_{L-1} = 0

        M:  (Bf, L2, V, V)
        G0: (Bf, L2, V)
        -> S: (Bf, L2, V)
        """
        # --- sanity checks mirroring forward
        assert M.dim() == 4 and G0.dim() == 3, f"M {M.shape} G0 {G0.shape}"
        Bf, L2, V, V2 = M.shape
        assert V == V2, f"M last dims must be (V,V), got {V},{V2}"
        assert G0.shape == (Bf, L2, V), f"G0 {G0.shape} vs ({Bf},{L2},{V})"
        assert (L2 & (L2 - 1)) == 0 and L2 > 0, f"L2 must be power of two, got {L2}"

        R = torch.zeros_like(M)
        R[:, :-1] = M[:, 1:].transpose(-1, -2)  # R_t = M_{t+1}^T
        Y = torch.zeros_like(G0)
        Y[:, :-1] = G0[:, 1:]

        R_rev = torch.flip(R, dims=[1])
        Y_rev = torch.flip(Y, dims=[1])

        S_rev = PScan_K._pscan_affine(R_rev, Y_rev)  # reuse forward scan
        S = torch.flip(S_rev, dims=[1])
        return S

    class _Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, A, X, K, H_init=None, feature_chunk: int = None):
            """
            A: (B, L, V, D, S)
            X: (B, L, V, D, S)
            K: (B, L, V, V)
            H_init (optional): (B, V, D, S)  -> injected via M_0 @ H_init into X[:,0]
            feature_chunk (optional): int, chunk FS to reduce memory
            return: (B, L, V, D, S)
            """
            if feature_chunk is not None:
                assert feature_chunk > 0, "feature_chunk must be positive"

            B, L, V, D, Sdim = A.shape
            assert X.shape == (B, L, V, D, Sdim), f"A/X shape mismatch: A{A.shape} X{X.shape}"
            FS = D * Sdim

            # Pad to power-of-two along time
            A2, L_orig = PScan_K._pad_lenpow2(A)
            X2, _       = PScan_K._pad_lenpow2(X)
            K2, _       = PScan_K._pad_lenpow2(K)
            L2 = X2.size(1)

            # Flatten (D,S)->FS
            a_flat = A2.reshape(B, L2, V, FS)            # (B,L2,V,FS)
            x_flat = X2.reshape(B, L2, V, FS)            # (B,L2,V,FS)

            # Build M = K @ diag(a) by column scaling
            K_col = K2.unsqueeze(2)                      # (B,L2,1,V,V)

            if feature_chunk is None or feature_chunk >= FS:
                a_cols = a_flat.transpose(2, 3).unsqueeze(-2)                        # (B,L2,FS,1,V)
                M = (K_col * a_cols).contiguous().reshape(B * FS, L2, V, V)          # (Bf,L2,V,V)
                X_bf = x_flat.transpose(2, 3).contiguous().reshape(B * FS, L2, V)    # (Bf,L2,V)

                # Inject H_init correctly: X_0 += M_0 @ H_init
                if H_init is not None:
                    H0_bf = H_init.reshape(B, V, FS).transpose(1, 2).contiguous().reshape(B * FS, V)  # (Bf,V)
                    X_bf[:, 0] = X_bf[:, 0] + torch.matmul(M[:, 0], H0_bf.unsqueeze(-1)).squeeze(-1)

                H_bf = PScan_K._pscan_affine(M, X_bf)                                # (Bf,L2,V)
            else:
                # chunked build+scan
                H_chunks = []
                for c0 in range(0, FS, feature_chunk):
                    c1 = min(FS, c0 + feature_chunk)
                    a_cols_c = a_flat[..., c0:c1].transpose(2, 3).unsqueeze(-2)      # (B,L2,cFS,1,V)
                    M_c = (K_col * a_cols_c).contiguous().reshape(B * (c1 - c0), L2, V, V)
                    X_c = x_flat[..., c0:c1].transpose(2, 3).contiguous().reshape(B * (c1 - c0), L2, V)

                    if H_init is not None:
                        H0_c = H_init.reshape(B, V, FS)[:, :, c0:c1]                 # (B,V,cFS)
                        H0_c = H0_c.transpose(1, 2).contiguous().reshape(B * (c1 - c0), V)
                        X_c[:, 0] = X_c[:, 0] + torch.matmul(M_c[:, 0], H0_c.unsqueeze(-1)).squeeze(-1)

                    H_c = PScan_K._pscan_affine(M_c, X_c)                            # (B*cFS,L2,V)
                    H_chunks.append(H_c.reshape(B, (c1 - c0), L2, V))
                H_bf = torch.cat(H_chunks, dim=1).reshape(B * FS, L2, V)

            # Save for backward
            ctx.save_for_backward(A2, X2, K2, H_bf)
            ctx.meta = (B, L_orig, L2, V, D, Sdim, FS, feature_chunk)

            # Restore and trim
            H_flat = H_bf.reshape(B, FS, L2, V).transpose(1, 2)  # (B,L2,V,FS)
            H = H_flat.contiguous().reshape(B, L2, V, D, Sdim)
            return H[:, :L_orig]

        @staticmethod
        def backward(ctx, grad_out):
            A2, X2, K2, H_bf = ctx.saved_tensors
            B, L_orig, L2, V, D, Sdim, FS, feature_chunk = ctx.meta

            # Pad grad_out to L2 if needed
            if grad_out.size(1) != L2:
                go = F.pad(grad_out.transpose(1, -1), (0, L2 - grad_out.size(1)), value=0).transpose(1, -1).contiguous()
            else:
                go = grad_out

            # Flatten (D,S)->FS and fold features into batch
            grad0_bf = go.reshape(B, L2, V, FS).transpose(2, 3).contiguous().reshape(B * FS, L2, V)  # (Bf,L2,V)

            # Rebuild M for backward (same as forward), with optional chunking
            a_flat = A2.reshape(B, L2, V, FS)
            K_col  = K2.unsqueeze(2)  # (B,L2,1,V,V)

            dK = torch.zeros(B, L2, V, V, dtype=K2.dtype, device=K2.device)
            dA_flat_total = torch.zeros(B, L2, V, FS, dtype=A2.dtype, device=A2.device)
            dX_bf_total = torch.zeros_like(grad0_bf)
            need_Hinit = ctx.needs_input_grad[3]

            if feature_chunk is None or feature_chunk >= FS:
                a_cols = a_flat.transpose(2, 3).unsqueeze(-2)               # (B,L2,FS,1,V)
                M_bf  = (K_col * a_cols).contiguous().reshape(B * FS, L2, V, V)

                # Reverse parallel scan to accumulate future contributions
                S_bf = PScan_K._pscan_affine_reverse(M_bf, grad0_bf)        # (Bf,L2,V)
                g_bf = grad0_bf + S_bf                                      # final per-time grads
                dX_bf_total = g_bf

                # h_{t-1} (prepend zeros)
                h_prev = torch.cat([torch.zeros_like(H_bf[:, :1]), H_bf[:, :-1]], dim=1)  # (Bf,L2,V)

                # dM_t = g_t ⊗ h_prev_t^T
                dM_bf = g_bf.unsqueeze(-1) * h_prev.unsqueeze(-2)           # (Bf,L2,V,V)

                dM_b  = dM_bf.reshape(B, FS, L2, V, V)
                a_b   = a_flat.transpose(2, 3).contiguous().reshape(B, FS, L2, V)    # (B,FS,L2,V)
                K_b   = K2.unsqueeze(2).expand(B, L2, FS, V, V).transpose(1, 2)      # (B,FS,L2,V,V)

                dK_b  = dM_b * a_b.unsqueeze(-2)                                      # (B,FS,L2,V,V)
                da_b  = (dM_b * K_b).sum(dim=-2)                                      # (B,FS,L2,V)

                dK = dK_b.sum(dim=1)                                                  # (B,L2,V,V)
                dA_flat_total = da_b.permute(0, 2, 3, 1).contiguous()                 # (B,L2,V,FS)

                # dH_init = M_0^T @ g_0
                if need_Hinit:
                    g0 = g_bf[:, 0]                                                   # (Bf, V)
                    M0 = M_bf[:, 0]                                                   # (Bf, V, V)
                    dH0_bf = torch.matmul(M0.transpose(-1, -2), g0.unsqueeze(-1)).squeeze(-1)
                    dH_init = dH0_bf.reshape(B, FS, V).transpose(1, 2).contiguous().reshape(B, V, D, Sdim)
                else:
                    dH_init = None
            else:
                # chunked backward
                H_view = H_bf.reshape(B, FS, L2, V)
                dX_view = dX_bf_total.reshape(B, FS, L2, V)
                if need_Hinit:
                    dH0_accum = torch.zeros(B, FS, V, dtype=A2.dtype, device=A2.device)

                for c0 in range(0, FS, feature_chunk):
                    c1 = min(FS, c0 + feature_chunk)
                    cFS = c1 - c0

                    # Build M for this chunk
                    a_cols_c = a_flat[..., c0:c1].transpose(2, 3).unsqueeze(-2)      # (B,L2,cFS,1,V)
                    M_c = (K_col * a_cols_c).contiguous().reshape(B * cFS, L2, V, V)

                    # Grad slice for this chunk
                    grad0_c = grad0_bf.reshape(B, FS, L2, V)[:, c0:c1].reshape(B * cFS, L2, V)

                    # Reverse scan and final g
                    S_c = PScan_K._pscan_affine_reverse(M_c, grad0_c)                # (B*cFS,L2,V)
                    g_c = grad0_c + S_c

                    # Write dX for this chunk
                    dX_view[:, c0:c1] = g_c.reshape(B, cFS, L2, V)

                    # h_prev for the same chunk
                    H_chunk = H_view[:, c0:c1].reshape(B * cFS, L2, V)
                    h_prev_c = torch.cat([torch.zeros_like(H_chunk[:, :1]), H_chunk[:, :-1]], dim=1)

                    # dM_t = g_t ⊗ h_prev_t^T
                    dM_c = g_c.unsqueeze(-1) * h_prev_c.unsqueeze(-2)                # (B*cFS,L2,V,V)

                    dM_c_b = dM_c.reshape(B, cFS, L2, V, V)
                    a_b_c  = a_flat[..., c0:c1].transpose(2, 3).contiguous().reshape(B, cFS, L2, V)
                    K_b_c  = K2.unsqueeze(2).expand(B, L2, cFS, V, V).transpose(1, 2)

                    dK += (dM_c_b * a_b_c.unsqueeze(-2)).sum(dim=1)                  # sum over cFS
                    da_c = (dM_c_b * K_b_c).sum(dim=-2)                               # (B,cFS,L2,V)

                    # Write dA chunk back as (B, L2, V, cFS)
                    dA_flat_total[..., c0:c1] = da_c.permute(0, 2, 3, 1).contiguous()

                    # accumulate dH_init for this chunk
                    if need_Hinit:
                        g0_c = g_c[:, 0]                                             # (B*cFS,V)
                        M0_c = M_c[:, 0]                                             # (B*cFS,V,V)
                        dH0_c = torch.matmul(M0_c.transpose(-1, -2), g0_c.unsqueeze(-1)).squeeze(-1)
                        dH0_accum[:, c0:c1] = dH0_c.reshape(B, cFS, V)

                dX_bf_total = dX_view.reshape(B * FS, L2, V)
                if need_Hinit:
                    dH_init = dH0_accum.transpose(1, 2).contiguous().reshape(B, V, D, Sdim)
                else:
                    dH_init = None

            # Map dX back to (B,L2,V,D,S)
            dX = dX_bf_total.reshape(B, FS, L2, V).transpose(1, 2).contiguous().reshape(B, L2, V, D, Sdim)

            # Trim to original L
            dA = dA_flat_total[:, :L_orig].reshape(B, L_orig, V, D, Sdim)
            dX = dX[:, :L_orig]
            dK = dK[:, :L_orig]

            return dA, dX, dK, dH_init, None  # last None for feature_chunk (non-tensor arg)

    def forward(self, A, X, K, H_init=None, feature_chunk: int = None):
        """
        feature_chunk: optional int, process FS=D*S features in chunks to reduce memory.
        """
        return PScan_K._Function.apply(A, X, K, H_init, feature_chunk)


class RAdamW(Optimizer):
    """Implements RAdamW: Rectified Adam with decoupled weight decay.
    
    - RAdam: stabilizes variance in the early phase (no need for warmup).
    - AdamW: decouples weight decay from the gradient update.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(RAdamW, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("RAdamW does not support sparse gradients")

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1
                step = state['step']

                # Decoupled weight decay (AdamW style)
                if group['weight_decay'] != 0:
                    p.data.add_(p.data, alpha=-group['weight_decay'] * group['lr'])

                # Update biased first moment estimate
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Update biased second moment estimate
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias corrections
                beta2_t = beta2 ** step
                N_sma_max = 2 / (1 - beta2) - 1
                N_sma = N_sma_max - 2 * step * beta2_t / (1 - beta2_t)

                if N_sma >= 5:  # use rectified update
                    step_size = (
                        group['lr'] * sqrt(
                            (1 - beta2_t) * (N_sma - 4) / (N_sma_max - 4) *
                            (N_sma - 2) / N_sma * N_sma_max / (N_sma_max - 2)
                        ) / (1 - beta1 ** step)
                    )
                    denom = exp_avg_sq.sqrt().add_(group['eps'])
                    p.data.addcdiv_(exp_avg, denom, value=-step_size)
                else:  # like SGD with momentum
                    step_size = group['lr'] / (1 - beta1 ** step)
                    p.data.add_(exp_avg, alpha=-step_size)

        return loss


class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class Decompose(nn.Module):
    """
    Decompose a series into (residual, trend) via smoothing over time.
    Supports a moving-average (boxcar) kernel and a Gaussian kernel.
    Preserves length L for both odd and even kernel sizes.

    Shapes:
      input x: (B, T, V)
      returns: residual, trend each (B, T, V)
    """

    def __init__(self, kernel_size: int, kernel: str = "ma", sigma: Optional[float] = None):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.kernel_size = int(kernel_size)
        self.kernel = kernel.lower()
        self.sigma = sigma

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected x of shape (B, T, V), got {tuple(x.shape)}")

        K = self.kernel_size

        # Fast path: K=1 → trend = x, residual = 0
        if K == 1:
            trend = x
            residual = x - trend
            return residual, trend

        B, _, V = x.shape

        # Asymmetric replicate-padding to keep output length = T for any K
        # For odd K: p_left = p_right; for even K: p_right = p_left + 1
        p_left = (K - 1) // 2
        p_right = K - 1 - p_left

        if self.kernel == "ma":
            # Replicate-pad on both ends along the time axis (dimension=1)
            left = x[:, :1, :].expand(B, p_left, V)
            right = x[:, -1:, :].expand(B, p_right, V)
            x_pad = torch.cat([left, x, right], dim=1)                 # (B, T + K - 1, V)

            # Average pool over time with stride=1 (operate as (B, V, ·) for pooling)
            trend = F.avg_pool1d(
                x_pad.transpose(1, 2),  # (B, V, T + K - 1)
                kernel_size=K,
                stride=1,               # preserve length
            ).transpose(1, 2)           # (B, T, V)

        elif self.kernel == "gaussian":
            # Build symmetric Gaussian FIR of length K (linear-phase)
            center = (K - 1) / 2.0
            i = torch.arange(K, device=x.device, dtype=x.dtype)
            sigma = self.sigma if self.sigma is not None else (0.25 * (K - 1) if K > 1 else 1.0)
            g = torch.exp(-0.5 * ((i - center) / float(sigma)) ** 2)   # (K,)
            g = g / g.sum().clamp_min(1e-12)                           # normalize

            # Depthwise 1D conv across time: (B, V, T) * (V,1,K)
            x_ch = x.transpose(1, 2)                                     # (B, V, L)
            x_pad = F.pad(x_ch, (p_left, p_right), mode="replicate")     # (B, V, T + K - 1)
            weight = g.view(1, 1, K).repeat(V, 1, 1)                     # (V, 1, K), same kernel for all V
            trend = F.conv1d(x_pad, weight=weight, bias=None,
                             stride=1, padding=0, dilation=1, groups=V)  # (B, V, T)
            trend = trend.transpose(1, 2)                                # (B, T, V)

        else:
            raise ValueError(f"Unknown kernel '{self.kernel}'. Use 'ma' or 'gaussian'.")

        residual = x - trend
        return residual, trend


class EMAStats(nn.Module):
    """
    Compute EMA-based mean and std for each variable in a sequence.

    Args
    ----
    period : int
        Dominant period (used as half-life for EMA).
    eps : float
        Small constant to avoid division by zero.

    Shapes
    ------
    input x : (B, L, V)
    returns : (mu, std) each (B, 1, V)
    """

    def __init__(self, period: int, eps: float = 1e-6):
        super().__init__()
        if period <= 0:
            raise ValueError("period must be >= 1")
        # Convert period to EMA decay: half-life = period → beta = exp(-ln(2)/period)
        beta = float(torch.exp(-torch.log(torch.tensor(2.0)) / period))
        self.register_buffer("beta", torch.tensor(beta, dtype=torch.float32))
        self.eps = eps
        self._cached_len = None
        self.register_buffer("w", torch.empty(0))  # weights (L,)

    def _ensure_weights(self, L: int, device, dtype):
        if self._cached_len == L and self.w.device == device and self.w.dtype == dtype:
            return
        idx = torch.arange(L, device=device, dtype=dtype)
        w = (1 - self.beta) * (self.beta ** (L - 1 - idx))  # causal exponential
        w = w / w.sum()
        self.w = w
        self._cached_len = L

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected x of shape (B, L, V), got {tuple(x.shape)}")

        B, L, V = x.shape
        self._ensure_weights(L, x.device, x.dtype)

        X = x.transpose(1, 2).contiguous().view(B * V, L)      # (B*V, L)
        mu = X @ self.w                                        # (B*V,)
        x2 = (X ** 2) @ self.w                                 # (B*V,)
        var = (x2 - mu ** 2).clamp_min(self.eps)

        mu  = mu.view(B, V).unsqueeze(1)                       # (B,1,V)
        std = var.sqrt().view(B, V).unsqueeze(1)               # (B,1,V)
        return mu, std