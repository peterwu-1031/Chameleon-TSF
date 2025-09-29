import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.utils import weight_norm

from utils.tools import PScan, PScan_K


# ============================== utilities ==============================

def softplus_inv(y: float, eps: float = 1e-12) -> torch.Tensor:
    """Exact inverse of softplus for positive y (for stable scale init)."""
    y = torch.as_tensor(y, dtype=torch.float32)
    return torch.log(torch.expm1(y.clamp_min(eps)))

def add_diag_jitter(M: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """
    Relative jitter on the diagonal:
      diag += max(1e-8, eps * mean|diag|)   for shapes [..., V, V]
    Scale-aware and gentle; fixes borderline PD without distorting spectra.
    """
    d = M.diagonal(offset=0, dim1=-2, dim2=-1)      # [..., V]
    ref = d.abs().mean(dim=-1, keepdim=True)        # [..., 1]
    rel = (eps * ref).clamp_min(1e-8)               # [..., 1]
    return M.diagonal_scatter(d + rel, offset=0, dim1=-2, dim2=-1)

def safe_cholesky(M: torch.Tensor, base_eps: float = 1e-4, tries: int = 3) -> torch.Tensor:
    """
    Robust Cholesky with fp32 solves + escalating relative jitter; eigen fallback if needed.
    Returns L (fp32) such that M ≈ L @ L^T.
    """
    eps = base_eps
    for _ in range(tries):
        try:
            with torch.cuda.amp.autocast(enabled=False):
                return torch.linalg.cholesky(add_diag_jitter(M.float(), eps))
        except RuntimeError:
            eps *= 10
    with torch.cuda.amp.autocast(enabled=False):
        w, Q = torch.linalg.eigh(M.float())
        w = torch.clamp(w, min=1e-6)
        M_pd = (Q * w) @ Q.transpose(-1, -2)
        return torch.linalg.cholesky(add_diag_jitter(M_pd, eps))

def chol_inv_psd(M: torch.Tensor) -> torch.Tensor:
    """
    Compute inv(M) for batched SPD M using fp32 Cholesky solves; cast result back to M.dtype.
    Safe for mixed precision.
    """
    L = safe_cholesky(M)  # fp32
    I = torch.eye(M.size(-1), dtype=L.dtype, device=M.device).expand_as(M)
    invM32 = torch.cholesky_solve(I, L)  # fp32
    return invM32.to(M.dtype)

def chol_solve_psd(M: torch.Tensor, RHS: torch.Tensor) -> torch.Tensor:
    """
    Solve M * X = RHS for SPD M using fp32 Cholesky solves; cast X back to RHS.dtype.
    Use when you need Y^{-1} @ A without forming Y^{-1}.
    """
    L = safe_cholesky(M)  # fp32
    X32 = torch.cholesky_solve(RHS.to(L.dtype), L)
    return X32.to(RHS.dtype)


# ============================== kernel ==============================

class CorrRQKernel(nn.Module):
    r"""
    Corr ⊕ (Corr ⊙ RQ) kernel per time step with stability guards.

    Constructs a correlation-like matrix:
        R: [B, L, V, V], symmetric, unit-diagonal, strictly diagonally dominant.

    Pipeline
      1) Embed (weight norm) → across-V mean remove → RMS standardize → per-var L2 normalize
      2) Corr = cosine Gram(E)
      3) Metric features: EL = concat([E * S, E @ B]) with low-rank factors B (rank=4)
      4) RQ weight W_ij = (1 + 0.5 * ||u_i - u_j||^2)^(-alpha)
      5) Blend: R_base = (1 - λ) * Corr + λ * (Corr ⊙ W)
      6) Finish: unit-diag → soft sparsify → Gershgorin shrink → SPD polish
    """

    def __init__(self, d_ff: int, d_kernel: int):
        super().__init__()
        self.d_ff = d_ff
        self.d_kernel = d_kernel

        # ---- Embedding with weight norm; orthogonal init for stable signal geometry ----
        base = nn.Linear(d_ff, d_kernel, bias=False)
        nn.init.orthogonal_(base.weight)
        self.E_proj = weight_norm(base)
        self.E_proj.weight_g._no_weight_decay = True  # hint to optimizer schedulers

        # ---- Blend coefficient λ ∈ [0.2, 0.8] (sigmoid paramization) ----
        self.lambda_raw = nn.Parameter(torch.tensor(0.0))
        self.lambda_raw._no_weight_decay = True
        self.lam_min, self.lam_max = 0.2, 0.8

        # ---- Metric factors: scalar stretch S and low-rank B (rank=4) ----
        self.S_max = 1.5
        self.log_S = nn.Parameter(torch.tensor(0.0))
        self.log_S._no_weight_decay = True
        self.rank = 4
        # Small random init; column-normalized at use time
        self.B_raw = nn.Parameter(0.1 * torch.randn(d_kernel, self.rank) / (d_kernel ** 0.5))

        # ---- EMA scale for distance normalization (keeps RQ distances well-conditioned) ----
        self.register_buffer("d2_ema", torch.tensor(1.0))
        self.d2_momentum = 0.01

        # ---- RQ α (fixed here; could be made learnable if desired) ----
        self.register_buffer("alpha_fixed", torch.tensor(2.0))

        # ---- Finishing guards ----
        self.margin = 1e-3           # slack for strict diagonal dominance
        self.soft_tau = 0.02         # soft-threshold base level

        # ---- Tiling knobs ----
        self.tile_threshold = 32     # switch to tiled path if V exceeds this
        self.tile_size = 32          # tile edge length (last tiles may be smaller)

    # ----------------- helpers -----------------

    @property
    def lam(self) -> torch.Tensor:
        """Blend factor λ in [lam_min, lam_max]."""
        return self.lam_min + (self.lam_max - self.lam_min) * torch.sigmoid(self.lambda_raw)

    @property
    def S(self) -> torch.Tensor:
        """Positive scalar stretch S ∈ (0, S_max]."""
        return self.S_max * torch.sigmoid(self.log_S)

    @staticmethod
    def _col_norm(B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Column-wise L2 normalization."""
        return B / (B.norm(dim=0, keepdim=True) + eps)

    @staticmethod
    def _unit_diag(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Rescale so that diagonal entries are 1 (preserves symmetry)."""
        R = 0.5 * (R + R.transpose(-1, -2))
        d = torch.diagonal(R, dim1=-2, dim2=-1).clamp_min(eps)
        s = torch.sqrt(d).unsqueeze(-1)
        R = R / (s @ s.transpose(-1, -2) + eps)
        return 0.5 * (R + R.transpose(-1, -2))

    @staticmethod
    def _diag_scatter(M: torch.Tensor, new_diag: torch.Tensor) -> torch.Tensor:
        """Replace diagonal with new_diag (batched)."""
        d = torch.diagonal(M, dim1=-2, dim2=-1)
        return M + torch.diag_embed(new_diag - d)

    @staticmethod
    def _soft_threshold(X: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Elementwise soft threshold with broadcastable tau."""
        ax = X.abs()
        return torch.sign(X) * torch.clamp(ax - tau, min=0.0)

    # ----------------- forward -----------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, V, d_ff]
        Returns:
            R: [B, L, V, V] (SPD-like correlation with strong stability guards)
        """
        V = x.size(2)
        if V > self.tile_threshold:
            return self._forward_tiled(x, tile=self.tile_size)
        else:
            return self._forward_dense(x)

    # ---- Dense path for small V (simple and readable) ----
    def _forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        B, L, V, _ = x.shape

        # (1) Embed + per-step standardization (center across V; RMS; L2)
        E = self.E_proj(x)                                 # [B, L, V, K]
        E = E - E.mean(dim=2, keepdim=True)                # remove across-V mean
        rms = (E.pow(2).mean(dim=2, keepdim=True) + 1e-6).sqrt()
        E = E / rms
        E = F.normalize(E, p=2, dim=-1, eps=1e-6)          # per-var L2 normalize

        # (2) Cosine Gram
        Corr = (E @ E.transpose(-1, -2)).clamp(-1.0, 1.0)  # [B, L, V, V]

        # (3) Metric features (ARD-like scaling + low-rank factors)
        Bfac = self._col_norm(self.B_raw)                  # [K, r]
        EL = torch.cat([E * self.S, E @ Bfac], dim=-1)     # [B, L, V, K+r]

        # (4) Pairwise squared distances (fully vectorized)
        sq  = (EL ** 2).sum(dim=-1, keepdim=True)          # [B, L, V, 1]
        dot = EL @ EL.transpose(-1, -2)                    # [B, L, V, V]
        D2  = (sq + sq.transpose(-1, -2) - 2.0 * dot).clamp_min(0.0)

        # (5) EMA-based normalization for stable RQ scaling
        with torch.no_grad():
            m2 = (EL.pow(2).sum(-1)).mean(dim=2)           # [B, L]
            mu = EL.mean(dim=2)                            # [B, L, K+r]
            cur = (2.0 * (m2 - mu.pow(2).sum(-1))).mean().clamp_min(1e-6)
            self.d2_ema.mul_(1 - self.d2_momentum).add_(self.d2_momentum * cur)
        D2n = D2 / (self.d2_ema + 1e-6)

        # (6) RQ weights and blend with cosine Corr
        alpha = self.alpha_fixed.to(D2n.dtype)
        W = (1.0 + 0.5 * D2n).pow(-alpha)                  # [B, L, V, V]
        W = 0.5 * (W + W.transpose(-1, -2))                # square here → safe
        R_base = (1.0 - self.lam) * Corr + self.lam * (Corr * W)
        R_base = 0.5 * (R_base + R_base.transpose(-1, -2))

        return self._finish_R(R_base)

    # ---- Tiled path for large V (handles non-square edge tiles robustly) ----
    def _forward_tiled(self, x: torch.Tensor, tile: int) -> torch.Tensor:
        B, L, V, _ = x.shape

        # Shared embedding + normalization (same as dense path)
        E = self.E_proj(x)
        E = E - E.mean(dim=2, keepdim=True)
        rms = (E.pow(2).mean(dim=2, keepdim=True) + 1e-6).sqrt()
        E = E / rms
        E = F.normalize(E, p=2, dim=-1, eps=1e-6)

        Bfac = self._col_norm(self.B_raw)
        EL = torch.cat([E * self.S, E @ Bfac], dim=-1)     # [B, L, V, K+r]

        # Update EMA denominator once for the whole pass
        with torch.no_grad():
            m2 = (EL.pow(2).sum(-1)).mean(dim=2)
            mu = EL.mean(dim=2)
            cur = (2.0 * (m2 - mu.pow(2).sum(-1))).mean().clamp_min(1e-6)
            self.d2_ema.mul_(1 - self.d2_momentum).add_(self.d2_momentum * cur)
        denom = (self.d2_ema + 1e-6)

        alpha = self.alpha_fixed.to(EL.dtype)

        # Initialize with zeros (avoids uninitialized memory on sparse writes)
        R_base = x.new_zeros((B, L, V, V))

        # Blocked computation over variables (V-axis)
        for i0 in range(0, V, tile):
            i1 = min(i0 + tile, V)                         # row block range
            Ei, ELi = E[..., i0:i1, :], EL[..., i0:i1, :]
            sq_i = (ELi ** 2).sum(dim=-1, keepdim=True)    # [B, L, i, 1]

            for j0 in range(i0, V, tile):
                j1 = min(j0 + tile, V)                     # col block range
                Ej, ELj = E[..., j0:j1, :], EL[..., j0:j1, :]
                sq_j = (ELj ** 2).sum(dim=-1, keepdim=True)  # [B, L, j, 1]

                # Cosine Gram for the (i,j) block (rectangular allowed)
                Corr_block = (Ei @ Ej.transpose(-1, -2)).clamp(-1.0, 1.0)  # [B, L, i, j]

                # Pairwise distances for the block (broadcast-safe)
                dot_block  = ELi @ ELj.transpose(-1, -2)                    # [B, L, i, j]
                D2_block   = (sq_i + sq_j.transpose(-1, -2) - 2.0 * dot_block).clamp_min(0.0)
                D2n_block  = D2_block / denom

                # RQ weights for block; DO NOT symmetrize per-block (rectangular)
                W_block = (1.0 + 0.5 * D2n_block).pow(-alpha)               # [B, L, i, j]

                # Blend on the block
                Rb = (1.0 - self.lam) * Corr_block + self.lam * (Corr_block * W_block)

                # Write upper-right block
                R_base[..., i0:i1, j0:j1] = Rb
                # Mirror to lower-left (transpose swaps i and j)
                if j0 != i0:
                    R_base[..., j0:j1, i0:i1] = Rb.transpose(-1, -2)

        # Global symmetrization before finishing (safe for entire V×V)
        R_base = 0.5 * (R_base + R_base.transpose(-1, -2))
        return self._finish_R(R_base)

    # ---- Stability finishing: unit diag, soft sparsify, Gershgorin shrink ----
    def _finish_R(self, R_base: torch.Tensor) -> torch.Tensor:
        V = R_base.size(-1)
        I = torch.eye(V, device=R_base.device, dtype=R_base.dtype)

        # (i) Enforce unit diagonal
        R = self._unit_diag(R_base)

        # Pre-sparsify mass to calibrate τ (row-wise ℓ1 envelope)
        Off0 = R - I
        row_abs_pre = Off0.abs().sum(dim=-1, keepdim=True)                 # [B, L, V, 1]
        rho_pre = row_abs_pre.max(dim=-2, keepdim=True).values             # [B, L, 1, 1]
        scale_pre = torch.clamp((1.0 - self.margin) / (rho_pre + 1e-12), max=1.0)
        tau_eff = self.soft_tau * scale_pre                                # broadcastable τ

        # (ii) Soft sparsify off-diagonals (keeps gradients smooth)
        Off = self._soft_threshold(Off0, tau_eff)
        Off = 0.5 * (Off + Off.transpose(-1, -2))
        R = I + Off

        # (iii) Gershgorin shrink: scale rows to ensure strict diagonal dominance
        row_abs = Off.abs().sum(dim=-1, keepdim=True)                      # [B, L, V, 1]
        rho = row_abs.max(dim=-2, keepdim=True).values                     # [B, L, 1, 1]
        scale = torch.clamp((1.0 - self.margin) / (rho + 1e-12), max=1.0)
        R = I + Off * scale

        # Final polish and diagonal floor
        R = 0.5 * (R + R.transpose(-1, -2))
        d = torch.diagonal(R, dim1=-2, dim2=-1)
        R = self._diag_scatter(R, d.clamp_min(1e-6))
        return R


# ============================== Mamba2 ==============================

class Mamba2(nn.Module):
    """
    Mamba-2 block with optional Kalman-like measurement mixing branch.

    mixer=False → plain selective scan
    mixer=True  → blending an additional channel-mixing branch with Kalman-like measurement and kernel-derived measurement covariance R
    """

    def __init__(self, d_model: int, d_ff: int, d_state: int, a0: float = 0.85, d_kernel: int = None, mixer: bool = True):
        super().__init__()
        self.d_state = d_state
        self.d_ff = d_ff
        self.mixer = mixer
        self.d_kernel = d_kernel if (mixer and d_kernel is not None) else d_ff

        self.pscan   = PScan()
        self.pscan_k = PScan_K()

        # Input projection: features and gating stream.
        self.in_proj = nn.Linear(d_model, 2 * d_ff, bias=True)

        # State decay A ∈ (0,1). Default init ~0.85.
        a0_logit = torch.log(torch.tensor(a0) / (1.0 - torch.tensor(a0)))
        self.A_logit = nn.Parameter(torch.full((d_ff, d_state), float(a0_logit)))
        self.A_logit._no_weight_decay = True

        # Input-dependent B, C, D. D starts near 1 ± 0.1·tanh(·) for safe output scale.
        self.x_proj = nn.Linear(d_ff, 2 * d_state + d_ff, bias=True)

        # Output projection.
        self.out_proj = nn.Linear(d_ff, d_model, bias=True)

        if self.mixer:
            self.H_proj = nn.Linear(d_ff, d_state, bias=True)

            # Branch blend gate: start modest mixed contribution (sigmoid(-2.0) ≈ 0.12).
            self.mix_scale_state = nn.Parameter(torch.tensor(-2.0))
            self.mix_scale_state._no_weight_decay = True

            # Raw kerenl-derived R vs Identity gate in [0.1, 0.9]; init 0.5 (balanced).
            self.mix_scale_R = nn.Parameter(torch.tensor(0.0))
            self.mix_scale_R._no_weight_decay = True

            # Inverse covariance (Y=P^{-1}) decay f ∈ [0.05, 0.95]; init mid (0.5).
            self.F = nn.Parameter(torch.tensor(0.0))
            self.F._no_weight_decay = True

            # Small Y prior avoids singular start.
            self.register_buffer("Y_init", torch.tensor(1e-2))

            # Kernel with EMA-scaling, low-rank anisotropy, adaptive soft sparsify, tiling.
            self.kernel = CorrRQKernel(d_ff, self.d_kernel)

    def forward(self, x: torch.Tensor, require_P: bool = False):
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = F.silu(x)

        x, P = self.ssm(x, require_P=require_P)

        z = F.silu(0.5 * z)
        out = self.out_proj(x * z)
        return out, P

    def ssm(self, x: torch.Tensor, require_P: bool = False):
        A = torch.sigmoid(self.A_logit)

        B_raw, C, D_raw = torch.split(self.x_proj(x), [self.d_state, self.d_state, self.d_ff], dim=-1)
        D = torch.tanh(D_raw)
        B = torch.tanh(B_raw)

        P_last = None
        if self.mixer:
            H = torch.tanh(self.H_proj(x))
            mixed_x, P_last = self.mixed_selective_scan(x, A, B, C, D, H, require_P=require_P)
            x_base = self.selective_scan(x, A, B, C, D)

            # Feature-wise blend between base and mixed branches.
            mix_scale = torch.sigmoid(self.mix_scale_state)
            x = x_base * (1.0 - mix_scale) + mixed_x * mix_scale
        else:
            x = self.selective_scan(x, A, B, C, D)

        return x, P_last

    def mixed_selective_scan(self, x, A, B, C, D, H, require_P: bool = False):
        nB, L, V, _ = x.shape
        A = A.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(nB, L, V, self.d_ff, self.d_state)

        Bx = B.unsqueeze(3) * x.unsqueeze(-1)
        Hx = H.unsqueeze(3) * x.unsqueeze(-1)

        # Kernel-derived R (unit diag + adaptive sparsify + diagonal dominance).
        R_raw = self.kernel(x).to(x.dtype)

        # Keep a sliver of both Identity and R early for stability.
        gate = (0.10 + 0.80 * torch.sigmoid(self.mix_scale_R)).to(x.dtype)
        I_V = torch.eye(V, device=x.device, dtype=x.dtype)
        R = gate * R_raw + (1.0 - gate) * I_V

        # inv(R) via fp32 solves; cast back to x.dtype.
        R_flat = rearrange(R, 'b l u v -> (b l) u v')
        inv_R_flat = chol_inv_psd(R_flat)  # [B*L, V, V] in x.dtype

        # Precision decay f ∈ [0.05, 0.95].
        f = (0.05 + 0.90 * torch.sigmoid(self.F)).to(x.dtype)

        # Precision scan: Y_t = f·Y_{t-1} + (1-f)·inv(R_t)
        inv_R_scan = rearrange(inv_R_flat, '(b l) u v -> b l 1 u v', b=nB, l=L) * (1.0 - f)
        F_scan     = f.expand(nB, L, 1, V, V)
        Y0_scan    = (self.Y_init.to(x.dtype) * I_V).expand(nB, 1, V, V)
        ys = self.pscan(F_scan, inv_R_scan, Y0_scan).squeeze(2)  # [B, L, V, V]

        # Kalman gain: K = Y^{-1} @ inv(R) via fp32 solves; cast back.
        ys_flat = rearrange(ys, 'b l u v -> (b l) u v')
        K_flat = chol_solve_psd(ys_flat, inv_R_flat)  # [B*L, V, V] in x.dtype
        K = rearrange(K_flat, '(b l) u v -> b l u v', b=nB, l=L).to(x.dtype)

        diff_IK = (I_V.expand(nB, L, V, V) - K).to(x.dtype)

        # Mix inputs then state-scan (dtype-consistent heavy matmuls).
        Bx_flat = rearrange(Bx, 'b l v d s -> b l v (d s)')
        Hx_flat = rearrange(Hx, 'b l v d s -> b l v (d s)')
        mixed_Bx = torch.matmul(diff_IK, Bx_flat).reshape_as(Bx)
        mixed_Hx = torch.matmul(K,      Hx_flat).reshape_as(Hx)

        hs = self.pscan_k(A, mixed_Bx + mixed_Hx, diff_IK)
        out = (hs @ C.unsqueeze(-1)).squeeze(-1) + (D * x)

        P_last = None
        if require_P:
            ys_last = ys[:, -1, :, :]
            P_last = chol_inv_psd(ys_last)  # terminal covariance (Y^{-1}) in x.dtype

        return out, P_last

    def selective_scan(self, x, A, B, C, D):
        A = A.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        BX = B.unsqueeze(3) * x.unsqueeze(-1)
        hs = self.pscan(A.expand_as(BX), BX)
        out  = (hs @ C.unsqueeze(-1)).squeeze(-1) + (D * x)
        return out