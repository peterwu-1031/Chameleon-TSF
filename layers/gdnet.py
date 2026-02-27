import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.tools import Scan_matmul, Scan_matmatmul, Scan_ewmul
from einops import rearrange


# ======================================================================
# Utilities
# ======================================================================

def add_diag_jitter(M: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    d = M.diagonal(offset=0, dim1=-2, dim2=-1)            # [..., V]
    ref = d.abs().mean(dim=-1, keepdim=True)              # [..., 1]
    rel = (eps * ref).clamp_min(1e-8)                     # [..., 1]
    return M.diagonal_scatter(d + rel, offset=0, dim1=-2, dim2=-1)


def safe_cholesky(M: torch.Tensor, base_eps: float = 1e-4, tries: int = 3) -> torch.Tensor:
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
    L = safe_cholesky(M)  # fp32
    I = torch.eye(M.size(-1), dtype=L.dtype, device=M.device).expand_as(M)
    invM32 = torch.cholesky_solve(I, L)
    return invM32.to(M.dtype)


def chol_solve_psd(M: torch.Tensor, RHS: torch.Tensor) -> torch.Tensor:
    L = safe_cholesky(M)  # fp32
    X32 = torch.cholesky_solve(RHS.to(L.dtype), L)
    return X32.to(RHS.dtype)


def _sanitize_all(M: torch.Tensor, nan_val: float = 0.0, clip: float = 1e6) -> torch.Tensor:
    """Replace NaN/±Inf and clip magnitudes; avoid in-place ops to keep autograd safe."""
    M2 = torch.nan_to_num(M, nan=nan_val, posinf=clip, neginf=-clip)
    return M2.clamp(-clip, clip)

def _col_norm(B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Column-normalize a K×r matrix."""
    return B / (B.norm(dim=0, keepdim=True) + eps)

class RowNormLinear(nn.Linear):
    """
    Linear with row-wise unit-norm weights at use time (scale-free directions).
    Bias is disabled for correlation-style embeddings.
    """
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.weight
        Wn = W / (W.norm(dim=1, keepdim=True) + 1e-8)  # [out, in]
        return F.linear(x, Wn, self.bias)

# ======================================================================
# Corr ⊕ (Corr ⊙ RQ) Kernel
# ======================================================================

class CorrRQKernel(nn.Module):
    r"""
    Input:  x [B, L, V, d_ff]
    Output: R [B, L, V, V]  (symmetric, unit-diag, strictly diag-dominant)

    Pipeline:
      1) Embed (row-normalized linear) → remove across-V mean → RMS standardize → L2 normalize
      2) Corr = cosine Gram(E)
      3) Metric features: EL = concat([E * S, E @ B]) with col-normed low-rank B
      4) RQ weights: W_ij = (1 + 0.5 * ||u_i - u_j||^2)^(-α)   [per-(B,L) variance scaled]
      5) Blend: R_base = (1−λ) * Corr + λ * (Corr ⊙ W)
      6) Finish: unit diag → soft sparsify → Gershgorin shrink → SPD polish
    """
    def __init__(self, d_ff: int, d_kernel: int, topk: float = 1.0):
        super().__init__()
        self.d_ff = d_ff
        self.d_kernel = d_kernel
        self.topk = float(topk)

        # Feature projection WITHOUT weight_norm (orthogonal init; scale-free at use time)
        self.E_proj = RowNormLinear(d_ff, d_kernel, bias=False)
        nn.init.orthogonal_(self.E_proj.weight)
        self.E_proj.weight._no_weight_decay = True

        # Blend factor λ ∈ [lam_min, lam_max]
        self.lambda_raw = nn.Parameter(torch.tensor(-2.0))
        self.lambda_raw._no_weight_decay = True
        self.lam_min, self.lam_max = 0.0, 1.0

        # Scale S for feature block [E * S] (bounded via sigmoid)
        self.S_max = 1.5
        self.log_S = nn.Parameter(torch.tensor(0.0))
        self.log_S._no_weight_decay = True

        # Low-rank metric factor B (K×r) with column-normed factors
        self.rank = 8
        self.B_raw = nn.Parameter(0.1 * torch.randn(d_kernel, self.rank) / (d_kernel ** 0.5))
        self.B_raw._no_weight_decay = True

        # Learnable α for RQ (softplus-bounded with floor/ceiling)
        self.alpha_raw = nn.Parameter(torch.tensor(1.0))
        self.alpha_raw._no_weight_decay = True
        self._alpha_floor, self._alpha_ceiling = 0.8, 6.0

        # Finishing controls
        self.margin = 1e-4
        self.soft_tau = 0.01

    # ----- helpers -----

    @property
    def lam(self) -> torch.Tensor:
        return self.lam_min + (self.lam_max - self.lam_min) * torch.sigmoid(self.lambda_raw)

    @property
    def S(self) -> torch.Tensor:
        return self.S_max * torch.sigmoid(self.log_S)

    @property
    def alpha(self) -> torch.Tensor:
        a = F.softplus(self.alpha_raw) + self._alpha_floor
        return torch.clamp(a, max=self._alpha_ceiling)

    @staticmethod
    def _unit_diag(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Symmetrize then scale to unit diagonal: R ← D^{-1/2} R D^{-1/2}."""
        R = 0.5 * (R + R.transpose(-1, -2))
        d = torch.diagonal(R, dim1=-2, dim2=-1).clamp_min(eps)
        s = torch.sqrt(d).unsqueeze(-1)
        R = R / (s @ s.transpose(-1, -2) + eps)
        return 0.5 * (R + R.transpose(-1, -2))

    @staticmethod
    def _diag_scatter(M: torch.Tensor, new_diag: torch.Tensor) -> torch.Tensor:
        """Replace diagonal of M with new_diag (keeps off-diagonals)."""
        d = torch.diagonal(M, dim1=-2, dim2=-1)
        return M + torch.diag_embed(new_diag - d)

    @staticmethod
    def _soft_threshold(X: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Elementwise soft-thresholding with threshold tau (broadcastable)."""
        ax = X.abs()
        return torch.sign(X) * torch.clamp(ax - tau, min=0.0)

    def _pair_scale(self, EL: torch.Tensor) -> torch.Tensor:
        """
        Per-(B,L) robust pairwise scale in fp32.
        s = 2 * (E[||EL||^2] - ||E[EL]||^2)  ≥ 0  (variance-like)
        """
        with torch.cuda.amp.autocast(enabled=False):
            EL32 = EL.float()
            m2 = (EL32.pow(2).sum(-1)).mean(dim=2)          # [B, L]
            mu = EL32.mean(dim=2)                           # [B, L, K+r]
            s = 2.0 * (m2 - mu.pow(2).sum(-1))              # [B, L]
            s = s.clamp_min(1e-6)
            return s.unsqueeze(-1).unsqueeze(-1)            # [B, L, 1, 1]

    # ----- forward -----

    def _embed_norm_fp32(self, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            x32 = _sanitize_all(x.float())
            E = _sanitize_all(self.E_proj(x32))               # [B, L, V, K]
            E = E - E.mean(dim=2, keepdim=True)
            E = E / (E.pow(2).mean(dim=2, keepdim=True) + 1e-6).sqrt()
            E = _sanitize_all(F.normalize(E, p=2, dim=-1, eps=1e-6))
        return E  # fp32, L2-normalized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        E32 = self._embed_norm_fp32(x)                          # [B, L, V, K], fp32, L2-normed

        # Cosine Gram (V×V matmul #1, inner dim K)
        Corr = (E32 @ E32.transpose(-1, -2)).clamp(-1.0, 1.0).to(out_dtype)

        # Metric features via low-rank projection (avoids 2nd V×V Gram with inner K+r)
        Bfac = _col_norm(torch.nan_to_num(self.B_raw, nan=0.0, posinf=1e3, neginf=-1e3))
        E_B = E32 @ Bfac                                        # [B, L, V, r], r=8
        S2 = self.S ** 2

        # Reuse Corr: dot(EL) = S²·Corr + E_B·E_B^T  (V×V matmul #2, inner dim r=8)
        dot32 = S2 * Corr.float() + (E_B @ E_B.transpose(-1, -2))

        # sq(EL_v) = S²·||E_v||² + ||E_B_v||² = S² + ||E_B_v||²  (E is L2-normed)
        sq32 = S2 + (E_B ** 2).sum(dim=-1, keepdim=True)        # [B, L, V, 1]
        D2_32 = (sq32 + sq32.transpose(-1, -2) - 2.0 * dot32).clamp_min(0.0)

        # _pair_scale: needs EL only for mean/variance stats (no V×V)
        EL32 = _sanitize_all(torch.cat([E32 * self.S, E_B], dim=-1))
        denom32 = self._pair_scale(EL32).detach()               # [B, L, 1, 1]
        D2n = _sanitize_all((D2_32 / denom32).clamp_(0.0, 1e6)).to(out_dtype)

        # RQ weights and blend: R_base = Corr · (1 − λ(1−W))
        a = self.alpha.to(out_dtype)
        W = (1.0 + 0.5 * D2n).pow(-a)
        W = 0.5 * (W + W.transpose(-1, -2))

        R_base = Corr * (1.0 - self.lam * (1.0 - W))
        R_base = _sanitize_all(0.5 * (R_base + R_base.transpose(-1, -2)))

        return self._finish_R(R_base).to(out_dtype)

    def _finish_R(self, R_base: torch.Tensor) -> torch.Tensor:
        """
        Finish correlation:
          - Unit diagonal
          - Top-K sparsification (if topk > 0): keep K strongest off-diag per row
          - Soft sparsify off-diagonals with adaptive τ
          - Gershgorin shrink for strict diagonal dominance
          - Final symmetry + diagonal floor + sanitize
        """
        V = R_base.size(-1)
        I = torch.eye(V, device=R_base.device, dtype=R_base.dtype)

        # Unit diagonal (ensures Corr-like scale)
        R = self._unit_diag(R_base)

        Off0 = R - I

        # Top-K sparsification: keep only the K largest |Off| per row (union-symmetrized)
        K = max(1, min(int(self.topk * (V - 1) + 0.5), V - 1))
        if K < V - 1:
            idx = torch.arange(V, device=R_base.device)
            scores = Off0.abs()
            scores[..., idx, idx] = -1.0
            _, topk_idx = torch.topk(scores, K, dim=-1)
            mask = torch.zeros_like(Off0, dtype=torch.bool)
            mask.scatter_(-1, topk_idx, True)
            mask = mask | mask.transpose(-1, -2)
            mask[..., idx, idx] = False
            Off0 = Off0 * mask.to(Off0.dtype)

        # Soft sparsify with adaptive τ (keeps small correlations small)
        row_abs_pre = Off0.abs().sum(dim=-1, keepdim=True)      # [B, L, V, 1]
        rho_pre = row_abs_pre.max(dim=-2, keepdim=True).values  # [B, L, 1, 1]
        scale_pre = torch.clamp((1.0 - self.margin) / (rho_pre + 1e-12), max=1.0)
        tau_eff = self.soft_tau * scale_pre
        Off = self._soft_threshold(Off0, tau_eff)
        Off = 0.5 * (Off + Off.transpose(-1, -2))
        R = I + Off

        # Gershgorin shrink: strict diagonal dominance (SPD-friendly)
        row_abs = Off.abs().sum(dim=-1, keepdim=True)           # [B, L, V, 1]
        rho = row_abs.max(dim=-2, keepdim=True).values          # [B, L, 1, 1]
        scale = torch.clamp((1.0 - self.margin) / (rho + 1e-12), max=1.0)
        R = I + Off * scale

        # Final symmetry + diagonal floor + sanitize
        R = 0.5 * (R + R.transpose(-1, -2))
        d = torch.diagonal(R, dim1=-2, dim2=-1)
        R = self._diag_scatter(R, d.clamp_min(1e-6))
        R = _sanitize_all(R)
        return R


class GatedDeltaNet(nn.Module):
    """
    Shapes:
      x         : [B, L, V, d_model]
      q, k      : [B, L, V, d_state]
      v         : [B, L, V, d_ff]
      alpha,beta: [B, L, V, 1]
      G_t       : [B, L, d_state, d_state]     (broadcast over V)
      A_t       : [B, L, d_state, d_ff, V]
      X_t       : [B, L, d_state, d_ff, V]
      S_t       : [B, L, d_state, d_ff, V]
      out       : [B, L, V, d_model]

    Recurrence (conceptual):
        S_t = (S_{t-1} @ G_t) ⊙ A_t + X_t
        y_t = Σ_s S_t[s, :, v] * q_t[v, s]  -> [B, L, V, d_ff]
        out = out_proj(y_t) ⊙ gate
    """
    def __init__(self, d_model: int, d_ff: int, d_state: int,
                 d_kernel: int = None, mixer: bool = False,
                 kernel_topk: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.d_state = d_state

        # Projections
        self.in_proj  = nn.Linear(d_model, 2 * d_model, bias=True)   # -> [x_feat, gate]
        self.out_proj = nn.Linear(d_ff, d_model, bias=True)

        self.q_proj     = nn.Linear(d_model, d_state, bias=False)
        self.k_proj     = nn.Linear(d_model, d_state, bias=False)
        self.v_proj     = nn.Linear(d_model, d_ff,   bias=False)
        self.alpha_proj = nn.Linear(d_model, 1, bias=True)
        self.beta_proj  = nn.Linear(d_model, 1, bias=True)

        # Optional mixer branch
        self.mixer = mixer
        if self.mixer:
            self.h_proj     = nn.Linear(d_model, d_state, bias=False)
            self.z_proj     = nn.Linear(d_model, d_ff,   bias=False)
            self.gamma_proj = nn.Linear(d_model, 1,      bias=True)

            # Blend between base and mixer output (logit)
            self.mix_scale_state = nn.Parameter(torch.tensor(-2.0))
            self.mix_scale_state._no_weight_decay = True
            # Blend between Identity and kernel-derived R (logit)
            self.mix_scale_R     = nn.Parameter(torch.tensor(-2.0))
            self.mix_scale_R._no_weight_decay = True
            self.mix_scale_R_min = 0.05
            self.mix_scale_R_max = 0.95

            # Precision decay f ∈ [f_min, f_max] from alpha (stop-grad; variable-wise)
            self.f_min = 0.05
            self.f_max = 0.95
            self.f_w   = nn.Parameter(torch.tensor(1e-3))
            self.f_b   = nn.Parameter(torch.tensor(0.0))
            self.f_w._no_weight_decay = True
            self.f_b._no_weight_decay = True

            # Initial precision prior (avoid singular start)
            self.register_buffer("Y_init", torch.tensor(1e-3))

            # Kernel producing SPD-like measurement covariances (use d_model features)
            d_kernel = d_kernel if d_kernel is not None else d_model
            self.kernel = CorrRQKernel(d_model, d_kernel, topk=float(kernel_topk))

        # Parallel scans
        self.scan        = Scan_matmul()
        self.scan_Y      = Scan_ewmul()
        self.scan_mixed  = Scan_matmatmul()

    # ----------------------------- helpers -----------------------------

    @staticmethod
    def _l2_normalize(t: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        return t / (t.norm(dim=dim, keepdim=True) + eps)

    def build_projections(self, x_feat: torch.Tensor):
        """Compute q, k, v, alpha, beta (and mix variants)."""
        q = self._l2_normalize(F.silu(self.q_proj(x_feat)))     # [B, L, V, s]
        k = self._l2_normalize(F.silu(self.k_proj(x_feat)))     # [B, L, V, s]
        v = F.silu(self.v_proj(x_feat))                         # [B, L, V, f]
        alpha = torch.sigmoid(self.alpha_proj(x_feat))          # [B, L, V, 1]
        beta  = torch.sigmoid(self.beta_proj(x_feat))           # [B, L, V, 1]
        h, z, gamma = None, None, None
        if self.mixer:
            h = self._l2_normalize(F.silu(self.h_proj(x_feat)))
            z = F.silu(self.z_proj(x_feat))
            gamma = torch.sigmoid(self.gamma_proj(x_feat))
        return q, k, v, alpha, beta, h, z, gamma

    # ----------------------------- channel mixing -----------------------------

    def channel_mixing(self, x_feat: torch.Tensor, alpha: torch.Tensor,
                       require_P: bool = False):
        """
        Kalman-like measurement mixing: build R, precision-scan, and return K.

        Precision EMA:
            Y_t = F_t ⊙ Y_{t-1} + (1 - F_t) ⊙ R_t^{-1},

        with variable-wise f[b,l,v] ∈ [f_min, f_max] from alpha (stop-grad) and
        F_t[b,l,i,j] = sqrt(f_{b,l,i} * f_{b,l,j}).
        """
        nB, L, V, _ = x_feat.shape
        dtype = x_feat.dtype
        device = x_feat.device

        # Blend between Identity and kernel-derived R
        gate = (self.mix_scale_R_min + (self.mix_scale_R_max - self.mix_scale_R_min) * torch.sigmoid(self.mix_scale_R)).to(dtype)
        I_V  = torch.eye(V, device=device, dtype=dtype)

        # Variable-wise f from alpha (stop-grad)
        # alpha: [B, L, V, 1] -> f: [B, L, V] in [f_min, f_max]
        alpha_sg = alpha.detach().squeeze(-1)                          # [B, L, V]
        u = self.f_w * (alpha_sg - 0.5) + self.f_b                     # [B, L, V]
        f = self.f_min + (self.f_max - self.f_min) * torch.sigmoid(u)  # [B, L, V]
        f = f.to(dtype=dtype, device=device)                           # [B, L, V]

        # Pairwise decay F_t[b,l,i,j] = sqrt(f_i f_j)
        F_scan = torch.sqrt(
            f.unsqueeze(-1) * f.unsqueeze(-2)
        ).unsqueeze(2)                                                 # [B, L, 1, V, V]

        # Batched path (stores [L,V,V])
        R_raw = self.kernel(x_feat.detach()).to(dtype)
        R = gate * R_raw + (1.0 - gate) * I_V                          # [B, L, V, V]

        # Flatten over (B,L)
        R_flat     = rearrange(R, 'b l u v -> (b l) u v')
        inv_R_flat = chol_inv_psd(R_flat)                              # [(B L), V, V]

        inv_R_scan = rearrange(inv_R_flat, '(b l) u v -> b l 1 u v', b=nB, l=L)
        inv_R_scan = inv_R_scan * (1.0 - F_scan)                       # (1 - F_t) ⊙ R_t^{-1}

        Y0_scan = (self.Y_init.to(dtype) * I_V).expand(nB, 1, V, V)
        Ys = self.scan_Y(F_scan, inv_R_scan, Y0_scan).squeeze(2)       # [B, L, V, V]

        Ys_flat = rearrange(Ys, 'b l u v -> (b l) u v')
        K_flat  = chol_solve_psd(Ys_flat, inv_R_flat)
        K = rearrange(K_flat, '(b l) u v -> b l u v', b=nB, l=L).to(dtype)

        P_last = None
        if require_P:
            Y_last = Ys[:, -1, :, :]                                   # [B, V, V]
            P_last = chol_inv_psd(Y_last)
        return K, P_last

    # ------------------------------- forward -------------------------------

    def forward(self, x: torch.Tensor,
                return_scan: bool = False,
                require_P: bool   = False):
        """
        x: [B, L, V, d_model]
        returns:
          out: [B, L, V, d_model]
        """
        # Input projection and gating
        x_feat, gate = self.in_proj(x).chunk(2, dim=-1)   # [B,L,V,d_model] x2
        x_feat = F.silu(x_feat)
        gate   = F.silu(gate)

        # Local projections
        q, k, v, alpha, beta, h, z, gamma = self.build_projections(x_feat)

        # Per-step (L) operators
        BkkT = torch.einsum('blvs,blvt->blvst', k, k) * beta.unsqueeze(-1)  # [B, L, V, s, s]
        X    = torch.einsum('blvs,blvf->blvsf', beta * k, v)                # [B, L, V, s, f]
        I = torch.eye(self.d_state, device=BkkT.device, dtype=BkkT.dtype).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        A = alpha.unsqueeze(-1) * (I - BkkT)                                # [B, L, V, s, s]

        # Parallel scan (temporal dynamics)
        S = self.scan(A, X)                                                # [B, L, V, s, f]

        P_last = None
        if self.mixer:
            # Kalman-like measurement mixing (uses variable-wise f and CorrRQ kernel)
            K, P_last = self.channel_mixing(x_feat, alpha, require_P)

            Z = torch.einsum('blvs,blvf->blvsf', gamma * h, z)             # [B, L, V, s, f]

            # Efficient mixing: (I-K)X + KZ = X + K(Z - X)  →  one V×V matmul instead of two
            Xf = rearrange(X, 'b l v s f -> b l v (s f)')
            Zf = rearrange(Z, 'b l v s f -> b l v (s f)')
            mix = (Xf + torch.matmul(K, Zf - Xf)).view_as(X)

            Vn = x.shape[2]
            IK = torch.eye(Vn, device=K.device, dtype=K.dtype).view(1, 1, Vn, Vn) - K

            m = torch.sigmoid(self.mix_scale_state)
            S = (1 - m) * S + m * self.scan_mixed(A, mix, IK)

        # Readout
        y   = torch.einsum('blvsf,blvs->blvf', S, q)  # [B, L, V, f]
        out = self.out_proj(y) * gate                 # [B, L, V, d_model]
        return out, P_last