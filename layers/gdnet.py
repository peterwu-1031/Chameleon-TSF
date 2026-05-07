import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from utils.tools import Scan_matmul

# ======================================================================
# Utilities
# ======================================================================

def _sanitize_all(M: torch.Tensor, nan_val: float = 0.0, clip: float = 1e4) -> torch.Tensor:
    """Standard sanitization to prevent NaN/Inf propagation in deep networks."""
    M2 = torch.nan_to_num(M, nan=nan_val, posinf=clip, neginf=-clip)
    return M2.clamp(-clip, clip)

def _soft_threshold(X: torch.Tensor, tau: float) -> torch.Tensor:
    """Adaptive denoising: zeroes out weak, spurious correlations."""
    ax = X.abs()
    return torch.sign(X) * torch.clamp(ax - tau, min=0.0)

# ======================================================================
# KalmanGainGenerator
# ======================================================================

class KalmanGainGenerator(nn.Module):
    """
    Stabilized Neumann-Kalman Gain Generator.

    Theory:
      Let P = diag(p) represent the Prior Trust.
      Let R = diag(d)^(1/2) C diag(d)^(1/2) represent the Measurement Covariance.
      The true Kalman Gain is K = P(P + R)^(-1).

      Using a first-order Neumann expansion around the diagonal D = P + diag(d),
      the diagonal of K is:
          K_ii = p / (p + d)
      By dividing numerator and denominator by p, this folds into:
          K_ii = 1 / (1 + (d / p))

      The off-diagonal elements are:
          - (p / (p + d)) * (1 / sqrt(p)) * sqrt(d) * C * sqrt(d) * (1 / (p + d))

    Implementation:
      Because the network only needs to learn the relative ratio (d / p),
      learning both p and d is mathematically redundant. We implicitly fix p = 1,
      letting d represent this relative covariance ratio.

      To prevent vanishing gradients from unbounded d values, we directly predict
      the bounded diagonal gain K_ii = 1 / (1 + d). The off-diagonal multiplier
      sqrt(d) / (1 + d) is algebraically derived exactly as sqrt(K_ii * (1 - K_ii)).
    """
    def __init__(
        self,
        d_model: int,
        d_mixer: int,
        init_k_bias: float,
        gamma_logit: float = -2.0,
    ):
        super().__init__()

        # Cosine Similarity Embedding Projection
        self.E_proj = nn.Linear(d_model, d_mixer, bias=False)
        nn.init.orthogonal_(self.E_proj.weight)

        # Direct K_ii ratio projection
        self.k_proj = nn.Linear(d_model, 1)
        self.k_min = 0.05
        self.k_max = 0.95

        with torch.no_grad():
            self.k_proj.bias.fill_(float(init_k_bias))

        # Global Spatial Volume (Gamma)
        self.gamma_logit = nn.Parameter(torch.tensor(float(gamma_logit)))
        self.gamma_logit._no_weight_decay = True

        self.soft_tau = max(0.5 / math.sqrt(d_mixer), 0.01)
        self.margin = 1e-4

    def _get_safe_structure(self, z: torch.Tensor, V: int) -> torch.Tensor:
        """Cosine similarity -> Soft Threshold -> Gershgorin Shrink (FP32)."""
        z32 = _sanitize_all(z.detach().float())
        E = self.E_proj(z32)
        E = F.normalize(E, p=2, dim=-1, eps=1e-6)

        C = torch.matmul(E, E.transpose(-1, -2))
        C = 0.5 * (C + C.transpose(-1, -2))

        I = torch.eye(V, device=z.device, dtype=torch.float32)
        Delta = (C - I).clamp(-1.0, 1.0)

        Delta = _soft_threshold(Delta, self.soft_tau)

        row_abs = Delta.abs().sum(dim=-1, keepdim=True)
        rho = row_abs.max(dim=-2, keepdim=True).values
        scale = torch.clamp((1.0 - self.margin) / (rho + 1e-12), max=1.0)

        return _sanitize_all(Delta * scale)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Output 4D Gain K: [B, L, V, V]"""
        V = z.shape[-2]
        out_dtype = z.dtype

        # 1. Measurement structure (FP32)
        Delta32 = self._get_safe_structure(z, V)

        # 2. Direct Ratio Gating (FP32)
        k_pre = self.k_proj(z.float()).squeeze(-1)
        K_ii = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(k_pre)

        # 3. Exact Neumann Off-Diagonal Multiplier
        term_shared = torch.sqrt(K_ii * (1.0 - K_ii)).unsqueeze(-1)

        # 4. Final Gain Assembly
        gamma32 = torch.sigmoid(self.gamma_logit)

        K_off32 = -gamma32 * (term_shared @ term_shared.transpose(-1, -2)) * Delta32
        K32 = torch.diag_embed(K_ii) + K_off32

        return K32.to(out_dtype)

# ======================================================================
# GatedDeltaNet
# ======================================================================

class GatedDeltaNet(nn.Module):
    """
    Shapes:
      x         : [B, L, V, d_model]
      q_out,k   : [B, L, V, d_state]
      v         : [B, L, V, d_model]
      alpha,beta: [B, L, V, 1]
      S_t       : [B, L, V, d_state, d_model]
      out       : [B, L, V, d_model]

    Flow (high-level):
      1) Time update (prior): build per-step operators (A_scan, X) and run a parallel scan -> S
      2) Measurement signal: build Z = h ⊗ z (outer product)
      3) Gain generation: generate K from x_feat
      4) One-step measurement update (parallel): S_mixed = S + K (Z - S)
      5) Blend base vs mixed via a learnable outer gate m
      6) Readout with q_out and output projection
    """
    def __init__(
        self,
        d_model: int,
        d_state: int,
        one_step: bool = False,
        mixer: bool = False,
        d_mixer: int = None,
        alpha_logit_normalizer: float = 4.0,
        alpha_init: float = 0.5,
        init_beta_bias: float = -0.5,
        init_k_bias: float = -0.5,
        mix_state_logit: float = -2.0,
        gamma_logit: float = -2.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.mixer = mixer
        self.mixer_active = bool(mixer)
        self.one_step = bool(one_step)

        # Input projection and output gate
        self.in_proj  = nn.Linear(d_model, 2 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        # "Original q" used for output readout
        self.q_out_proj = nn.Linear(d_model, d_state, bias=False)

        # Core GatedDeltaNet projections (time update)
        self.k_proj     = nn.Linear(d_model, d_state, bias=False)
        self.v_proj     = nn.Linear(d_model, d_model, bias=False)

        if not self.one_step:
            self.alpha_proj = nn.Linear(d_model, 1, bias=True)
            self.beta_proj  = nn.Linear(d_model, 1, bias=True)

            # Sanitize the target alpha to prevent log(0) errors
            alpha_init = max(min(float(alpha_init), 1.0 - 1e-6), 1e-6)
            self.alpha_logit_normalizer = float(alpha_logit_normalizer)

            # Inverse of exp(log-sigmoid(u) / tau)
            p = alpha_init ** self.alpha_logit_normalizer
            p = max(min(p, 1.0 - 1e-6), 1e-6)
            b = math.log(p / (1.0 - p))

            with torch.no_grad():
                self.alpha_proj.bias.fill_(b)
                self.beta_proj.bias.fill_(float(init_beta_bias))

            # Parallel scan for temporal dynamics
            self.scan = Scan_matmul()

        # Optional mixer branch
        if self.mixer:
            self.h_proj = nn.Linear(d_model, d_state, bias=False)
            self.z_proj = nn.Linear(d_model, d_model, bias=False)

            # Outer blend gate between base S and mixed S (gentle start)
            self.mix_state_logit = nn.Parameter(torch.tensor(float(mix_state_logit)))
            self.mix_state_logit._no_weight_decay = True

            # Kalman gain generator:
            d_mixer = d_model if d_mixer is None else d_mixer
            self.k_gain = KalmanGainGenerator(
                d_model,
                d_mixer,
                init_k_bias=init_k_bias,
                gamma_logit=gamma_logit,
            )

    # ----------------------------- helpers -----------------------------

    @staticmethod
    def _l2_normalize(t: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        return t / (t.norm(dim=dim, keepdim=True) + eps)

    def set_mixer_trainable(self, trainable: bool) -> None:
        if not self.mixer:
            return
        flag = bool(trainable)
        for module in (self.h_proj, self.z_proj, self.k_gain):
            for p in module.parameters():
                p.requires_grad = flag
        self.mix_state_logit.requires_grad = flag

    def set_mixer_active(self, active: bool) -> None:
        if not self.mixer:
            return
        self.mixer_active = bool(active)

    def build_projections(self, x_feat: torch.Tensor):
        """Compute q_out, k, v, alpha, beta (and mix variants)."""
        q_out = self._l2_normalize(F.silu(self.q_out_proj(x_feat)))  # [B,L,V,s]
        k     = self._l2_normalize(F.silu(self.k_proj(x_feat)))      # [B,L,V,s]
        v     = F.silu(self.v_proj(x_feat))                          # [B,L,V,f]

        if not self.one_step:
            alpha_pre = self.alpha_proj(x_feat).float()
            log_alpha = F.logsigmoid(alpha_pre) / self.alpha_logit_normalizer
            alpha = torch.exp(log_alpha).to(dtype=x_feat.dtype)

            beta = torch.sigmoid(self.beta_proj(x_feat).float()).to(dtype=x_feat.dtype)
        else:
            alpha = torch.zeros_like(k[..., :1])
            beta = torch.ones_like(alpha)

        h = z = None
        if self.mixer and self.mixer_active:
            h = self._l2_normalize(F.silu(self.h_proj(x_feat)))      # [B,L,V,s]
            z = F.silu(self.z_proj(x_feat))                          # [B,L,V,f]
        return q_out, k, v, alpha, beta, h, z

    # ------------------------------- forward -------------------------------

    def forward(self, x: torch.Tensor):
        """
        x: [B, L, V, d_model]
        returns:
          out: [B, L, V, d_model]
        """
        # 1) Input projection + output gate
        x_feat, gate = self.in_proj(x).chunk(2, dim=-1)
        x_feat = F.silu(x_feat)
        gate   = F.silu(gate)

        # 2) Local projections for scan, readout, and mixer
        q_out, k, v, alpha, beta, h, z = self.build_projections(x_feat)

        # 3) Build per-step scan operators
        BkkT = torch.einsum('blvs,blvt->blvst', k, k) * beta.unsqueeze(-1)
        X    = torch.einsum('blvs,blvf->blvsf', beta * k, v)

        # 4) Time update (parallel scan): prior state S
        if not self.one_step:
            I = torch.eye(self.d_state, device=x.device, dtype=X.dtype).view(1, 1, 1, self.d_state, self.d_state)
            A_scan = alpha.unsqueeze(-1) * (I - BkkT)
            S = self.scan(A_scan, X)
        else:
            S = X

        # 5) Measurement update (one-step, parallel over time)
        if self.mixer and self.mixer_active:
            # 5.1) Measurement signal: Z = h ⊗ z
            Z = torch.einsum('blvs,blvf->blvsf', h, z)

            # 5.2) Gain K
            K = self.k_gain(x_feat)

            # 5.3) One-step update: S_mixed = S + K (Z - S)
            Sf = rearrange(S, 'b l v s f -> b l v (s f)')
            Zf = rearrange(Z, 'b l v s f -> b l v (s f)')
            Sf_mixed = Sf + torch.matmul(K, (Zf - Sf))
            S_mixed = rearrange(Sf_mixed, 'b l v (s f) -> b l v s f', s=self.d_state, f=self.d_model)

            # 5.4) Outer blend gate (stability)
            m = torch.sigmoid(self.mix_state_logit).to(dtype=S.dtype)
            S = (1 - m) * S + m * S_mixed

        # 6) Readout and output projection
        y   = torch.einsum('blvsf,blvs->blvf', S, q_out)
        out = self.out_proj(y) * gate
        return out