import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from utils.tools import Scan_matmul
from layers.chunk_gated_delta import chunk_gated_delta_states, resolve_gdn_chunk_size

# ======================================================================
# Utilities
# ======================================================================

def _sanitize_all(M: torch.Tensor, nan_val: float = 0.0, clip: float = 1e4) -> torch.Tensor:
    """Standard sanitization to prevent NaN/Inf propagation in deep networks."""
    M2 = torch.nan_to_num(M, nan=nan_val, posinf=clip, neginf=-clip)
    return M2.clamp(-clip, clip)


def _center_and_bound_log_scale(
    log_scale: torch.Tensor,
    bound: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Remove the globally unidentifiable common scale and bound relative scales.

    Properties after transform:
      1. mean_i(log_scale_i) = 0
      2. max_i |log_scale_i| <= bound
      3. geometric_mean_i(exp(log_scale_i)) = 1
    """
    if bound <= 0.0:
        return torch.zeros_like(log_scale)
    centered = log_scale - log_scale.mean(dim=-1, keepdim=True)
    max_abs = centered.abs().amax(dim=-1, keepdim=True)
    shrink = torch.clamp(float(bound) / (max_abs + eps), max=1.0)
    return centered * shrink

# ======================================================================
# KalmanUpdate
# ======================================================================

class KalmanUpdate(nn.Module):
    """Apply the data-dependent cross-variable Kalman measurement update."""
    D_LOG_BOUND = 1.0
    DIRECT_SOLVE_MAX_VARIABLES = 32
    JITTER = 1e-6

    def __init__(
        self,
        d_model: int,
        d_state: int,
        num_variables: int,
        rank: int = None,
        init_gain_bias: float = -0.5,
        rho_max: float = 3.0,
        gamma_logit: float = -1.5,
        detach_state_for_gain: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.num_variables = num_variables
        self.rank = d_model if rank is None else rank
        if rho_max <= 0.0:
            raise ValueError(f"rho_max must be positive, got {rho_max}.")
        self.rho_max = float(rho_max)
        self.detach_state_for_gain = bool(detach_state_for_gain)

        # Low-rank cross-variable correlation embedding projection
        self.factor_proj = nn.Linear(d_model, self.rank, bias=False)
        nn.init.orthogonal_(self.factor_proj.weight)

        # Dedicated gain query for reading S^- (separate from final readout q_out).
        # y^- = (S^-)^T q_gain already has shape [..., d_model], so no extra state_proj.
        self.q_gain_proj = nn.Linear(d_model, d_state, bias=False)
        nn.init.orthogonal_(self.q_gain_proj.weight)

        # Measurement variance: log d_i = d_proj(x_i). Zero init -> d_i = 1 after centering.
        # No bias: a shared additive constant is removed by centering anyway.
        self.d_proj = nn.Linear(d_model, 1, bias=False)
        nn.init.zeros_(self.d_proj.weight)

        # Prior/measurement log ratio: rho_i = log(p_i / d_i) from [x; y^-].
        # init_gain_bias is the desired initial rho (base_gain = sigmoid(rho)).
        self.rho_proj = nn.Linear(2 * d_model, 1)
        rho_init = float(init_gain_bias)
        rho_margin = 1e-4
        rho_init = max(min(rho_init, self.rho_max - rho_margin), -self.rho_max + rho_margin)
        # Invert rho = rho_max * tanh(rho_raw / rho_max) so init rho equals init_gain_bias.
        rho_raw_bias = self.rho_max * math.atanh(rho_init / self.rho_max)
        with torch.no_grad():
            # Zero both halves: ρ starts flat at init_gain_bias (via bias).
            nn.init.zeros_(self.rho_proj.weight)
            self.rho_proj.bias.fill_(rho_raw_bias)

        # Fraction of measurement variance assigned to shared structure
        self.gamma_logit = nn.Parameter(torch.tensor(gamma_logit))
        self.gamma_logit._no_weight_decay = True

        use_direct = (
            self.num_variables <= self.DIRECT_SOLVE_MAX_VARIABLES
            or self.num_variables <= self.rank
        )
        self.solver = "direct" if use_direct else "woodbury"

    def _read_prior_state(self, prior_state: torch.Tensor, x32: torch.Tensor) -> torch.Tensor:
        """
        Read S^- with a dedicated gain query: y^- = (S^-)^T q_gain.

        prior_state: [B, L, V, d_state, d_model]
        Returns y^- : [B, L, V, d_model]
        """
        if self.detach_state_for_gain:
            prior_state = prior_state.detach()

        q_gain = F.normalize(
            F.silu(self.q_gain_proj(x32)),
            p=2,
            dim=-1,
            eps=self.JITTER,
        )
        prior_token = torch.einsum('blvsf,blvs->blvf', prior_state, q_gain)
        return _sanitize_all(prior_token.float())

    def _build_covariance_parameters(self, x: torch.Tensor, prior_state: torch.Tensor):
        """Build prior variance and the DPLR factors for (P + R)."""
        x32 = _sanitize_all(x.float())

        # Unit-normalized embeddings -> valid PSD correlation Gram matrix
        embedding = F.normalize(self.factor_proj(x32), p=2, dim=-1, eps=self.JITTER)

        # Measurement variance d with unidentifiable common scale removed
        log_d = _center_and_bound_log_scale(
            self.d_proj(x32).squeeze(-1),
            bound=self.D_LOG_BOUND,
        )
        measurement_variance = torch.exp(log_d)

        # Prior/measurement ratio from [x; y^-]
        prior_token32 = self._read_prior_state(prior_state, x32)
        rho_raw = self.rho_proj(torch.cat([x32, prior_token32], dim=-1)).squeeze(-1)
        rho = self.rho_max * torch.tanh(rho_raw / self.rho_max)
        # p = d * exp(rho); diagonal gain is sigmoid(rho) but only p,d enter the DPLR solve.
        prior_variance = measurement_variance * torch.exp(rho)

        # C = (1 - gamma) I + gamma E E^T
        # R = (1 - gamma) D + factor factor^T
        gamma = torch.sigmoid(self.gamma_logit)
        factor = torch.sqrt((gamma * measurement_variance).clamp_min(0.0)).unsqueeze(-1) * embedding
        base_diag = (prior_variance + (1.0 - gamma) * measurement_variance).clamp_min(self.JITTER)

        return prior_variance, base_diag, factor

    def _direct_solve(
        self,
        base_diag: torch.Tensor,
        factor: torch.Tensor,
        rhs: torch.Tensor,
    ) -> torch.Tensor:
        """Solve [diag(base_diag) + factor factor^T] X = rhs via Cholesky."""
        V = rhs.shape[-2]
        matrix = torch.diag_embed(base_diag) + torch.matmul(factor, factor.transpose(-1, -2))
        matrix = matrix + self.JITTER * torch.eye(V, device=matrix.device, dtype=matrix.dtype)
        return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))

    def _woodbury_solve(
        self,
        base_diag: torch.Tensor,
        factor: torch.Tensor,
        rhs: torch.Tensor,
    ) -> torch.Tensor:
        """Solve [diag(base_diag) + factor factor^T] X = rhs via Woodbury."""
        inv_base_diag = base_diag.reciprocal()
        inverse_times_rhs = inv_base_diag.unsqueeze(-1) * rhs
        inverse_times_factor = inv_base_diag.unsqueeze(-1) * factor

        core_matrix = torch.matmul(factor.transpose(-1, -2), inverse_times_factor)
        I = torch.eye(self.rank, device=core_matrix.device, dtype=core_matrix.dtype)
        core_matrix = core_matrix + I + self.JITTER * I

        core_rhs = torch.matmul(factor.transpose(-1, -2), inverse_times_rhs)
        core_solution = torch.cholesky_solve(core_rhs, torch.linalg.cholesky(core_matrix))
        return inverse_times_rhs - torch.matmul(inverse_times_factor, core_solution)

    def forward(
        self,
        x: torch.Tensor,
        innovation: torch.Tensor,
        prior_state: torch.Tensor,
    ):
        """
        Compute correction = P(P + R)^(-1) innovation.
          x          : [B, L, V, d_model]
          innovation : [B, L, V, H]
          prior_state: [B, L, V, d_state, d_model]
        """
        out_dtype = innovation.dtype
        innovation32 = _sanitize_all(innovation.float())
        prior_variance, base_diag, factor = self._build_covariance_parameters(
            x, prior_state
        )

        if self.solver == "direct":
            solution = self._direct_solve(base_diag, factor, innovation32)
        else:
            solution = self._woodbury_solve(base_diag, factor, innovation32)

        return (prior_variance.unsqueeze(-1) * solution).to(out_dtype)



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
      3) Covariance construction: generate P and R from the input tokens
      4) Exact measurement update: S_mixed = S + P(P + R)^(-1)(Z - S)
      5) Blend base vs mixed via a learnable outer gate m
      6) Readout with q_out and output projection
    """
    def __init__(
        self,
        d_model: int,
        d_state: int,
        num_variables: int = None,
        one_step: bool = False,
        mixer: bool = False,
        d_mixer: int = None,
        alpha_logit_normalizer: float = 4.0,
        alpha_init: float = 0.5,
        init_beta_bias: float = -0.5,
        init_k_bias: float = -0.5,
        rho_max: float = 3.0,
        gamma_logit: float = -1.5,
        mix_state_logit: float = -1.5,
        scan_mode: str = "sequential",
        chunk_size: int = 0,
        num_patches: int | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.num_variables = num_variables
        self.mixer = mixer
        self.one_step = one_step
        scan_mode = str(scan_mode).strip().lower()
        if scan_mode not in {"sequential", "chunk"}:
            raise ValueError("scan_mode must be one of: sequential, chunk")
        self.scan_mode = scan_mode
        # <=0 means auto from patch/token length at forward time.
        self.chunk_size = chunk_size
        self.num_patches = num_patches
        if self.scan_mode == "chunk" and self.num_patches is not None:
            # Resolve once for logging / inspectability; forward still re-resolves on L.
            self.resolved_chunk_size = resolve_gdn_chunk_size(
                self.num_patches, requested=self.chunk_size
            )
        else:
            self.resolved_chunk_size = None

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
            alpha_init = max(min(alpha_init, 1.0 - 1e-6), 1e-6)
            self.alpha_logit_normalizer = alpha_logit_normalizer

            # Inverse of exp(log-sigmoid(u) / tau)
            p = alpha_init ** self.alpha_logit_normalizer
            p = max(min(p, 1.0 - 1e-6), 1e-6)
            b = math.log(p / (1.0 - p))

            with torch.no_grad():
                self.alpha_proj.bias.fill_(b)
                self.beta_proj.bias.fill_(init_beta_bias)

            # Default sequential scan (unchanged). Chunk mode is selected at forward time.
            self.scan = Scan_matmul()

        # Optional mixer branch
        if self.mixer:
            if self.num_variables is None:
                raise ValueError("GatedDeltaNet mixer requires num_variables for KalmanUpdate.")
            self.h_proj = nn.Linear(d_model, d_state, bias=False)
            self.z_proj = nn.Linear(d_model, d_model, bias=False)

            # Outer blend gate between base S and mixed S
            self.mix_state_logit = nn.Parameter(torch.tensor(float(mix_state_logit)))
            self.mix_state_logit._no_weight_decay = True

            # d_mixer is the rank of the learned cross-variable covariance factor
            self.k_update = KalmanUpdate(
                d_model,
                d_state,
                self.num_variables,
                rank=d_mixer,
                init_gain_bias=init_k_bias,
                rho_max=rho_max,
                gamma_logit=gamma_logit,
            )

    # ----------------------------- helpers -----------------------------

    @staticmethod
    def _l2_normalize(t: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        return t / (t.norm(dim=dim, keepdim=True) + eps)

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
        if self.mixer:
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

        # 3-4) Time update: prior state S
        if self.one_step:
            S = torch.einsum('blvs,blvf->blvsf', beta * k, v)
        elif self.scan_mode == "chunk":
            # Chunkwise WY gated-delta scan (optional); same recurrence as sequential.
            S = chunk_gated_delta_states(
                k=k,
                v=v,
                alpha=alpha,
                beta=beta,
                chunk_size=self.chunk_size,
            )
        else:
            # Original sequential scan path (default).
            BkkT = torch.einsum('blvs,blvt->blvst', k, k) * beta.unsqueeze(-1)
            X = torch.einsum('blvs,blvf->blvsf', beta * k, v)
            I = torch.eye(self.d_state, device=x.device, dtype=X.dtype).view(
                1, 1, 1, self.d_state, self.d_state
            )
            A_scan = alpha.unsqueeze(-1) * (I - BkkT)
            S = self.scan(A_scan, X)

        # 5) Measurement update (one-step, parallel over time)
        if self.mixer:
            # 5.1) Measurement signal: Z = h ⊗ z
            Z = torch.einsum('blvs,blvf->blvsf', h, z)

            # 5.2) Flatten state dims before mixing variables
            Sf = rearrange(S, 'b l v s f -> b l v (s f)')
            Zf = rearrange(Z, 'b l v s f -> b l v (s f)')

            # 5.3) Exact update: S_mixed = S + P(P + R)^(-1)(Z - S)
            #     rho is conditioned on prior state S via a dedicated gain query.
            correction = self.k_update(x_feat, Zf - Sf, prior_state=S)
            S_mixed = rearrange(
                Sf + correction, 'b l v (s f) -> b l v s f', s=self.d_state, f=self.d_model
            )

            # 5.4) Outer blend gate (stability)
            m = torch.sigmoid(self.mix_state_logit).to(dtype=S.dtype)
            S = (1 - m) * S + m * S_mixed

        # 6) Readout and output projection
        y   = torch.einsum('blvsf,blvs->blvf', S, q_out)
        out = self.out_proj(y) * gate
        return out
