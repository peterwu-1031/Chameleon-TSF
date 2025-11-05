import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.tools import Scan_matmul, Scan_matmatmul, Scan_ewmul
# from utils.Pscan import Pscan_matmul as Scan_matmul, Pscan_matmatmul as Scan_matmatmul, Pscan_ewmul as Scan_ewmul
from layers.mamba import CorrRQKernel, chol_inv_psd, chol_solve_psd
from einops import rearrange


# ---- Minimal NaN/Inf guard (only trips when something is non-finite) ----
def _assert_finite(name: str, t: torch.Tensor):
    if not torch.isfinite(t).all():
        raise RuntimeError(f"[NaN/Inf] {name}")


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
    def __init__(self, d_model: int, d_ff: int, d_state: int, d_kernel: int=None, mixer: bool=False,
                 kernel_tile: int = 8, stream_mixer: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.d_state = d_state
        self.stream_mixer = bool(stream_mixer)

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
            self.z_proj     = nn.Linear(d_model, d_ff, bias=False)
            self.gamma_proj = nn.Linear(d_model, 1, bias=True)

            # Blend between base and mixer output (logit)
            self.mix_scale_state = nn.Parameter(torch.tensor(-2.0)); self.mix_scale_state._no_weight_decay = True
            # Blend between Identity and kernel-derived R (logit)
            self.mix_scale_R     = nn.Parameter(torch.tensor(-0.5)); self.mix_scale_R._no_weight_decay = True
            # Precision decay parameter f ∈ [0.05, 0.95]
            self.F               = nn.Parameter(torch.tensor(0.0));  self.F._no_weight_decay = True

            # Initial precision prior (avoid singular start)
            self.register_buffer("Y_init", torch.tensor(1e-2))

            # Kernel producing SPD-like measurement covariances (use d_model features)
            d_kernel = d_kernel if d_kernel is not None else d_model
            self.kernel = CorrRQKernel(d_model, d_kernel, tile_size=int(kernel_tile))

        # Parallel scans
        self.scan = Scan_matmul()
        self.scan_Y = Scan_ewmul()
        self.scan_mixed = Scan_matmatmul()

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

    def channel_mixing(self, x_feat: torch.Tensor, require_P: bool = False):
        """Kalman-like measurement mixing: build R, precision-scan, and return K."""
        nB, L, V, _ = x_feat.shape

        dtype = x_feat.dtype
        device = x_feat.device
        gate = (0.05 + 0.90 * torch.sigmoid(self.mix_scale_R)).to(dtype)
        I_V = torch.eye(V, device=device, dtype=dtype)
        f = (0.05 + 0.90 * torch.sigmoid(self.F)).to(dtype)

        if self.stream_mixer:
            # Stream over time to avoid storing [L,V,V] for R/inv_R/ys
            K = torch.empty(nB, L, V, V, dtype=dtype, device=device)
            Y_t_prev = (self.Y_init.to(dtype) * I_V).expand(nB, V, V).contiguous()
            for t in range(L):
                R_t = self.kernel(x_feat[:, t:t+1].detach()).squeeze(1).to(dtype)
                _assert_finite("kernel/R_t", R_t)
                R_t = gate * R_t + (1.0 - gate) * I_V
                inv_R_t = chol_inv_psd(R_t)
                Y_t = f * Y_t_prev + (1.0 - f) * inv_R_t
                K_t = chol_solve_psd(Y_t, inv_R_t)
                K[:, t] = K_t.to(dtype)
                Y_t_prev = Y_t
        else:
            # Batched path (stores [L,V,V])
            R_raw = self.kernel(x_feat.detach()).to(dtype)
            _assert_finite("kernel/R_raw", R_raw)
            R = gate * R_raw + (1.0 - gate) * I_V
            R_flat = rearrange(R, 'b l u v -> (b l) u v')
            inv_R_flat = chol_inv_psd(R_flat)
            inv_R_scan = rearrange(inv_R_flat, '(b l) u v -> b l 1 u v', b=nB, l=L) * (1.0 - f)
            F_scan     = f.expand(nB, L, 1, V, V)
            Y0_scan    = (self.Y_init.to(dtype) * I_V).expand(nB, 1, V, V)
            Ys = self.scan_Y(F_scan, inv_R_scan, Y0_scan).squeeze(2)  # [B, L, V, V]
            Ys_flat = rearrange(Ys, 'b l u v -> (b l) u v')
            K_flat = chol_solve_psd(Ys_flat, inv_R_flat)
            K = rearrange(K_flat, '(b l) u v -> b l u v', b=nB, l=L).to(dtype)

        P_last = None
        if require_P:
            Y_last = Y_t_prev if self.stream_mixer else Ys[:, -1, :, :]
            P_last = chol_inv_psd(Y_last)
        return K, P_last

    # ------------------------------- forward -------------------------------

    def forward(self, x: torch.Tensor, return_scan: bool = False, require_P: bool = False):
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

        # Parallel scan
        S = self.scan(A, X)  # [B, L, V, s, f]

        P_last = None
        if self.mixer:
            # Kalman-like measurement mixing
            K, P_last = self.channel_mixing(x_feat, require_P)

            # Measurement term and (I-K)
            Z = torch.einsum('blvs,blvf->blvsf', gamma * h, z)        # [B, L, V, s, f]
            Vn = x.shape[2]
            I_V = torch.eye(Vn, device=K.device, dtype=K.dtype)
            diff_IK = I_V.unsqueeze(0).unsqueeze(0).expand_as(K) - K  # [B, L, V, V]

            # Route X through (I-K) and Z through K
            X_flat = rearrange(X, 'b l v s f -> b l v (s f)')
            Z_flat = rearrange(Z, 'b l v s f -> b l v (s f)')
            mix_X = torch.matmul(diff_IK, X_flat).reshape_as(X)
            mix_Z = torch.matmul(K, Z_flat).reshape_as(Z)

            # Mixed scan with channel mixing matrix (I-K)
            mix_S = self.scan_mixed(A, mix_X + mix_Z, diff_IK)

            # Feature-wise blend between base and mixed branches
            mix_scale = torch.sigmoid(self.mix_scale_state)
            S = S * (1.0 - mix_scale) + mix_S * mix_scale

        # Readout
        y = torch.einsum('blvsf,blvs->blvf', S, q)  # [B, L, V, f]
        out = self.out_proj(y) * gate               # [B, L, V, d_model]
        return out, P_last