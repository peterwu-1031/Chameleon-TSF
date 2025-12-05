import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from utils.tools import Scan_ewmul, Scan_matewmul
from layers.gdnet import CorrRQKernel, chol_inv_psd, chol_solve_psd

# ======================================================================
# Mamba-2
# ======================================================================

class Mamba2(nn.Module):
    """
    mixer=False → plain selective scan
    mixer=True  → add Kalman-like channel-mixing via kernel R
    """
    def __init__(self, d_model: int, d_ff: int, d_state: int, steps: int = 32, d_kernel: int = None, mixer: bool = False):
        super().__init__()
        self.d_state = d_state
        self.d_ff = d_ff
        self.mixer = mixer
        self.d_kernel = d_kernel if (mixer and d_kernel is not None) else d_model

        self.scan = Scan_ewmul()
        self.scan_mixed = Scan_matewmul()

        self.in_proj = nn.Linear(d_model, 2 * d_ff, bias=True)
        self.out_proj = nn.Linear(d_ff, d_model, bias=True)

        # Half-life init for A
        h_min = max(1.0, steps / 8)
        h_max = max(h_min + 1.0, steps * 8)
        hs = torch.exp(torch.linspace(
            torch.log(torch.tensor(h_min, dtype=torch.float32)),
            torch.log(torch.tensor(h_max, dtype=torch.float32)),
            d_state
        ))  # [d_state]
        A_col = torch.exp(-torch.log(torch.tensor(2.0, dtype=torch.float32)) / hs)  # [d_state]
        A = A_col.unsqueeze(0).repeat(d_ff, 1)
        A = A * (1.0 + 0.01 * torch.randn_like(A))
        A = A.clamp(1e-4, 1.0 - 1e-4)
        self.A_logit = nn.Parameter(torch.logit(A))
        self.A_logit._no_weight_decay = True

        self.x_proj = nn.Linear(d_ff, 2 * d_state + d_ff, bias=True)

        if self.mixer:
            self.H_proj = nn.Linear(d_ff, d_state, bias=True)
            self.mix_scale_state = nn.Parameter(torch.tensor(-2.0))  # sigmoid≈0.12
            self.mix_scale_state._no_weight_decay = True
            self.mix_scale_R = nn.Parameter(torch.tensor(0.0))
            self.mix_scale_R._no_weight_decay = True
            self.F = nn.Parameter(torch.tensor(0.0))                 # precision decay
            self.F._no_weight_decay = True

            self.register_buffer("Y_init", torch.tensor(1e-2))
            self.kernel = CorrRQKernel(d_model, self.d_kernel)

    def forward(self, x: torch.Tensor, require_P: bool = False):
        """
        x: [B, L, V, d_model]
        returns:
          out: [B, L, V, d_model]
          P:   terminal covariance if requested and mixer=True
        """
        x_feat = x
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)      # [B, L, V, d_ff] each
        x = F.silu(x)

        x, P = self.ssm(x, x_feat, require_P=require_P)

        z = F.silu(0.5 * z)
        out = self.out_proj(x * z)
        return out, P

    def ssm(self, x: torch.Tensor, x_feat: torch.Tensor, require_P: bool = False):
        A = torch.sigmoid(self.A_logit)  # [d_ff, d_state]
        B_raw, C, D_raw = torch.split(self.x_proj(x), [self.d_state, self.d_state, self.d_ff], dim=-1)
        D = torch.tanh(D_raw)
        B = torch.tanh(B_raw)

        P_last = None
        if self.mixer:
            H = torch.tanh(self.H_proj(x))
            mix_x, P_last = self.mix_selective_scan(x, x_feat, A, B, C, D, H, require_P=require_P)
            x_base = self.selective_scan(x, A, B, C, D)
            mix_scale = torch.sigmoid(self.mix_scale_state)
            x = x_base * (1.0 - mix_scale) + mix_x * mix_scale
        else:
            x = self.selective_scan(x, A, B, C, D)

        return x, P_last

    def mix_selective_scan(self, x, x_feat, A, B, C, D, H, require_P: bool = False):
        """Mixer path: precision scan over inv(R), gain K, then selective scan with (I-K)/K splits."""
        nB, L, V, _ = x.shape
        A = A.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(nB, L, V, self.d_ff, self.d_state)

        Bx = B.unsqueeze(3) * x.unsqueeze(-1)   # [B, L, V, d_ff, d_state]
        Hx = H.unsqueeze(3) * x.unsqueeze(-1)   # [B, L, V, d_ff, d_state]

        # Kernel-derived measurement covariance (expects d_ff-width input)
        R_raw = self.kernel(x_feat.detach()).to(x.dtype)

        gate = (0.05 + 0.90 * torch.sigmoid(self.mix_scale_R)).to(x.dtype)
        I_V = torch.eye(V, device=x.device, dtype=x.dtype)
        R = gate * R_raw + (1.0 - gate) * I_V

        # Build inv(R) once (needed by precision scan); reuse for K via a solve on Y
        R_flat = rearrange(R, 'b l u v -> (b l) u v')
        inv_R_flat = chol_inv_psd(R_flat)

        f = (0.05 + 0.90 * torch.sigmoid(self.F)).to(x.dtype)

        # Precision scan: Y_t = f·Y_{t-1} + (1−f)·inv(R_t)
        inv_R_scan = rearrange(inv_R_flat, '(b l) u v -> b l 1 u v', b=nB, l=L) * (1.0 - f)
        F_scan     = f.expand(nB, L, 1, V, V)
        Y0_scan    = (self.Y_init.to(x.dtype) * I_V).expand(nB, 1, V, V)
        ys = self.scan(F_scan, inv_R_scan, Y0_scan).squeeze(2)  # [B, L, V, V]

        # Gain: K = Y^{-1} @ inv(R)  (no extra inverse; solve on Y)
        ys_flat = rearrange(ys, 'b l u v -> (b l) u v')
        K_flat = chol_solve_psd(ys_flat, inv_R_flat)
        K = rearrange(K_flat, '(b l) u v -> b l u v', b=nB, l=L).to(x.dtype)

        diff_IK = (I_V.expand(nB, L, V, V) - K).to(x.dtype)

        # Mix inputs then selective scan with K and (I-K)
        Bx_flat = rearrange(Bx, 'b l v d s -> b l v (d s)')
        Hx_flat = rearrange(Hx, 'b l v d s -> b l v (d s)')
        mix_Bx = torch.matmul(diff_IK, Bx_flat).reshape_as(Bx)
        mix_Hx = torch.matmul(K,      Hx_flat).reshape_as(Hx)

        hs = self.scan_mixed(A, mix_Bx + mix_Hx, diff_IK)      # [B, L, V, d_ff, d_state]
        out = (hs @ C.unsqueeze(-1)).squeeze(-1) + (D * x)  # [B, L, V, d_ff]

        P_last = None
        if require_P:
            ys_last = ys[:, -1, :, :]
            P_last = chol_inv_psd(ys_last)  # terminal covariance
        return out, P_last

    def selective_scan(self, x, A, B, C, D):
        A = A.unsqueeze(0).unsqueeze(0).unsqueeze(0)                 # [1,1,1,d_ff,d_state]
        BX = B.unsqueeze(3) * x.unsqueeze(-1)                        # [B,L,V,d_ff,d_state]
        hs = self.scan(A.expand_as(BX), BX)                         # [B,L,V,d_ff,d_state]
        out = (hs @ C.unsqueeze(-1)).squeeze(-1) + (D * x)           # [B,L,V,d_ff]
        return out
