"""
Lightweight sequential scan kernels optimized for torch.compile, plus utilities.

Classes:
- Scan_ewmul: elementwise A over features, no cross-series K.
- Scan_matewmul: elementwise A with cross-series K over V.
- Scan_matmul: per-series SxS mixer, no cross-series K.
- Scan_matmatmul: per-series SxS mixer with cross-series K.
- RAdamW: Rectified Adam with decoupled weight decay (AdamW-style)
- EarlyStopping: validation-loss monitor that saves the best checkpoint
- Decompose: decompose a series into (residual, trend) via smoothing over time
- WeightedRegressionLoss: Weighted MAE or MSE for (pred, target) of shape [B, H, V]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer
from math import sqrt
from typing import Optional, Tuple

class Scan_ewmul(nn.Module):
    """
    Fully vectorized scan for h_t = A_t * h_{t-1} + X_t (elementwise over all features).
    Shapes:
      A, X   : (B, L, D1, D2, M)
      H_init : (B, D1, D2, M) or None
      return : (B, L, D1, D2, M)
    """

    def __init__(self, eps: float = 0.0):
        super().__init__()
        self.eps = eps  # optional numerical guard for divisions when products hit 0

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor | None = None) -> torch.Tensor:
        # Flatten features to maximize vectorization
        B, L, *feat = A.shape
        F = 1
        for d in feat: F *= d
        a = A.reshape(B, L, F)
        x = X.reshape(B, L, F)

        # Exclusive cumprod trick:
        # For t>=0: P_t = prod_{i=0..t} a_i
        # Closed-form: h_t = P_t * (h_(-1) + sum_{k=0..t} x_k / P_k)
        P = torch.cumprod(a, dim=1)  # (B,L,F)

        if H_init is None:
            h0 = torch.zeros(B, F, dtype=X.dtype, device=X.device)
        else:
            h0 = H_init.reshape(B, F)

        # Safe division when products can be zero:
        if self.eps > 0:
            P_safe = P.clamp_min(self.eps)
            y = x / P_safe
        else:
            # Let PyTorch handle inf/NaN gradients if zeros appear; often fine with learned a in (0,1)
            y = x / P

        c = torch.cumsum(y, dim=1)                   # (B,L,F)
        H = P * (h0.unsqueeze(1) + c)                # (B,L,F)
        return H.reshape(B, L, *feat)


class Scan_matewmul(nn.Module):
    """
    Fast block-engine scan with cross-series mixing:
        y_t = a_t ⊙ h_{t-1}          # (B,V,F)
        z_t = K_t @ y_t              # (B,V,F)  mix over V
        h_t = z_t + x_t

    Shapes:
      A, X   : (B, L, V, D, S)  -> F = D*S
      K      : (B, L, V, V)
      H_init : (B, V, D, S) or None
      return : (B, L, V, D, S)

    Notes:
      - Designed to be torch.compile-friendly to erase Python overhead.
      - Uses batched bmm over (B,V,V) × (B,V,F) without (V·F)^2 materialization.
      - Optional feature_chunk to reduce working-set size when F is large.
    """

    def __init__(self, feature_chunk: int | None = None):
        super().__init__()
        self.feature_chunk = feature_chunk

    def forward(self, A: torch.Tensor, X: torch.Tensor, K: torch.Tensor,
                H_init: torch.Tensor | None = None,
                feature_chunk: int | None = None) -> torch.Tensor:
        B, L, V, D, S = A.shape
        F = D * S

        a = A.reshape(B, L, V, F).contiguous()     # (B,L,V,F)
        x = X.reshape(B, L, V, F).contiguous()     # (B,L,V,F)
        K = K.contiguous()                          # (B,L,V,V)

        if H_init is None:
            h_prev = torch.zeros(B, V, F, dtype=X.dtype, device=X.device)
        else:
            h_prev = H_init.reshape(B, V, F).contiguous()

        H = torch.empty(B, L, V, F, dtype=X.dtype, device=X.device)

        # Decide chunk
        fc = feature_chunk if feature_chunk is not None else self.feature_chunk
        if fc is None or fc >= F:
            # Single pass path (fastest when F fits comfortably)
            for t in range(L):
                y = a[:, t] * h_prev                       # (B,V,F)
                z = torch.bmm(K[:, t], y)                  # (B,V,F)
                h = z + x[:, t]
                H[:, t] = h
                h_prev = h
        else:
            # Chunk over features to reduce activation footprint
            for t in range(L):
                y_t = torch.empty_like(h_prev)
                # elementwise scale is cheap; do it chunked anyway to keep cache locality
                for f0 in range(0, F, fc):
                    f1 = min(F, f0 + fc)
                    y_t[:, :, f0:f1] = a[:, t, :, f0:f1] * h_prev[:, :, f0:f1]
                # One bmm per chunk
                h_t = torch.empty_like(h_prev)
                for f0 in range(0, F, fc):
                    f1 = min(F, f0 + fc)
                    h_t[:, :, f0:f1] = torch.bmm(K[:, t], y_t[:, :, f0:f1]) + x[:, t, :, f0:f1]
                H[:, t] = h_t
                h_prev = h_t

        return H.reshape(B, L, V, D, S)


class Scan_matmul(nn.Module):
    """
    Fast time scan (sequential in t, but Python overhead is compilable away):
        h_t = A_t @ h_{t-1} + x_t

    Shapes:
      A      : (B, L, V, S, S)
      X      : (B, L, V, S, D)
      H_init : (B, V, S, D) or None
      return : (B, L, V, S, D)

    Notes:
      - Uses high-throughput torch.matmul; no materialization over D.
      - Torch.compile will capture the loop and remove Python per-step overhead.
    """

    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor | None = None) -> torch.Tensor:
        B, L, V, S, _ = A.shape
        D = X.size(-1)

        A = A.contiguous()
        X = X.contiguous()

        if H_init is None:
            h_prev = torch.zeros(B, V, S, D, dtype=X.dtype, device=X.device)
        else:
            h_prev = H_init.contiguous()

        H = torch.empty(B, L, V, S, D, dtype=X.dtype, device=X.device)

        # Single tight loop; compile your model to erase Python overhead.
        for t in range(L):
            # (B,V,S,S) @ (B,V,S,D) -> (B,V,S,D)
            y = torch.matmul(A[:, t], h_prev)
            h = y + X[:, t]
            H[:, t] = h
            h_prev = h

        return H


class Scan_matmatmul(nn.Module):
    """
    Fast time scan with SxS mixers + cross-series K:
        y_t = A_t @ h_{t-1}                      # (B,V,S,D)
        z_t = K_t @ y_t   over V (broadcast over S×D)
        h_t = z_t + x_t

    Shapes:
      A : (B, L, V, S, S)
      K : (B, L, V, V)
      X : (B, L, V, S, D)
      H_init : (B, V, S, D) or None
      return : (B, L, V, S, D)

    Args:
      feat_chunk: optional int to chunk F=S*D during the K paths to cap working-set size.
    """

    def __init__(self, feat_chunk: int | None = None):
        super().__init__()
        self.feat_chunk = feat_chunk

    def forward(self, A: torch.Tensor, X: torch.Tensor, K: torch.Tensor,
                H_init: torch.Tensor | None = None,
                feat_chunk: int | None = None) -> torch.Tensor:
        B, L, V, S, _ = A.shape
        D = X.size(-1)
        F = S * D

        A = A.contiguous()
        K = K.contiguous()
        X = X.contiguous()

        if H_init is None:
            h_prev = torch.zeros(B, V, S, D, dtype=X.dtype, device=X.device)
        else:
            h_prev = H_init.contiguous()

        H = torch.empty(B, L, V, S, D, dtype=X.dtype, device=X.device)

        fc = self.feat_chunk if feat_chunk is None else feat_chunk

        if fc is None or fc >= F:
            # Fused path: reshape (B,V,S,D) -> (B,F,V), apply K^T, reshape back.
            for t in range(L):
                y = torch.matmul(A[:, t], h_prev)                           # (B,V,S,D)
                Y = y.permute(0, 2, 3, 1).reshape(B, F, V)                  # (B,F,V)
                Z = torch.bmm(Y, K[:, t].transpose(1, 2))                   # (B,F,V)
                z = Z.reshape(B, S, D, V).permute(0, 3, 1, 2).contiguous()  # (B,V,S,D)
                h = z + X[:, t]
                H[:, t] = h
                h_prev = h
        else:
            # Feature-chunked: operate on Y_flat in F-slices to bound working set
            for t in range(L):
                y = torch.matmul(A[:, t], h_prev)                           # (B,V,S,D)
                Y_flat = y.permute(0, 2, 3, 1).reshape(B, F, V).contiguous()# (B,F,V)
                Z_flat = torch.empty_like(Y_flat)                           # (B,F,V)
                KT = K[:, t].transpose(1, 2).contiguous()                   # (B,V,V)
                for f0 in range(0, F, fc):
                    f1 = min(F, f0 + fc)
                    Z_flat[:, f0:f1, :] = torch.bmm(Y_flat[:, f0:f1, :], KT)  # (B,cF,V)
                z = Z_flat.reshape(B, S, D, V).permute(0, 3, 1, 2).contiguous()
                h = z + X[:, t]
                H[:, t] = h
                h_prev = h

        return H


# ------------------------
# Moved utility components
# ------------------------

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
                sigma_eff = float(self.sigma) if self.sigma is not None else ((K - 1) / (12.0**0.5))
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


class WeightedRegressionLoss(nn.Module):
    """
    Weighted MAE or MSE for (pred, target) of shape [B, H, V].
    weight: None | scalar | (H,) | (V,) | (H, V) | broadcastable to [B, H, V].
    """
    def __init__(self, kind: str = "mae", eps: float = 1e-8):
        super().__init__()
        assert kind in {"mae", "mse"}
        self.kind = kind
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,      # [B, H, V]
        target: torch.Tensor,    # [B, H, V]
        weight: torch.Tensor | None = None,  # optional broadcastable weight
    ) -> torch.Tensor:
        err = pred - target
        base = err.abs() if self.kind == "mae" else err.pow(2)   # [B, H, V]

        if weight is None:
            w = torch.ones_like(base)
        else:
            w = torch.as_tensor(weight, dtype=base.dtype, device=base.device)
            w = torch.broadcast_to(w, base.shape)

        # weighted mean over H and V, then mean over batch
        num = (base * w).sum(dim=(1, 2))
        den = w.sum(dim=(1, 2)).clamp_min(self.eps)
        per_sample = num / den
        return per_sample.mean()
