"""
Lightweight sequential scan kernels optimized for torch.compile, plus utilities.

Classes:
- Scan_ewmul: elementwise A over features, no cross-series K.
- Scan_matewmul: elementwise A with cross-series K over V.
- Scan_matmul: per-series SxS mixer, no cross-series K.
- Scan_matmatmul: per-series SxS mixer with cross-series K.
- EarlyStopping: validation-loss monitor that saves the best checkpoint
- EMA: Exponential Moving Average for model weights
"""

import numpy as np
import os
import torch
import torch.nn as nn


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped in DataParallel/DDP; else the model itself."""
    return getattr(model, 'module', model)

class Scan_ewmul(nn.Module):
    """
    Fully vectorized scan for h_t = A_t * h_{t-1} + X_t (elementwise over all features).
    Shapes:
      A, X   : (B, L, D1, D2, M)
      H_init : (B, D1, D2, M) or None
      return : (B, L, D1, D2, M)
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps  # optional numerical guard for divisions when products hit 0

    def forward(self, A: torch.Tensor, X: torch.Tensor, H_init: torch.Tensor | None = None) -> torch.Tensor:
        # Flatten features to maximize vectorization
        B, L, *feat = A.shape
        F = 1
        for d in feat: F *= d
        a = A.reshape(B, L, F)
        x = X.reshape(B, L, F)

        # Exclusive cumprod trick (compute in fp32 for stability):
        # For t>=0: P_t = prod_{i=0..t} a_i
        # Closed-form: h_t = P_t * (h_(-1) + sum_{k=0..t} x_k / P_k)
        P = torch.cumprod(a, dim=1)  # (B,L,F)

        if H_init is None:
            h0 = torch.zeros(B, F, dtype=X.dtype, device=X.device)
        else:
            h0 = H_init.reshape(B, F)

        # Safe division when products can be zero:
        if self.eps > 0:
            y = x / P.clamp_min(self.eps)
        else:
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

        a = A.reshape(B, L, V, F).contiguous()   # (B,L,V,F)
        x = X.reshape(B, L, V, F).contiguous()   # (B,L,V,F)
        K = K.contiguous()                       # (B,L,V,V)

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


class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0, enable_save: bool = True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.enable_save = enable_save

    def __call__(self, val_loss, model, path, state: dict | None = None):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, state)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, state)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path, state: dict | None = None):
        if not self.enable_save:
            # Skip disk IO on non-main ranks; still track current best
            self.val_loss_min = val_loss
            return
        os.makedirs(path, exist_ok=True)
        if not os.path.isdir(path):
            raise RuntimeError(f"Checkpoint path exists but is not a directory: {path}")
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        # Save full training state if provided; otherwise save unwrapped model weights
        save_obj = state if state is not None else _unwrap_model(model).state_dict()
        torch.save(save_obj, os.path.join(path, 'checkpoint.pth'))
        self.val_loss_min = val_loss


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        # keep same keys as model.state_dict; tensors on same device
        with torch.no_grad():
            self.shadow = {k: v.detach().clone()
                           for k, v in model.state_dict().items()
                           if torch.is_floating_point(v)}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow and torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap_inplace(self, model, backup):
        """Copy EMA weights into model parameters IN-PLACE (preserves storage)."""
        for k, v in model.state_dict().items():
            if k in self.shadow and torch.is_floating_point(v):
                backup[k].copy_(v)                 # save current
                v.copy_(self.shadow[k])            # overwrite with EMA

    @torch.no_grad()
    def restore_inplace(self, model, backup):
        """Restore original weights IN-PLACE."""
        for k, v in model.state_dict().items():
            if k in backup and torch.is_floating_point(v):
                v.copy_(backup[k])
