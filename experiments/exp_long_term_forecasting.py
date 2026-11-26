"""
Long-term forecasting experiment implementation.

Sections:
- Build model and data loaders
- Train loop with early stopping and StepLR
- Validation and testing with EMA weights
"""
from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, EMA
import torch
import torch.nn as nn
from torch import optim
import os
import warnings
try:
    import torch.distributed as dist
except Exception:
    dist = None


warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.ema = EMA(self.model, decay=self.args.ema_decay)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        return model

    def _build_train_state(self, epoch, early_stopping, sch, use_ema_weights: bool = False):
        backup = None
        if use_ema_weights:
            backup = {
                k: v.detach().clone()
                for k, v in self.model.state_dict().items()
                if torch.is_floating_point(v)
            }
            self.ema.swap_inplace(self.model, backup)
        state = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'ema': {
                'decay': self.ema.decay,
                'shadow': {k: v.detach().clone().cpu() for k, v in self.ema.shadow.items()},
            },
        }
        if backup is not None:
            self.ema.restore_inplace(self.model, backup)
        return state

    def _make_param_groups(self):
        """Split params by weight decay and raise LR for mixer gate / gamma logits."""
        base_lr = float(self.args.lr)
        mixer_lr_ratio = float(getattr(self.args, "mixer_lr_ratio", 2.0))
        wd = float(self.args.weight_decay)

        decay, no_decay, high_lr = [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            # Global sigmoid scalars: freer movement via larger LR, no weight decay.
            if n.endswith("mix_state_logit") or n.endswith("gamma_logit"):
                high_lr.append(p)
            elif hasattr(p, "_no_weight_decay") and p._no_weight_decay:
                no_decay.append(p)
            elif n.endswith("bias") or "norm" in n.lower():
                no_decay.append(p)
            else:
                decay.append(p)

        param_groups = []
        if decay:
            param_groups.append(
                {"params": decay, "lr": base_lr, "weight_decay": wd, "lr_scale": 1.0}
            )
        if no_decay:
            param_groups.append(
                {"params": no_decay, "lr": base_lr, "weight_decay": 0.0, "lr_scale": 1.0}
            )
        if high_lr:
            param_groups.append(
                {
                    "params": high_lr,
                    "lr": base_lr * mixer_lr_ratio,
                    "weight_decay": 0.0,
                    "lr_scale": mixer_lr_ratio,
                }
            )
        return param_groups

    def _build_optimizer_and_loss(self):
        """Build optimizer with WD split + mixer_lr_ratio for mix_state_logit / gamma_logit."""
        param_groups = self._make_param_groups()
        opt = torch.optim.Adam(param_groups)

        loss_name = str(self.args.loss_fn).upper()
        if loss_name == "MAE":
            loss_fn = nn.L1Loss()
        elif loss_name == "SMOOTH_L1":
            loss_fn = nn.SmoothL1Loss(beta=self.args.beta)
        elif loss_name == "MSE":
            loss_fn = nn.MSELoss()
        else:
            print(f"Unknown loss: {loss_name}, using MSE")
            loss_fn = nn.MSELoss()

        if self.is_main_process():
            mixer_lr_ratio = float(getattr(self.args, "mixer_lr_ratio", 2.0))
            n_high = sum(
                len(g["params"]) for g in param_groups if g.get("lr_scale", 1.0) != 1.0
            )
            if n_high > 0:
                print(
                    f"mixer_lr_ratio={mixer_lr_ratio}: {n_high} param(s) "
                    f"(mix_state_logit / gamma_logit) at lr={self.args.lr * mixer_lr_ratio:g}"
                )
        return opt, loss_fn

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _unwrap_model(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    @staticmethod
    def _load_model_flexible(model: nn.Module, state_dict: dict):
        """
        Load a state_dict into model, handling DataParallel 'module.' prefixes.
        """
        target = model.module if hasattr(model, 'module') else model
        try:
            target.load_state_dict(state_dict)
            return
        except Exception:
            # Try stripping or adding 'module.' prefix to keys
            keys = list(state_dict.keys())
            if len(keys) == 0:
                raise
            if keys[0].startswith('module.'):
                new_sd = {k.replace('module.', '', 1): v for k, v in state_dict.items()}
            else:
                new_sd = {('module.' + k): v for k, v in state_dict.items()}
            target.load_state_dict(new_sd)

    def vali(self, vali_loader, vali_data=None):
        # Accumulate numerators/denominator to avoid bias from unequal last batch
        mse_num = 0.0
        mae_num = 0.0
        s1_num  = 0.0
        denom = 0
        self.model.eval()
        with torch.no_grad():
            # Swap EMA weights once for the whole validation pass
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_floating_point(v)}
            self.ema.swap_inplace(self.model, backup)
            for batch_x, batch_y in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x)
                # support models returning tuples/lists (e.g., (y, P, aux))
                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]
                outputs = outputs[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:]
                err = outputs - batch_y
                # Sum over all elements in this batch
                mse_num += err.pow(2).sum().item()
                mae_num += err.abs().sum().item()
                # Smooth L1 per-element sum (beta from args)
                s1_num  += torch.nn.functional.smooth_l1_loss(
                    outputs, batch_y, beta=self.args.beta, reduction='sum'
                ).item()
                denom   += err.numel()
            # Restore original weights after validation
            self.ema.restore_inplace(self.model, backup)
        # All-reduce across ranks if distributed
        if (dist is not None) and dist.is_available() and dist.is_initialized():
            device = self.device
            t = torch.tensor([mse_num, mae_num, s1_num, float(denom)], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            mse_num, mae_num, s1_num, denom = t.tolist()
        # Global mean over all elements
        total_mse_loss = mse_num / max(denom, 1)
        total_mae_loss = mae_num / max(denom, 1)
        total_s1_loss  = s1_num  / max(denom, 1)
        self.model.train()
        return total_mse_loss, total_mae_loss, total_s1_loss

    def train(self, setting):
        # Use loaders prepared by the base class
        train_loader = self._train_loader
        vali_loader  = self._val_loader
        test_loader  = self._test_loader

        path = os.path.join(self.args.ckpt_path, setting)
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=self.is_main_process())
        # Only rank-0 writes checkpoints
        try:
            early_stopping.enable_save = self.is_main_process()
        except Exception:
            pass
        criterion = self.loss_fn if hasattr(self, 'loss_fn') else nn.L1Loss()
        # Ensure optimizer has WD split + mixer_lr_ratio groups (rebuild if missing).
        opt = self.optimizer if hasattr(self, 'optimizer') else None
        if opt is None:
            self.optimizer, self.loss_fn = self._build_optimizer_and_loss()
            criterion = self.loss_fn
        sch = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=self.args.gamma)

        # Preserve the historical seeded DataLoader iteration order.
        next(iter(train_loader))

        loss_name = self.args.loss_fn.upper()

        for epoch in range(1, self.args.epochs+1):
            # Ensure different shuffles per epoch for DistributedSampler
            try:
                if hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(epoch)
            except Exception:
                pass
            # Track unbiased train loss: sum over elements / count
            train_num = 0.0
            train_den = 0

            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            for i, (batch_x, batch_y) in enumerate(train_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x)
                if isinstance(outputs, (tuple, list)):
                    # support models returning tuples/lists; use first element as prediction
                    y = outputs[0]
                else:
                    y = outputs

                y = y[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:]
                loss = criterion(y, batch_y)  # mean over all elements in batch
                # Accumulate unbiased training loss
                train_num += loss.item() * y.numel()
                train_den += y.numel()

                (loss / self.args.grad_accum).backward()
                if (i + 1) % self.args.grad_accum == 0:
                    # gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.5)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.ema.update(self.model)

            sch.step()
            for pg in self.optimizer.param_groups:
                floor = float(self.args.min_lr) * float(pg.get('lr_scale', 1.0))
                if pg.get('lr', 0.0) < floor:
                    pg['lr'] = floor

            train_loss = (train_num / max(train_den, 1)) if train_den > 0 else 0.

            vali_mse_loss, vali_mae_loss, vali_s1_loss = self.vali(vali_loader, self._val_data)
            test_mse_loss, test_mae_loss, test_s1_loss = self.vali(test_loader, self._test_data)
            if loss_name == 'MAE':
                vali_loss = vali_mae_loss
            elif loss_name == 'SMOOTH_L1':
                vali_loss = vali_s1_loss
            else:
                vali_loss = vali_mse_loss

            if self.is_main_process():
                print(
                    "Epoch: {0} | Train Loss {1:.5f} | Vali Loss {2:.5f} | Test MSE {3:.5f} MAE {4:.5f}".format(
                        epoch, train_loss, vali_loss, test_mse_loss, test_mae_loss
                    )
                )

            # Save the validation-selected checkpoint and its EMA weights.
            will_save = (
                early_stopping.best_score is None or
                (-vali_loss) >= early_stopping.best_score + early_stopping.delta
            )
            if will_save:
                state = self._build_train_state(epoch, early_stopping, sch, use_ema_weights=True)
                early_stopping(vali_loss, self.model, path, state)
            else:
                early_stopping(vali_loss, self.model, path, None)
            if early_stopping.early_stop:
                if self.is_main_process():
                    print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        if self.is_main_process():
            if not os.path.exists(best_model_path):
                # Fallback: save a full checkpoint if none was saved
                backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_floating_point(v)}
                self.ema.swap_inplace(self.model, backup)
                state = {
                    'epoch': epoch if 'epoch' in locals() else 0,
                    'model': self.model.state_dict(),
                    'ema': {
                        'decay': self.ema.decay,
                        'shadow': {k: v.detach().clone().cpu() for k, v in self.ema.shadow.items()},
                    },
                }
                torch.save(state, best_model_path)
                self.ema.restore_inplace(self.model, backup)
            # Load best checkpoint for returning model (weights only)
            ckpt = torch.load(best_model_path, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'model' in ckpt:
                self._load_model_flexible(self.model, ckpt['model'])
                # Rebuild EMA to match checkpoint
                self.ema = EMA(self.model, decay=ckpt.get('ema', {}).get('decay', self.ema.decay))
                if 'ema' in ckpt and 'shadow' in ckpt['ema']:
                    device = next(self.model.parameters()).device
                    self.ema.shadow = {k: v.to(device) for k, v in ckpt['ema']['shadow'].items()}
            else:
                self._load_model_flexible(self.model, ckpt)
                self.ema = EMA(self.model, decay=self.ema.decay)

        return self.model


    def test(self, setting, test=0):
        """Evaluate the validation-selected EMA checkpoint on the test split."""
        if test:
            path = os.path.join(self.args.ckpt_path, setting, 'checkpoint.pth')
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            self._load_model_flexible(self.model, state)
            self.ema = EMA(self.model, decay=self.args.ema_decay)
            if isinstance(ckpt, dict) and 'shadow' in ckpt.get('ema', {}):
                self.ema.shadow = {k: v.to(self.device) for k, v in ckpt['ema']['shadow'].items()}
        mse, mae, _ = self.vali(self._test_loader, self._test_data)
        if self.is_main_process():
            print(f"[test] mse:{mse}, mae:{mae}")
        return mse, mae
