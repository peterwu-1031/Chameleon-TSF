"""
Long-term forecasting experiment implementation.

Sections:
- Build model and data loaders
- Train loop with early stopping and StepLR
- Eval/test with optional result saving
"""
from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, EMA
import torch
import torch.nn as nn
from torch import optim
import os
import warnings
import numpy as np
import random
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

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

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

    def vali(self, vali_loader):
        # Accumulate numerators/denominator to avoid bias from unequal last batch
        mse_num = 0.0
        mae_num = 0.0
        s1_num  = 0.0
        denom = 0
        self.model.eval()
        with torch.no_grad():
            amp_enabled = bool(self.args.amp and torch.cuda.is_available())
            amp_dtype = torch.bfloat16
            # Swap EMA weights once for the whole validation pass
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_floating_point(v)}
            self.ema.swap_inplace(self.model, backup)
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=amp_enabled):
                    outputs = self.model(batch_x)
                # support models returning tuples/lists (e.g., (y, P, aux))
                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]
                outputs = outputs[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:].to(self.device)

                err = outputs - batch_y
                # Sum over all elements in this batch
                mse_num += (err.pow(2).sum()).item()
                mae_num += (err.abs().sum()).item()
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
        # split params to avoid decaying biases/norm
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if hasattr(p, "_no_weight_decay") and p._no_weight_decay:
                no_decay.append(p)
            elif n.endswith("bias") or "norm" in n.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        param_groups = [
            {"params": decay, "weight_decay": self.args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

        # Prefer optimizer from base; fallback to Adam if not set
        opt = self.optimizer if hasattr(self, 'optimizer') else None
        if opt is None:
            opt = optim.Adam(param_groups, lr=self.args.lr)
            self.optimizer = opt
        scheduler_type = str(getattr(self.args, 'scheduler', 'step')).lower()
        if scheduler_type == 'cosine':
            sch = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.args.epochs,
                eta_min=getattr(self.args, 'min_lr', 1e-5),
            )
        else:
            sch = optim.lr_scheduler.StepLR(
                self.optimizer,
                self.args.step_size,
                self.args.gamma,
            )

        num_channels = next(iter(train_loader))[0].shape[-1]
        left_ch = int(num_channels * (1.0 - float(self.args.channel_dropout)))
        channel_dropout = left_ch < num_channels
        if channel_dropout:
            assert left_ch >= 2, "Less than 2 channels left. Reduce channel dropout or turn off the mixer."

        # -----------------------
        # Resume from checkpoint if available
        # -----------------------
        start_epoch = 1
        ckpt_file = os.path.join(path, 'checkpoint.pth')
        if self.args.resume and os.path.exists(ckpt_file):
            try:
                ckpt = torch.load(ckpt_file, map_location='cpu', weights_only=False)
                if isinstance(ckpt, dict) and 'model' in ckpt:
                    self._load_model_flexible(self.model, ckpt['model'])
                    if 'optimizer' in ckpt and ckpt['optimizer'] is not None:
                        self.optimizer.load_state_dict(ckpt['optimizer'])
                    if 'scheduler' in ckpt and ckpt['scheduler'] is not None:
                        try:
                            sch.load_state_dict(ckpt['scheduler'])
                        except Exception:
                            pass
                    if 'ema' in ckpt and isinstance(ckpt['ema'], dict) and 'shadow' in ckpt['ema']:
                        self.ema.decay = ckpt['ema'].get('decay', self.ema.decay)
                        device = next(self.model.parameters()).device
                        self.ema.shadow = {k: v.to(device) for k, v in ckpt['ema']['shadow'].items()}
                    if 'early_stopping' in ckpt and isinstance(ckpt['early_stopping'], dict):
                        es = ckpt['early_stopping']
                        early_stopping.best_score = es.get('best_score', early_stopping.best_score)
                        early_stopping.val_loss_min = es.get('val_loss_min', early_stopping.val_loss_min)
                        early_stopping.counter = es.get('counter', early_stopping.counter)
                    if 'rng' in ckpt and isinstance(ckpt['rng'], dict):
                        try:
                            if 'python' in ckpt['rng'] and ckpt['rng']['python'] is not None:
                                random.setstate(ckpt['rng']['python'])
                            if 'numpy' in ckpt['rng'] and ckpt['rng']['numpy'] is not None:
                                np.random.set_state(ckpt['rng']['numpy'])
                            if 'torch' in ckpt['rng'] and ckpt['rng']['torch'] is not None:
                                torch.set_rng_state(ckpt['rng']['torch'])
                            if 'cuda' in ckpt['rng'] and ckpt['rng']['cuda'] is not None and torch.cuda.is_available():
                                torch.cuda.set_rng_state_all(ckpt['rng']['cuda'])
                        except Exception:
                            pass
                    start_epoch = int(ckpt.get('epoch', 0)) + 1
                else:
                    # Legacy weights-only checkpoint; load weights and start fresh for optimizer/scheduler
                    self._load_model_flexible(self.model, ckpt)
            except Exception:
                pass

        amp_enabled = bool(self.args.amp and torch.cuda.is_available())
        amp_dtype = torch.bfloat16

        for epoch in range(start_epoch, self.args.epochs+1):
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

                # Channel dropout via slicing for training (reduces memory/compute)
                if channel_dropout:
                    # Random subset of channels
                    idx = torch.randperm(num_channels)[:left_ch]
                    batch_x = batch_x[:, :, idx]
                    batch_y = batch_y[:, :, idx]
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=amp_enabled):
                    outputs = self.model(batch_x)
                if isinstance(outputs, (tuple, list)):
                    # support models returning tuples/lists; use first element as prediction
                    y = outputs[0]
                else:
                    y = outputs

                y = y[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:].to(self.device)
                with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=amp_enabled):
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
                if pg.get('lr', 0.0) < self.args.min_lr:
                    pg['lr'] = self.args.min_lr

            train_loss = (train_num / max(train_den, 1)) if train_den > 0 else 0.

            vali_mse_loss, vali_mae_loss, vali_s1_loss = self.vali(vali_loader)
            test_mse_loss, test_mae_loss, test_s1_loss = self.vali(test_loader)
            loss_name = str(self.args.loss_fn).upper()
            if loss_name == 'MSE':
                vali_loss = vali_mse_loss
            elif loss_name == 'MAE':
                vali_loss = vali_mae_loss
            elif loss_name == 'SMOOTH_L1':
                vali_loss = vali_s1_loss
            else:
                vali_loss = vali_mse_loss

            if self.is_main_process():
                print("Epoch: {0} | Train Loss {1:.5f} | Vali Loss {2:.5f} | Test MSE {3:.5f} MAE {4:.5f}".format(epoch, train_loss, vali_loss, test_mse_loss, test_mae_loss))

            # Save EMA weights in checkpoint when improving
            will_save = (
                early_stopping.best_score is None or
                (-vali_loss) >= early_stopping.best_score + early_stopping.delta
            )
            if will_save:
                backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_floating_point(v)}
                self.ema.swap_inplace(self.model, backup)
                # Prepare comprehensive checkpoint state
                state = {
                    'epoch': epoch,
                    'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': sch.state_dict() if hasattr(sch, 'state_dict') else None,
                    'ema': {
                        'decay': self.ema.decay,
                        'shadow': {k: v.detach().clone().cpu() for k, v in self.ema.shadow.items()},
                    },
                    'early_stopping': {
                        'best_score': early_stopping.best_score,
                        'val_loss_min': early_stopping.val_loss_min,
                        'counter': early_stopping.counter,
                        'delta': early_stopping.delta,
                    },
                    'args': vars(self.args),
                    'rng': {
                        'python': random.getstate(),
                        'numpy': np.random.get_state(),
                        'torch': torch.get_rng_state(),
                        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    },
                }
                early_stopping(vali_loss, self.model, path, state)
                self.ema.restore_inplace(self.model, backup)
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
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': sch.state_dict() if hasattr(sch, 'state_dict') else None,
                    'ema': {
                        'decay': self.ema.decay,
                        'shadow': {k: v.detach().clone().cpu() for k, v in self.ema.shadow.items()},
                    },
                    'early_stopping': {
                        'best_score': early_stopping.best_score,
                        'val_loss_min': early_stopping.val_loss_min,
                        'counter': early_stopping.counter,
                        'delta': early_stopping.delta,
                    },
                    'args': vars(self.args),
                    'rng': {
                        'python': random.getstate(),
                        'numpy': np.random.get_state(),
                        'torch': torch.get_rng_state(),
                        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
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
        test_data, test_loader = self._get_data(flag='test')
        if test:
            if self.is_main_process():
                print('loading model')
            ckpt_path = os.path.join(self.args.ckpt_path, setting, 'checkpoint.pth')
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'model' in ckpt:
                self._load_model_flexible(self.model, ckpt['model'])
                self.ema = EMA(self.model, decay=ckpt.get('ema', {}).get('decay', self.ema.decay))
                if 'ema' in ckpt and 'shadow' in ckpt['ema']:
                    device = next(self.model.parameters()).device
                    self.ema.shadow = {k: v.to(device) for k, v in ckpt['ema']['shadow'].items()}
            else:
                self._load_model_flexible(self.model, ckpt)
                self.ema = EMA(self.model, decay=self.ema.decay)

        # In DDP, aggregate metrics via vali() and print on rank-0
        self.model.eval()
        with torch.no_grad():
            vmse, vmae, vs1 = self.vali(test_loader)
        if self.is_main_process():
            print(f"[test] mse:{vmse}, mae:{vmae}")
        return
