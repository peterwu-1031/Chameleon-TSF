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
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import warnings
import numpy as np
import random


warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.ema = EMA(self.model, decay=0.995)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def vali(self, vali_data, vali_loader):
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
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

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
        # Global mean over all elements
        total_mse_loss = mse_num / max(denom, 1)
        total_mae_loss = mae_num / max(denom, 1)
        total_s1_loss  = s1_num  / max(denom, 1)
        self.model.train()
        return total_mse_loss, total_mae_loss, total_s1_loss

    def train(self, setting):
        # Use loaders prepared by the base class
        train_loader = getattr(self, '_train_loader')
        vali_loader  = getattr(self, '_val_loader')
        test_loader  = getattr(self, '_test_loader')

        warmup_epochs = self.args.warmup_epochs

        path = os.path.join(self.args.ckpt_path, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        criterion = getattr(self, 'loss_fn', nn.L1Loss())
        # split params to avoid decaying biases/norm
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if getattr(p, "_no_weight_decay", False):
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
        opt = getattr(self, 'optimizer', None)
        if opt is None:
            opt = optim.Adam(param_groups, lr=self.args.lr)
            self.optimizer = opt
        if warmup_epochs > 0:
            warmup_sch = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            main_sch = optim.lr_scheduler.StepLR(
                self.optimizer,
                self.args.step_size,
                self.args.gamma,
            )
            sch = optim.lr_scheduler.SequentialLR(
                self.optimizer,
                [warmup_sch, main_sch],
                milestones=[warmup_epochs],
            )
        else:
            sch = optim.lr_scheduler.StepLR(
                self.optimizer,
                self.args.step_size,
                self.args.gamma,
            )

        num_channels = next(iter(train_loader))[0].shape[-1]
        channel_dropout = self.args.channel_dropout > 0.0
        left_ch = int(num_channels * (1 - self.args.channel_dropout))

        # -----------------------
        # Resume from checkpoint if available
        # -----------------------
        start_epoch = 1
        ckpt_file = os.path.join(path, 'checkpoint.pth')
        if os.path.exists(ckpt_file):
            try:
                ckpt = torch.load(ckpt_file, map_location='cpu')
                if isinstance(ckpt, dict) and 'model' in ckpt:
                    self.model.load_state_dict(ckpt['model'])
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
                    self.model.load_state_dict(ckpt)
            except Exception:
                pass

        for epoch in range(start_epoch, self.args.epochs+1):
            # Track unbiased train loss: sum over elements / count
            train_num = 0.0
            train_den = 0

            self.model.train()
            self.optimizer.zero_grad()
            for i, (batch_x, batch_y) in enumerate(train_loader):

                if channel_dropout:
                    idx = torch.randperm(num_channels)[:left_ch]
                    batch_x = batch_x[:, :, idx]
                    batch_y = batch_y[:, :, idx]
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x)
                if isinstance(outputs, (tuple, list)):
                    # support models returning tuples/lists; use first element as prediction
                    y = outputs[0]
                else:
                    y = outputs

                y = y[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:].to(self.device)
                loss = criterion(y, batch_y)  # mean over all elements in batch
                # Accumulate unbiased training loss
                train_num += loss.item() * y.numel()
                train_den += y.numel()

                loss /= self.args.grad_accum
                loss.backward()
                if (i + 1) % self.args.grad_accum == 0:
                    # gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.ema.update(self.model)

            sch.step()
            if self.optimizer.param_groups[0]['lr'] < self.args.min_lr:
                self.optimizer.param_groups[0]['lr'] = self.args.min_lr

            train_loss = (train_num / max(train_den, 1)) if train_den > 0 else 0.0

            if epoch <= warmup_epochs:
                print("Epoch: {0} | Train Loss {1:.5f} | Warm-up".format(epoch, train_loss))
                continue

            vali_mse_loss, vali_mae_loss, vali_s1_loss = self.vali(None, vali_loader)
            test_mse_loss, test_mae_loss, test_s1_loss = self.vali(None, test_loader)
            loss_name = str(self.args.loss_fn).upper()
            if loss_name == 'MSE':
                vali_loss = vali_mse_loss
            elif loss_name == 'MAE':
                vali_loss = vali_mae_loss
            elif loss_name == 'SMOOTH_L1':
                vali_loss = vali_s1_loss
            else:
                vali_loss = vali_mse_loss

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
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        if not os.path.exists(best_model_path):
            # Fallback: save a full checkpoint if none was saved (e.g., all warmup)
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
        ckpt = torch.load(best_model_path, map_location='cpu')
        if isinstance(ckpt, dict) and 'model' in ckpt:
            self.model.load_state_dict(ckpt['model'])
            # Rebuild EMA to match checkpoint
            self.ema = EMA(self.model, decay=ckpt.get('ema', {}).get('decay', self.ema.decay))
            if 'ema' in ckpt and 'shadow' in ckpt['ema']:
                device = next(self.model.parameters()).device
                self.ema.shadow = {k: v.to(device) for k, v in ckpt['ema']['shadow'].items()}
        else:
            self.model.load_state_dict(ckpt)
            self.ema = EMA(self.model, decay=self.ema.decay)

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            ckpt_path = os.path.join(self.args.ckpt_path, setting, 'checkpoint.pth')
            ckpt = torch.load(ckpt_path, map_location='cpu')
            if isinstance(ckpt, dict) and 'model' in ckpt:
                self.model.load_state_dict(ckpt['model'])
                self.ema = EMA(self.model, decay=ckpt.get('ema', {}).get('decay', self.ema.decay))
                if 'ema' in ckpt and 'shadow' in ckpt['ema']:
                    device = next(self.model.parameters()).device
                    self.ema.shadow = {k: v.to(device) for k, v in ckpt['ema']['shadow'].items()}
            else:
                self.model.load_state_dict(ckpt)
                self.ema = EMA(self.model, decay=self.ema.decay)

        preds = []
        trues = []

        self.model.eval()
        with torch.no_grad():
            # Swap EMA weights once for the whole test pass
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_floating_point(v)}
            self.ema.swap_inplace(self.model, backup)
            for i, (batch_x, batch_y) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x)
                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]
                outputs = outputs[:, -self.args.pred_len:]
                batch_y = batch_y[:, -self.args.pred_len:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

            # Restore original weights after testing
            self.ema.restore_inplace(self.model, backup)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        
        if self.args.save_test_results:
            folder_path = './results/' + setting + '/'
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)

        return
