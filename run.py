import argparse
import os
import torch
import random
import numpy as np
from math import ceil
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast as Exp

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Time Series Forecasting')

    # -----------------------
    # Basic configuration
    # -----------------------
    parser.add_argument('--model_id', type=str, required=True, help='Unique run identifier (used in checkpoint names, logs, etc.)')
    parser.add_argument('--model', type=str, required=True, help='Model name key (Defined in Exp_basic.py)')

    # -----------------------
    # Data loading
    # -----------------------
    parser.add_argument('--dataset', type=str, default='ETTh1',
                        help='Dataset name (e.g., ETTh1, ETTm2)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to data file')
    parser.add_argument('--features', type=str, default='M',
                        help="Forecasting setup: [M, S, MS]; M=multi→multi, S=uni→uni, MS=multi→uni")
    parser.add_argument('--target', type=str, default='OT',
                        help='Target column name (used for S or MS)')
    parser.add_argument('--freq', type=str, default='h',
                        help="Time feature frequency (pandas offset alias). Options: s,t,h,d,b,w,m; also supports '15min', '3h', etc.")
    parser.add_argument('--ckpt_path', type=str, default='./checkpoints/',
                        help='Checkpoint directory')

    # -----------------------
    # Forecasting task shape
    # -----------------------
    parser.add_argument('--seq_len', type=int, required=True, help='Input sequence length (look-back)')
    parser.add_argument('--label_len', type=int, default=1, help='Additional label length') # not used in our settings
    parser.add_argument('--pred_len', type=int, required=True, help='Prediction horizon length')

    # -----------------------
    # Model definition (generic)
    # -----------------------
    parser.add_argument('--e_layers', type=int, default=1, help='Number of hidden layers (SFNN) or encoder blocks (Chameleon)')
    parser.add_argument('--dropout', type=float, default=0.0, help='Global dropout rate')
    parser.add_argument('--mixer', action='store_true', default=False, help='Use cross-channel/series mixing')
    parser.add_argument('--norm_len', type=int, default=None, help='Look-back length for de-mean/revin stats derivation; defaults to dataset period, <= seq_len')

    # -----------------------
    # SFNN extras
    # -----------------------
    parser.add_argument('--layernorm', action='store_true', default=False, help='Use LayerNorm in SFNN')
    parser.add_argument('--de_mean', action='store_true', default=False, help='De-mean the input sequence per batch, per channel/series')

    # -----------------------
    # Chameleon / SSM-related
    # -----------------------
    parser.add_argument('--revin', action='store_true', default=False, help='Use RevIN normalization')
    parser.add_argument('--revin_mean_jitter', type=float, default=0.1, help='RevIN mean noise scale (multiplies randn)')
    parser.add_argument('--revin_std_jitter', type=float, default=0.02, help='RevIN std log-noise scale (multiplies randn in exp)')
    parser.add_argument('--decompose', type=str, default='none', help='Decomposition mode: [none, ma, gaussian]')
    parser.add_argument('--decomp_kernel_size', type=int, default=None, help='Decomposition kernel size')
    parser.add_argument('--patch_len', type=int, default=48, help='Patch length')
    parser.add_argument('--patch_stride', type=int, default=None, help='Stride between patches; defaults to patch_len')
    parser.add_argument('--d_model', type=int, default=None, help='Token/embedding dimension; defaults to patch_len')
    parser.add_argument('--expand', type=float, default=1.0, help='Expansion ratio for Mamba')
    parser.add_argument('--d_state', type=int, default=None, help='Mamba hidden state dimension; defaults to ceil(seq_len / patch_len)')
    parser.add_argument('--d_mixer', type=int, default=None, help='Mamba mixer/channel-mixing dimension; defaults to d_model')
    parser.add_argument('--d_layers', type=int, default=0, help='Number of additional MLP blocks in decoder')
    parser.add_argument('--enc_dropout', type=float, default=None, help='Encoder dropout rate (applies to encoder blocks)')
    parser.add_argument('--embed_dropout', type=float, default=None, help='Embedding/patch dropout rate; defaults to enc_dropout')
    parser.add_argument('--mixer_topk', type=float, default=1.0, help='Top-K ratio for mixer sparsification (0,1]; 1.0 = dense, e.g. 0.1 = keep top 10%% off-diag per row')
    parser.add_argument('--amp', action='store_true', default=False, help='Enable mixed precision (bf16 autocast)')

    # -----------------------
    # Optimization & training
    # -----------------------
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience (epochs)')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Optimizer weight decay')
    parser.add_argument('--scheduler', type=str, default='step', help='LR scheduler: [step, cosine]')
    parser.add_argument('--step_size', type=int, default=1, help='StepLR step size (epochs)')
    parser.add_argument('--gamma', type=float, default=0.9, help='StepLR decay factor')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--grad_accum', type=int, default=1, help='Gradient accumulation steps (batches)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=5e-5, help='Minimum LR (for schedulers with floors)')
    parser.add_argument('--opt', type=str, default='Adam', help='Optimizer: [AdamW, Adam]')
    parser.add_argument('--loss_fn', type=str, default='MSE', help='Loss: [MSE, MAE, SMOOTH_L1]')
    parser.add_argument('--beta', type=float, default=0.0, help='Beta for SmoothL1Loss')
    parser.add_argument('--channel_dropout', type=float, default=0.0, help='Channel dropout rate')
    parser.add_argument('--drop_path', type=float, default=0.0, help='Stochastic depth rate (DropPath) for residual blocks (Chameleon decoder)')
    parser.add_argument('--resume', action='store_true', default=False, help='Resume training from checkpoint')
    parser.add_argument('--ema_decay', type=float, default=0.995, help='EMA decay for shadow weights')
    parser.add_argument('--save_test_results', action='store_true', default=False, help='Save test results to ./')
    parser.add_argument('--compile', action='store_true', default=False, help='Use torch.compile')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (Python/NumPy/PyTorch)')
    parser.add_argument('--deterministic', action='store_true', default=False, help='Enable fully deterministic (slower) kernels')

    args = parser.parse_args()

    # -----------------------
    # Reproducibility
    # -----------------------
    torch.backends.cudnn.benchmark = True
    if args.seed is not None:
        os.environ["PYTHONHASHSEED"] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if args.deterministic:
            # Enable full determinism (may slow down training)
            if torch.cuda.is_available():
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            except Exception:
                pass

    # -----------------------
    # Validate & normalize options
    # -----------------------
    args.label_len = args.seq_len

    # Derive dataset periods
    args.dataset = args.dataset.lower()
    if args.dataset in ('etth1', 'etth2', 'traffic', 'electricity'):
        period = 168     # weekly seasonality (hourly)
        decomp_kernel_size = 95
    elif args.dataset in ('solar', 'weather'):
        period = 144     # daily seasonality (10-min)
        decomp_kernel_size = 73
    elif args.dataset in ('ettm1', 'ettm2'):
        period = 96      # daily seasonality (15-min)
        decomp_kernel_size = 47
    elif args.dataset in ('ili'):
        period = 52      # annual seasonality (weekly)
        decomp_kernel_size = 27
    elif args.dataset in ('exchange'):
        period = 5       # weekly seasonality (daily(business day))
        decomp_kernel_size = 3
    else:
        raise ValueError(f"Unrecognized dataset: {args.dataset}")

    # Default RevIN normalization length → dataset period
    if args.norm_len is None:
        args.norm_len = period

    # Default decomposition kernel size → roughly 0.5~0.6 times of dataset period
    if args.decomp_kernel_size is None:
        args.decomp_kernel_size = decomp_kernel_size

    # Default patch stride → patch length
    if args.patch_stride is None:
        args.patch_stride = args.patch_len

    # Default token/embedding dimension → patch length
    if args.d_model is None:
        args.d_model = args.patch_len

    # Default Mamba hidden state dimension → sequence length after patching
    if args.d_state is None:
        args.d_state = max(1, ceil(args.seq_len / max(1, args.patch_len)))

    # Default Mamba kernel dimension → token/embedding dimension
    if args.d_mixer is None:
        args.d_mixer = args.d_model

    # Default encoder dropout rate → global dropout rate
    if args.enc_dropout is None:
        args.enc_dropout = args.dropout
    # Default embed dropout → encoder dropout
    if args.embed_dropout is None:
        args.embed_dropout = args.enc_dropout

    # -----------------------
    # Run experiment
    # -----------------------
    setting = f'{args.model_id}'

    exp = Exp(args)

    # Rank-0 only prints to avoid duplicates under DDP
    try:
        is_main = exp.is_main_process()
    except Exception:
        is_main = True

    seed = f'_seed{args.seed}' if args.seed is not None else ''
    if is_main:
        print(f'>>>>>>>start training : {setting}{seed}>>>>>>>>>>>>>>>>>>>>>>>>>>')
    exp.train(setting)
    if is_main:
        print(f'>>>>>>>testing : {setting}{seed}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    exp.test(setting)

