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
    parser.add_argument('--model', type=str, default='Chameleon', choices=['Chameleon'], help='Forecasting model')

    # -----------------------
    # Data loading
    # -----------------------
    parser.add_argument('--dataset', type=str, default='ETTh1',
                        help='Dataset name (e.g., ETTh1, ETTm2)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to data file')
    parser.add_argument('--ckpt_path', type=str, default='./checkpoints/',
                        help='Checkpoint directory')

    # -----------------------
    # Forecasting task shape
    # -----------------------
    parser.add_argument('--seq_len', type=int, required=True, help='Input sequence length (look-back)')
    parser.add_argument('--pred_len', type=int, required=True, help='Prediction horizon length')

    # -----------------------
    # Model definition (generic)
    # -----------------------
    parser.add_argument('--e_layers', type=int, default=1, help='Number of encoder blocks')
    parser.add_argument('--dropout', type=float, default=0.0, help='Global dropout rate')
    parser.add_argument(
        '--mixer',
        type=int,
        default=0,
        help=(
            'Number of first encoder layers that use the spatial mixer '
            '(0 = no measurement-update layers).'
        ),
    )
    parser.add_argument('--norm_len', type=int, default=None, help='RevIN statistics window length; defaults to seq_len')

    # -----------------------
    # Chameleon / SSM-related
    # -----------------------
    parser.add_argument('--revin', action='store_true', default=False, help='Use RevIN normalization')
    parser.add_argument('--revin_mean_jitter', type=float, default=0.1, help='RevIN mean noise scale (multiplies randn)')
    parser.add_argument('--revin_std_jitter', type=float, default=0.02, help='RevIN std log-noise scale (multiplies randn in exp)')
    parser.add_argument('--decompose', type=str, default='none', choices=['none', 'ma'], help='Moving-average decomposition')
    parser.add_argument('--decomp_kernel_size', type=int, default=None, help='Decomposition kernel size')
    parser.add_argument('--patch_len', type=int, default=48, help='Patch length')
    parser.add_argument('--patch_stride', type=int, default=None, help='Stride between patches; defaults to patch_len')
    parser.add_argument('--d_model', type=int, default=None, help='Token/embedding dimension; defaults to patch_len')
    parser.add_argument('--expand', type=float, default=1.0, help='Encoder FFN expansion ratio')
    parser.add_argument('--d_state', type=int, default=None, help='SSM hidden state dimension; defaults to ceil(seq_len / patch_len)')
    parser.add_argument('--d_mixer', type=int, default=None, help='Mixer/channel-mixing dimension; defaults to d_model')
    parser.add_argument(
        '--gdn_scan_mode',
        type=str,
        default='sequential',
        choices=['sequential', 'chunk'],
        help=(
            'Temporal scan backend for GatedDeltaNet: '
            '"sequential" is the original per-step matmul scan; '
            '"chunk" uses chunkwise WY gated-delta parallelization over time.'
        ),
    )
    parser.add_argument(
        '--gdn_chunk_size',
        type=int,
        default=0,
        help=(
            'Chunk length for --gdn_scan_mode chunk. '
            '0 (default) auto-selects from the number of patches: '
            'use L when L<=64 (no padding), else 64. '
            'A positive value is honored but capped at L.'
        ),
    )
    parser.add_argument('--enc_ffn', action='store_true', default=False, help='Enable FFN block in Chameleon encoder')
    parser.add_argument('--d_layers', type=int, default=0, help='Number of additional MLP blocks in decoder')
    parser.add_argument('--enc_dropout', type=float, default=None, help='Encoder dropout rate (applies to encoder blocks)')
    parser.add_argument('--embed_dropout', type=float, default=None, help='Embedding/patch dropout rate; defaults to enc_dropout')

    # -----------------------
    # Optimization & training
    # -----------------------
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience (epochs)')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Optimizer weight decay')
    parser.add_argument('--gamma', type=float, default=0.9, help='StepLR decay factor')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--grad_accum', type=int, default=1, help='Gradient accumulation steps (batches)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument(
        '--mixer_lr_ratio',
        type=float,
        default=2.0,
        help='LR multiplier for mixer scalars mix_state_logit and gamma_logit (default: 2.0)',
    )
    parser.add_argument(
        '--mix_state_logit',
        type=float,
        default=-2.0,
        help='Initial mix_state_logit (ω=sigmoid(logit); default -2.0 → ω≈0.119)',
    )
    parser.add_argument(
        '--gamma_logit',
        type=float,
        default=-2.0,
        help='Initial gamma_logit for Kalman cross-series coupling (γ=sigmoid(logit); default -2.0 → γ≈0.119)',
    )
    parser.add_argument('--min_lr', type=float, default=5e-5, help='Minimum LR (for schedulers with floors)')
    parser.add_argument('--loss_fn', type=str, default='MSE', help='Loss: [MSE, MAE, SMOOTH_L1]')
    parser.add_argument('--beta', type=float, default=0.0, help='Beta for SmoothL1Loss')
    parser.add_argument('--ema_decay', type=float, default=0.995, help='EMA decay for shadow weights')
    parser.add_argument('--compile', action='store_true', default=False, help='Use torch.compile')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (Python/NumPy/PyTorch)')
    parser.add_argument('--deterministic', action='store_true', help='Use strict deterministic kernels')

    parser.add_argument('--test_only', action='store_true', help='Evaluate the saved best checkpoint without training')

    args = parser.parse_args()

    # -----------------------
    # Reproducibility
    # -----------------------
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cudnn.benchmark = True
    if args.seed is not None:
        os.environ["PYTHONHASHSEED"] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    # -----------------------
    # Validate & normalize options
    # -----------------------

    # Normalize dataset key
    args.dataset = args.dataset.lower()

    # Default RevIN normalization length → full input window
    if args.norm_len is None:
        args.norm_len = args.seq_len

    # Default decomposition kernel size → patch_len - 1
    if args.decomp_kernel_size is None:
        args.decomp_kernel_size = args.patch_len - 1

    # Default patch stride → patch length
    if args.patch_stride is None:
        args.patch_stride = args.patch_len

    # Default token/embedding dimension → patch length
    if args.d_model is None:
        args.d_model = args.patch_len

    # Default temporal state dimension → sequence length after patching
    if args.d_state is None:
        args.d_state = max(1, ceil(args.seq_len / max(1, args.patch_len)))

    # Default correlation-factor width → token/embedding dimension
    if args.d_mixer is None:
        args.d_mixer = args.d_model

    # Validate the number of measurement-update layers
    args.mixer = int(args.mixer or 0)
    if args.mixer < 0:
        raise ValueError(f"--mixer must be >= 0, got {args.mixer}")
    if args.mixer > args.e_layers:
        print(
            f"[warn] --mixer={args.mixer} exceeds e_layers={args.e_layers}; "
            f"clamping to {args.e_layers}"
        )
        args.mixer = args.e_layers

    if args.gdn_chunk_size < 0:
        raise ValueError(f"--gdn_chunk_size must be >= 0 (0 = auto), got {args.gdn_chunk_size}")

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
    if is_main and not args.test_only:
        print(f'>>>>>>>start training : {setting}{seed}>>>>>>>>>>>>>>>>>>>>>>>>>>')
    if not args.test_only:
        exp.train(setting)
    if is_main:
        print(f'>>>>>>>testing : {setting}{seed}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    exp.test(setting, test=int(args.test_only))
