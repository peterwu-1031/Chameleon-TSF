import argparse
import numpy as np
import torch
import os
import sys

# Ensure project root is on sys.path when running this script directly
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..'))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from data_provider.data_factory import data_provider


def derive_defaults(args):
    # Dataset-specific defaults (mirrors run.py)
    ds = args.dataset.lower()
    args.dataset = ds
    if ds in ("etth1", "etth2", "traffic", "electricity"):
        period = 168
    elif ds in ("solar", "weather"):
        period = 144
    elif ds in ("ettm1", "ettm2"):
        period = 96
    elif ds in ("ili"):
        period = 52
    elif ds in ("exchange"):
        period = 5
    else:
        raise ValueError(f"Unrecognized dataset: {args.dataset}")

    if args.norm_len is None:
        args.norm_len = period

    # Label length to match look-back by default
    if args.label_len is None:
        args.label_len = args.seq_len


@torch.no_grad()
def compute_stats(loader, norm_len: int):
    sum_x = None
    sumsq_x = None
    sum_y = None
    sumsq_y = None
    total_x = 0
    total_y = 0

    for batch_x, batch_y in loader:
        # shapes: batch_x (B, Lx, V), batch_y (B, Ly, V)
        bx = batch_x.float()
        by = batch_y.float()

        bx_tail = bx[:, -norm_len:, :]
        by_tail = by  # use entire batch_y

        Vx = bx_tail.shape[-1]
        Vy = by_tail.shape[-1]

        flat_x = bx_tail.reshape(-1, Vx)
        flat_y = by_tail.reshape(-1, Vy)

        sx = flat_x.sum(dim=0)
        ssx = (flat_x * flat_x).sum(dim=0)
        sy = flat_y.sum(dim=0)
        ssy = (flat_y * flat_y).sum(dim=0)

        if sum_x is None:
            sum_x, sumsq_x = sx, ssx
            sum_y, sumsq_y = sy, ssy
        else:
            sum_x = sum_x + sx
            sumsq_x = sumsq_x + ssx
            sum_y = sum_y + sy
            sumsq_y = sumsq_y + ssy

        total_x += flat_x.size(0)
        total_y += flat_y.size(0)

    # Compute mean/var per channel (V,)
    eps = 1e-12
    mean_x = sum_x / max(total_x, 1)
    var_x = (sumsq_x / max(total_x, 1)) - mean_x * mean_x
    std_x = var_x.clamp_min(eps).sqrt()

    mean_y = sum_y / max(total_y, 1)
    var_y = (sumsq_y / max(total_y, 1)) - mean_y * mean_y
    std_y = var_y.clamp_min(eps).sqrt()

    return (
        mean_x.cpu().numpy(), var_x.clamp_min(0).cpu().numpy(), std_x.cpu().numpy(),
        mean_y.cpu().numpy(), var_y.clamp_min(0).cpu().numpy(), std_y.cpu().numpy(),
    )


@torch.no_grad()
def compute_ratio_stats(loader, norm_len: int):
    """
    For each sample, compute per-channel ratios:
      ratio_mean = mean_y / mean_x_tail(norm_len)
      ratio_std  = std_y  / std_x_tail(norm_len)
    Then summarize per-sample by taking mean and std across channels.
    Returns four 1D numpy arrays (one entry per sample in the split):
      mean_ratio_mu, mean_ratio_sd, std_ratio_mu, std_ratio_sd
    """
    eps = 1e-12
    mean_ratio_mu_list = []
    mean_ratio_sd_list = []
    std_ratio_mu_list  = []
    std_ratio_sd_list  = []

    for batch_x, batch_y in loader:
        bx = batch_x.float()
        by = batch_y.float()

        bx_tail = bx[:, -norm_len:, :]

        mean_x = bx_tail.mean(dim=1)                       # (B, V)
        std_x  = bx_tail.std(dim=1, unbiased=False)        # (B, V)
        mean_y = by.mean(dim=1)                            # (B, V)
        std_y  = by.std(dim=1, unbiased=False)             # (B, V)

        denom_mean = mean_x.abs().clamp_min(eps)
        denom_std  = std_x.clamp_min(eps)

        ratio_mean = mean_y / denom_mean                   # (B, V)
        ratio_std  = std_y / denom_std                     # (B, V)

        mean_ratio_mu = ratio_mean.mean(dim=1)             # (B,)
        mean_ratio_sd = ratio_mean.std(dim=1, unbiased=False)
        std_ratio_mu  = ratio_std.mean(dim=1)
        std_ratio_sd  = ratio_std.std(dim=1, unbiased=False)

        mean_ratio_mu_list.append(mean_ratio_mu.cpu())
        mean_ratio_sd_list.append(mean_ratio_sd.cpu())
        std_ratio_mu_list.append(std_ratio_mu.cpu())
        std_ratio_sd_list.append(std_ratio_sd.cpu())

    mean_ratio_mu_arr = torch.cat(mean_ratio_mu_list, dim=0).numpy()
    mean_ratio_sd_arr = torch.cat(mean_ratio_sd_list, dim=0).numpy()
    std_ratio_mu_arr  = torch.cat(std_ratio_mu_list,  dim=0).numpy()
    std_ratio_sd_arr  = torch.cat(std_ratio_sd_list,  dim=0).numpy()

    return mean_ratio_mu_arr, mean_ratio_sd_arr, std_ratio_mu_arr, std_ratio_sd_arr


@torch.no_grad()
def compute_ratio_channel_avgs(loader, norm_len: int):
    """
    Compute channel-wise averages of per-sample ratios across the dataset:
      avg_mean_ratio_per_channel = average over samples of (mean_y / mean_x_tail)
      avg_std_ratio_per_channel  = average over samples of (std_y  / std_x_tail)
    Returns two numpy arrays of shape (V,).
    """
    eps = 1e-12
    sum_mean_ratio = None
    sumsq_mean_ratio = None
    sum_std_ratio = None
    sumsq_std_ratio = None
    total_samples = 0

    for batch_x, batch_y in loader:
        bx = batch_x.float()
        by = batch_y.float()

        bx_tail = bx[:, -norm_len:, :]

        mean_x = bx_tail.mean(dim=1)                       # (B, V)
        std_x  = bx_tail.std(dim=1, unbiased=False)        # (B, V)
        mean_y = by.mean(dim=1)                            # (B, V)
        std_y  = by.std(dim=1, unbiased=False)             # (B, V)

        denom_mean = mean_x.abs().clamp_min(eps)
        denom_std  = std_x.clamp_min(eps)

        ratio_mean = mean_y / denom_mean                   # (B, V)
        ratio_std  = std_y / denom_std                     # (B, V)

        # Sum over batch dimension
        batch_sum_mean = ratio_mean.sum(dim=0)             # (V,)
        batch_sumsq_mean = (ratio_mean * ratio_mean).sum(dim=0)
        batch_sum_std  = ratio_std.sum(dim=0)              # (V,)
        batch_sumsq_std  = (ratio_std * ratio_std).sum(dim=0)

        if sum_mean_ratio is None:
            sum_mean_ratio = batch_sum_mean
            sumsq_mean_ratio = batch_sumsq_mean
            sum_std_ratio  = batch_sum_std
            sumsq_std_ratio  = batch_sumsq_std
        else:
            sum_mean_ratio = sum_mean_ratio + batch_sum_mean
            sumsq_mean_ratio = sumsq_mean_ratio + batch_sumsq_mean
            sum_std_ratio  = sum_std_ratio + batch_sum_std
            sumsq_std_ratio  = sumsq_std_ratio + batch_sumsq_std

        total_samples += ratio_mean.size(0)

    denom = max(total_samples, 1)
    avg_mean_ratio = (sum_mean_ratio / denom)
    avg_std_ratio  = (sum_std_ratio  / denom)
    var_mean_ratio = (sumsq_mean_ratio / denom) - avg_mean_ratio * avg_mean_ratio
    var_std_ratio  = (sumsq_std_ratio  / denom) - avg_std_ratio  * avg_std_ratio
    std_mean_ratio = var_mean_ratio.clamp_min(1e-12).sqrt().cpu().numpy()
    std_std_ratio  = var_std_ratio.clamp_min(1e-12).sqrt().cpu().numpy()
    return avg_mean_ratio.cpu().numpy(), std_mean_ratio, avg_std_ratio.cpu().numpy(), std_std_ratio


def main():
    parser = argparse.ArgumentParser(description="Compare mean/var of last norm_len for batch_x and batch_y")
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seq_len', type=int, required=True)
    parser.add_argument('--pred_len', type=int, required=True)
    parser.add_argument('--label_len', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--norm_len', type=int, default=None)

    args = parser.parse_args()

    derive_defaults(args)

    # Build loaders
    train_data, train_loader = data_provider(args, 'train')
    test_data, test_loader = data_provider(args, 'test')

    # Compute stats
    tx_mean, tx_var, tx_std, ty_mean, ty_var, ty_std = compute_stats(train_loader, args.norm_len)
    vx_mean, vx_var, vx_std, vy_mean, vy_var, vy_std = compute_stats(test_loader, args.norm_len)
    # Per-channel ratio averages and std across samples
    tr_mean_ratio_ch, tr_mean_ratio_ch_std, tr_std_ratio_ch, tr_std_ratio_ch_std = compute_ratio_channel_avgs(train_loader, args.norm_len)
    te_mean_ratio_ch, te_mean_ratio_ch_std, te_std_ratio_ch, te_std_ratio_ch_std = compute_ratio_channel_avgs(test_loader, args.norm_len)

    # Print summaries
    np.set_printoptions(precision=6, suppress=True)
    print("Train batch_x mean:", tx_mean)
    print("Train batch_y mean:", ty_mean)
    print("Test batch_x mean:", vx_mean)
    print("Test batch_y mean:", vy_mean)
    print("Train batch_x std:", tx_std)
    print("Train batch_y std:", ty_std)
    print("Test batch_x std:", vx_std)
    print("Test batch_y std:", vy_std)

    # Per-sample ratio summaries (arrays: one value per sample in split)
    # Channel-wise averages and stds of ratios across samples
    # print("Train channel-wise mean_ratio avg:", tr_mean_ratio_ch)
    # print("Train channel-wise mean_ratio std:", tr_mean_ratio_ch_std)
    # print("Test channel-wise mean_ratio avg:", te_mean_ratio_ch)
    # print("Test channel-wise mean_ratio std:", te_mean_ratio_ch_std)
    # print("Train channel-wise std_ratio avg:", tr_std_ratio_ch)
    # print("Train channel-wise std_ratio std:", tr_std_ratio_ch_std)
    # print("Test channel-wise std_ratio avg:", te_std_ratio_ch)
    # print("Test channel-wise std_ratio std:", te_std_ratio_ch_std)

if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    main()


