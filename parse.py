#!/usr/bin/env python3
"""
parse.py

Parse ONE training log .txt (like your example), and for a given metric (mse|mae)
and a grid of epoch budgets K, report which K values achieve the best (lowest) metric.
We simulate early-stop-at-K by picking the epoch <= K with the lowest validation loss
and using that epoch's Test MSE/MAE reported on the same line.

Usage examples:
  python single_log_best_range.py --log path/to/run.txt --metric mae --k-min 80 --k-max 200 --k-step 10
  python single_log_best_range.py --log path/to/run.txt --metric mse --k-list 90,100,110,120,130
"""

import argparse
import re
from pathlib import Path
from typing import List, Tuple
from statistics import mean, stdev

FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
RE_EPOCH_LINE = re.compile(
    rf"Epoch:\s*(\d+)\s*\|.*?\bVali\s+Loss\s+({FLOAT}).*?\bTest\s+MSE\s+({FLOAT})\s+MAE\s+({FLOAT})",
    re.IGNORECASE
)

def read_epochs(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    epochs, vloss, mse, mae = [], [], [], []
    for m in RE_EPOCH_LINE.finditer(txt):
        epochs.append(int(m.group(1)))
        vloss.append(float(m.group(2)))
        mse.append(float(m.group(3)))
        mae.append(float(m.group(4)))
    if not epochs:
        raise SystemExit("No epoch lines found. Check the log format/regex.")
    return epochs, vloss, mse, mae

def read_runs(log_path: Path):
    """
    Parse the log into multiple runs. A new run is detected when the epoch counter
    restarts at 1. Returns a list of (epochs, vloss, mse, mae) tuples per run.
    """
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    runs = []
    cur_epochs, cur_vloss, cur_mse, cur_mae = [], [], [], []
    prev_epoch = None
    for m in RE_EPOCH_LINE.finditer(txt):
        e = int(m.group(1))
        if prev_epoch is not None and e == 1 and cur_epochs:
            runs.append((cur_epochs, cur_vloss, cur_mse, cur_mae))
            cur_epochs, cur_vloss, cur_mse, cur_mae = [], [], [], []
        cur_epochs.append(e)
        cur_vloss.append(float(m.group(2)))
        cur_mse.append(float(m.group(3)))
        cur_mae.append(float(m.group(4)))
        prev_epoch = e
    if cur_epochs:
        runs.append((cur_epochs, cur_vloss, cur_mse, cur_mae))
    if not runs:
        raise SystemExit("No epoch lines found. Check the log format/regex.")
    return runs

def best_metric_at_K(epochs: List[int], vloss: List[float], metric_vals: List[float], K: int):
    """
    Among epochs <= K, find the one with min validation loss; return its metric value.
    If no epoch <= K, return None.
    """
    best_idx = None
    best_val = float("inf")
    for i, e in enumerate(epochs):
        if e > K:
            continue
        if vloss[i] < best_val:
            best_val = vloss[i]
            best_idx = i
    if best_idx is None:
        return None
    return metric_vals[best_idx]

def merge_contiguous(sorted_keys: List[int]) -> List[Tuple[int, int]]:
    if not sorted_keys:
        return []
    ranges = []
    start = prev = sorted_keys[0]
    # Infer adjacency by the smallest observed step in the K grid (fallback: 1).
    step = min((b - a) for a, b in zip(sorted_keys, sorted_keys[1:])) if len(sorted_keys) > 1 else 1
    for k in sorted_keys[1:]:
        if k - prev == step:
            prev = k
        else:
            ranges.append((start, prev))
            start = prev = k
    ranges.append((start, prev))
    return ranges

def parse_k_list(args) -> List[int]:
    if args.k_list:
        ks = [int(x) for x in args.k_list.split(",") if x.strip()]
        ks = sorted(set(ks))
        if not ks:
            raise SystemExit("--k-list parsed to an empty set.")
        return ks
    # range mode
    if args.k_min is None or args.k_max is None or args.k_step is None:
        raise SystemExit("Provide either --k-list or all of --k-min, --k-max, --k-step.")
    if args.k_min > args.k_max or args.k_step <= 0:
        raise SystemExit("Invalid K range params.")
    return list(range(args.k_min, args.k_max + 1, args.k_step))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="Path to ONE .txt log file")
    ap.add_argument("--metric", required=True, choices=["mse", "mae"], help="Metric to optimize (lower is better)")
    # Either explicit list OR range
    ap.add_argument("--k-list", default=None, help="Comma-separated K list, e.g. 90,100,110")
    ap.add_argument("--k-min", type=int, default=None)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--k-step", type=int, default=None)
    args = ap.parse_args()

    log_path = Path(args.log)
    if not log_path.is_file():
        raise SystemExit(f"Log not found: {log_path}")

    epochs, vloss, mse, mae = read_epochs(log_path)
    runs = read_runs(log_path)
    ks = parse_k_list(args)
    metric_vals = mse if args.metric == "mse" else mae

    # compute metric at each K
    k_to_val = {}
    for K in ks:
        val = best_metric_at_K(epochs, vloss, metric_vals, K)
        if val is not None:
            k_to_val[K] = val

    if not k_to_val:
        raise SystemExit("No K had any epochs <= K. Check your grid vs. logged epochs.")

    # Compute per-run average across K grid, then aggregate across runs
    run_avgs = []
    for r_epochs, r_vloss, r_mse, r_mae in runs:
        r_metric = r_mse if args.metric == "mse" else r_mae
        r_vals = []
        for K in ks:
            v = best_metric_at_K(r_epochs, r_vloss, r_metric, K)
            if v is not None:
                r_vals.append(v)
        if r_vals:
            run_avgs.append(mean(r_vals))
    if not run_avgs:
        raise SystemExit("No valid values across runs for the provided K grid.")
    avg_val = mean(run_avgs)
    std_val = stdev(run_avgs) if len(run_avgs) >= 2 else 0.0

    # For each K, aggregate the simulated early-stop metric across runs,
    # then pick the K with the minimum cross-run average.
    k_to_run_vals = {}
    for K in ks:
        vals_for_K = []
        for r_epochs, r_vloss, r_mse, r_mae in runs:
            r_metric = r_mse if args.metric == "mse" else r_mae
            v = best_metric_at_K(r_epochs, r_vloss, r_metric, K)
            if v is not None:
                vals_for_K.append(v)
        if vals_for_K:
            k_to_run_vals[K] = vals_for_K

    if not k_to_run_vals:
        raise SystemExit("No per-K values across runs; check K grid vs epochs.")

    k_to_avg = {K: mean(vs) for K, vs in k_to_run_vals.items()}
    k_to_std = {
        K: (stdev(vs) if len(vs) >= 2 else 0.0)
        for K, vs in k_to_run_vals.items()
    }

    # Among ties on the mean, prefer smaller std
    best_cross_K = min(k_to_avg, key=lambda K: (k_to_avg[K], k_to_std[K]))
    best_cross_avg = k_to_avg[best_cross_K]
    best_cross_std = k_to_std[best_cross_K]

    # All Ks (and contiguous ranges) that achieve the same best average
    best_cross_Ks = sorted([K for K, v in k_to_avg.items() if v == best_cross_avg])
    cross_ranges = merge_contiguous(best_cross_Ks)

    # Print concise summary.
    print(f"metric={args.metric}")
    print(f"cross_run_best_K={best_cross_K}")  # K with the smallest cross-run average metric
    print(f"cross_run_best_avg={best_cross_avg:.9f}")
    print(f"cross_run_best_std={best_cross_std:.9f}")
    print(f"cross_run_best_Ks={best_cross_Ks}")
    print(f"cross_run_best_ranges={cross_ranges}")  # list of inclusive (start, end) ranges

if __name__ == "__main__":
    main()
