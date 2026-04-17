import os
import numpy as np
import pandas as pd
import sys
import matplotlib.pyplot as plt


if len(sys.argv) < 2:
    raise SystemExit("Usage: python detect.py <csv_path> [output_image]")

input_path = sys.argv[1]
output_path = sys.argv[2] if len(sys.argv) > 2 else None
max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
max_p = int(sys.argv[4]) if len(sys.argv) > 4 else 168 * 3

if output_path is None:
    stem = os.path.splitext(os.path.basename(input_path))[0]
    output_path = f"{stem}_detect.png"

read_rows = None if max_len <= 0 else max_len
data = pd.read_csv(input_path, nrows=read_rows).values[:, 1:].astype(np.float32)

I = 0
T0 = 1000
T1 = 2680

# Create 2x2 subplots
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 6), gridspec_kw={'height_ratios': [1, 2, 2, 2]})

def plot_data(data, ax_time, ax_freq, ax_auto, ax_ours, title_prefix):
    # Set colors based on dataset
    color = 'green'
    
    # Time series subplot
    ax_time.plot(data[T0:T1, I], color=color)
    ax_time.set_title(f'{title_prefix} - Part of Time Series')
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Value')
    ax_time.set_xticklabels([])
    ax_time.set_yticklabels([])
    
    full_time_series = data[:, I]
    
    # Frequency domain subplot for traffic
    fft_values = np.fft.fft(full_time_series)
    frequencies = np.fft.fftfreq(len(full_time_series))
    magnitude = np.abs(fft_values)
    
    # Plot only positive frequencies
    positive_freq_idx = frequencies >= 0
    ax_freq.plot(frequencies[positive_freq_idx], magnitude[positive_freq_idx], color=color)

    ax_freq.set_title(f'{title_prefix} - Frequency Domain Magnitude')
    ax_freq.set_xlabel('Frequency')
    ax_freq.set_ylabel('Magnitude')

    n = len(full_time_series)
    autocorr = np.correlate(full_time_series, full_time_series, mode='full')
    autocorr = autocorr[n-1:]  # Take only positive lags
    autocorr = autocorr / autocorr[0]  # Normalize
    
    # Plot autocorrelation up to lag 500
    max_lag = min(500, len(autocorr))
    lags = np.arange(max_lag)
    ax_auto.plot(lags, autocorr[:max_lag], color=color)
    
    ax_auto.set_title(f'{title_prefix} - Autocorrelation Function')
    ax_auto.set_xlabel('Lag')
    ax_auto.set_ylabel('Autocorrelation')

    ps = list(range(2, min(max_p, len(full_time_series) - 1) + 1))
    errs = []
    series = full_time_series.astype(np.float64)
    n = len(series)
    csum = np.concatenate(([0.0], np.cumsum(series)))
    csum2 = np.concatenate(([0.0], np.cumsum(series * series)))

    for p in ps:
        # Rolling mean/std for windows of size p.
        win_count = n - p + 1
        sums = csum[p:] - csum[:-p]
        sums2 = csum2[p:] - csum2[:-p]
        means = sums / p
        vars_ = sums2 / p - means * means
        vars_[vars_ < 0] = 0.0
        stds = np.sqrt(vars_)
        stds[stds == 0] = 1.0

        # Dot products between window i and window i+p via rolling sum of x[i]*x[i+p].
        y = series[:-p] * series[p:]
        y_csum = np.concatenate(([0.0], np.cumsum(y)))
        dot_raw = y_csum[p:] - y_csum[:-p]  # length n - 2p + 1

        valid_len = n - 2 * p + 1
        if valid_len <= 0:
            errs.append(np.nan)
            continue

        mu_i = means[:valid_len]
        mu_ip = means[p:p + valid_len]
        std_i = stds[:valid_len]
        std_ip = stds[p:p + valid_len]

        dot_norm = (dot_raw[:valid_len] - p * mu_i * mu_ip) / (std_i * std_ip)
        err = np.mean(2.0 - (2.0 / p) * dot_norm)
        errs.append(err)

    ax_ours.plot(ps, errs, color=color)

    # Find minimum error points for annotation
    min_idx = np.argmin(errs)
    min_p = ps[min_idx]
    min_err = errs[min_idx]
    
    ax_ours.set_title(f'{title_prefix} - Errors of Using Previous P Points to Predict Next P Points')
    ax_ours.set_xlabel('Lag (P)')
    ax_ours.set_ylabel('Error')
    
    ax_auto.set_xticklabels([])
    ax_auto.set_yticklabels([])
    # ax_ours.set_xticklabels([])
    # ax_ours.set_yticklabels([])

plot_data(data, ax1, ax2, ax3, ax4, input_path)

plt.tight_layout()
plt.savefig(output_path, dpi=200)
print(f"Saved plot to {output_path}")