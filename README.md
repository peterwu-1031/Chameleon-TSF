# Chameleon

[Paper: Channel-Dependent State Space Model for Multivariate Time Series Forecasting](https://arxiv.org/abs/2609.36453)

Chameleon is a channel-dependent state space model for multivariate time series forecasting. It combines a [GatedDeltaNet](https://arxiv.org/abs/2412.06464) temporal backbone with a structured cross-variable measurement update.

## Setup

Use Python 3.10 or later and install PyTorch with the appropriate CUDA support for your GPU, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

The implementation was checked with PyTorch 2.8.0. Both sequential and chunkwise GatedDeltaNet scans are available. The supplied recipes use the original sequential scan. No additional SSM or attention library is required.

## Data

Place the datasets beside the repository under `../dataset/` using this structure.

```text
dataset/
  ETT/ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
  PEMS/PEMS03.npz, PEMS08.npz
  ODE/double-pendulum.csv, lorenz-coupled.csv
  electricity/electricity.csv
  solar/solar.csv
  traffic/traffic.csv
```

CSV files contain one column per variable and may begin with a date/time column. PEMS files use the original NPZ data format. Scaling statistics are fitted on the training split.

## Training and testing

Run scripts from the repository root in an activated Python environment. For example,

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/ETTh2/Chameleon.sh
```

Each dataset script contains a separate loop for every forecast horizon and runs seeds 0 through 4. The scripts preserve the paper’s dataset-specific settings. For new datasets, the parser defaults to one measurement-update layer and initializes both gate logits to -1.5 (approximately 0.182 after the sigmoid). The scripts require no Slurm installation. Additional command-line arguments can be supplied after the script name.

Training selects the best checkpoint using validation loss under the training objective, then evaluates its EMA weights on the test split. Logs are appended to `results/<dataset>/Chameleon_<T>_<F>_final.txt` and checkpoints are saved under `checkpoints/<model_id>/`.

To test saved checkpoints for all settings in a script without retraining,

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/ETTh2/Chameleon.sh --test_only
```

To use the chunkwise temporal scan,

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/ETTh2/Chameleon.sh --gdn_scan_mode chunk
```

Use `python run.py --help` for the training arguments. Only final Chameleon recipes and original final-result logs are included. The broader research implementation is preserved separately in a code-only archive.

Add `--deterministic` to a script invocation to enable strict deterministic kernels with its fixed seeds.

## GatedDeltaNet reference

Our temporal backbone builds on GatedDeltaNet by Songlin Yang, Jan Kautz, and Ali Hatamizadeh (ICLR 2025).

```bibtex
@inproceedings{yang2025gated,
  title={Gated Delta Networks: Improving Mamba2 with Delta Rule},
  author={Songlin Yang and Jan Kautz and Ali Hatamizadeh},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://openreview.net/forum?id=r8H7xhYPwz}
}
```
