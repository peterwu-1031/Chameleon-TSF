#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --output=./Chameleon_traffic.log
#SBATCH --mem=48G
#SBATCH --signal=B:USR1@60   # 60s warning before preempt
#SBATCH --requeue            # allow Slurm to requeue after preempt

eval "$(conda shell.bash hook)" && conda activate tsf
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
set -euo pipefail

log() { echo "[$(date '+%F %T')] $*" >&2; }
on_preempt() {
    log "Preempt signal caught, requeueing job ${SLURM_JOB_ID:-unknown}"
    scontrol requeue "${SLURM_JOB_ID}"
}
trap on_preempt USR1

model_name=Chameleon
dataset=traffic
ckpt_root=./checkpoints
mkdir -p "$ckpt_root"

has_finished() {
    local model_id="$1"
    local files
    shopt -s nullglob
    files=(./results/"$dataset"/*.txt)
    shopt -u nullglob
    [[ ${#files[@]} -gt 0 ]] || return 1
    for f in "${files[@]}"; do
        awk -v id="$model_id" '
            index($0, "model_id='\''" id "'\''") {inside=1}
            inside && $0 ~ /^\\[test\\] mse:/ {exit 0}
            inside && $0 ~ /^Args in experiment:/ {inside=0}
            END {exit 1}
        ' "$f" && return 0
    done
    return 1
}

for sl in 1344; do
    for pl in 96; do
         mkdir -p "./results/$dataset"
        log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
        if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

        for rid in {3..9} ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            done_file="${ckpt_dir}/DONE"
            mkdir -p "$ckpt_dir"

            if [[ -f "$done_file" ]]; then
                log "Found $done_file; skipping $model_id."
                continue
            fi
            if has_finished "$model_id"; then
                log "Found completed [test] in log for $model_id; skipping."
                : > "$done_file"
                continue
            fi

            args=(
                --seed "$rid"
                --data_path ../dataset/traffic/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --enc_ffn
                --patch_len 1344
                --patch_stride 1344
                --d_model 1344
                --revin
                --revin_mean_jitter 0.03
                --revin_std_jitter 0.01
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 1344
                --d_state 1
                --expand 1.5
                --d_mixer 128
                --embed_dropout 0.0
                --dropout 0.4
                --batch_size 16
                --grad_accum 1
                --epochs 30
                --patience 30
                --lr 5e-4
                --min_lr 5e-5
                --scheduler step
                --step_size 1
                --gamma 0.95
                --weight_decay 2e-6
                --loss_fn Smooth_L1
                --beta 0.3
                --compile
            )

            if [[ -f "$ckpt_file" ]]; then
                log "Found checkpoint at $ckpt_file; resuming."
                args+=(--resume)
            fi

            python -u run.py "${args[@]}" >> "$log_file" 2>&1
            if has_finished "$model_id"; then
                : > "$done_file"
            fi
        done
    done

    for pl in 192; do
         mkdir -p "./results/$dataset"
        log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
        if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

        for rid in {0..9} ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            done_file="${ckpt_dir}/DONE"
            mkdir -p "$ckpt_dir"

            if [[ -f "$done_file" ]]; then
                log "Found $done_file; skipping $model_id."
                continue
            fi
            if has_finished "$model_id"; then
                log "Found completed [test] in log for $model_id; skipping."
                : > "$done_file"
                continue
            fi

            args=(
                --seed "$rid"
                --data_path ../dataset/traffic/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --enc_ffn
                --patch_len 1344
                --patch_stride 1344
                --d_model 1344
                --revin
                --revin_mean_jitter 0.05
                --revin_std_jitter 0.01
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 1344
                --d_state 1
                --expand 1.5
                --d_mixer 128
                --embed_dropout 0.0
                --dropout 0.4
                --batch_size 16
                --grad_accum 1
                --epochs 30
                --patience 30
                --lr 5e-4
                --min_lr 5e-5
                --scheduler step
                --step_size 1
                --gamma 0.95
                --weight_decay 2.5e-6
                --loss_fn Smooth_L1
                --beta 0.3
                --compile
            )

            if [[ -f "$ckpt_file" ]]; then
                log "Found checkpoint at $ckpt_file; resuming."
                args+=(--resume)
            fi

            python -u run.py "${args[@]}" >> "$log_file" 2>&1
            if has_finished "$model_id"; then
                : > "$done_file"
            fi
        done
    done

    for pl in 336; do
         mkdir -p "./results/$dataset"
        log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
        if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

        for rid in {0..9} ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            done_file="${ckpt_dir}/DONE"
            mkdir -p "$ckpt_dir"

            if [[ -f "$done_file" ]]; then
                log "Found $done_file; skipping $model_id."
                continue
            fi
            if has_finished "$model_id"; then
                log "Found completed [test] in log for $model_id; skipping."
                : > "$done_file"
                continue
            fi

            args=(
                --seed "$rid"
                --data_path ../dataset/traffic/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --enc_ffn
                --patch_len 1344
                --patch_stride 1344
                --d_model 1344
                --revin
                --revin_mean_jitter 0.05
                --revin_std_jitter 0.01
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 1344
                --d_state 1
                --expand 2.0
                --d_mixer 128
                --embed_dropout 0.0
                --dropout 0.4
                --batch_size 16
                --grad_accum 1
                --epochs 30
                --patience 30
                --lr 5e-4
                --min_lr 5e-5
                --scheduler step
                --step_size 1
                --gamma 0.95
                --weight_decay 3e-6
                --loss_fn Smooth_L1
                --beta 0.3
                --compile
            )

            if [[ -f "$ckpt_file" ]]; then
                log "Found checkpoint at $ckpt_file; resuming."
                args+=(--resume)
            fi

            python -u run.py "${args[@]}" >> "$log_file" 2>&1
            if has_finished "$model_id"; then
                : > "$done_file"
            fi
        done
    done

    for pl in 720; do
         mkdir -p "./results/$dataset"
        log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
        if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

        for rid in {0..9} ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            done_file="${ckpt_dir}/DONE"
            mkdir -p "$ckpt_dir"

            if [[ -f "$done_file" ]]; then
                log "Found $done_file; skipping $model_id."
                continue
            fi
            if has_finished "$model_id"; then
                log "Found completed [test] in log for $model_id; skipping."
                : > "$done_file"
                continue
            fi

            args=(
                --seed "$rid"
                --data_path ../dataset/traffic/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --enc_ffn
                --patch_len 1344
                --patch_stride 1344
                --d_model 1344
                --revin
                --revin_mean_jitter 0.03
                --revin_std_jitter 0.01
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 1344
                --d_state 1
                --expand 2.0
                --d_mixer 128
                --embed_dropout 0.0
                --dropout 0.5
                --batch_size 16
                --grad_accum 1
                --epochs 40
                --patience 40
                --lr 5e-4
                --min_lr 5e-5
                --scheduler step
                --step_size 1
                --gamma 0.95
                --weight_decay 1.5e-6
                --loss_fn Smooth_L1
                --beta 0.3
                --compile
            )

            if [[ -f "$ckpt_file" ]]; then
                log "Found checkpoint at $ckpt_file; resuming."
                args+=(--resume)
            fi

            python -u run.py "${args[@]}" >> "$log_file" 2>&1
            if has_finished "$model_id"; then
                : > "$done_file"
            fi
        done
    done
done