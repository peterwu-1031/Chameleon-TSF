#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --output=./Chameleon.log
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
dataset=electricity
ckpt_root=./checkpoints
mkdir -p "$ckpt_root"

has_finished() {
    local log_file="$1"
    local model_id="$2"
    [[ -f "$log_file" ]] || return 1
    awk -v id="$model_id" '
        index($0, "model_id='\''" id "'\''") {inside=1}
        inside && $0 ~ /^\\[test\\] mse:/ {exit 0}
        inside && $0 ~ /^Args in experiment:/ {inside=0}
        END {exit 1}
    ' "$log_file"
}

for sl in 1344; do
    # for pl in 96; do
    #     mkdir -p "./results/$dataset"
    #     log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
    #     if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

    #     for rid in {0..9} ; do
    #         model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
    #         ckpt_dir="${ckpt_root}/${model_id}"
    #         ckpt_file="${ckpt_dir}/checkpoint.pth"
    #         done_file="${ckpt_dir}/DONE"
    #         mkdir -p "$ckpt_dir"

    #         if [[ -f "$done_file" ]]; then
    #             log "Found $done_file; skipping $model_id."
    #             continue
    #         fi
    #         if has_finished "$log_file" "$model_id"; then
    #             log "Found completed [test] in log for $model_id; skipping."
    #             : > "$done_file"
    #             continue
    #         fi

    #         args=(
    #             --seed "$rid"
    #             --data_path ../dataset/electricity/"$dataset".csv
    #             --model_id "$model_id"
    #             --model $model_name
    #             --dataset $dataset
    #             --ckpt_path "$ckpt_root"
    #             --seq_len $sl
    #             --pred_len $pl
    #             --e_layers 2
    #             --d_layers 0
    #             --enc_ffn
    #             --patch_len 336
    #             --patch_stride 336
    #             --d_model 336
    #             --revin
    #             --revin_mean_jitter 0.03
    #             --revin_std_jitter 0.01
    #             --decompose ma
    #             --decomp_kernel_size 167
    #             --norm_len 1344
    #             --d_state 8
    #             --expand 1.0
    #             --d_mixer 64
    #             --batch_size 16
    #             --grad_accum 1
    #             --embed_dropout 0.0
    #             --dropout 0.5
    #             --epochs 50
    #             --patience 50
    #             --lr 7e-4
    #             --min_lr 7e-5
    #             --gamma 0.95
    #             --weight_decay 6e-6
    #             --loss_fn Smooth_L1
    #             --beta 0.1
    #             --compile
    #             --mixer
    #         )

    #         if [[ -f "$ckpt_file" ]]; then
    #             log "Found checkpoint at $ckpt_file; resuming."
    #             args+=(--resume)
    #         fi

    #         python -u run.py "${args[@]}" >> "$log_file" 2>&1
    #         if has_finished "$log_file" "$model_id"; then
    #             : > "$done_file"
    #         fi
    #     done
    # done

    # for pl in 192; do
    #     mkdir -p "./results/$dataset"
    #     log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
    #     if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

    #     for rid in {0..9} ; do
    #         model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
    #         ckpt_dir="${ckpt_root}/${model_id}"
    #         ckpt_file="${ckpt_dir}/checkpoint.pth"
    #         done_file="${ckpt_dir}/DONE"
    #         mkdir -p "$ckpt_dir"

    #         if [[ -f "$done_file" ]]; then
    #             log "Found $done_file; skipping $model_id."
    #             continue
    #         fi
    #         if has_finished "$log_file" "$model_id"; then
    #             log "Found completed [test] in log for $model_id; skipping."
    #             : > "$done_file"
    #             continue
    #         fi

    #         args=(
    #             --seed "$rid"
    #             --data_path ../dataset/electricity/"$dataset".csv
    #             --model_id "$model_id"
    #             --model $model_name
    #             --dataset $dataset
    #             --ckpt_path "$ckpt_root"
    #             --seq_len $sl
    #             --pred_len $pl
    #             --e_layers 2
    #             --d_layers 0
    #             --enc_ffn
    #             --patch_len 336
    #             --patch_stride 336
    #             --d_model 336
    #             --revin
    #             --revin_mean_jitter 0.03
    #             --revin_std_jitter 0.01
    #             --decompose ma
    #             --decomp_kernel_size 167
    #             --norm_len 1344
    #             --d_state 8
    #             --expand 1.0
    #             --d_mixer 32
    #             --batch_size 16
    #             --grad_accum 1
    #             --embed_dropout 0.0
    #             --dropout 0.5
    #             --epochs 40
    #             --patience 40
    #             --lr 8e-4
    #             --min_lr 8e-5
    #             --gamma 0.95
    #             --weight_decay 6e-6
    #             --loss_fn Smooth_L1
    #             --beta 0.05
    #             --compile
    #             --mixer
    #         )

    #         if [[ -f "$ckpt_file" ]]; then
    #             log "Found checkpoint at $ckpt_file; resuming."
    #             args+=(--resume)
    #         fi

    #         python -u run.py "${args[@]}" >> "$log_file" 2>&1
    #         if has_finished "$log_file" "$model_id"; then
    #             : > "$done_file"
    #         fi
    #     done
    # done

    for pl in 336; do
        mkdir -p "./results/$dataset"
        log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
        if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

        for rid in 1 2 3 4 5 6 7 8 9 0 ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            done_file="${ckpt_dir}/DONE"
            mkdir -p "$ckpt_dir"

            if [[ -f "$done_file" ]]; then
                log "Found $done_file; skipping $model_id."
                continue
            fi
            if has_finished "$log_file" "$model_id"; then
                log "Found completed [test] in log for $model_id; skipping."
                : > "$done_file"
                continue
            fi

            args=(
                --seed "$rid"
                --data_path ../dataset/electricity/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --enc_ffn
                --patch_len 672
                --patch_stride 672
                --d_model 672
                --revin
                --revin_mean_jitter 0.03
                --revin_std_jitter 0.01
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 1344
                --d_state 6
                --expand 1.0
                --d_mixer 32
                --batch_size 16
                --grad_accum 1
                --embed_dropout 0.0
                --dropout 0.6
                --epochs 40
                --patience 40
                --lr 8e-4
                --min_lr 8e-5
                --gamma 0.95
                --weight_decay 6e-6
                --loss_fn Smooth_L1
                --beta 0.1
                --compile
                --mixer
            )

            if [[ -f "$ckpt_file" ]]; then
                log "Found checkpoint at $ckpt_file; resuming."
                args+=(--resume)
            fi

            python -u run.py "${args[@]}" >> "$log_file" 2>&1
            if has_finished "$log_file" "$model_id"; then
                : > "$done_file"
            fi
        done
    done

    # for pl in 720; do
    #     mkdir -p "./results/$dataset"
    #     log_file="./results/$dataset/${model_name}_${sl}_${pl}.txt"
    #     if [[ ! -f "$log_file" ]]; then : > "$log_file"; fi

    #     for rid in {0..9} ; do
    #         model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
    #         ckpt_dir="${ckpt_root}/${model_id}"
    #         ckpt_file="${ckpt_dir}/checkpoint.pth"
    #         done_file="${ckpt_dir}/DONE"
    #         mkdir -p "$ckpt_dir"

    #         if [[ -f "$done_file" ]]; then
    #             log "Found $done_file; skipping $model_id."
    #             continue
    #         fi
    #         if has_finished "$log_file" "$model_id"; then
    #             log "Found completed [test] in log for $model_id; skipping."
    #             : > "$done_file"
    #             continue
    #         fi

    #         args=(
    #             --seed "$rid"
    #             --data_path ../dataset/electricity/"$dataset".csv
    #             --model_id "$model_id"
    #             --model $model_name
    #             --dataset $dataset
    #             --ckpt_path "$ckpt_root"
    #             --seq_len $sl
    #             --pred_len $pl
    #             --e_layers 3
    #             --d_layers 0
    #             --enc_ffn
    #             --patch_len 672
    #             --patch_stride 672
    #             --d_model 672
    #             --revin
    #             --revin_mean_jitter 0.03
    #             --revin_std_jitter 0.01
    #             --decompose ma
    #             --decomp_kernel_size 167
    #             --norm_len 1344
    #             --d_state 6
    #             --expand 1.0
    #             --d_mixer 32
    #             --batch_size 16
    #             --grad_accum 1
    #             --embed_dropout 0.0
    #             --dropout 0.55
    #             --epochs 20
    #             --patience 20
    #             --lr 8e-4
    #             --min_lr 8e-5
    #             --gamma 0.95
    #             --weight_decay 6e-6
    #             --loss_fn Smooth_L1
    #             --beta 0.05
    #             --compile
    #             --mixer
    #         )

    #         if [[ -f "$ckpt_file" ]]; then
    #             log "Found checkpoint at $ckpt_file; resuming."
    #             args+=(--resume)
    #         fi

    #         python -u run.py "${args[@]}" >> "$log_file" 2>&1
    #         if has_finished "$log_file" "$model_id"; then
    #             : > "$done_file"
    #         fi
    #     done
    # done
done