#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/PEMS03

for seq_len in 288; do
  for pred_len in 48; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_PEMS03_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset PEMS03 \
        --seed "$seed" \
        --data_path ../dataset/PEMS/PEMS03.npz \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 2 \
        --dropout 0.25 \
        --mixer 2 \
        --revin \
        --revin_mean_jitter 0.02 \
        --revin_std_jitter 0.005 \
        --decompose ma \
        --decomp_kernel_size 25 \
        --patch_len 288 \
        --d_state 2 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 30 \
        --weight_decay 2e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 1.0 \
        --mix_state_logit 0.0 \
        --gamma_logit 0.0 \
        --loss_fn Smooth_L1 \
        --beta 0.1 \
        --compile \
        "$@" >> "results/PEMS03/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 288; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_PEMS03_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset PEMS03 \
        --seed "$seed" \
        --data_path ../dataset/PEMS/PEMS03.npz \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 2 \
        --dropout 0.25 \
        --mixer 2 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.005 \
        --decompose ma \
        --decomp_kernel_size 25 \
        --patch_len 288 \
        --d_state 2 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 30 \
        --weight_decay 2e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 1.0 \
        --mix_state_logit -0.5 \
        --gamma_logit 0.5 \
        --loss_fn Smooth_L1 \
        --beta 0.1 \
        --compile \
        "$@" >> "results/PEMS03/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
