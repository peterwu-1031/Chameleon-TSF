#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/electricity

for seq_len in 1344; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_electricity_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset electricity \
        --seed "$seed" \
        --data_path ../dataset/electricity/electricity.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 2 \
        --dropout 0.5 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.01 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 336 \
        --d_state 8 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 50 \
        --weight_decay 8e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0008 \
        --mixer_lr_ratio 1.0 \
        --mix_state_logit -2.5 \
        --gamma_logit -2.5 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        --compile \
        "$@" >> "results/electricity/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_electricity_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset electricity \
        --seed "$seed" \
        --data_path ../dataset/electricity/electricity.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 2 \
        --dropout 0.5 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.01 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 336 \
        --d_state 8 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 50 \
        --weight_decay 9e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0008 \
        --mixer_lr_ratio 1.0 \
        --mix_state_logit -2.5 \
        --gamma_logit -2.5 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        --compile \
        "$@" >> "results/electricity/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_electricity_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset electricity \
        --seed "$seed" \
        --data_path ../dataset/electricity/electricity.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.6 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.01 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 672 \
        --d_state 6 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 30 \
        --weight_decay 8e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0008 \
        --mixer_lr_ratio 0.5 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        --compile \
        "$@" >> "results/electricity/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_electricity_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset electricity \
        --seed "$seed" \
        --data_path ../dataset/electricity/electricity.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.6 \
        --mixer 3 \
        --revin \
        --revin_mean_jitter 0.02 \
        --revin_std_jitter 0.005 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 672 \
        --d_state 6 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --patience 5 \
        --weight_decay 7e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0008 \
        --mixer_lr_ratio 0.25 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        --beta 0.05 \
        --compile \
        "$@" >> "results/electricity/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
