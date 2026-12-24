#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/ETTm1

for seq_len in 672; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 2 \
        --dropout 0.3 \
        --norm_len 96 \
        --revin \
        --revin_std_jitter 0.01 \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 8 \
        --d_mixer 32 \
        --d_layers 1 \
        --enc_dropout 0.05 \
        --epochs 5 \
        --patience 5 \
        --weight_decay 1e-05 \
        --gamma 1.0 \
        --batch_size 272 \
        --lr 0.0009 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 9e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTm1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 672; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.15 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 4 \
        --d_mixer 64 \
        --d_layers 2 \
        --enc_dropout 0.1 \
        --epochs 10 \
        --weight_decay 2.5e-05 \
        --gamma 1.0 \
        --batch_size 512 \
        --lr 0.0009 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 9e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTm1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 672; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.15 \
        --norm_len 96 \
        --revin \
        --revin_mean_jitter 0.15 \
        --revin_std_jitter 0.03 \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 4 \
        --d_mixer 64 \
        --d_layers 2 \
        --enc_dropout 0.1 \
        --epochs 10 \
        --weight_decay 3e-05 \
        --gamma 1.0 \
        --batch_size 512 \
        --lr 0.0008 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTm1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.15 \
        --norm_len 192 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 192 \
        --d_state 4 \
        --d_mixer 32 \
        --d_layers 2 \
        --enc_dropout 0.4 \
        --epochs 10 \
        --weight_decay 0.0004 \
        --batch_size 256 \
        --lr 0.00012 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 1.2e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTm1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
