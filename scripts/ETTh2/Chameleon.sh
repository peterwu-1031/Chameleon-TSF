#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/ETTh2

for seq_len in 672; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.2 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --d_state 1 \
        --d_mixer 16 \
        --epochs 200 \
        --patience 200 \
        --weight_decay 9e-05 \
        --batch_size 256 \
        --lr 0.0002 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 2e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        "$@" >> "results/ETTh2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 672; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --d_state 1 \
        --d_mixer 16 \
        --embed_dropout 0.15 \
        --epochs 200 \
        --patience 200 \
        --weight_decay 9e-05 \
        --batch_size 256 \
        --lr 0.0002 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 2e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        "$@" >> "results/ETTh2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 672; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --d_state 1 \
        --d_mixer 16 \
        --embed_dropout 0.15 \
        --epochs 250 \
        --patience 250 \
        --weight_decay 9e-05 \
        --gamma 0.9 \
        --batch_size 256 \
        --lr 0.0002 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 1.5e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        "$@" >> "results/ETTh2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 672; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.45 \
        --norm_len 48 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 49 \
        --patch_len 96 \
        --d_state 1 \
        --embed_dropout 0.4 \
        --epochs 100 \
        --patience 100 \
        --weight_decay 2e-05 \
        --gamma 0.9 \
        --batch_size 512 \
        --lr 0.0003 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --loss_fn Smooth_L1 \
        "$@" >> "results/ETTh2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
