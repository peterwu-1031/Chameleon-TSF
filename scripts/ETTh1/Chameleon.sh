#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/ETTh1

for seq_len in 1344; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.4 \
        --norm_len 168 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 49 \
        --patch_len 336 \
        --d_state 8 \
        --d_mixer 32 \
        --epochs 20 \
        --patience 20 \
        --weight_decay 0.0003 \
        --batch_size 128 \
        --lr 0.001 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 0.0001 \
        --loss_fn MAE \
        "$@" >> "results/ETTh1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.4 \
        --norm_len 168 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 49 \
        --patch_len 336 \
        --d_state 8 \
        --d_mixer 32 \
        --epochs 20 \
        --patience 20 \
        --weight_decay 0.0003 \
        --batch_size 128 \
        --lr 0.001 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 0.0001 \
        --loss_fn MAE \
        "$@" >> "results/ETTh1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.7 \
        --norm_len 192 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 192 \
        --d_state 12 \
        --d_mixer 32 \
        --epochs 40 \
        --patience 40 \
        --weight_decay 0.0002 \
        --batch_size 256 \
        --lr 0.0008 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 8e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTh1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTh1_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTh1 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTh1.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --dropout 0.7 \
        --norm_len 192 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 193 \
        --patch_len 192 \
        --d_state 12 \
        --d_mixer 128 \
        --epochs 40 \
        --patience 40 \
        --weight_decay 0.00015 \
        --gamma 0.8 \
        --batch_size 256 \
        --lr 0.0006 \
        --mix_state_logit -2.0 \
        --gamma_logit -2.0 \
        --min_lr 3e-05 \
        --loss_fn MAE \
        "$@" >> "results/ETTh1/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
