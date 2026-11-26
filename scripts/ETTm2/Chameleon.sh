#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/ETTm2

for seq_len in 1344; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.15 \
        --mixer 1 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 8 \
        --d_mixer 64 \
        --epochs 5 \
        --patience 5 \
        --weight_decay 0.0001 \
        --gamma 1.0 \
        --batch_size 128 \
        --lr 0.0005 \
        --loss_fn MAE \
        "$@" >> "results/ETTm2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.2 \
        --mixer 1 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 8 \
        --d_mixer 64 \
        --epochs 5 \
        --patience 5 \
        --weight_decay 9e-05 \
        --gamma 1.0 \
        --batch_size 128 \
        --lr 0.00045 \
        --loss_fn MAE \
        "$@" >> "results/ETTm2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.1 \
        --mixer 1 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 97 \
        --patch_len 96 \
        --d_state 8 \
        --d_mixer 64 \
        --epochs 5 \
        --patience 5 \
        --weight_decay 0.00015 \
        --gamma 1.0 \
        --batch_size 128 \
        --lr 0.0004 \
        --loss_fn MAE \
        "$@" >> "results/ETTm2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_ETTm2_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset ETTm2 \
        --seed "$seed" \
        --data_path ../dataset/ETT/ETTm2.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.1 \
        --mixer 1 \
        --norm_len 96 \
        --revin \
        --decompose ma \
        --decomp_kernel_size 193 \
        --patch_len 96 \
        --d_state 8 \
        --d_mixer 64 \
        --epochs 5 \
        --patience 5 \
        --weight_decay 0.0002 \
        --gamma 1.0 \
        --batch_size 128 \
        --lr 0.0002 \
        --loss_fn MAE \
        "$@" >> "results/ETTm2/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
