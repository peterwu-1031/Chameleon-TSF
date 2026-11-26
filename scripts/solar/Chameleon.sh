#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/solar

for seq_len in 1008; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_solar_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset solar \
        --seed "$seed" \
        --data_path ../dataset/solar/solar.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.05 \
        --mixer 3 \
        --revin \
        --revin_mean_jitter 0.04 \
        --decompose ma \
        --decomp_kernel_size 73 \
        --patch_len 144 \
        --d_state 8 \
        --d_mixer 32 \
        --epochs 20 \
        --patience 5 \
        --weight_decay 6e-05 \
        --gamma 0.95 \
        --batch_size 256 \
        --grad_accum 2 \
        --lr 0.0007 \
        --mix_state_logit -1.0 \
        --gamma_logit 0.0 \
        --min_lr 7e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.05 \
        --compile \
        "$@" >> "results/solar/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1008; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_solar_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset solar \
        --seed "$seed" \
        --data_path ../dataset/solar/solar.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.1 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.04 \
        --decompose ma \
        --decomp_kernel_size 145 \
        --patch_len 72 \
        --d_state 16 \
        --d_mixer 32 \
        --epochs 30 \
        --patience 10 \
        --weight_decay 4e-05 \
        --gamma 0.95 \
        --batch_size 256 \
        --grad_accum 3 \
        --mix_state_logit -1.0 \
        --gamma_logit -1.0 \
        --min_lr 0.0001 \
        --loss_fn Smooth_L1 \
        --beta 0.05 \
        --compile \
        "$@" >> "results/solar/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1008; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_solar_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset solar \
        --seed "$seed" \
        --data_path ../dataset/solar/solar.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.1 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.04 \
        --decompose ma \
        --decomp_kernel_size 145 \
        --patch_len 72 \
        --d_state 16 \
        --d_mixer 32 \
        --epochs 40 \
        --patience 10 \
        --weight_decay 6e-05 \
        --gamma 0.95 \
        --batch_size 256 \
        --grad_accum 3 \
        --mix_state_logit -1.0 \
        --gamma_logit -1.0 \
        --min_lr 0.0001 \
        --loss_fn Smooth_L1 \
        --beta 0.05 \
        --compile \
        "$@" >> "results/solar/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1008; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_solar_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset solar \
        --seed "$seed" \
        --data_path ../dataset/solar/solar.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.1 \
        --mixer 1 \
        --revin \
        --revin_mean_jitter 0.04 \
        --revin_std_jitter 0.01 \
        --decompose ma \
        --decomp_kernel_size 145 \
        --patch_len 72 \
        --d_state 16 \
        --d_mixer 32 \
        --epochs 20 \
        --patience 10 \
        --weight_decay 7e-05 \
        --gamma 0.95 \
        --batch_size 256 \
        --grad_accum 3 \
        --mix_state_logit -1.5 \
        --gamma_logit -1.0 \
        --min_lr 0.0001 \
        --loss_fn Smooth_L1 \
        --beta 0.05 \
        --compile \
        "$@" >> "results/solar/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
