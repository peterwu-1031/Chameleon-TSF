#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/double-pendulum

for seq_len in 96; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_double-pendulum_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset double-pendulum \
        --seed "$seed" \
        --data_path ../dataset/ODE/double-pendulum.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.05 \
        --mixer 3 \
        --patch_len 16 \
        --d_model 256 \
        --d_state 8 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 80 \
        --weight_decay 1.5e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 5.0 \
        --mix_state_logit 0.0 \
        --gamma_logit 1.0 \
        --min_lr 3e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        "$@" >> "results/double-pendulum/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 96; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_double-pendulum_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset double-pendulum \
        --seed "$seed" \
        --data_path ../dataset/ODE/double-pendulum.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.05 \
        --mixer 3 \
        --patch_len 16 \
        --d_model 256 \
        --d_state 8 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 80 \
        --weight_decay 1e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 5.0 \
        --mix_state_logit 0.0 \
        --gamma_logit 1.0 \
        --min_lr 3e-05 \
        --loss_fn Smooth_L1 \
        --beta 0.2 \
        "$@" >> "results/double-pendulum/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
