#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/lorenz-coupled

for seq_len in 96; do
  for pred_len in 48; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_lorenz-coupled_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset lorenz-coupled \
        --seed "$seed" \
        --data_path ../dataset/ODE/lorenz-coupled.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 6 \
        --dropout 0.1 \
        --mixer 6 \
        --patch_len 16 \
        --d_model 256 \
        --d_state 8 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 100 \
        --weight_decay 2e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 3.0 \
        --mix_state_logit 0.0 \
        --gamma_logit 0.5 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        "$@" >> "results/lorenz-coupled/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 96; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_lorenz-coupled_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset lorenz-coupled \
        --seed "$seed" \
        --data_path ../dataset/ODE/lorenz-coupled.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 6 \
        --dropout 0.1 \
        --mixer 6 \
        --patch_len 16 \
        --d_model 256 \
        --d_state 8 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 100 \
        --weight_decay 2e-06 \
        --gamma 0.95 \
        --batch_size 64 \
        --lr 0.0005 \
        --mixer_lr_ratio 3.0 \
        --mix_state_logit 0.0 \
        --gamma_logit 0.5 \
        --loss_fn Smooth_L1 \
        --beta 0.3 \
        "$@" >> "results/lorenz-coupled/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
