#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/traffic

for seq_len in 1344; do
  for pred_len in 96; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_traffic_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset traffic \
        --seed "$seed" \
        --data_path ../dataset/traffic/traffic.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.45 \
        --mixer 3 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.0 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 1344 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 5 \
        --weight_decay 2e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0005 \
        --mixer_lr_ratio 1.5 \
        --mix_state_logit -1.0 \
        --gamma_logit -1.0 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        --compile \
        "$@" >> "results/traffic/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 192; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_traffic_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset traffic \
        --seed "$seed" \
        --data_path ../dataset/traffic/traffic.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.45 \
        --mixer 3 \
        --norm_len 672 \
        --revin \
        --revin_mean_jitter 0.04 \
        --revin_std_jitter 0.0 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 1344 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 10 \
        --weight_decay 3e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0005 \
        --mixer_lr_ratio 1.5 \
        --mix_state_logit -1.0 \
        --gamma_logit -1.5 \
        --loss_fn Smooth_L1 \
        --beta 0.2 \
        --compile \
        "$@" >> "results/traffic/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 336; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_traffic_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset traffic \
        --seed "$seed" \
        --data_path ../dataset/traffic/traffic.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.45 \
        --mixer 3 \
        --norm_len 672 \
        --revin \
        --revin_mean_jitter 0.03 \
        --revin_std_jitter 0.0 \
        --decompose ma \
        --decomp_kernel_size 169 \
        --patch_len 1344 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 10 \
        --weight_decay 3.5e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0005 \
        --mixer_lr_ratio 1.5 \
        --mix_state_logit -1.5 \
        --gamma_logit -1.5 \
        --loss_fn Smooth_L1 \
        --beta 0.2 \
        --compile \
        "$@" >> "results/traffic/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done

for seq_len in 1344; do
  for pred_len in 720; do
    for seed in {0..4}; do
      python -u run.py \
        --model_id "Chameleon_traffic_${seq_len}_${pred_len}_final_seed${seed}" \
        --dataset traffic \
        --seed "$seed" \
        --data_path ../dataset/traffic/traffic.csv \
        --seq_len "$seq_len" \
        --pred_len "$pred_len" \
        --e_layers 3 \
        --dropout 0.45 \
        --mixer 3 \
        --norm_len 672 \
        --revin \
        --revin_mean_jitter 0.045 \
        --revin_std_jitter 0.0 \
        --decompose ma \
        --decomp_kernel_size 337 \
        --patch_len 1344 \
        --d_mixer 32 \
        --enc_ffn \
        --embed_dropout 0.0 \
        --epochs 30 \
        --patience 10 \
        --weight_decay 5e-06 \
        --gamma 0.95 \
        --batch_size 16 \
        --lr 0.0005 \
        --mixer_lr_ratio 0.7 \
        --mix_state_logit -1.4 \
        --loss_fn Smooth_L1 \
        --beta 0.25 \
        --compile \
        "$@" >> "results/traffic/Chameleon_${seq_len}_${pred_len}_final.txt" 2>&1
    done
  done
done
