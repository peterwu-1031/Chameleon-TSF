#!/usr/bin/env bash

model_name=Chameleon
dataset=double-pendulum

for sl in 192; do
    for pl in 96; do
        mkdir -p ./results/$dataset/
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ODE/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 4 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 24 \
            --patch_stride 24 \
            --d_model 256 \
            --expand 2.0 \
            --revin \
            --revin_mean_jitter 0.02 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 25 \
            --norm_len 192 \
            --d_state 8 \
            --d_mixer 256 \
            --mix_state_logit 0.0 \
            --gamma_logit 2.0 \
            --batch_size 64 \
            --grad_accum 1 \
            --dropout 0.05 \
            --enc_dropout 0.05 \
            --embed_dropout 0.05 \
            --epochs 50 \
            --patience 50 \
            --lr 5e-4 \
            --min_lr 5e-5 \
            --weight_decay 1e-6 \
            --scheduler step \
            --step_size 1 \
            --gamma 0.9 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --ema_decay 0.995 \
            --mixer
        done
    done
done
