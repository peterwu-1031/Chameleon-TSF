#!/usr/bin/env bash

model_name=Chameleon
dataset=PEMS08

for sl in 288; do
    for pl in 48; do
        mkdir -p ./results/$dataset/
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'_base.txt'
        for rid in {0..0} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'_base.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/PEMS/"$dataset".npz \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl"_base \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 256 \
            --expand 1.0 \
            --revin \
            --revin_mean_jitter 0.02 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 73 \
            --norm_len 288 \
            --d_state 8 \
            --d_mixer 256 \
            --mix_state_logit 0.0 \
            --gamma_logit 2.0 \
            --batch_size 16 \
            --grad_accum 1 \
            --dropout 0.1 \
            --enc_dropout 0.1 \
            --embed_dropout 0.0 \
            --epochs 30 \
            --patience 30 \
            --lr 5e-4 \
            --min_lr 5e-5 \
            --weight_decay 2e-6 \
            --scheduler step \
            --step_size 1 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --beta 0.25 \
            --ema_decay 0.995 \
            --compile \
            --mixer
        done
    done
done
