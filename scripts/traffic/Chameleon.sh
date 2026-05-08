#!/usr/bin/env bash

model_name=Chameleon
dataset=traffic

for sl in 1344; do
    for pl in 96; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/traffic/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --enc_ffn \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 1344 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 1.5 \
            --d_mixer 128 \
            --embed_dropout 0.0 \
            --enc_dropout 0.4 \
            --dropout 0.4 \
            --batch_size 16 \
            --epochs 30 \
            --patience 30 \
            --lr 5e-4 \
            --gamma 0.95 \
            --weight_decay 2e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --compile \
            --mixer
        done
    done

    for pl in 192; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/traffic/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --enc_ffn \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 1344 \
            --revin \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 1.5 \
            --d_mixer 128 \
            --embed_dropout 0.0 \
            --enc_dropout 0.4 \
            --dropout 0.4 \
            --batch_size 16 \
            --epochs 30 \
            --patience 30 \
            --lr 5e-4 \
            --gamma 0.95 \
            --weight_decay 2.5e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --compile \
            --mixer
        done
    done

    for pl in 336; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/traffic/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --enc_ffn \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 1344 \
            --revin \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 2.0 \
            --d_mixer 128 \
            --embed_dropout 0.0 \
            --enc_dropout 0.4 \
            --dropout 0.4 \
            --batch_size 16 \
            --epochs 30 \
            --patience 30 \
            --lr 5e-4 \
            --gamma 0.95 \
            --weight_decay 3e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --compile \
            --mixer
        done
    done

    for pl in 720; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/traffic/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --enc_ffn \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 1344 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 2.0 \
            --d_mixer 128 \
            --embed_dropout 0.0 \
            --enc_dropout 0.5 \
            --dropout 0.5 \
            --batch_size 16 \
            --epochs 50 \
            --patience 50 \
            --lr 5e-4 \
            --gamma 0.95 \
            --weight_decay 1.5e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --compile \
            --mixer
        done
    done
done
