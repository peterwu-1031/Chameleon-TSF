#!/usr/bin/env bash

model_name=Chameleon
dataset=electricity

for sl in 1344; do
    for pl in 96; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/electricity/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 336 \
            --patch_stride 336 \
            --d_model 336 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 8 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --dropout 0.5 \
            --epochs 50 \
            --patience 20 \
            --lr 7e-4 \
            --min_lr 7e-5 \
            --gamma 0.95 \
            --weight_decay 6e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.1 \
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
            --data_path ../dataset/electricity/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 672 \
            --patch_stride 672 \
            --d_model 672 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 8 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --dropout 0.55 \
            --epochs 40 \
            --patience 40 \
            --lr 8e-4 \
            --min_lr 8e-5 \
            --gamma 0.95 \
            --weight_decay 6e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.05 \
            --mixer \
            --compile
        done
    done

    for pl in 336; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/electricity/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 672 \
            --patch_stride 672 \
            --d_model 672 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 8 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --dropout 0.6 \
            --epochs 40 \
            --patience 40 \
            --lr 8e-4 \
            --min_lr 8e-5 \
            --gamma 0.95 \
            --weight_decay 6e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.05 \
            --mixer \
            --compile
        done
    done

    for pl in 720; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/electricity/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --d_layers 0 \
            --enc_ffn \
            --patch_len 672 \
            --patch_stride 672 \
            --d_model 672 \
            --revin \
            --revin_mean_jitter 0.03 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 6 \
            --expand 1.0 \
            --d_mixer 256 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --dropout 0.5 \
            --epochs 20 \
            --patience 20 \
            --lr 8e-4 \
            --min_lr 8e-5 \
            --gamma 0.95 \
            --weight_decay 6e-6 \
            --loss_fn Smooth_L1 \
            --beta 0.05 \
            --mixer \
            --compile
        done
    done
done