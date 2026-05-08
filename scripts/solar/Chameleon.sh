#!/usr/bin/env bash

model_name=Chameleon
dataset=solar

for sl in 1008; do
    for pl in 96; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/solar/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}_new" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --revin \
            --revin_mean_jitter 0.025 \
            --revin_std_jitter 0.01 \
            --decompose ma \
            --dropout 0.05 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --mixer \
            --compile \
            --patch_len 144 \
            --patch_stride 144 \
            --d_model 144 \
            --d_state 6 \
            --d_mixer 120 \
            --mix_state_logit 0.0 \
            --gamma_logit 2.0 \
            --norm_len 1008 \
            --decomp_kernel_size 73 \
            --batch_size 256 \
            --grad_accum 3 \
            --epochs 50 \
            --patience 10 \
            --lr 9e-4 \
            --min_lr 9e-5 \
            --weight_decay 3e-5 \
            --beta 0.05
        done
    done

    for pl in 192; do
        mkdir -p "./results/$dataset"
        echo > "./results/$dataset/${model_name}_${sl}_${pl}.txt"
        for rid in {0..9}; do
            python -u run.py >> "./results/$dataset/${model_name}_${sl}_${pl}.txt" 2>&1 \
            --seed "$rid" \
            --data_path ../dataset/solar/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}_new" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --revin \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.02 \
            --decompose ma \
            --dropout 0.1 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 72 \
            --d_state 16 \
            --d_mixer 64 \
            --norm_len 1008 \
            --decomp_kernel_size 143 \
            --batch_size 256 \
            --grad_accum 3 \
            --epochs 40 \
            --patience 10 \
            --lr 1e-3 \
            --min_lr 1e-4 \
            --weight_decay 4e-5 \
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
            --data_path ../dataset/solar/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --revin \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.02 \
            --decompose ma \
            --dropout 0.1 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 72 \
            --d_state 16 \
            --d_mixer 128 \
            --norm_len 1008 \
            --decomp_kernel_size 143 \
            --batch_size 256 \
            --grad_accum 3 \
            --epochs 50 \
            --patience 10 \
            --lr 1e-3 \
            --min_lr 1e-4 \
            --weight_decay 4e-5 \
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
            --data_path ../dataset/solar/"$dataset".csv \
            --model_id "${model_name}_${dataset}_${sl}_${pl}_seed${rid}" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --revin \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.02 \
            --decompose ma \
            --dropout 0.1 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 72 \
            --d_state 16 \
            --d_mixer 128 \
            --norm_len 1008 \
            --decomp_kernel_size 143 \
            --batch_size 256 \
            --grad_accum 3 \
            --epochs 40 \
            --patience 10 \
            --lr 1e-3 \
            --min_lr 1e-4 \
            --weight_decay 4e-5 \
            --beta 0.05 \
            --mixer \
            --compile
        done
    done
done