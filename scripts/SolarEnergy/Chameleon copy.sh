#!/usr/bin/env bash
# eval "$(conda shell.bash hook)" && conda activate tsf
export PYTHONUNBUFFERED=1

model_name=Chameleon
dataset=solar

for sl in 672; do
    # for pl in 720; do
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
    #     for rid in {0..9} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
    #         --seed $rid \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --e_layers 1 \
    #         --patch_len 192 \
    #         --patch_stride 192 \
    #         --d_model 192 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 168 \
    #         --d_state 12 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.75 \
    #         --epochs 25 \
    #         --patience 25 \
    #         --lr 4e-4 \
    #         --min_lr 1.5e-5 \
    #         --weight_decay 1.5e-4 \
    #         --gamma 0.8 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    # for pl in 336; do
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
    #     for rid in {0..9} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
    #         --seed $rid \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --e_layers 1 \
    #         --patch_len 192 \
    #         --patch_stride 192 \
    #         --d_model 192 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 167 \
    #         --norm_len 192 \
    #         --d_state 12 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.7 \
    #         --epochs 30 \
    #         --patience 30 \
    #         --lr 2.75e-4 \
    #         --min_lr 1.5e-5 \
    #         --weight_decay 1.5e-4 \
    #         --gamma 0.875 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    # for pl in 192; do
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt'
    #     for rid in {0..9} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt' 2>&1 \
    #         --seed $rid \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --e_layers 1 \
    #         --patch_len 336 \
    #         --patch_stride 336 \
    #         --d_model 336 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 168 \
    #         --d_state 10 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 64 \
    #         --dropout 0.75 \
    #         --epochs 200 \
    #         --patience 200 \
    #         --lr 1.5e-4 \
    #         --min_lr 6e-5 \
    #         --weight_decay 1.5e-4 \
    #         --gamma 0.9 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    for pl in 96; do
        mkdir -p ./results/$dataset/
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {1..0} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ETT-small/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 2 \
            --d_layers 1 \
            --patch_len 96 \
            --patch_stride 96 \
            --d_model 96 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 49 \
            --norm_len 96 \
            --d_state 16 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 128 \
            --dropout 0.5 \
            --enc_dropout 0.2 \
            --epochs 30 \
            --patience 30 \
            --lr 2e-4 \
            --min_lr 1e-5 \
            --weight_decay 1e-4 \
            --enc_wd 1e-4 \
            --gamma 0.85 \
            --loss_fn MAE \
            --compile \
            --mixer
        done
    done
done