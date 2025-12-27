#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=32G
eval "$(conda shell.bash hook)" && conda activate tsf
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2

model_name=Chameleon
dataset=ETTm2

for sl in 1344; do
    # for pl in 720; do
    #     mkdir -p ./results/$dataset/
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
    #         --e_layers 3 \
    #         --d_layers 0 \
    #         --patch_len 96 \
    #         --patch_stride 96 \
    #         --d_model 96 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 96 \
    #         --d_state 8 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.1 \
    #         --epochs 5 \
    #         --patience 5 \
    #         --lr 2e-4 \
    #         --min_lr 2e-5 \
    #         --weight_decay 1.4e-4 \
    #         --gamma 0.95 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    # for pl in 336; do
    #     mkdir -p ./results/$dataset/
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
    #     for rid in {9..0} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
    #         --seed $rid \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --e_layers 3 \
    #         --d_layers 0 \
    #         --patch_len 96 \
    #         --patch_stride 96 \
    #         --d_model 96 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 96 \
    #         --d_state 8 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.1 \
    #         --epochs 5 \
    #         --patience 5 \
    #         --lr 4e-4 \
    #         --min_lr 4e-5 \
    #         --weight_decay 1.2e-4 \
    #         --gamma 0.95 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    # for pl in 192; do
    #     mkdir -p ./results/$dataset/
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
    #         --e_layers 3 \
    #         --d_layers 0 \
    #         --patch_len 96 \
    #         --patch_stride 96 \
    #         --d_model 96 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 96 \
    #         --d_state 8 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.2 \
    #         --epochs 5 \
    #         --patience 5 \
    #         --lr 5e-4 \
    #         --min_lr 5e-5 \
    #         --weight_decay 9e-5 \
    #         --gamma 0.95 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
    # for pl in 96; do
    #     mkdir -p ./results/$dataset/
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
    #     for rid in {9..0} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
    #         --seed $rid \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --e_layers 3 \
    #         --d_layers 0 \
    #         --patch_len 96 \
    #         --patch_stride 96 \
    #         --d_model 96 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 96 \
    #         --d_state 8 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 128 \
    #         --dropout 0.15 \
    #         --epochs 5 \
    #         --patience 5 \
    #         --lr 5e-4 \
    #         --min_lr 5e-5 \
    #         --weight_decay 8e-5 \
    #         --gamma 0.95 \
    #         --loss_fn MAE \
    #         --compile \
    #         --mixer
    #     done
    # done
done