#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=./Chameleon.log
eval "$(conda shell.bash hook)" && conda activate tsf
export PYTHONUNBUFFERED=1
# export CUDA_VISIBLE_DEVICES=1
model_name=Chameleon
dataset=ETTh2

for sl in 672; do
    for pl in 720; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ETT/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --d_layers 0 \
            --patch_len 96 \
            --patch_stride 96 \
            --d_model 96 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 49 \
            --norm_len 48 \
            --d_state 1 \
            --expand 1.0 \
            --d_mixer 128 \
            --batch_size 512 \
            --dropout 0.4 \
            --epochs 80 \
            --patience 80 \
            --lr 3e-4 \
            --min_lr 6e-5 \
            --weight_decay 4e-5 \
            --gamma 0.9 \
            --loss_fn Smooth_L1 \
            --beta 0.1 \
            --mixer
        done
    done
    for pl in 336; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ETT/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --patch_len 48 \
            --patch_stride 48 \
            --d_model 48 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 96 \
            --d_state 1 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 256 \
            --dropout 0.15 \
            --epochs 200 \
            --patience 200 \
            --lr 2e-4 \
            --min_lr 1.5e-5 \
            --weight_decay 9e-5 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --mixer
        done
    done
    for pl in 192; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ETT/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --patch_len 48 \
            --patch_stride 48 \
            --d_model 48 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 96 \
            --d_state 1 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 256 \
            --dropout 0.25 \
            --epochs 200 \
            --patience 200 \
            --lr 2e-4 \
            --min_lr 3e-5 \
            --weight_decay 1e-4 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --mixer
        done
    done
    for pl in 96; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/ETT/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --patch_len 48 \
            --patch_stride 48 \
            --d_model 48 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 96 \
            --d_state 1 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 256 \
            --dropout 0.25 \
            --epochs 200 \
            --patience 200 \
            --lr 2e-4 \
            --min_lr 3e-5 \
            --weight_decay 1e-4 \
            --gamma 0.95 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --mixer
        done
    done
done