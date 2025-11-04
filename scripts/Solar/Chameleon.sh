#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --output=./Chameleon_solar_192.log
eval "$(conda shell.bash hook)" && conda activate tsf
model_name=Chameleon
datapath=solar
dataset=solar


for rid in {0} ; do
    for sl in 576; do
        for pl in 720 336 192 96; do
            if [ $pred_len -eq 720 ] ; then
                wd=0.0001
            else
                wd=0.00005
            fi
            python -u run.py \
            --data_path ../dataset/"$datapath"/"$dataset".csv \
            --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 2 \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 72 \
            --expand 1.0 \
            --d_state 8 \
            --batch_size 32 \
            --grad_accum 16 \
            --dropout 0.1 \
            --epochs 50 \
            --patience 10 \
            --step_size 1 \
            --lr 0.005 \
            --min_lr 5e-5 \
            --opt Adam \
            --weight_decay $wd \
            --gamma 0.85 \
            --loss_fn MSE \
            --norm_len 144
        done
    done
done

for rid in {0} ; do
    for sl in 576; do
        for pl in 720 336 192 96; do
            if [ $pred_len -eq 720 ] ; then
                wd=0.0001
            else
                wd=0.00005
            fi
            python -u run.py \
            --data_path ../dataset/"$datapath"/"$dataset".csv \
            --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 2 \
            --patch_len 72 \
            --patch_stride 72 \
            --d_model 72 \
            --expand 1.0 \
            --d_state 8 \
            --d_kernel 32 \
            --batch_size 32 \
            --grad_accum 16 \
            --dropout 0.1 \
            --epochs 50 \
            --patience 10 \
            --step_size 1 \
            --lr 0.005 \
            --min_lr 5e-5 \
            --opt Adam \
            --weight_decay $wd \
            --gamma 0.85 \
            --loss_fn MSE \
            --norm_len 144 \
            --mixer
        done
    done
done