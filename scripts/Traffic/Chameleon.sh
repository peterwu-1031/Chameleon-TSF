#!/usr/bin/env bash
#SBATCH --job-name=tsf
#SBATCH --output=./Chameleon.log


eval "$(conda shell.bash hook)" && conda activate tsf
# export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# export PYTHONWARNINGS="ignore:::torch.fx.experimental.symbolic_shapes"

model_name=Chameleon
dataset=traffic

# for sl in 1344 672 336 192 96 ; do
for sl in 1344; do
    for pl in 96; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..0} ; do
            # DDP: set NPROC to number of GPUs to use on this node 
            # NPROC=${NPROC:-2}
            # torchrun --nproc_per_node=${NPROC} run.py \
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../dataset/traffic/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --patch_len 168 \
            --patch_stride 168 \
            --d_model 168 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 168 \
            --d_state 12 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --dropout 0.15 \
            --epochs 200 \
            --patience 200 \
            --lr 4e-4 \
            --min_lr 1e-5 \
            --weight_decay 4e-5 \
            --gamma 0.9 \
            --loss_fn MSE \
            --beta 1.5 \
            --compile \
            --kernel_tile 1024
        done
    done
done