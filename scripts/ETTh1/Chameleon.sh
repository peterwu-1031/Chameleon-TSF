export CUDA_VISIBLE_DEVICES=1

model_name=Chameleon
dataset=ETTh1

# for sl in 1344 672 336 192 96 ; do
for sl in 1344; do
    # for pl in 336; do
    #     echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
    #     for rid in {0..9} ; do
    #         python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
    #         --data_path ../../dataset/ETT-small/"$dataset".csv \
    #         --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --ckpt_path ./checkpoints/ \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --n_layers 1 \
    #         --patch_len 336 \
    #         --patch_stride 336 \
    #         --d_model 336 \
    #         --revin \
    #         --decompose ma \
    #         --decomp_kernel_size 95 \
    #         --norm_len 168 \
    #         --a0 0.5 \
    #         --d_state 4 \
    #         --expand 1.0 \
    #         --d_kernel 64 \
    #         --batch_size 256 \
    #         --dropout 0.5 \
    #         --epochs 200 \
    #         --patience 100 \
    #         --lr 4e-4 \
    #         --min_lr 4e-5 \
    #         --weight_decay 4e-4 \
    #         --gamma 0.8 \
    #         --loss_fn MAE
    #     done
    # done
    for pl in 192 96; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../../dataset/ETT-small/"$dataset".csv \
            --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
            --patch_len 336 \
            --patch_stride 336 \
            --d_model 336 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 168 \
            --d_state 8 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 64 \
            --dropout 0.75 \
            --warmup_epochs 0 \
            --epochs 200 \
            --patience 200 \
            --lr 2e-4 \
            --min_lr 4e-5 \
            --weight_decay 8e-5 \
            --gamma 0.85 \
            --loss_fn MAE \
            --compile \
            --mixer
        done
    done
done