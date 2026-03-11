export CUDA_VISIBLE_DEVICES=0

model_name=Chameleon
dataset=traffic

for sl in 1344; do
    for pl in 96; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        for rid in {0..0} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
            --seed $rid \
            --data_path ../../dataset/traffic/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --d_layers 3 \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 1344 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 1.0 \
            --d_mixer 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --enc_dropout 0.2 \
            --dropout 0.5 \
            --epochs 50 \
            --patience 50 \
            --lr 5e-4 \
            --min_lr 5e-5 \
            --weight_decay 0 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --revin_mean_jitter 0.05 \
            --revin_std_jitter 0.01 \
            --scheduler step \
            --gamma 0.95 \
            --compile
        done
    done
done