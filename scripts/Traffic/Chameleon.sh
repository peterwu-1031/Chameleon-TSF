export CUDA_VISIBLE_DEVICES=1

model_name=TimeFilter
dataset=traffic

for sl in 1344; do
    for pl in 96; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt'
        for rid in {0..0} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt' 2>&1 \
            --seed $rid \
            --data_path ../../dataset/traffic/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints_new/ \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --patch_len 1344 \
            --patch_stride 1344 \
            --d_model 512 \
            --revin \
            --decompose none \
            --decomp_kernel_size 167 \
            --norm_len 1344 \
            --d_state 1 \
            --expand 4.0 \
            --d_mixer 64 \
            --batch_size 16 \
            --grad_accum 1 \
            --embed_dropout 0.0 \
            --dropout 0.5 \
            --epochs 30 \
            --patience 30 \
            --lr 1e-3 \
            --min_lr 0 \
            --weight_decay 0 \
            --loss_fn Smooth_L1 \
            --beta 0.3 \
            --mixer \
            --revin_mean_jitter 0.0 \
            --revin_std_jitter 0.0 \
            --scheduler cosine
        done
    done
done