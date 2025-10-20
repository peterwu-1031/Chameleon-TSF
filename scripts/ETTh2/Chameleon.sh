export CUDA_VISIBLE_DEVICES=1

model_name=Chameleon
dataset=ETTh2

# for sl in 1344 672 336 192 96 ; do
for sl in 336; do
    for pl in 336; do
        echo > ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt'
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt' 2>&1 \
            --seed $rid \
            --data_path ../../dataset/ETT-small/"$dataset".csv \
            --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 3 \
            --patch_len 48 \
            --patch_stride 48 \
            --d_model 48 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 168 \
            --d_state 10 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 128 \
            --dropout 0.45 \
            --warmup_epochs 0 \
            --epochs 200 \
            --patience 200 \
            --lr 3e-4 \
            --min_lr 2e-5 \
            --weight_decay 4e-4 \
            --gamma 0.85 \
            --loss_fn MSE \
            --compile \
            --mixer
        done
    done
done

# for sl in 672; do
#     for pl in 192; do
#         echo > ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt'
#         for rid in {0..9} ; do
#             python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'_new.txt' 2>&1 \
#             --seed $rid \
#             --data_path ../../dataset/ETT-small/"$dataset".csv \
#             --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
#             --model $model_name \
#             --dataset $dataset \
#             --ckpt_path ./checkpoints/ \
#             --seq_len $sl \
#             --pred_len $pl \
#             --n_layers 1 \
#             --patch_len 96 \
#             --patch_stride 96 \
#             --d_model 96 \
#             --revin \
#             --decompose ma \
#             --decomp_kernel_size 95 \
#             --norm_len 168 \
#             --d_state 8 \
#             --expand 1.0 \
#             --d_kernel 64 \
#             --batch_size 128 \
#             --dropout 0.35 \
#             --warmup_epochs 0 \
#             --epochs 200 \
#             --patience 200 \
#             --lr 3e-4 \
#             --min_lr 3e-5 \
#             --weight_decay 3e-4 \
#             --gamma 0.8 \
#             --loss_fn MAE \
#             --compile \
#             --mixer
#         done
#     done
#     for pl in 96; do
#         echo > ./results/$dataset/$model_name'_'$sl'_'$pl.txt
#         for rid in {0..9} ; do
#             python -u run.py >> ./results/$dataset/$model_name'_'$sl'_'$pl'.txt' 2>&1 \
#             --seed $rid \
#             --data_path ../../dataset/ETT-small/"$dataset".csv \
#             --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
#             --model $model_name \
#             --dataset $dataset \
#             --ckpt_path ./checkpoints/ \
#             --seq_len $sl \
#             --pred_len $pl \
#             --n_layers 1 \
#             --patch_len 96 \
#             --patch_stride 96 \
#             --d_model 96 \
#             --revin \
#             --decompose ma \
#             --decomp_kernel_size 95 \
#             --norm_len 168 \
#             --d_state 8 \
#             --expand 1.0 \
#             --d_kernel 64 \
#             --batch_size 128 \
#             --dropout 0.25 \
#             --warmup_epochs 0 \
#             --epochs 200 \
#             --patience 200 \
#             --lr 3e-4 \
#             --min_lr 3e-5 \
#             --weight_decay 3e-4 \
#             --gamma 0.8 \
#             --loss_fn MAE \
#             --compile \
#             --mixer
#         done
#     done
# done