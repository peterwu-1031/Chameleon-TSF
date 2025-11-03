export CUDA_VISIBLE_DEVICES=2
model_name=Chameleon
dataset=ETTh2

# for sl in 672; do
#     for pl in 720; do
#         echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
#         for rid in {0..0} ; do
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
#             --norm_len 672 \
#             --d_state 1 \
#             --expand 1.0 \
#             --d_kernel 64 \
#             --batch_size 128 \
#             --embed_dropout 0.5 \
#             --dropout 0.5 \
#             --epochs 150 \
#             --patience 150 \
#             --lr 2e-4 \
#             --min_lr 2e-5 \
#             --weight_decay 6e-5 \
#             --gamma 0.9 \
#             --loss_fn Smooth_L1 \
#             --beta 0.4 \
#             --compile \
#             --mixer
#         done
#     done
# done

for sl in 672; do
#     for pl in 96; do
#         echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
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
#             --patch_len 48 \
#             --patch_stride 48 \
#             --d_model 48 \
#             --revin \
#             --decompose ma \
#             --decomp_kernel_size 95 \
#             --norm_len 96 \
#             --d_state 1 \
#             --expand 1.0 \
#             --d_kernel 64 \
#             --batch_size 128 \
#             --dropout 0.25 \
#             --epochs 200 \
#             --patience 200 \
#             --lr 2e-4 \
#             --min_lr 2e-5 \
#             --weight_decay 1e-4 \
#             --gamma 0.9 \
#             --loss_fn Smooth_L1 \
#             --beta 0.25 \
#             --compile \
#             --mixer
#         done
#     done
#     for pl in 192; do
#         echo > ./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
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
#             --patch_len 48 \
#             --patch_stride 48 \
#             --d_model 48 \
#             --revin \
#             --decompose ma \
#             --decomp_kernel_size 95 \
#             --norm_len 96 \
#             --d_state 1 \
#             --expand 1.0 \
#             --d_kernel 64 \
#             --batch_size 128 \
#             --dropout 0.25 \
#             --epochs 200 \
#             --patience 200 \
#             --lr 2e-4 \
#             --min_lr 2e-5 \
#             --weight_decay 1e-4 \
#             --gamma 0.9 \
#             --loss_fn Smooth_L1 \
#             --beta 0.425 \
#             --compile \
#             --mixer
#         done
#     done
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
            --n_layers 1 \
            --patch_len 48 \
            --patch_stride 48 \
            --d_model 48 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 96 \
            --d_state 1 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 128 \
            --dropout 0.25 \
            --epochs 200 \
            --patience 200 \
            --lr 1.5e-4 \
            --min_lr 1.5e-5 \
            --weight_decay 3.5e-5 \
            --gamma 0.925 \
            --loss_fn Smooth_L1 \
            --beta 0.4 \
            --compile \
            --mixer
        done
    done
done