export CUDA_VISIBLE_DEVICES=0

model_name=Chameleon
datapath=solar
dataset=solar


# for rid in {0} ; do
#     for sl in 576; do
#         for pl in 720 336 192 96; do
#             if [ $pred_len -eq 720 ] ; then
#                 wd=0.0001
#             else
#                 wd=0.00005
#             fi
#             python -u run.py \
#             --data_path ../../dataset/"$datapath"/"$dataset".csv \
#             --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
#             --model $model_name \
#             --dataset $dataset \
#             --features M \
#             --target OT \
#             --freq h \
#             --ckpt_path ./checkpoints/ \
#             --seq_len $sl \
#             --label_len 1 \
#             --pred_len $pl \
#             --e_layers 3 \
#             --patch_len 36 \
#             --patch_stride 36 \
#             --batch_size 32 \
#             --grad_accum 16 \
#             --dropout 0.1 \
#             --epochs 50 \
#             --patience 10 \
#             --step_size 1 \
#             --lr 0.005 \
#             --min_lr 5e-5 \
#             --opt Adam \
#             --weight_decay $wd \
#             --gamma 0.85 \
#             --loss_fn MSE \
#             --mixer \
#             --norm_len 144
#         done
#     done
# done


for sl in 576; do
    for pl in 720 336 192 96; do
        for rid in {0} ; do
            if [ $pred_len -eq 720 ] ; then
                wd=0.0001
            else
                wd=0.00005
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --features M \
            --target OT \
            --freq h \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --label_len 1 \
            --pred_len $pl \
            --e_layers 3 \
            --patch_len 36 \
            --patch_stride 36 \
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
            --mixer \
            --norm_len 144
        done
    done
done