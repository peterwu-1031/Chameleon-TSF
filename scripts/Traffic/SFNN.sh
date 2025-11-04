model_name=SFNN
datapath=traffic
dataset=traffic

for rid in {0..9} ; do
    for sl in 168 336 672 1344 ; do
        for pl in 96 192 336 720 ; do
            python -u run.py >> ./results/$dataset/$model_name.txt 2>&1 \
              --data_path ./dataset/"$datapath"/"$dataset".csv \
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
              --n_layers 4 \
              --batch_size 16 \
              --grad_accum 1 \
              --epochs 100 \
              --patience 20 \
              --weight_decay 0.00005 \
              --step_size 1 \
              --dropout 0.1 \
              --loss_fn MSE \
              --lr 0.0004 \
              --min_lr 1e-5 \
              --opt Adam \
              --gamma 0.9 \
              --norm_len 168
        done
    done
done
