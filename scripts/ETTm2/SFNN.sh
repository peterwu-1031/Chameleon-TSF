model_name=SFNN
datapath=ETT-small
dataset=ETTm2

for rid in {0..9} ; do
    for sl in 96 192 384 672 1344 ; do
        for pl in 96 192 336 720 ; do
            if [ $pl -eq 96 ]; then
                mixer="--mixer"
                wd=0.0005
                bs=64
            elif [ $pl -eq 192 ]; then
                mixer="--mixer"
                wd=0.001
                bs=64
            elif [ $pl -eq 336 ]; then
                mixer="--mixer"
                wd=0.0015
                bs=256
            else
                mixer=""
                wd=0.002
                bs=256
            fi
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
              --n_layers 2 \
              $mixer \
              --de_mean \
              --layernorm \
              --batch_size $bs \
              --grad_accum 1 \
              --epochs 100 \
              --patience 20 \
              --weight_decay $wd \
              --step_size 1 \
              --dropout 0.7 \
              --loss_fn MAE \
              --lr 0.0005 \
              --min_lr 5e-5 \
              --opt Adam \
              --gamma 0.9 \
              --norm_len 96
        done
    done
done
