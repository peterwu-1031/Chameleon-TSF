model_name=SFNN
datapath=ETT-small
dataset=ETTh2

for rid in {0..9} ; do
    for sl in 168 336 672 1344 ; do
        for pl in 96 192 336 720 ; do
            if [ $pl -eq 96 ] ; then
                mixer="--mixer"
            elif [ $pl -eq 192 ] ; then
                mixer="--mixer"
            elif [ $pl -eq 336 ] ; then
                mixer=""
            elif [ $pl -eq 720 ] ; then
                mixer=""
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
              --n_layers 1 \
              $mixer \
              --de_mean \
              --layernorm \
              --batch_size 64 \
              --grad_accum 1 \
              --epochs 100 \
              --patience 20 \
              --weight_decay 0.0015 \
              --step_size 1 \
              --dropout 0.7 \
              --loss_fn MAE \
              --lr 0.0005 \
              --min_lr 5e-5 \
              --opt Adam \
              --gamma 0.9 \
              --norm_len 168
        done
    done
done
