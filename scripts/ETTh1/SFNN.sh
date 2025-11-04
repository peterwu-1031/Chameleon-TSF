model_name=SFNN
dataset=ETTh1
> ./results/$dataset/$model_name.txt

for rid in {0..9} ; do
    for sl in 1344 168 336 672 1344 ; do
        for pl in 96 192 336 720 ; do
            python -u run.py >> ./results/$dataset/$model_name.txt 2>&1 \
              --data_path ../../dataset/ETT-small/"$dataset".csv \
              --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
              --model $model_name \
              --dataset $dataset \
              --seq_len $sl \
              --pred_len $pl \
              --n_layers 1 \
              --de_mean \
              --layernorm \
              --batch_size 64 \
              --epochs 50 \
              --weight_decay 0.001 \
              --dropout 0.7 \
              --loss_fn MAE \
              --lr 0.0005 \
              --norm_len 96 \
              --seed $rid \
              --gamma 0.85 \
              --patience 30 \
              --opt Adam \
              --min_lr 5e-5
        done
    done
done
