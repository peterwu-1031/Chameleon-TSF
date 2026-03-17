export CUDA_VISIBLE_DEVICES=1

model_name=SFNN
datapath=solar
dataset=solar

# for rid in {0..9} ; do
for rid in {0} ; do
    # for sl in 144 288 576 1008 ; do
    for sl in 288 ; do
        for pl in 96 192 336 720 ; do
            if [ $pl -eq 96 ] ; then
                wd=0
                lf="MAE"
                dr=0.7
                lr=5e-4
                ga=2
            else
                wd=0.001
                lf="MSE"
                dr=0.1
                lr=5e-3
                ga=4
            fi
            python -u run.py >> ./results/$dataset/$model_name.txt 2>&1 \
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
              --mixer \
              --de_mean \
              --batch_size 128 \
              --grad_accum $ga \
              --epochs 150 \
              --patience 20 \
              --weight_decay $wd \
              --step_size 1 \
              --dropout $dr \
              --loss_fn $lf \
              --lr $lr \
              --min_lr 5e-5 \
              --opt Adam \
              --gamma 0.9 \
              --norm_len 144
        done
    done
done