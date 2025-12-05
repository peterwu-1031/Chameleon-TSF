export CUDA_VISIBLE_DEVICES=1

model_name=Chameleon
datapath=ETT-small
dataset=ETTh1

# for sl in 1344 672 336 192 96 ; do
for sl in 1344; do
    for pl in 96 192 336 720; do
        for rid in {0..9} ; do
            if [ $pl -ge 336 ] ; then
                let bs=128
                if [ $sl -ge 336 ] ; then
                    let patch_len=$sl/7
                else
                    let patch_len=48
                fi
            else
                let bs=64
                if [ $sl -ge 192 ] ; then
                    let patch_len=$sl/4
                else
                    let patch_len=48
                fi
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --patch_len $patch_len \
            --batch_size $bs \
            --dropout 0.7 \
            --embed_dropout 0.7 \
            --epochs 80 \
            --patience 20 \
            --lr 0.0005 \
            --weight_decay 0.0005 \
            --gamma 0.7 \
            --loss_fn MAE
        done
    done
done