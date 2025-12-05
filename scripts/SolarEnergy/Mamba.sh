export CUDA_VISIBLE_DEVICES=1

model_name=Chameleon
datapath=solar
dataset=solar


for rid in {0} ; do
    for sl in 144; do
        for pl in 96; do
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
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 3 \
            --patch_len 36 \
            --batch_size 64 \
            --grad_accum 8 \
            --dropout 0.1 \
            --epochs 50 \
            --patience 5 \
            --lr 0.005 \
            --weight_decay $wd \
            --gamma 0.85
        done
    done
done