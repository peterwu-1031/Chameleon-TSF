export CUDA_VISIBLE_DEVICES=2

model_name=Chameleon
datapath=ETT-small
dataset=ETTh2

# for sl in 1344 672 336 192 96 ; do
for sl in 672; do
    for pl in 192; do
        for rid in {0..9} ; do
            if [ $pl -eq 96 ] ; then
                bs=128
                drop=0.45
                e_drop=0.55
                pt=100
                epochs=200
                lr=5e-4
                min_lr=2.5e-5
                gamma=0.8
                wd=0.0006
                let patch_len=$sl/4
            elif [ $pl -eq 192 ] ; then
                bs=64
                drop=0.75
                e_drop=0.65
                pt=120
                epochs=120
                lr=1.2e-4
                min_lr=1.5e-5
                gamma=0.65
                wd=0.0004
                let patch_len=$sl/4
            else
                bs=64
                drop=0.6
                e_drop=0.7
                pt=40
                epochs=40
                lr=1.5e-5
                min_lr=1.5e-5
                gamma=0.8
                wd=0.0003
                let patch_len=$sl/4
            fi

            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --e_layers 1 \
            --e_layers 1 \
            --e_layers 1 \
            --e_layers 1 \
            --patch_len $patch_len \
            --d_ff $patch_len \
            --d_kernel 2 \
            --batch_size $bs \
            --dropout $drop \
            --embed_dropout $e_drop \
            --epochs $epochs \
            --patience $pt \
            --lr $lr \
            --min_lr $min_lr \
            --weight_decay $wd \
            --gamma $gamma \
            --loss_fn MAE \
            --mixer
        done
    done
done