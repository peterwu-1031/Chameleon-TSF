export CUDA_VISIBLE_DEVICES=1

model_name=Chameleon
datapath=ETT-small
dataset=ETTh1

# for sl in 1344 672 336 192 96 ; do
for sl in 1344; do
    for pl in 96; do
        for rid in {0..9} ; do
            drop=0.5
            if [ $pl -eq 336 ] ; then
                e_drop=0.6
            else
                e_drop=0.7
            fi
            if [ $pl -ge 336 ] ; then
                bs=128
                pt=20
                epochs=20
                lr=5e-4
                min_lr=2.5e-5
                wd=0.0008
                if [ $sl -ge 336 ] ; then
                    let patch_len=$sl/7
                else
                    patch_len=48
                fi
            else
                bs=64
                pt=100
                epochs=200
                lr=2.5e-4
                min_lr=5e-5
                wd=0.0005
                if [ $sl -ge 192 ] ; then
                    let patch_len=$sl/4
                else
                    patch_len=48
                fi
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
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
            --gamma 0.7 \
            --loss_fn MAE \
            --mixer
        done
    done
    for pl in 192; do
        for rid in {0..9} ; do
            drop=0.5
            if [ $pl -eq 336 ] ; then
                e_drop=0.6
            else
                e_drop=0.7
            fi
            if [ $pl -ge 336 ] ; then
                bs=128
                pt=20
                epochs=20
                lr=5e-4
                min_lr=2.5e-5
                wd=0.0008
                if [ $sl -ge 336 ] ; then
                    let patch_len=$sl/7
                else
                    patch_len=48
                fi
            else
                bs=64
                pt=100
                epochs=200
                lr=2.5e-4
                min_lr=5e-5
                wd=0.0005
                if [ $sl -ge 192 ] ; then
                    let patch_len=$sl/4
                else
                    patch_len=48
                fi
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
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
            --gamma 0.7 \
            --loss_fn MAE \
            --mixer
        done
    done
    for pl in 336; do
        for rid in {0..9} ; do
            drop=0.5
            if [ $pl -eq 336 ] ; then
                e_drop=0.6
            else
                e_drop=0.7
            fi
            if [ $pl -ge 336 ] ; then
                bs=128
                pt=20
                epochs=20
                lr=5e-4
                min_lr=2.5e-5
                wd=0.0008
                if [ $sl -ge 336 ] ; then
                    let patch_len=$sl/7
                else
                    patch_len=48
                fi
            else
                bs=64
                pt=100
                epochs=200
                lr=2.5e-4
                min_lr=5e-5
                wd=0.0005
                if [ $sl -ge 192 ] ; then
                    let patch_len=$sl/4
                else
                    patch_len=48
                fi
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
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
            --gamma 0.7 \
            --loss_fn MAE \
            --mixer
        done
    done
    for pl in 720; do
        for rid in {0..9} ; do
            drop=0.5
            if [ $pl -eq 336 ] ; then
                e_drop=0.6
            else
                e_drop=0.7
            fi
            if [ $pl -ge 336 ] ; then
                bs=128
                pt=20
                epochs=20
                lr=5e-4
                min_lr=2.5e-5
                wd=0.0008
                if [ $sl -ge 336 ] ; then
                    let patch_len=$sl/7
                else
                    patch_len=48
                fi
            else
                bs=64
                pt=100
                epochs=200
                lr=2.5e-4
                min_lr=5e-5
                wd=0.0005
                if [ $sl -ge 192 ] ; then
                    let patch_len=$sl/4
                else
                    patch_len=48
                fi
            fi
            python -u run.py \
            --data_path ../../dataset/"$datapath"/"$dataset".csv \
            --model_id "$model_name"_"$dataset"_"$sl"_"$pl" \
            --model $model_name \
            --dataset $dataset \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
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
            --gamma 0.7 \
            --loss_fn MAE \
            --mixer
        done
    done
done