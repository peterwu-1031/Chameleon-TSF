export CUDA_VISIBLE_DEVICES=0

model_name=Chameleon
dataset=ETTh2

# for sl in 1344 672 336 192 96 ; do
for sl in 672; do
    for pl in 96; do
        echo > ./results/$dataset/$model_name'_'$pl.txt
        for rid in {0..9} ; do
            python -u run.py >> ./results/$dataset/$model_name'_'$pl'.txt' 2>&1 \
            --data_path ../../dataset/ETT-small/"$dataset".csv \
            --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
            --model $model_name \
            --dataset $dataset \
            --ckpt_path ./checkpoints/ \
            --seq_len $sl \
            --pred_len $pl \
            --n_layers 1 \
            --patch_len 168 \
            --patch_stride 168 \
            --d_model 168 \
            --revin \
            --decompose ma \
            --decomp_kernel_size 95 \
            --norm_len 168 \
            --a0 0.5 \
            --d_state 4 \
            --expand 1.0 \
            --d_kernel 64 \
            --batch_size 128 \
            --dropout 0.55 \
            --epochs 200 \
            --patience 100 \
            --lr 4e-4 \
            --min_lr 2e-5 \
            --weight_decay 4e-4 \
            --gamma 0.8 \
            --loss_fn MAE
        done
    done
    # for pl in 192; do
    #     for rid in {0..9} ; do
    #         drop=0.5
    #         if [ $pl -eq 336 ] ; then
    #             e_drop=0.6
    #         else
    #             e_drop=0.7
    #         fi
    #         if [ $pl -ge 336 ] ; then
    #             bs=128
    #             pt=20
    #             epochs=20
    #             lr=5e-4
    #             min_lr=2.5e-5
    #             wd=0.0008
    #             if [ $sl -ge 336 ] ; then
    #                 let patch_len=$sl/7
    #             else
    #                 patch_len=48
    #             fi
    #         else
    #             bs=64
    #             pt=100
    #             epochs=200
    #             lr=2.5e-4
    #             min_lr=5e-5
    #             wd=0.0005
    #             if [ $sl -ge 192 ] ; then
    #                 let patch_len=$sl/4
    #             else
    #                 patch_len=48
    #             fi
    #         fi
    #         python -u run.py \
    #         --data_path ../../dataset/"$datapath"/"$dataset".csv \
    #         --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --n_layers 1 \
    #         --patch_len $patch_len \
    #         --d_ff $patch_len \
    #         --d_kernel 2 \
    #         --batch_size $bs \
    #         --dropout $drop \
    #         --embed_dropout $e_drop \
    #         --epochs $epochs \
    #         --patience $pt \
    #         --lr $lr \
    #         --min_lr $min_lr \
    #         --weight_decay $wd \
    #         --gamma 0.7 \
    #         --loss_fn MAE \
    #         --mixer
    #     done
    # done
    # for pl in 336; do
    #     for rid in {0..9} ; do
    #         drop=0.5
    #         if [ $pl -eq 336 ] ; then
    #             e_drop=0.6
    #         else
    #             e_drop=0.7
    #         fi
    #         if [ $pl -ge 336 ] ; then
    #             bs=128
    #             pt=20
    #             epochs=20
    #             lr=5e-4
    #             min_lr=2.5e-5
    #             wd=0.0008
    #             if [ $sl -ge 336 ] ; then
    #                 let patch_len=$sl/7
    #             else
    #                 patch_len=48
    #             fi
    #         else
    #             bs=64
    #             pt=100
    #             epochs=200
    #             lr=2.5e-4
    #             min_lr=5e-5
    #             wd=0.0005
    #             if [ $sl -ge 192 ] ; then
    #                 let patch_len=$sl/4
    #             else
    #                 patch_len=48
    #             fi
    #         fi
    #         python -u run.py \
    #         --data_path ../../dataset/"$datapath"/"$dataset".csv \
    #         --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --n_layers 1 \
    #         --patch_len $patch_len \
    #         --d_ff $patch_len \
    #         --d_kernel 2 \
    #         --batch_size $bs \
    #         --dropout $drop \
    #         --embed_dropout $e_drop \
    #         --epochs $epochs \
    #         --patience $pt \
    #         --lr $lr \
    #         --min_lr $min_lr \
    #         --weight_decay $wd \
    #         --gamma 0.7 \
    #         --loss_fn MAE \
    #         --mixer
    #     done
    # done
    # for pl in 720; do
    #     for rid in {0..9} ; do
    #         drop=0.5
    #         if [ $pl -eq 336 ] ; then
    #             e_drop=0.6
    #         else
    #             e_drop=0.7
    #         fi
    #         if [ $pl -ge 336 ] ; then
    #             bs=128
    #             pt=20
    #             epochs=20
    #             lr=5e-4
    #             min_lr=2.5e-5
    #             wd=0.0008
    #             if [ $sl -ge 336 ] ; then
    #                 let patch_len=$sl/7
    #             else
    #                 patch_len=48
    #             fi
    #         else
    #             bs=64
    #             pt=100
    #             epochs=200
    #             lr=2.5e-4
    #             min_lr=5e-5
    #             wd=0.0005
    #             if [ $sl -ge 192 ] ; then
    #                 let patch_len=$sl/4
    #             else
    #                 patch_len=48
    #             fi
    #         fi
    #         python -u run.py \
    #         --data_path ../../dataset/"$datapath"/"$dataset".csv \
    #         --model_id "$dataset"_"$sl"_"$pl"_"$rid" \
    #         --model $model_name \
    #         --dataset $dataset \
    #         --seq_len $sl \
    #         --pred_len $pl \
    #         --n_layers 1 \
    #         --patch_len $patch_len \
    #         --d_ff $patch_len \
    #         --d_kernel 2 \
    #         --batch_size $bs \
    #         --dropout $drop \
    #         --embed_dropout $e_drop \
    #         --epochs $epochs \
    #         --patience $pt \
    #         --lr $lr \
    #         --min_lr $min_lr \
    #         --weight_decay $wd \
    #         --gamma 0.7 \
    #         --loss_fn MAE \
    #         --mixer
        done
    done
done