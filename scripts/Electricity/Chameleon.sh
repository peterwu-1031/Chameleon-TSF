export CUDA_VISIBLE_DEVICES=2

model_name=Chameleon
dataset=electricity
ckpt_root=./checkpoints
mkdir -p "$ckpt_root"

for sl in 1344; do
    for pl in 96; do
        mkdir -p ./results/$dataset/
        log_file=./results/$dataset/$model_name'_'$sl'_'$pl'.txt'
        echo > "$log_file"
        for rid in {0..0} ; do
            model_id="${model_name}_${dataset}_${sl}_${pl}_seed${rid}"
            ckpt_dir="${ckpt_root}/${model_id}"
            ckpt_file="${ckpt_dir}/checkpoint.pth"
            mkdir -p "$ckpt_dir"
            args=(
                --seed "$rid"
                --data_path ../../dataset/electricity/"$dataset".csv
                --model_id "$model_id"
                --model $model_name
                --dataset $dataset
                --ckpt_path "$ckpt_root"
                --seq_len $sl
                --pred_len $pl
                --e_layers 3
                --d_layers 0
                --patch_len 48
                --patch_stride 48
                --d_model 48
                --revin
                --decompose ma
                --decomp_kernel_size 167
                --norm_len 168
                --d_state 4
                --expand 1.0
                --d_mixer 128
                --batch_size 64
                --grad_accum 1
                --dropout 0.1
                --epochs 80
                --patience 20
                --lr 5e-4
                --min_lr 5e-5
                --gamma 0.95
                --weight_decay 1e-5
                --loss_fn MAE
                --mixer
                --compile
            )
            python -u run.py "${args[@]}" >> "$log_file" 2>&1
        done
    done
done
