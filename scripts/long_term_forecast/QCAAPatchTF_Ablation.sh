#!/bin/bash
# QCSA + WOptPatch (fixed patch length, same value as your existing FA+WOptPatch runs)
for pred_len in 96 192 336 720; do
  for data_name in ETTh2 ETTm2 weather exchange_rate; do
    python run.py \
      --task_name long_term_forecast --is_training 1 \
      --model_id QCSA_WOptPatch_${data_name}_${pred_len} \
      --model QCAAPatchTF --data ${data_name} \
      --seq_len 96 --label_len 48 --pred_len ${pred_len} \
      --e_layers 4 --d_model 32 --n_heads 4 --d_ff 64 \
      --use_quantum_attention 1 \
      --patch_len_override 16   # <-- match your existing WOptPatch fixed value
  done
done

# QCSA + OptPatch, no entanglement
for pred_len in 96 192 336 720; do
  for data_name in ETTh2 ETTm2 weather exchange_rate; do
    python run.py \
      --task_name long_term_forecast --is_training 1 \
      --model_id QCSA_NoEntangle_${data_name}_${pred_len} \
      --model QCAAPatchTF --data ${data_name} \
      --seq_len 96 --label_len 48 --pred_len ${pred_len} \
      --e_layers 4 --d_model 32 --n_heads 4 --d_ff 64 \
      --use_quantum_attention 1 \
      --use_entanglement 0
  done
done