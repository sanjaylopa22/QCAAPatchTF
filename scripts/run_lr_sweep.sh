#!/bin/bash
# Learning-rate sensitivity of QCAAPatchTF (QCSA on even layers, same configuration as "QCSA-OptPatch") on PEMS.
# The default learning rate of the main runs is 1e-4 and is ALREADY run as config "QCSA-OptPatch": do not repeat it here.
# Every other learning rate is a separate config, named QCSA-LR<lr> (e.g. QCSA-LR1e-3), same seeds/datasets/horizon:
#
#   bash scripts/revision/run_lr_sweep.sh                         # default grid 5e-4 1e-3 3e-3 on PEMS04 PEMS08, seeds 2021-2023 = 18 runs
#   DRY_RUN=1 bash scripts/revision/run_lr_sweep.sh | grep -c "python run.py"
#   LRS="0.0005 0.001" ONLY="PEMS04" SEEDS="2021" bash scripts/revision/run_lr_sweep.sh
#
#   python aggregate_seeds.py --horizons 48 --seeds 2021 2022 2023 \
#       --configs QCSA-OptPatch QCSA-LR5e-4 QCSA-LR1e-3 QCSA-LR3e-3 --common-seeds --vs-baseline QCSA-OptPatch
#
# COST: QCSA on PEMS is slow (hours per run on PEMS07, which is why it is not in the default ONLY).
set -u
LRS="${LRS:-0.0005 0.001 0.003}"
SEEDS="${SEEDS:-2021 2022 2023}"
ONLY="${ONLY:-PEMS04 PEMS08}"
PRED_LENS="${PRED_LENS:-48}"
SEQ_LEN=${SEQ_LEN:-96}; LABEL_LEN=${LABEL_LEN:-48}
DRY_RUN="${DRY_RUN:-0}"
QCSA_EXTRA="${QCSA_EXTRA:-}"
DATASETS=(
  "PEMS03|PEMS|./dataset/PEMS/|PEMS03.npz|358"
  "PEMS04|PEMS|./dataset/PEMS/|PEMS04.npz|307"
  "PEMS07|PEMS|./dataset/PEMS/|PEMS07.npz|883"
  "PEMS08|PEMS|./dataset/PEMS/|PEMS08.npz|170"
)
declare -A LRNAME=( ["0.0001"]="1e-4" ["0.0005"]="5e-4" ["0.001"]="1e-3" ["0.002"]="2e-3" ["0.003"]="3e-3" ["0.005"]="5e-3" ["0.01"]="1e-2" )
MFLAGS="--use_quantum_attention 1 --track_qcsa_stats 1 --e_layers ${E_LAYERS:-4} --d_model ${D_MODEL:-32} --n_heads ${N_HEADS:-4} --d_ff ${D_FF:-64} --batch_size ${BATCH:-32} --train_epochs ${EPOCHS:-10} --patience ${PATIENCE:-3} ${QCSA_EXTRA}"
want() { local o=" ${ONLY,,} " l=" ${1,,} "; [[ "${o}" == *"${l}"* ]]; }
for tok in ${ONLY}; do case "${tok^^}" in PEMS03|PEMS04|PEMS07|PEMS08) ;; *) echo "ERROR: ONLY contains '${tok}'; valid: PEMS03 PEMS04 PEMS07 PEMS08" >&2; exit 1;; esac; done
for seed in ${SEEDS}; do
  for ds in "${DATASETS[@]}"; do
    IFS='|' read -r label dflag root dpath enc <<< "${ds}"
    want "${label}" || continue
    for lr in ${LRS}; do
      name="${LRNAME[$lr]:-${lr//./p}}"; cfg="QCSA-LR${name}"
      RUN=(python run.py); [ "${DRY_RUN}" = "1" ] && RUN=(echo python run.py)
      for pl in ${PRED_LENS}; do
        "${RUN[@]}" --task_name long_term_forecast --is_training 1 \
          --model QCAAPatchTF --model_id "${cfg}_${label}_${pl}" --des "s${seed}" --global_seed ${seed} \
          --data ${dflag} --root_path ${root} --data_path ${dpath} \
          --features M --enc_in ${enc} --dec_in ${enc} --c_out ${enc} \
          --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len ${pl} \
          --itr 1 --skip_if_done ${SKIP_DONE:-1} --learning_rate ${lr} ${MFLAGS} ${EXTRA_ARGS:-}
      done
    done
  done
done
