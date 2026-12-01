#!/bin/bash
# Sensitivity of QCAAPatchTF (QCSA) on CLASSIFICATION to its real hyperparameters, one setting changed at a time.
# The DEFAULT setting (n_q=4, L_v=2, lambda=0.5, 6 patches) is ALREADY run as config "QCSA-OptPatch" by run_other_tasks.sh: not repeated here.
# Each setting is its own config (QCSA-nq2, QCSA-lv3, QCSA-lam025, QCSA-np4, ...), same seeds and datasets.
#
#   bash scripts/revision/run_cls_sweep.sh                       # 8 settings x 4 datasets x 3 seeds = 96 runs
#   DRY_RUN=1 bash scripts/revision/run_cls_sweep.sh | grep -c "python run.py"
#   ONLY="JapaneseVowels" SEEDS="2021" bash scripts/revision/run_cls_sweep.sh
#   python aggregate_other_tasks.py --task classification --baseline QCSA-OptPatch --out seed_summary_cls_sweep
#   python make_cls_sweep_table.py --mean-std seed_summary_cls_sweep/classification_mean_std.csv --out table_cls_sensitivity.tex
#
# IMPORTANT: the training settings below must equal those of your MAIN classification runs (check with `python collect_hparams.py`),
# otherwise the sweep is not comparable with the default row. Override with D_MODEL, D_FF, E_LAYERS, N_HEADS, BATCH, LR, EPOCHS, PATIENCE.
set -u
SEEDS="${SEEDS:-2021 2022 2023}"
ONLY="${ONLY:-}"; DRY_RUN="${DRY_RUN:-0}"
DATASETS="${DATASETS:-Handwriting JapaneseVowels UWaveGestureLibrary SpokenArabicDigits}"
D_MODEL=${D_MODEL:-128}; D_FF=${D_FF:-256}; E_LAYERS=${E_LAYERS:-3}; N_HEADS=${N_HEADS:-4}
BATCH=${BATCH:-16}; LR=${LR:-0.001}; EPOCHS=${EPOCHS:-30}; PATIENCE=${PATIENCE:-10}
SETTINGS=(
  "nq2|--num_qubits 2"
  "nq6|--num_qubits 6"
  "lv1|--num_quantum_var_layers 1"
  "lv3|--num_quantum_var_layers 3"
  "lam025|--quantum_weight 0.25"
  "lam1|--quantum_weight 1.0"
  "np4|--num_patches 4"
  "np8|--num_patches 8"
)
want() { [ -z "${ONLY}" ] && return 0; local o=" ${ONLY,,} " l=" ${1,,} "; [[ "${o}" == *"${l}"* ]]; }
for tok in ${ONLY}; do case " ${DATASETS,,} " in *" ${tok,,} "*) ;; *) echo "ERROR: ONLY contains '${tok}'; valid: ${DATASETS}" >&2; exit 1;; esac; done
RUN=(python run.py); [ "${DRY_RUN}" = "1" ] && RUN=(echo python run.py)
for seed in ${SEEDS}; do for ds in ${DATASETS}; do
  want "${ds}" || continue
  for spec in "${SETTINGS[@]}"; do
    IFS='|' read -r name flags <<< "${spec}"
    "${RUN[@]}" --task_name classification --is_training 1 --root_path ./dataset/${ds}/ --data UEA \
      --model QCAAPatchTF --model_id "QCSA-${name}_${ds}" --des "s${seed}" --global_seed ${seed} \
      --e_layers ${E_LAYERS} --d_model ${D_MODEL} --d_ff ${D_FF} --n_heads ${N_HEADS} \
      --batch_size ${BATCH} --learning_rate ${LR} --train_epochs ${EPOCHS} --patience ${PATIENCE} --itr 1 --skip_if_done ${SKIP_DONE:-1} \
      --use_quantum_attention 1 --track_qcsa_stats 1 ${flags} ${EXTRA_ARGS:-}
  done
done; done
