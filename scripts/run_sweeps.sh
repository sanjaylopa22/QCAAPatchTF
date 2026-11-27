#!/bin/bash
# Sensitivity sweeps requested in review (Reviewer 1: MC3 qubit count / depth / lambda / QCSA placement,
# MC7(d) num_patches, minor 6 circuit sharing).  Every config below changes ONE thing relative to the default
# QCSA-OptPatch configuration (n_q=4, L_v=2, lambda=0.5 fixed, QCSA on even layers, num_patches=6, circuit shared
# across heads and between Q/K).  The default itself is "QCSA-OptPatch" in run_ablation_seeds.sh -- run that first
# with the SAME seeds/datasets/horizons, then compare everything against it:
#
#   python aggregate_seeds.py --horizons 96 336 --vs-baseline QCSA-OptPatch
#
# Usage:  bash scripts/run_sweeps.sh              (edit the HYPERPARAMETER block or override via env)
#         DRY_RUN=1 bash scripts/run_sweeps.sh | head
#         INCLUDE_NQ10=1 ...                      n_q=10 (needs a large GPU, see note below)
#
# Defaults are a reduced grid so the sweep is affordable: 25 configs x 2 datasets x 3 seeds x 2 horizons (96, 336) = 300 runs.
# MEMORY NOTE: the circuit simulation state has 2^n_q amplitudes. Saved activations for one QCSA layer at
# batch 32 x 7 variates, 12 patches, 4 heads were measured (CPU, autograd hooks): ~23 MiB (n_q=4), ~111 MiB (n_q=6),
# ~553 MiB (n_q=8); roughly x5 per +2 qubits. For n_q >= 8 consider QUANTUM_CHECKPOINT=1 (identical results,
# ~2x circuit compute, near-zero saved activations).

set -u

# ---------------- HYPERPARAMETER BLOCK (EDIT / OVERRIDE) ----------------
D_MODEL=${D_MODEL:-32}
N_HEADS=${N_HEADS:-4}
E_LAYERS=${E_LAYERS:-4}
D_FF=${D_FF:-64}
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
LR=${LR:-0.0001}
BATCH=${BATCH:-32}
EPOCHS=${EPOCHS:-10}
PATIENCE=${PATIENCE:-3}
SEEDS="${SEEDS:-2021 2022 2023}"
PRED_LENS="${PRED_LENS:-96 336}"
ONLY="${ONLY:-ETTm2 Weather}"
DRY_RUN="${DRY_RUN:-0}"
QUANTUM_CHECKPOINT="${QUANTUM_CHECKPOINT:-0}"
INCLUDE_NQ10="${INCLUDE_NQ10:-0}"
# -------------------------------------------------------------------------

DATASETS=(
  "ETTh2|ETTh2|./dataset/ETT-small/|ETTh2.csv|7"
  "ETTm2|ETTm2|./dataset/ETT-small/|ETTm2.csv|7"
  "Weather|custom|./dataset/weather/|weather.csv|21"
  "Exchange|custom|./dataset/exchange_rate/|exchange_rate.csv|8"
)

# name (letters/digits/hyphens only) | extra flags
CONFIGS=(
  # --- qubit count (R1 MC3) ---
  "SW-nq2|--use_quantum_attention 1 --num_qubits 2"
  "SW-nq6|--use_quantum_attention 1 --num_qubits 6"
  "SW-nq8|--use_quantum_attention 1 --num_qubits 8"
  # --- variational depth (R1 MC3) ---
  "SW-Lv1|--use_quantum_attention 1 --num_quantum_var_layers 1"
  "SW-Lv3|--use_quantum_attention 1 --num_quantum_var_layers 3"
  "SW-Lv4|--use_quantum_attention 1 --num_quantum_var_layers 4"
  # --- lambda: fixed values and learned (R1 MC3) ---
  "SW-lam01|--use_quantum_attention 1 --quantum_weight 0.1"
  "SW-lam025|--use_quantum_attention 1 --quantum_weight 0.25"
  "SW-lam1|--use_quantum_attention 1 --quantum_weight 1.0"
  "SW-lam2|--use_quantum_attention 1 --quantum_weight 2.0"
  "SW-lamLearn|--use_quantum_attention 1 --quantum_weight 0.5 --learnable_lambda 1"
  # --- where QCSA sits in the encoder (R1 MC3): even is the default ---
  "PL-odd|--use_quantum_attention 1 --qcsa_layers odd"
  "PL-all|--use_quantum_attention 1 --qcsa_layers all"
  "PL-first|--use_quantum_attention 1 --qcsa_layers first"
  "PL-last|--use_quantum_attention 1 --qcsa_layers last"
  # --- number of patches, for QCSA and for the classical baseline (R1 MC7d) ---
  "NP-3|--use_quantum_attention 1 --num_patches 3"
  "NP-4|--use_quantum_attention 1 --num_patches 4"
  "NP-8|--use_quantum_attention 1 --num_patches 8"
  "NP-12|--use_quantum_attention 1 --num_patches 12"
  "FANP-3|--use_quantum_attention 0 --num_patches 3"
  "FANP-4|--use_quantum_attention 0 --num_patches 4"
  "FANP-8|--use_quantum_attention 0 --num_patches 8"
  "FANP-12|--use_quantum_attention 0 --num_patches 12"
  # --- circuit weight sharing (R1 minor 6): per-head theta, and separate theta for the key branch ---
  "SH-head|--use_quantum_attention 1 --share_quantum_circuit_across_heads 0"
  "SH-qk|--use_quantum_attention 1 --share_qk_circuit 0"
)
if [ "${INCLUDE_NQ10}" = "1" ]; then
  CONFIGS+=("SW-nq10|--use_quantum_attention 1 --num_qubits 10")
fi


# --- ONLY handling: case-insensitive; "exchange_rate" accepted for Exchange; unknown names are an ERROR (never a silent no-op) ---
want() {
  [ -z "${ONLY}" ] && return 0
  local o=" ${ONLY,,} " l=" ${1,,} "
  o="${o// exchange_rate / exchange }"
  [[ "${o}" == *"${l}"* ]]
}
validate_only() {
  [ -z "${ONLY}" ] && return 0
  local tok v hit bad=0
  for tok in ${ONLY}; do
    tok="${tok,,}"; [ "${tok}" = "exchange_rate" ] && tok="exchange"; hit=0
    for v in "$@"; do [ "${v,,}" = "${tok}" ] && hit=1; done
    if [ "${hit}" = 0 ]; then echo "ERROR: ONLY contains '${tok}', which is not valid here. Valid choices: $*" >&2; bad=1; fi
  done
  [ "${bad}" = 0 ] || exit 1
}

labels=(); for _d in "${DATASETS[@]}"; do labels+=("${_d%%|*}"); done
validate_only "${labels[@]}"

for seed in ${SEEDS}; do
  for ds in "${DATASETS[@]}"; do
    IFS='|' read -r label dflag root dpath enc <<< "${ds}"
    if ! want "${label}"; then continue; fi
    for cfg in "${CONFIGS[@]}"; do
      IFS='|' read -r cname cflags <<< "${cfg}"
      for pl in ${PRED_LENS}; do
        RUN=(python run.py)
        if [ "${DRY_RUN}" = "1" ]; then RUN=(echo python run.py); fi
        "${RUN[@]}" \
          --task_name long_term_forecast --is_training 1 \
          --model QCAAPatchTF \
          --model_id "${cname}_${label}_${pl}" \
          --des "s${seed}" --global_seed ${seed} \
          --data ${dflag} --root_path ${root} --data_path ${dpath} \
          --features M --enc_in ${enc} --dec_in ${enc} --c_out ${enc} \
          --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len ${pl} \
          --d_model ${D_MODEL} --n_heads ${N_HEADS} --e_layers ${E_LAYERS} --d_ff ${D_FF} \
          --learning_rate ${LR} --batch_size ${BATCH} \
          --train_epochs ${EPOCHS} --patience ${PATIENCE} \
          --itr 1 --skip_if_done ${SKIP_DONE:-1} --track_qcsa_stats 1 --quantum_checkpoint ${QUANTUM_CHECKPOINT} ${cflags} ${EXTRA_ARGS:-}
      done
    done
  done
done
