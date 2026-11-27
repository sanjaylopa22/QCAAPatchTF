#!/bin/bash
# Multi-seed ablation launcher (Reviewer 1, Major Comment 1 / Table XVIII).
#
# Runs every ablation configuration under several seeds with IDENTICAL settings,
# so the only thing varying across a config's runs is --global_seed.
#
# BEFORE RUNNING: edit the HYPERPARAMETER block so it matches the settings used for your
# reported results exactly (d_model, n_heads, e_layers, d_ff, lr, batch size, epochs, ...).
# Also set WOPT_PL to the fixed patch length used in your existing WOptPatch rows
# (Reviewer 1 MC7(d) asks you to report it).

set -u

# ---------------- HYPERPARAMETER BLOCK (EDIT) ----------------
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
WOPT_STRIDE="${WOPT_STRIDE:-}"   # optional fixed stride for the WOptPatch rows (default: patch_len//2)
WOPT_PL="${WOPT_PL:-}"          # <-- REQUIRED: fixed patch length used for the WOptPatch rows. Must differ from SEQ_LEN/6.
SEEDS="${SEEDS:-2021 2022 2023 2024 2025}"   # 2021 reproduces the original single-run protocol
PRED_LENS="${PRED_LENS:-96 192 336 720}"
ONLY="${ONLY:-}"          # e.g. ONLY="ETTm2 Weather" runs just those datasets
DRY_RUN="${DRY_RUN:-0}"   # DRY_RUN=1 prints the commands without running them
# --------------------------------------------------------------

# ---------------- SAFETY CHECKS ----------------
OPT_PL=$(( SEQ_LEN / 6 ))   # patch length that OptPatch derives (compute_patch_len, num_patches=6)
if [ -z "${WOPT_PL}" ]; then
  echo "ERROR: set WOPT_PL (the fixed patch length of your existing WOptPatch rows)."; exit 1
fi
if [ "${WOPT_PL}" -eq "${OPT_PL}" ]; then
  echo "ERROR: WOPT_PL=${WOPT_PL} equals the optimized patch length for SEQ_LEN=${SEQ_LEN}."
  echo "       The WOptPatch rows would be identical to the OptPatch rows. Use the value from your original runs."; exit 1
fi
# -----------------------------------------------

# label | data flag | root_path | data_path | enc_in
DATASETS=(
  "ETTh1|ETTh1|./dataset/ETT-small/|ETTh1.csv|7"
  "ETTh2|ETTh2|./dataset/ETT-small/|ETTh2.csv|7"
  "ETTm2|ETTm2|./dataset/ETT-small/|ETTm2.csv|7"
  "Weather|custom|./dataset/weather/|weather.csv|21"
  "Exchange|custom|./dataset/exchange_rate/|exchange_rate.csv|8"
)

# config name (hyphens only; parsed by aggregate_seeds.py) | extra flags
CONFIGS=(
  "QCSA-OptPatch|--use_quantum_attention 1"
  "QCSA-WOptPatch|--use_quantum_attention 1 --patch_len_override ${WOPT_PL}${WOPT_STRIDE:+ --patch_stride_override ${WOPT_STRIDE}}"
  "QCSA-NoEnt|--use_quantum_attention 1 --use_entanglement 0"
  "CLS-MLP|--use_quantum_attention 1 --quantum_score_type mlp"
  "FA-OptPatch|--use_quantum_attention 0"
  "FA-WOptPatch|--use_quantum_attention 0 --patch_len_override ${WOPT_PL}${WOPT_STRIDE:+ --patch_stride_override ${WOPT_STRIDE}}"
)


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
          --des "s${seed}" \
          --global_seed ${seed} \
          --data ${dflag} --root_path ${root} --data_path ${dpath} \
          --features M --enc_in ${enc} --dec_in ${enc} --c_out ${enc} \
          --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len ${pl} \
          --d_model ${D_MODEL} --n_heads ${N_HEADS} --e_layers ${E_LAYERS} --d_ff ${D_FF} \
          --learning_rate ${LR} --batch_size ${BATCH} \
          --train_epochs ${EPOCHS} --patience ${PATIENCE} \
          --itr 1 --skip_if_done ${SKIP_DONE:-1} --track_qcsa_stats 1 ${cflags} ${EXTRA_ARGS:-}
      done
    done
  done
done
