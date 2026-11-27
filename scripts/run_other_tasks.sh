#!/bin/bash
# Classification, anomaly detection and M4 runs with seeds (Reviewer 1: MC1 for Tables XV/XVI/XII, MC5 M4 loss,
# MC8 TimesNet/DLinear baselines, anomaly protocol).  *** TEMPLATES in TSLib conventions: I could NOT test these
# against your datasets. Check one run per task by hand first (DRY_RUN=1 prints the commands). ***
#
#   TASK=classification|anomaly|m4   MODELS="QCAAPatchTF PatchTST iTransformer DLinear TimesNet"
#   SEEDS="2021 2022 2023"           DRY_RUN=1
#
# QCAAPatchTF is run as QCSA-OptPatch (even layers) by default; set QCSA=0 to run its FA-only variant, named "FA-OptPatch".
# Baselines keep their own name as the config. Model_id = <config>_<dataset> (hyphens only, parsed by
# aggregate_other_tasks.py).  Per-model flags below are starting points -- edit to the settings you report.
#
# ANOMALY: all models use --anomaly_ratio ${ANOMALY_RATIO} (default 1, as in the paper's Table XVI). exp_anomaly_detection.py
#   (patched version supplied) reports BOTH point-adjusted and raw F1.
# M4: loss is SMAPE (TSLib convention) -- state this in the paper. exp_short_term_forecasting.py writes ./m4_results/<model>/
#   (keyed by model only), so this script moves the folder aside after every full 6-pattern pass to keep seeds apart.

set -u
TASK="${TASK:-classification}"
MODELS="${MODELS:-QCAAPatchTF PatchTST iTransformer DLinear TimesNet}"
SEEDS="${SEEDS:-2021 2022 2023}"
DRY_RUN="${DRY_RUN:-0}"
QCSA="${QCSA:-1}"
ONLY="${ONLY:-}"            # restrict to some datasets / M4 patterns, e.g. ONLY="Heartbeat" or ONLY="Yearly"
EXTRA_ARGS="${EXTRA_ARGS:-}" # appended to every command, e.g. EXTRA_ARGS="--train_epochs 1" for a smoke test (last value wins)
ANOMALY_RATIO="${ANOMALY_RATIO:-1}"
D_MODEL=${D_MODEL:-128}; D_FF=${D_FF:-128}; E_LAYERS=${E_LAYERS:-3}; N_HEADS=${N_HEADS:-4}

RUN=(python run.py); if [ "${DRY_RUN}" = "1" ]; then RUN=(echo python run.py); fi

cfg_for() {   # config name used in --model_id
  if [ "$1" = "QCAAPatchTF" ]; then if [ "${QCSA}" = "1" ]; then echo "QCSA-OptPatch"; else echo "FA-OptPatch"; fi; else echo "$1"; fi
}
extra_for() {  # QCSA switches for QCAAPatchTF only
  if [ "$1" = "QCAAPatchTF" ]; then echo "--use_quantum_attention ${QCSA} --track_qcsa_stats 1"; fi
}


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

case "${TASK}" in
  classification) validate_only EthanolConcentration Handwriting Heartbeat FaceDetection JapaneseVowels UWaveGestureLibrary SpokenArabicDigits ;;
  anomaly)        validate_only SMD MSL SMAP SWaT PSM ;;
  m4)             validate_only Yearly Quarterly Monthly Weekly Daily Hourly ;;
esac

if [ "${TASK}" = "classification" ]; then
  DATASETS="EthanolConcentration Handwriting Heartbeat FaceDetection JapaneseVowels UWaveGestureLibrary SpokenArabicDigits"
  for seed in ${SEEDS}; do for ds in ${DATASETS}; do
    if ! want "${ds}"; then continue; fi
    for model in ${MODELS}; do
    "${RUN[@]}" --task_name classification --is_training 1 --root_path ./dataset/${ds}/ --data UEA \
      --model ${model} --model_id "$(cfg_for ${model})_${ds}" --des "s${seed}" --global_seed ${seed} \
      --e_layers ${E_LAYERS} --d_model ${D_MODEL} --d_ff 256 --n_heads ${N_HEADS} --top_k 3 \
      --batch_size 16 --learning_rate 0.001 --train_epochs 30 --patience 10 --itr 1 --skip_if_done ${SKIP_DONE:-1} $(extra_for ${model}) ${EXTRA_ARGS:-}
  done; done; done

elif [ "${TASK}" = "anomaly" ]; then
  # dataset | enc_in
  for seed in ${SEEDS}; do for spec in "SMD|38" "MSL|55" "SMAP|25" "SWaT|51" "PSM|25"; do
    IFS='|' read -r ds enc <<< "${spec}"
    if ! want "${ds}"; then continue; fi
    dflag=${ds}; [ "${ds}" = "SWaT" ] && dflag=SWAT
    for model in ${MODELS}; do
      "${RUN[@]}" --task_name anomaly_detection --is_training 1 --root_path ./dataset/${ds} --data ${dflag} \
        --model ${model} --model_id "$(cfg_for ${model})_${ds}" --des "s${seed}" --global_seed ${seed} \
        --features M --seq_len 100 --pred_len 0 --enc_in ${enc} --dec_in ${enc} --c_out ${enc} \
        --e_layers ${E_LAYERS} --d_model ${D_MODEL} --d_ff ${D_FF} --n_heads ${N_HEADS} --top_k 3 \
        --anomaly_ratio ${ANOMALY_RATIO} --batch_size 128 --learning_rate 0.0001 --train_epochs 10 --patience 3 \
        --itr 1 --skip_if_done ${SKIP_DONE:-1} $(extra_for ${model}) ${EXTRA_ARGS:-}
    done
  done; done

elif [ "${TASK}" = "m4" ]; then
  for seed in ${SEEDS}; do for model in ${MODELS}; do
    for pat in Yearly Quarterly Monthly Weekly Daily Hourly; do
      if ! want "${pat}"; then continue; fi
      "${RUN[@]}" --task_name short_term_forecast --is_training 1 --root_path ./dataset/m4 --data m4 \
        --seasonal_patterns ${pat} --model ${model} --model_id "$(cfg_for ${model})_m4${pat}" \
        --des "s${seed}" --global_seed ${seed} --features M --enc_in 1 --dec_in 1 --c_out 1 \
        --e_layers 2 --d_layers 1 --factor 3 --d_model 512 --d_ff 2048 --n_heads 8 \
        --batch_size 16 --learning_rate 0.001 --train_epochs 10 --patience 3 --loss SMAPE --itr 1 --skip_if_done ${SKIP_DONE:-1} $(extra_for ${model}) ${EXTRA_ARGS:-}
    done
    if [ "${DRY_RUN}" != "1" ]; then mv ./m4_results/${model} ./m4_results_seed${seed}_${model} 2>/dev/null; fi
  done; done
else
  echo "TASK must be classification | anomaly | m4"; exit 1
fi
