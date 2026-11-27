#!/bin/bash
# Main-results runs WITH SEEDS for Tables X (long-term, 8 datasets) and XI (PEMS short-term), for QCAAPatchTF and
# every baseline, under one identical protocol (Reviewer 1: MC1 seeds; MC8 DLinear/TimesNet).
#
#   SUITE=long   Table X : ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Exchange Traffic, horizons 96 192 336 720
#   SUITE=pems   Table XI: PEMS03 PEMS04 PEMS07 PEMS08, horizon 48 (lookback 96)
#
# QCAAPatchTF is run as config "QCSA-OptPatch" (QCSA on even layers, same name as in run_ablation_seeds.sh).
# Baselines are named after the model ("_" -> "-", e.g. Nonstationary-Transformer). Same seeds/datasets/horizons for
# all models so results can be PAIRED BY SEED:
#   python aggregate_seeds.py --compare QCSA-OptPatch:PatchTST QCSA-OptPatch:iTransformer ...        (SUITE=long)
#   python aggregate_seeds.py --horizons 48 --vs-baseline QCSA-OptPatch                              (SUITE=pems)
#   python rank_summary.py --mean-std seed_summary/mean_std.csv --target QCSA-OptPatch               (quantify "best/second-best")
#
# Each model should use the hyperparameters you REPORT for it: edit MFLAGS below (the entries are TSLib-style starting
# points, NOT verified against your data). Models without an entry use DEFAULT_FLAGS.
# COST: 12 models x 8 datasets x 4 horizons x 5 seeds = 1920 runs for SUITE=long. Subset with MODELS= ONLY= SEEDS= PRED_LENS=.
# Traffic (862 variates) and Electricity (321) are heavy for QCSA: lower BATCH and/or add QCSA_EXTRA="--quantum_checkpoint 1".

set -u
SUITE="${SUITE:-long}"
SEQ_LEN=${SEQ_LEN:-96}; LABEL_LEN=${LABEL_LEN:-48}
SEEDS="${SEEDS:-2021 2022 2023}"
MODELS="${MODELS:-QCAAPatchTF PatchTST iTransformer DLinear TimesNet Autoformer Informer Nonstationary_Transformer Reformer Crossformer ETSformer FEDformer}"
ONLY="${ONLY:-}"; DRY_RUN="${DRY_RUN:-0}"
QCSA_EXTRA="${QCSA_EXTRA:-}"

if [ "${SUITE}" = "long" ]; then
  PRED_LENS="${PRED_LENS:-96 192 336 720}"
  DATASETS=(
    "ETTh1|ETTh1|./dataset/ETT-small/|ETTh1.csv|7"
    "ETTh2|ETTh2|./dataset/ETT-small/|ETTh2.csv|7"
    "ETTm1|ETTm1|./dataset/ETT-small/|ETTm1.csv|7"
    "ETTm2|ETTm2|./dataset/ETT-small/|ETTm2.csv|7"
    "Weather|custom|./dataset/weather/|weather.csv|21"
    "Electricity|custom|./dataset/electricity/|electricity.csv|321"
    "Exchange|custom|./dataset/exchange_rate/|exchange_rate.csv|8"
    "Traffic|custom|./dataset/traffic/|traffic.csv|862"
  )
elif [ "${SUITE}" = "pems" ]; then
  PRED_LENS="${PRED_LENS:-48}"
  DATASETS=(
    "PEMS03|PEMS|./dataset/PEMS/|PEMS03.npz|358"
    "PEMS04|PEMS|./dataset/PEMS/|PEMS04.npz|307"
    "PEMS07|PEMS|./dataset/PEMS/|PEMS07.npz|883"
    "PEMS08|PEMS|./dataset/PEMS/|PEMS08.npz|170"
  )
else
  echo "SUITE must be long | pems"; exit 1
fi

DEFAULT_FLAGS="--e_layers 2 --d_layers 1 --d_model 512 --d_ff 2048 --factor 3 --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --patience 3"
declare -A MFLAGS
MFLAGS[QCAAPatchTF]="--use_quantum_attention 1 --track_qcsa_stats 1 --e_layers ${E_LAYERS:-4} --d_model ${D_MODEL:-32} --n_heads ${N_HEADS:-4} --d_ff ${D_FF:-64} --learning_rate ${LR:-0.0001} --batch_size ${BATCH:-32} --train_epochs ${EPOCHS:-10} --patience ${PATIENCE:-3} ${QCSA_EXTRA}"
MFLAGS[PatchTST]="--e_layers 1 --d_model 128 --d_ff 256 --n_heads 16 --factor 3 --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --patience 3"
MFLAGS[iTransformer]="--e_layers 2 --d_model 128 --d_ff 128 --factor 1 --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --patience 3"
MFLAGS[DLinear]="--learning_rate 0.0001 --batch_size 32 --train_epochs 10 --patience 3"
MFLAGS[TimesNet]="--e_layers 2 --d_model 32 --d_ff 32 --top_k 5 --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --patience 3"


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
    for model in ${MODELS}; do
      cfgname="${model//_/-}"; [ "${model}" = "QCAAPatchTF" ] && cfgname="QCSA-OptPatch"
      for pl in ${PRED_LENS}; do
        RUN=(python run.py); if [ "${DRY_RUN}" = "1" ]; then RUN=(echo python run.py); fi
        "${RUN[@]}" \
          --task_name long_term_forecast --is_training 1 \
          --model ${model} --model_id "${cfgname}_${label}_${pl}" \
          --des "s${seed}" --global_seed ${seed} \
          --data ${dflag} --root_path ${root} --data_path ${dpath} \
          --features M --enc_in ${enc} --dec_in ${enc} --c_out ${enc} \
          --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len ${pl} \
          --itr 1 --skip_if_done ${SKIP_DONE:-1} ${MFLAGS[$model]:-${DEFAULT_FLAGS}} ${EXTRA_ARGS:-}
      done
    done
  done
done
