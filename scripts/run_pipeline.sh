#!/bin/bash
# Master driver: runs the stages in the recommended order.
#
#   bash run_pipeline.sh --list
#   bash run_pipeline.sh preflight
#   bash run_pipeline.sh pilot            # then READ the decision gate output before going on
#   bash run_pipeline.sh ablation sweeps main_long_p1 main_pems_p1 classification anomaly
#   DRY_RUN=1 bash run_pipeline.sh ablation      # prints the commands (and counts them) without running anything
#
# Settings come from qcsa_config.env (CONFIG=other.env to use another file). Launchers live in $SCRIPTS_DIR (default: scripts/revision).
# Every run is resumable: re-running a stage skips finished runs (results/<setting>/DONE).
# Stage logs go to logs/<stage>.log.

set -u
CONFIG="${CONFIG:-qcsa_config.env}"
if [ -f "${CONFIG}" ]; then set -a; source "${CONFIG}"; set +a; else echo "config ${CONFIG} not found"; exit 1; fi
SCRIPTS_DIR="${SCRIPTS_DIR:-scripts/revision}"
DRY_RUN="${DRY_RUN:-0}"; export DRY_RUN
mkdir -p logs

STAGES_ALL="preflight pilot ablation sweeps main_long_p1 main_pems_p1 main_long_p2 main_pems_p2 classification anomaly m4 runtime aggregate"

say()  { echo; echo "================ $* ================"; }
tool() { if [ "${DRY_RUN}" = "1" ]; then echo "[dry-run, not executed] $*"; else "$@"; fi; }
launch() {  # launchers honour DRY_RUN themselves (they print the python commands)
  local script="$1"; shift
  env "$@" bash "${SCRIPTS_DIR}/${script}"
}

stage_preflight() {
  say "preflight: files, models, datasets"
  local models="${MODELS_P1} ${MODELS_LONG_P2} ${MODELS_PEMS_P2} ${MODELS_CLS} ${MODELS_ANOM} ${MODELS_M4}"
  models=$(echo ${models} | tr ' ' '\n' | sort -u | tr '\n' ' ')
  tool python preflight.py --suites ablation long pems classification anomaly m4 --models ${models}
  say "preflight: tests"
  tool python test_quantum_equivalence.py
  tool python test_new_features.py
  say "preflight: 1-epoch smoke run (confirms QCSA layers are really active)"
  if [ "${DRY_RUN}" = "1" ]; then echo "[dry-run] smoke run skipped"; return; fi
  python run.py --task_name long_term_forecast --is_training 1 --model QCAAPatchTF --model_id SMOKE_ETTm2_96 \
    --des smoke --global_seed 2021 --data ETTm2 --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
    --features M --enc_in 7 --dec_in 7 --c_out 7 --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len 96 \
    --d_model ${D_MODEL} --n_heads ${N_HEADS} --e_layers ${E_LAYERS} --d_ff ${D_FF} \
    --train_epochs 1 --batch_size ${BATCH} --itr 1 --use_quantum_attention 1 --track_qcsa_stats 1 --skip_if_done 0 2>&1 | tee logs/smoke.log
  if grep -q "QCSA\[" logs/smoke.log; then echo "SMOKE OK: QCSA layers are active"; else echo "SMOKE FAILED: no QCSA layer in the log"; exit 1; fi
}
stage_pilot() {
  say "pilot: ETTm2 + Weather, pilot seeds, all 6 ablation configs"
  launch run_ablation_seeds.sh ONLY="ETTm2 Weather" SEEDS="${PILOT_SEEDS}"
  tool python aggregate_seeds.py --out seed_summary_pilot
  tool python decision_gate.py --paired seed_summary_pilot/paired_tests.csv
}
stage_ablation() { say "full ablation (Table XVIII)"; launch run_ablation_seeds.sh; }
stage_sweeps() {
  say "sweeps: n_q, L_v, lambda, placement, num_patches, circuit sharing (ETTm2+Weather, horizons 96 336)"
  launch run_sweeps.sh SEEDS="${SWEEP_SEEDS}"
}
stage_main_long_p1()  { say "Table X, priority-1 models";  launch run_main_seeds.sh SUITE=long MODELS="${MODELS_P1}"; }
stage_main_pems_p1()  { say "Table XI, priority-1 models"; launch run_main_seeds.sh SUITE=pems MODELS="${MODELS_P1}"; }
stage_main_long_p2()  { say "Table X, remaining models";   launch run_main_seeds.sh SUITE=long MODELS="${MODELS_LONG_P2}"; }
stage_main_pems_p2()  { say "Table XI, remaining models";  launch run_main_seeds.sh SUITE=pems MODELS="${MODELS_PEMS_P2}"; }
stage_classification(){ say "classification (7 UEA datasets)"; launch run_other_tasks.sh TASK=classification MODELS="${MODELS_CLS}"; }
stage_anomaly()       { say "anomaly detection (5 datasets; raw + point-adjusted F1)"; launch run_other_tasks.sh TASK=anomaly MODELS="${MODELS_ANOM}"; }
stage_m4()            { say "M4 (loss SMAPE; per-seed folders m4_results_seed<seed>_<model>)"; launch run_other_tasks.sh TASK=m4 MODELS="${MODELS_M4}"; }
stage_runtime() {
  say "runtime: QCSA vs FA-only (+ baselines)"
  tool python benchmark_runtime.py --num_qubits 4 6 8 --baselines PatchTST iTransformer DLinear TimesNet
}
stage_aggregate() {
  say "aggregate everything"
  EXCL="QCSA-WOptPatch QCSA-NoEnt CLS-MLP FA-OptPatch FA-WOptPatch"
  tool python aggregate_seeds.py --out seed_summary_full
  tool python aggregate_seeds.py --horizons 96 336 --vs-baseline QCSA-OptPatch --out seed_summary_sweeps
  tool python aggregate_seeds.py --horizons 48 --vs-baseline QCSA-OptPatch --out seed_summary_pems
  tool python rank_summary.py --mean-std seed_summary_full/mean_std.csv --target QCSA-OptPatch --exclude ${EXCL}
  tool python rank_summary.py --mean-std seed_summary_pems/mean_std.csv --target QCSA-OptPatch --exclude ${EXCL}
  tool python aggregate_qcsa_stats.py --results ./results --out seed_summary_qcsa
  tool python aggregate_other_tasks.py --task classification --baseline QCSA-OptPatch
  tool python aggregate_other_tasks.py --task anomaly --baseline QCSA-OptPatch
  tool python rank_summary.py --mean-std seed_summary_other/classification_mean_std.csv --target QCSA-OptPatch \
        --metrics accuracy_mean --higher-is-better
  tool python rank_summary.py --mean-std seed_summary_other/anomaly_mean_std.csv --target QCSA-OptPatch \
        --metrics adj_F1_mean raw_F1_mean --higher-is-better
}

if [ $# -eq 0 ] || [ "$1" = "--list" ]; then
  echo "stages (recommended order): ${STAGES_ALL}"; exit 0
fi
for st in "$@"; do
  if ! declare -f "stage_${st}" > /dev/null; then echo "unknown stage: ${st} (try --list)"; exit 1; fi
  "stage_${st}" 2>&1 | tee "logs/${st}.log"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "stage ${st} FAILED -- stopping"; exit 1; }
done
echo; echo "finished stages: $*"
