# QCAAPatchTF: Quantum-Classical Self-Attention Advanced Patch based Transformer

QCAAPatchTF is a quantum-classical hybrid attention module embedded into an advanced patch based transformer architecture which is suitable for deep time series analysis.

We provide a neat code base to evaluate advanced deep time series models or develop your model, which covers five mainstream tasks: **long- and short-term forecasting, anomaly detection, and classification.**

https://arxiv.org/pdf/2504.00068

# Time Series Library (TSLib)
TSLib is an open-source library for deep learning researchers, especially for deep time series analysis.

We provide a neat code base to evaluate advanced deep time series models or develop your model, which covers five mainstream tasks: **long- and short-term forecasting**

## Leaderboard for Time Series Analysis as Baseline Models

**Compared models of this leaderboard.** ☑ means that their codes have already been included in this repo.
  - [x] **iTransformer** - iTransformer: Inverted Transformers Are Effective for Time Series Forecasting [[ICLR 2024]](https://arxiv.org/abs/2310.06625) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/iTransformer.py).
  - [x] **PatchTST** - A Time Series is Worth 64 Words: Long-term Forecasting with Transformers [[ICLR 2023]](https://openreview.net/pdf?id=Jbdc0vTOcol) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/PatchTST.py).
  - [x] **Non-stationary Transformer** - Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting [[NeurIPS 2022]](https://openreview.net/pdf?id=ucNDIDRNjjv) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Nonstationary_Transformer.py).
  - [x] **Pyraformer** - Pyraformer: Low-complexity Pyramidal Attention for Long-range Time Series Modeling and Forecasting [[ICLR 2022]](https://openreview.net/pdf?id=0EXmFzUn5I) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Pyraformer.py).
  - [x] **Autoformer** - Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting [[NeurIPS 2021]](https://openreview.net/pdf?id=I55UqU-M11y) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Autoformer.py).
  - [x] **Informer** - Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting [[AAAI 2021]](https://ojs.aaai.org/index.php/AAAI/article/view/17325/17132) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Informer.py).
  - [x] **Reformer** - Reformer: The Efficient Transformer [[ICLR 2020]](https://openreview.net/forum?id=rkgNKkHtvB) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Reformer.py).
  - [x] **Transformer** - Attention is All You Need [[NeurIPS 2017]](https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) [[Code]](https://github.com/thuml/Time-Series-Library/blob/main/models/Transformer.py).
  - [x] **DLinear**

Usage
Install Python 3.8. For convenience, execute the following command.
pip install -r requirements.txt

Prepare Data. You can obtain the well pre-processed datasets from [Google Drive].
Train and evaluate model. We provide the experiment scripts for all benchmarks under the folder ./scripts/. You can reproduce the experiment results as the following examples:
# long-term forecast
bash ./scripts/long_term_forecast/ETT_script/QCAAPatchTF.sh
# short-term forecast
bash ./scripts/short_term_forecast/QCAAPatchTF.sh
# anomaly detection
bash ./scripts/anomaly_detection/PSM/QCAAPatchTF.sh
# classification
bash ./scripts/classification/QCAAPatchTF.sh

# Additional requirements for the QCSA code (on top of Time-Series-Library's own requirements).
# Tested with: torch 2.15 (CPU), pennylane 0.45.1, numpy 2.x, scipy 1.x on Python 3.12.

pip install -r requirements_qcsa.txt

bash run_pipeline.sh preflight        # files, models, datasets, tests, 1-epoch smoke run
bash run_pipeline.sh pilot 

python enable_qcsa_in_scripts.py $(find scripts -name "QCAAPatchTF*.sh")
python enable_qcsa_in_scripts.py --apply --fix-epochs $(find scripts -name "QCAAPatchTF*.sh")
git diff scripts/

python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv --model_id SMOKE_Exchange_96 --model QCAAPatchTF --data custom --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --e_layers 2 --d_layers 1 --factor 3 --enc_in 8 --dec_in 8 --c_out 8 \
  --des smoke --itr 1 --train_epochs 1 --use_quantum_attention 1 --track_qcsa_stats 1 --skip_if_done 0
  

# classification, anomaly, M4
TASK=classification ONLY=Heartbeat MODELS=QCAAPatchTF SEEDS=2021 EXTRA_ARGS="--train_epochs 1" bash scripts/run_other_tasks.sh
TASK=anomaly        ONLY=PSM       MODELS=QCAAPatchTF SEEDS=2021 EXTRA_ARGS="--train_epochs 1" bash scripts/run_other_tasks.sh
TASK=m4             ONLY=Yearly    MODELS=QCAAPatchTF SEEDS=2021 EXTRA_ARGS="--train_epochs 1" bash scripts/run_other_tasks.sh

# PEMS (check memory with `nvidia-smi` while it runs), then Traffic
SUITE=pems ONLY=PEMS07 PRED_LENS=48 MODELS=QCAAPatchTF SEEDS=2021 EXTRA_ARGS="--train_epochs 1" bash scripts/run_main_seeds.sh
SUITE=long ONLY=Traffic PRED_LENS=96 MODELS=QCAAPatchTF SEEDS=2021 EXTRA_ARGS="--train_epochs 1" bash scripts/run_main_seeds.sh

-----------------------------------------------------------------------------------------------------------------------------------

pip install -r requirements_qcsa.txt
python test_quantum_equivalence.py && python test_new_features.py     # must PASS, including the GPU check
python benchmark_runtime.py --num_qubits 4 6 8                         # per-iteration cost, for budgeting

for m in QCAAPatchTF PatchTST iTransformer DLinear Autoformer Informer Nonstationary_Transformer Reformer Crossformer ETSformer Transformer EDformer; do
  test -f models/$m.py && echo "ok $m" || echo "MISSING $m"; done

SUITE=long MODELS="QCAAPatchTF PatchTST iTransformer DLinear" bash scripts/run_main_seeds.sh   
SUITE=pems MODELS="QCAAPatchTF PatchTST iTransformer DLinear" bash scripts/run_main_seeds.sh  

SUITE=long MODELS="QCAAPatchTF Autoformer Informer Nonstationary_Transformer Reformer Crossformer ETSformer FEDformer" bash scripts/run_main_seeds.sh   
SUITE=pems MODELS="QCAAPatchTF Crossformer EDformer" bash scripts/run_main_seeds.sh


python aggregate_seeds.py --compare QCSA-OptPatch:PatchTST QCSA-OptPatch:iTransformer QCSA-OptPatch:DLinear QCSA-OptPatch:TimesNet --out seed_summary_main

python aggregate_seeds.py --compare QCSA-OptPatch:Autoformer QCSA-OptPatch:Informer QCSA-OptPatch:Nonstationary_Transformer QCSA-OptPatch:Reformer QCSA-OptPatch:Crossformer --out seed_summary_main

python rank_summary.py --mean-std seed_summary_main/mean_std.csv --target QCSA-OptPatch  


TASK=classification MODELS="QCAAPatchTF PatchTST iTransformer DLinear Autoformer Informer Reformer FEDformer Crossformer Transformer" bash scripts/run_other_tasks.sh                                              
python aggregate_other_tasks.py --task classification --baseline QCSA-OptPatch

TASK=anomaly MODELS="QCAAPatchTF PatchTST iTransformer DLinear Informer Crossformer Transformer" bash scripts/run_other_tasks.sh                                               
python aggregate_other_tasks.py --task anomaly --baseline QCSA-OptPatch
python make_anomaly_table.py --mean-std seed_summary_other/anomaly_mean_std.csv --out table_anomaly.tex       # point-adjusted AND raw F1

# TASK=m4 MODELS="QCAAPatchTF iTransformer Reformer Nonstationary_Transformer Informer Autoformer Crossformer EDformer" bash scripts/run_other_tasks.sh     
  
python benchmark_runtime.py --num_qubits 4 6 8 --baselines PatchTST iTransformer DLinear


----------------------------------------------------------------------------------------------------------------

ONLY=ETTm2 PRED_LENS="96 336" SEEDS="2021 2022 2023" WOPT_PL=<value>  bash scripts/run_ablation_seeds.sh       
ONLY="ETTh1 ETTh2 Exchange" PRED_LENS="96 336" SEEDS="2021 2022 2023" WOPT_PL=8 bash scripts/run_ablation_seeds.sh

python aggregate_seeds.py --results ./results --out seed_summary_ablation --horizons 96 336 --seeds 2021 2022 2023
python make_ablation_table.py --mean-std seed_summary_ablation/mean_std.csv --datasets ETTm2 ETTh1 ETTh2 Exchange --out table_ablation.tex


Develop your own model.
Add the model file to the folder ./models. You can follow the ./models/Transformer.py.
Include the newly added model in the Exp_Basic.model_dict of ./exp/exp_basic.py.
Create the corresponding scripts under the folder ./scripts.

# Contact
If you have any questions or suggestions, feel free to contact our maintenance team:

# Current:
Sanjay Chakraborty (Postdoc, sanjay.chakraborty@liu.se)
Or describe it in Issues.
