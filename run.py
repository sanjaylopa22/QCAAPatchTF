import argparse
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from utils.print_args import print_args
from utils.qcsa_logging import dump_run_config, collect_qcsa_stats, reset_qcsa_stats, dump_qcsa_stats
import random
import numpy as np

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')

    # QCAAPatchTF / QCSA ablation flags
    parser.add_argument('--use_quantum_attention', type=int, default=0,
                        help='QCAAPatchTF: 1 to use QCSA on even encoder layers, 0 for full attention only (FA baseline)')
    parser.add_argument('--use_quantum_term', type=int, default=1,
                        help='QCAAPatchTF: 1 to include the quantum feature-map term in QCSA scores (0 isolates the classical term, equivalent to FA)')
    parser.add_argument('--use_classical_term', type=int, default=1,
                        help='QCAAPatchTF: 1 to include the classical dot-product term in QCSA scores (0 isolates the quantum-only term)')
    parser.add_argument('--use_entanglement', type=int, default=1,
                        help='QCAAPatchTF: 1 to include CNOT entangling gates in the quantum circuit, 0 to ablate entanglement while keeping the quantum feature map')
    parser.add_argument('--num_qubits', type=int, default=4,
                        help='QCAAPatchTF: number of qubits in the QCSA variational circuit')
    parser.add_argument('--num_quantum_var_layers', type=int, default=2,
                        help='QCAAPatchTF: number of trainable RY+CNOT variational layers in the QCSA circuit')
    parser.add_argument('--quantum_weight', type=float, default=0.5,
                        help='QCAAPatchTF: lambda, weight of the quantum score term relative to the classical term '
                             '(formerly --entanglement_factor; it does not control entanglement, the CNOT gates do)')
    parser.add_argument('--learnable_lambda', type=int, default=0,
                        help='QCAAPatchTF: 1 to make lambda a trainable scalar (initialised at --quantum_weight)')
    parser.add_argument('--share_qk_circuit', type=int, default=1,
                        help='QCAAPatchTF: 1 = query and key branches share circuit weights theta; 0 = separate theta for keys')
    parser.add_argument('--qcsa_layers', type=str, default='even', choices=['even', 'odd', 'all', 'first', 'last'],
                        help='QCAAPatchTF: which 0-indexed encoder layers use QCSA (even = layers 0,2,4,...)')
    parser.add_argument('--track_qcsa_stats', type=int, default=0,
                        help='QCAAPatchTF: 1 to record |lambda*S_q|/|S_c| magnitudes (writes results/<setting>/qcsa_stats.json)')
    parser.add_argument('--skip_if_done', type=int, default=0,
                        help='1 = skip a run whose results/<setting>/DONE marker exists (resume after a crash); the marker is written after test()')
    parser.add_argument('--quantum_checkpoint', type=int, default=0,
                        help='QCAAPatchTF: 1 = activation checkpointing of the circuit (use for num_qubits >= 8 if memory-bound)')
    parser.add_argument('--num_patches', type=int, default=6,
                        help='QCAAPatchTF: number of patches used to derive patch_len = floor(seq_len/num_patches)')
    parser.add_argument('--patch_stride_override', type=int, default=-1,
                        help='QCAAPatchTF: fixed stride; -1 (default) uses patch_len // 2')
    parser.add_argument('--share_quantum_circuit_across_heads', type=int, default=1,
                        help='QCAAPatchTF: 1 for one shared circuit across attention heads, 0 for independent trainable circuits per head')
    parser.add_argument('--quantum_backend', type=str, default='torch', choices=['torch', 'pennylane'],
                        help="QCAAPatchTF: 'torch' = exact real-valued statevector simulation (GPU-safe, default); 'pennylane' = PennyLane QNode")
    parser.add_argument('--quantum_score_type', type=str, default='quantum', choices=['quantum', 'cosine', 'mlp'],
                        help="QCAAPatchTF: second-score feature map: 'quantum' (PQC), or classical controls 'cosine' / 'mlp' (R1 MC2)")
    parser.add_argument('--patch_len_override', type=int, default=-1,
                        help='QCAAPatchTF: fixed patch length for the WOptPatch ablation; -1 (default) uses the optimized patch length')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--alpha', type=float, default=0.1, help='FA decomposition cutoff ratio')
    parser.add_argument('--learnable_alpha', type=int, default=0, help='1 to learn alpha, 0 for fixed')
    parser.add_argument('--taper_ratio', type=float, default=0.1, help='Width of raised-cosine transition band')
    parser.add_argument('--optimizer', type=str, default='adam', help='optimizer type')

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False, 
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')
    
    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed (augmentation only)")
    parser.add_argument('--global_seed', type=int, default=2021,
                        help='seed for python/numpy/torch RNGs (model init, data shuffling, dropout); vary this for multi-seed runs')
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true", help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true", help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true", help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true", help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    args = parser.parse_args()

    # seed AFTER parsing so --global_seed actually controls the run (previously hardcoded to 2021 before parsing)
    random.seed(args.global_seed)
    np.random.seed(args.global_seed)
    torch.manual_seed(args.global_seed)
    torch.cuda.manual_seed_all(args.global_seed)
    # args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    args.use_gpu = True if torch.cuda.is_available() else False
    args.patch_len_override = None if args.patch_len_override < 0 else args.patch_len_override
    args.patch_stride_override = None if args.patch_stride_override < 0 else args.patch_stride_override

    print(torch.cuda.is_available())

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)
    print('QCAAPatchTF flags: use_quantum_attention={} use_quantum_term={} use_classical_term={} use_entanglement={} '
          'quantum_score_type={} quantum_backend={} num_qubits={} L_v={} lambda={} learnable_lambda={} qcsa_layers={} '
          'num_patches={} patch_len_override={} patch_stride_override={} share_qk={} global_seed={}'.format(
              args.use_quantum_attention, args.use_quantum_term, args.use_classical_term, args.use_entanglement,
              args.quantum_score_type, args.quantum_backend, args.num_qubits, args.num_quantum_var_layers,
              args.quantum_weight, args.learnable_lambda, args.qcsa_layers, args.num_patches,
              args.patch_len_override, args.patch_stride_override, args.share_qk_circuit, args.global_seed))

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    else:
        raise ValueError('unknown --task_name: {}'.format(args.task_name))

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            dump_run_config(args, exp.model, setting)
            done_flag = os.path.join('./results', setting, 'DONE')
            if args.skip_if_done and os.path.exists(done_flag):
                print('>>>>>>> already finished, skipping: {}'.format(setting))
                continue

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)
            train_stats = collect_qcsa_stats(exp.model, 'train')   # training-mode forward passes only
            reset_qcsa_stats(exp.model)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.track_qcsa_stats:
                dump_qcsa_stats(setting, train_stats, collect_qcsa_stats(exp.model, 'eval'))
            open(done_flag, 'w').write('finished\n')   # marker: only written after train AND test completed
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
