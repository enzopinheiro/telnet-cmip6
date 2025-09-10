import argparse
from collections import Counter
import os
import shutil
import torch
import numpy as np
from copy import deepcopy
from itertools import repeat, combinations
from random import sample
from datetime import datetime
from multiprocessing import Pool
from model_selection import main as selection_main
from gen_init_weights import main as init_weights_main
from utils import exp_data_dir, exp_results_dir, make_dir, read_input_data, get_search_matrix, get_indices_names, get_cmip6_names
from utilities.plots import plot_model_freq, plot_feat_freq


def main(nsamples, nmodels, ensmn, train_val_era5=False, reproduce_paper=True):
    torch.multiprocessing.set_start_method('spawn')
    init_time = datetime.now()
    if ensmn:
        sulfix = 'ensmn'
    else:
        if not train_val_era5:
            sulfix = 'models'
        else:
            sulfix = 'era5'
    result_dir = f'{exp_results_dir}/selection/{nmodels}_{sulfix}'
    make_dir(result_dir)
    checkpoints_dir = f'{exp_data_dir}/checkpoints_sel/{nmodels}_{sulfix}'
    make_dir(checkpoints_dir)
    print ('Reading data ...')
    X, Y = read_input_data()
    idcs_list = get_indices_names()
    models_names = get_cmip6_names()
    models_combs = list(combinations(models_names, nmodels))    

    search_arr, search_df = get_search_matrix()
    if os.path.exists(os.path.join(exp_data_dir, 'seeds_sel.txt')):
        # Read the existing seeds file
        seeds = np.loadtxt(os.path.join(exp_data_dir, 'seeds_sel.txt'), delimiter=',', dtype=int)
    else:
        if reproduce_paper:
            seeds = np.arange(nsamples)
        else:
            seeds = sample(range(100000), nsamples)
        # Save seeds as a text file
        np.savetxt(os.path.join(exp_data_dir, 'seeds_sel.txt'), seeds, delimiter=',', fmt='%i')
    
    top_idcs = []
    top_RPS = []
    feat_order = []
    models_list = []
    for seed in seeds:
        top_idcs_, top_RPS_, feat_order_, models_list_ = selection_main((seed, deepcopy(X), deepcopy(Y), search_arr, seeds, nmodels, ensmn, train_val_era5))
        top_idcs.append(top_idcs_)
        top_RPS.append(top_RPS_)
        feat_order.append(feat_order_)
        models_list.append(models_list_)
    
    top_idcs = np.array(top_idcs)  # (nsamples)
    top_RPS = np.array(top_RPS)  # (nsamples)
    feat_order = np.stack(feat_order, axis=0)  # (nsamples, nfeatures)
    models_list = np.stack(models_list, axis=0)  # (nsamples, nmodels)
    if not train_val_era5:
        combs_RPS = []
        combs_models = []
        for comb in models_combs:
            comb = np.array(comb)
            idx = np.unique([i for i, x in enumerate(models_list) if np.all(np.isin(np.array(x), comb))])
            if len(idx) > 0:
                combs_RPS.append(np.mean(top_RPS[idx]))
                combs_models.append(comb)
        top_model_comb = combs_models[np.argmin(combs_RPS)]
    else:
        top_model_comb = ['ERA5']
    print(f'Top model combination: {top_model_comb}')
    # Plot frequency of top 1 models
    model_freq = Counter(top_idcs)
    model_freq = {k: v for k, v in model_freq.items()}
    model_freq = dict(sorted(model_freq.items()))
    # top_model = max(model_freq, key=model_freq.get)
    max_freq = max(model_freq.values())
    top_freq_idx = [k for k, v in model_freq.items() if v == max_freq]
    if len(top_freq_idx) > 1:  # If two models have the same frequency, select the one with the lowest RPS
        top_RPSs = []
        for j in top_freq_idx:
            dummy_idcs = np.array([i for i in top_idcs if i == j])
            top_RPSs.append(top_RPS[dummy_idcs].mean())
        top_idx = top_freq_idx[np.argmin(top_RPSs)]
    else:
        top_idx = top_freq_idx[0]
    plot_model_freq(model_freq, top_idx, result_dir)

    # Plot features frequency conditioned on the most frequent model combination
    model_config = search_df.iloc[top_idx]
    print(f'Most frequent model {top_idx}:\n {model_config}')
    nfeats = int(model_config['nfeats'])
    feat_pos = np.where(top_idcs == top_idx)[0]
    feat_order = feat_order[feat_pos, :nfeats]
    plot_feat_freq(feat_order, result_dir)
    feat_order_list = [tuple(np.sort(row)) for row in feat_order]
    most_common_feats = Counter(feat_order_list).most_common(1)[0][0]
    final_feats = [i for i in idcs_list if i in most_common_feats]
    model_config = [int(x) if x % 1 == 0 else float(x) for x in model_config.values]
    print (f'Most frequent features: {final_feats}')
    # Sample init weigthts and selects the best one based on fixed validation RPS
    if not os.path.exists(os.path.join(f'{exp_data_dir}/models/', f'telnet_init_{nmodels}_{sulfix}.pt')):
        init_wgts_tmp_dir = f'{exp_data_dir}/models/tmp{nmodels}_{sulfix}'
        make_dir(init_wgts_tmp_dir)
        checkpoints_dir = f'{exp_data_dir}/checkpoints_init_weights/{nmodels}_{sulfix}'
        make_dir(checkpoints_dir)
        RPS = []
        for seed in seeds:
            RPS_ = init_weights_main((seed, deepcopy(X), deepcopy(Y), model_config, seeds, final_feats, top_model_comb, ensmn, train_val_era5))
            RPS.append(RPS_)
        RPS = np.concatenate(RPS, axis=0)  # nsamples, 4 init_months, 6 lead times
        RPS_mn = np.mean(RPS[:, :, 3:], np.s_[1, 2])
        min_idx = np.argmin(RPS_mn)
        os.rename(os.path.join(init_wgts_tmp_dir, f'telnet{min_idx:04d}.init.pt'), os.path.join(f'{exp_data_dir}/models/', f'telnet_init_{nmodels}_{sulfix}.pt'))
        shutil.rmtree(init_wgts_tmp_dir)
        shutil.rmtree(checkpoints_dir)
    np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.txt'), final_feats, delimiter=',', fmt='%s')
    np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'top_models_comb_{nmodels}_{sulfix}.txt'), top_model_comb, delimiter=',', fmt='%s')
    np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'model_config_{nmodels}_{sulfix}.txt'), model_config, delimiter=',', fmt='%.5f')
    print (f'Time elapsed: {datetime.now()-init_time}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Model selection sampling')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-m','--nmodels', help='Number of models to select per sample', required=False, default=7)
    parser.add_argument('--ensmn', help='CMIP6 Ensemble mean. Default=True, use no-ensmn for False', required=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--train_era5', help='Use ERA5 as training and validation dataset. Default=False', required=False, action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    n = int(args['number'])
    m = int(args['nmodels'])
    ensmn = bool(args['ensmn'])
    train_val_era5 = bool(args['train_era5'])
    main(n, m, ensmn, train_val_era5, reproduce_paper=True)
