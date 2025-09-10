import os
import torch
import numpy as np
import argparse
from copy import deepcopy
from datetime import datetime
from random import sample
from utils import exp_data_dir, exp_results_dir, make_dir, read_input_data, get_cmip6_names, read_num_models_data, read_dl_models_data
from test import main as test_main
from utilities.plots import plot_error_maps, plot_mn_varsel_wgts, plot_rank_histogram, plot_prob_diags, scorebars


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
    result_dir = f'{exp_results_dir}/test/{nmodels}_{sulfix}'
    make_dir(result_dir)
    checkpoints_dir = f'{exp_data_dir}/checkpoints_model/{nmodels}_{sulfix}'
    make_dir(checkpoints_dir)
    print ('Reading data ...')
    X, Y = read_input_data()
    target_regions = ['N', 'SE', 'SA']
    
    init_months = [1, 4, 7, 10]
    baseline_models = {}
    for i in init_months:
        dyn_models, _ = read_num_models_data(i+1, Y.lat, Y.lon)
        dl_models, _ = read_dl_models_data(i+1, Y.lat, Y.lon)
        # baseline_models[i+1] = {'dyn': dyn_models, 'dl': dl_models}
        baseline_models[i+1] = {'dyn': dyn_models}

    models_names = ['TelNet', 'CCSM4', 'CanCM4i', 'GEM-NEMO', 'GDFL-SPEAR', 'SEAS5']
    coords = {'N': [], 'SE': [], 'SA': []}
    for target_region in target_regions:
        if target_region == 'N':
            lat = (9.5, -5.5)
            lon = (-70.5, -49.5)
        elif target_region == 'NE':
            lat = (-0.5, -20.5)
            lon = (-50.5, -44.5)
        elif target_region == 'SE':
            lat = (-25.5, -34.5)
            lon = (-60.5, -49.5)
        else:
            lat = (12.5, -56.5)
            lon = (-82.5, -33.5)
        lat_idx = (np.where(Y['var'].lat.values == lat[0])[0][0], np.where(Y['var'].lat.values == lat[1])[0][0])
        lon_idx = (np.where(Y['var'].lon.values == lon[0])[0][0], np.where(Y['var'].lon.values == lon[1])[0][0])
        lats = Y['var'].lat.values[lat_idx[0]:lat_idx[1]+1]
        lons = Y['var'].lon.values[lon_idx[0]:lon_idx[1]+1]
        x, y = np.meshgrid(lons, lats)
        coords[target_region] = [(x, y) for i in range(len(models_names))]

    model_predictors = np.loadtxt(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.txt'), dtype=str)
    model_config = np.loadtxt(os.path.join(f'{exp_data_dir}/models/', f'model_config_{nmodels}_{sulfix}.txt'), dtype=float)
    cmip6_sel = np.loadtxt(os.path.join(f'{exp_data_dir}/models/', f'top_models_comb_{nmodels}_{sulfix}.txt'), dtype=str)
    if not train_val_era5:
        cmip6_sel = np.append(cmip6_sel, ['ERA5'])
    else:
        cmip6_sel = ['ERA5']
    model_config = [int(x) if x % 1 == 0 else float(x) for x in model_config]
    X['cov']['var'] = X['cov']['var'].sel(index_name=model_predictors, model=cmip6_sel)
    X['auto']['var'] = X['auto']['var'].sel(model=cmip6_sel)
    Y['var'] = Y['var'].sel(model=cmip6_sel)

    if os.path.exists(os.path.join(exp_data_dir, 'seeds_model.txt')):
        # Read the existing seeds file
        seeds = np.loadtxt(os.path.join(exp_data_dir, 'seeds_model.txt'), delimiter=',', dtype=int)
    else:
        if reproduce_paper:
            seeds = np.arange(nsamples)
        else:
            seeds = sample(range(100000), nsamples)
        # Save seeds as a text file
        np.savetxt(os.path.join(exp_data_dir, 'seeds_model.txt'), seeds, delimiter=',', fmt='%i')   
    
    Yval_RPS, RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, CRPSS = [{'N': [], 'SE': [], 'SA': []} for _ in range(15)]
    varsel_dict = {1:[], 4:[], 7:[], 10:[]}
    for seed in seeds:
        metrics_N, metrics_SE, metrics_SA, varsel_wgts = test_main((seed, deepcopy(X), deepcopy(Y), deepcopy(model_config), deepcopy(model_predictors), seeds, deepcopy(baseline_models), init_months, ensmn, train_val_era5))
        for i, region in zip([metrics_N, metrics_SE, metrics_SA], target_regions):
            Yval_RPS[region].append(i[0])
            RMSE[region].append(i[1][None, :, :, 3:])
            Bias[region].append(i[2][None, :, :, 3:])
            RPS[region].append(i[3][None, :, :, 3:])
            CRPS[region].append(i[4][None, :, :, 3:])
            ranks[region].append(i[5][None, :, :, 3:])
            ranks_ext[region].append(i[6][None, :, :, 3:])
            obs_freq[region].append(i[7][None, :, :, 3:])
            prob_avg[region].append(i[8][None, :, :, 3:])
            pred_marginal[region].append(i[9][None, :, :, 3:])
            rel[region].append(i[10][None, :, :, 3:])
            res[region].append(i[11][None, :, :, 3:])
            RMSESS[region].append(i[12][None, :, :, 3:])
            RPSS[region].append(i[13][None, :, :, 3:])
            CRPSS[region].append(i[14][None, :, :, 3:])
        for j in init_months:
            varsel_dict[j].append(varsel_wgts.sel(time=varsel_wgts['time.month']==j).values[:, 3:].mean(0)[None])

    for region in target_regions:
        RMSE[region] = np.concatenate(RMSE[region], axis=0)
        Bias[region] = np.concatenate(Bias[region], axis=0)
        RPS[region] = np.concatenate(RPS[region], axis=0)
        CRPS[region] = np.concatenate(CRPS[region], axis=0)
        ranks[region] = np.concatenate(ranks[region], axis=0)
        ranks_ext[region] = np.concatenate(ranks_ext[region], axis=0)
        obs_freq[region] = np.concatenate(obs_freq[region], axis=0)
        prob_avg[region] = np.concatenate(prob_avg[region], axis=0)
        pred_marginal[region] = np.concatenate(pred_marginal[region], axis=0)
        rel[region] = np.concatenate(rel[region], axis=0)
        res[region] = np.concatenate(res[region], axis=0)
        RMSESS[region] = np.concatenate(RMSESS[region], axis=0)
        RPSS[region] = np.concatenate(RPSS[region], axis=0)
        CRPSS[region] = np.concatenate(CRPSS[region], axis=0)

    varsel_dict = {j:np.concatenate(varsel_dict[j], axis=0) for j in init_months}  # dict values have shape (nsamples, nleads, nfeats)
    
    gs_rmse = {'plot_specs': [2, 1, 0.2, 0.1], 'subplot_specs': [[1, 3, None, None], [1, 3, None, None]], 'fig_size': (12, 11)}
    gs_rps = {'plot_specs': [2, 1, 0.2, 0.1], 'subplot_specs': [[1, 3, None, None], [1, 3, None, None]], 'fig_size': (12, 11)}

    # Plots
    for region in target_regions:
        for ii, i in enumerate(init_months):
            for jj, j in enumerate([3, 4, 5]):
                RMSE_ = np.nanmean(RMSE[region][:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords[region], RMSE_, models_names, f'{result_dir}/RMSE_{i}_{j}_{region}', '', gs_rmse, 'RMSE', True, cbar_orientation='vertical')
                Bias_ = np.nanmean(Bias[region][:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords[region], Bias_, models_names, f'{result_dir}/Bias_{i}_{j}_{region}', '', gs_rmse, 'Bias', True, cbar_orientation='vertical')
                RPS_ = np.nanmean(RPS[region][:, :, ii, jj], axis=0)  # (nmodel-1, nlat, nlon)
                plot_error_maps(coords[region], RPS_, models_names, f'{result_dir}/RPS_{i}_{j}_{region}', '', gs_rps, 'RPS', True, cbar_orientation='vertical')
                ranks_ = ranks[region][:, :, ii, jj]  # (nsample, nmodel-1, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_, models_names, f'{result_dir}/rank_histogram_{i}_{j}_{region}', 2, 3, (15, 10))
                ranks_ext_ = ranks_ext[region][:, :, ii, jj]  # (nsample, nmodel-1, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_ext_, models_names, f'{result_dir}/rank_histogram_ev_{i}_{j}_{region}', 2, 3, (15, 10))
                obs_freq_ = obs_freq[region][:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                prob_avg_ = prob_avg[region][:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                pred_marginal_ = pred_marginal[region][:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                rel_ = rel[region][:, :, ii, jj]  # (nsample, nmodel-1, ncategs)
                res_ = res[region][:, :, ii, jj]  # (nsample, nmodel-1, ncategs)
                plot_prob_diags(prob_avg_, obs_freq_, pred_marginal_, rel_, res_, models_names, f'{result_dir}/prob_diags_{i}_{j}_{region}', 2, 3, (22, 10))

    init_months_str = ['Feb', 'May', 'Aug', 'Nov']
    xlabels = {'Feb': ['MAM', 'AMJ', 'MJJ'],
               'May': ['JJA', 'JAS', 'ASO'],
               'Aug': ['SON', 'OND', 'NDJ'],
               'Nov': ['DJF', 'JFM', 'FMA']}
    
    for region in target_regions:
        scorebars(RMSESS[region], xlabels, models_names[1:], init_months_str, f'RMSESS_{region}', f'{result_dir}')
        scorebars(RPSS[region], xlabels, models_names[1:], init_months_str, f'RPSS_{region}', f'{result_dir}')
        scorebars(CRPSS[region], xlabels, models_names[1:], init_months_str, f'CRPSS_{region}', f'{result_dir}')
    plot_mn_varsel_wgts(varsel_dict, np.append(['ypred'], model_predictors), xlabels, init_months, init_months_str, 'varsel_weights_mn', f'{result_dir}')

    print (f'Time elapsed: {datetime.now()-init_time}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Model test sampling')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-m','--nmodels', help='Number of models used in the selection phase', required=False, default=7)
    parser.add_argument('--ensmn', help='CMIP6 Ensemble mean. Default=True, use no-ensmn for False', required=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--train_era5', help='Use ERA5 as training and validation dataset. Default=False', required=False, action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    n = int(args['number'])
    m = int(args['nmodels'])
    ensmn = bool(args['ensmn'])
    train_val_era5 = bool(args['train_era5'])
    main(n, m, ensmn, train_val_era5=train_val_era5, reproduce_paper=True)
