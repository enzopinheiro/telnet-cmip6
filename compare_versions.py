import argparse
from datetime import datetime
import math
import os
import h5py
import numpy as np
import xarray as xr
from utilities.plots import plot_error_maps, plot_global_avg, plot_mn_varsel_wgts, plot_rank_histogram, plot_prob_diags, scorebars
from utils import exp_data_dir, exp_results_dir, make_dir
from utils import read_input_data

def load_metric_array(seed_n, metric, result_dir):
 
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    if os.path.exists(checkpoint_file):
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        with h5py.File(checkpoint_file, 'r') as hf:
            arr = hf['dataset'][()]
    else:
        arr = None
   
    return arr

def read_test_metric_files(seed_n, region, metrics_dir, lat_wgts):

    metric_names = ['RMSE', 'Bias', 'RPS', 'CRPS', 'ranks', 'ranks_ext', 'obs_freq', 'prob_avg', 'pred_marginal', 'rel', 'res']
    metrics_names = [f'{i}{region}' for i in metric_names]
    metrics = [None]*len(metric_names)
    for i, metric in enumerate(metrics_names):
        metrics[i] = load_metric_array(seed_n, metric, metrics_dir)[0, :, 3:]  # Reads first model only and from the third lead onwards

    RMSE_avg = np.nanmean(metrics[0]*lat_wgts[None, None], axis=np.s_[-2, -1])  # ninits, nleads
    RMSB_avg = np.array([np.sqrt(np.nanmean((metrics[1]**2)*lat_wgts[None, None]))])  # scalar
    RPS_avg = np.nanmean(metrics[2]*lat_wgts[None, None], axis=np.s_[-2, -1])  # ninits, nleads
    CRPS_avg = np.nanmean(metrics[3]*lat_wgts[None, None], axis=np.s_[-2, -1])  # ninits, nleads

    RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res = metrics
    return RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg

def read_val_metric_files(seed_n, metrics_dir):

    ncombs = [i.split('/')[-1].split('_')[-1].split('.')[0] for i in os.listdir(metrics_dir)][0]
    RPS_avg = load_metric_array(f'{seed_n}_{ncombs}', 'checkpoint', metrics_dir)[1].mean()

    return RPS_avg

def stack_samples(seeds, region, metrics_dir, lat_wgts):
    
    RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
    
    for seed in seeds:
        RMSE_, Bias_, RPS_, CRPS_, ranks_, ranks_ext_, obs_freq_, prob_avg_, pred_marginal_, rel_, res_, RMSE_avg_, RMSB_avg_, RPS_avg_, CRPS_avg_ = read_test_metric_files(seed, region, metrics_dir, lat_wgts)
        RMSE.append(RMSE_)
        Bias.append(Bias_)
        RPS.append(RPS_)
        CRPS.append(CRPS_)
        ranks.append(ranks_)
        ranks_ext.append(ranks_ext_)
        obs_freq.append(obs_freq_)
        prob_avg.append(prob_avg_)
        pred_marginal.append(pred_marginal_)
        rel.append(rel_)
        res.append(res_)
        RMSE_avg.append(RMSE_avg_)
        RMSB_avg.append(RMSB_avg_)
        RPS_avg.append(RPS_avg_)
        CRPS_avg.append(CRPS_avg_)
    
    RMSE = np.stack(RMSE, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    Bias = np.stack(Bias, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    RPS = np.stack(RPS, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    CRPS = np.stack(CRPS, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    ranks = np.stack(ranks, axis=0)  # nsample, ninit, nlead, nvalidpoints*nyrs
    ranks_ext = np.stack(ranks_ext, axis=0)  # nsample, ninit, nlead, nvalidpoints*nyrs
    obs_freq = np.stack(obs_freq, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    prob_avg = np.stack(prob_avg, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    pred_marginal = np.stack(pred_marginal, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    rel = np.stack(rel, axis=0)  # nsample, ninit, nlead, ncategs
    res = np.stack(res, axis=0)  # nsample, ninit, nlead, ncategs
    RMSE_avg = np.stack(RMSE_avg, axis=0)  # nsample, ninit, nlead
    RMSB_avg = np.stack(RMSB_avg, axis=0)  # nsample
    RPS_avg = np.stack(RPS_avg, axis=0)  # nsample, ninit, nlead
    CRPS_avg = np.stack(CRPS_avg, axis=0)  # nsample, ninit, nlead

    return RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg

def stack_versions(seeds, models_versions, region, metrics_dir, lat_wgts):

    RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []

    for model_version in models_versions:
        metrics_dir_version = f'{metrics_dir}/{model_version}'
        RMSE_, Bias_, RPS_, CRPS_, ranks_, ranks_ext_, obs_freq_, prob_avg_, pred_marginal_, rel_, res_, RMSE_avg_, RMSB_avg_, RPS_avg_, CRPS_avg_ = stack_samples(seeds, region, metrics_dir_version, lat_wgts)
        RMSE.append(RMSE_)
        Bias.append(Bias_)
        RPS.append(RPS_)
        CRPS.append(CRPS_)
        ranks.append(ranks_)
        ranks_ext.append(ranks_ext_)
        obs_freq.append(obs_freq_)
        prob_avg.append(prob_avg_)
        pred_marginal.append(pred_marginal_)
        rel.append(rel_)
        res.append(res_)
        RMSE_avg.append(RMSE_avg_)
        RMSB_avg.append(RMSB_avg_)
        RPS_avg.append(RPS_avg_)
        CRPS_avg.append(CRPS_avg_)
    
    RMSE = np.stack(RMSE, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    Bias = np.stack(Bias, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    RPS = np.stack(RPS, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    CRPS = np.stack(CRPS, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    ranks = np.stack(ranks, axis=1)  # nsample, nmodel, ninit, nlead, nvalidpoints*nyrs
    ranks_ext = np.stack(ranks_ext, axis=1)  # nsample, nmodel, ninit, nlead, nvalidpoints*nyrs
    obs_freq = np.stack(obs_freq, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    prob_avg = np.stack(prob_avg, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    pred_marginal = np.stack(pred_marginal, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    rel = np.stack(rel, axis=1)  # nsample, nmodel, ninit, nlead, ncategs
    res = np.stack(res, axis=1)  # nsample, nmodel, ninit, nlead, ncategs
    RMSE_avg = np.stack(RMSE_avg, axis=1)  # nsample, nmodel, ninit, nlead
    RMSB_avg = np.stack(RMSB_avg, axis=1)  # nsample, nmodel
    RPS_avg = np.stack(RPS_avg, axis=1)  # nsample, nmodel, ninit, nlead
    CRPS_avg = np.stack(CRPS_avg, axis=1)  # nsample, nmodel, ninit, nlead

    # Reference is the first model
    RMSESS = np.stack([((1-(RMSE_avg[:, i]/RMSE_avg[:, 0]))*100) for i in range(1, RMSE.shape[1])], 1)  # nsamples, nmodels-1, ninits, nleads
    RPSS = np.stack([((1-(RPS_avg[:, i]/RPS_avg[:, 0]))*100) for i in range(1, RPS.shape[1])], 1)  # nmodels, nmodels-1, ninits, nleads
    CRPSS = np.stack([((1-(CRPS_avg[:, i]/CRPS_avg[:, 0]))*100) for i in range(1, CRPS.shape[1])], 1)  # nmodels, nmodels-1, ninits, nleads

    return RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg, RMSESS, RPSS, CRPSS

def read_varsel_weights(seeds, models_versions, metrics_dir):

    varsel_dict = {1: {ver: [] for ver in models_versions}, 
                   4: {ver: [] for ver in models_versions}, 
                   7: {ver: [] for ver in models_versions}, 
                   10: {ver: [] for ver in models_versions}}
    for version in models_versions:
        metrics_dir_version = f'{metrics_dir}/{version}'
        varsel_dict_version = {1:[], 4:[], 7:[], 10:[]}
        for seed in seeds:
            vs_ds = xr.open_dataset(f'{metrics_dir_version}/varsel_{seed}.nc')  # (time, lead, indices)
            for i in [1, 4, 7, 10]:
                varsel_dict_version[i].append(vs_ds['VSweights'].sel(time=vs_ds['time.month']==i).values[:, 3:].mean(0))  # (nleads, nfeats)
                # varsel_dict_version[i].append(vs_ds['VSweights'].sel(time=vs_ds['time.month']==i).values[:].mean(0))  # (nleads, nfeats)
        for i in [1, 4, 7, 10]:
            varsel_dict[i][version] = np.stack(varsel_dict_version[i], axis=0)  # (nsamples, nleads, nfeats)  per init month and version
    
    return varsel_dict

def main(n, models_versions):

    seeds = np.arange(n)
    init_months = [1, 4, 7, 10]
    leads = [3, 4, 5]
    result_dir = f'{exp_results_dir}/test/versions_comparison'
    make_dir(result_dir)
    val_metrics_dir = f'{exp_data_dir}/checkpoints_sel/'
    test_metrics_dir = f'{exp_data_dir}/checkpoints_model/'
    target_regions = ['N', 'SE', 'SA']

    X, Y = read_input_data()

    models_titles = []
    for i in models_versions:
        nmodels = i.split('_')[0]
        if 'ensmn' in i:
            models_titles.append(f'{nmodels} CMIP6 EnsMN')
        else:
            if nmodels == '1':
                if 'era5' in i:
                    models_titles.append(f'ERA5')
                else:
                    models_titles.append(f'{nmodels} CMIP6 model')
            else:
                models_titles.append(f'{nmodels} CMIP6 models')

    # Plot of RPS_avg from validation set with 95% confidence intervals
    RPS_avg_samples_versions = []
    for version in models_versions:
        RPS_avg_samples = []
        for seed in seeds:
            RPS_avg = read_val_metric_files(seed, val_metrics_dir+'/'+version)
            RPS_avg_samples.append(RPS_avg)
        RPS_avg_samples = np.stack(RPS_avg_samples, axis=0)
        RPS_avg_samples_versions.append(RPS_avg_samples)
    RPS_avg_samples_versions = np.stack(RPS_avg_samples_versions, axis=1)  # samples, models

    # Calculate mean and confidence intervals
    mean_RPS_avg = np.mean(RPS_avg_samples_versions, axis=0)  # Mean over samples
    std_RPS_avg = np.std(RPS_avg_samples_versions, axis=0)  # Standard deviation over samples
    conf_interval = 1.96 * std_RPS_avg / np.sqrt(RPS_avg_samples_versions.shape[0])  # 95% confidence interval

    # Plotting
    plot_global_avg(mean_RPS_avg, models_titles, conf_interval, 'RPS', result_dir, 'RPS_val_global_avg')

    nrows = 2 if len(models_versions) > 3 else 1
    ncols = math.ceil(len(models_versions) / 2) if len(models_versions) > 3 else 3
    for region in target_regions:
        if region == 'N':
            lat = (9.5, -5.5)
            lon = (-70.5, -49.5)
            if nrows > 1:
                fig_size = (18, 7)
            else:
                fig_size = (18, 10)
            hspace = 0.2
            draw_rects = False
        elif region == 'SE':
            lat = (-25.5, -34.5)
            lon = (-60.5, -49.5)
            if nrows > 1:
                fig_size = (18, 7)
            else:
                fig_size = (18, 10)
            hspace = 0.2
            draw_rects = False
        else:
            lat = (12.5, -56.5)
            lon = (-82.5, -33.5)
            if nrows > 1:
                fig_size = (13, 8)
            else:
                fig_size = (13, 10)
            hspace = 0.2
            draw_rects = True
        lat_idx = (np.where(Y['var'].lat.values == lat[0])[0][0], np.where(Y['var'].lat.values == lat[1])[0][0])
        lon_idx = (np.where(Y['var'].lon.values == lon[0])[0][0], np.where(Y['var'].lon.values == lon[1])[0][0])
        lats = Y['var'].lat.values[lat_idx[0]:lat_idx[1]+1]
        lons = Y['var'].lon.values[lon_idx[0]:lon_idx[1]+1]
        x, y = np.meshgrid(lons, lats)
        coords = [(x, y) for i in range(len(models_versions))]
        lat_wgts = np.cos(np.deg2rad(y))
        lat_wgts = lat_wgts / lat_wgts.mean()
        file_region_name = '' if region == 'SA' else f'_{region}'
        if nrows == 1:
            fig_size_diags = (21, 5)
        else:
            fig_size_diags = (26, 10)
        RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RMSB_avg, RPS_avg, CRPS_avg, RMSESS, RPSS, CRPSS = stack_versions(seeds, models_versions, file_region_name, test_metrics_dir, lat_wgts)
        gs = {'plot_specs': [nrows, ncols, None, hspace], 'subplot_specs': [[1, 1, None, None] for _ in range(len(models_versions))], 'fig_size': fig_size}
        print ('Plotting ...')
        # Plotting
        # Calculate mean and confidence intervals
        print (RPS_avg.shape, RMSE_avg.shape, RMSB_avg.shape, CRPS_avg.shape)
        mean_RPS_avg = np.mean(RPS_avg.mean(np.s_[-1, -2]), axis=0)  # Mean over samples
        std_RPS_avg = np.std(RPS_avg.mean(np.s_[-1, -2]), axis=0)  # Standard deviation over samples
        conf_interval = 1.96 * std_RPS_avg / np.sqrt(RPS_avg.shape[0])  # 95% confidence interval
        plot_global_avg(mean_RPS_avg, models_titles, conf_interval, 'RPS', result_dir, f'RPS_test_global_avg_{region}')

        # mean_RMSB_avg = np.mean(RMSB_avg.mean(np.s_[-1]), axis=0)  # Mean over samples
        # std_RMSB_avg = np.std(RMSB_avg.mean(np.s_[-1]), axis=0)  # Standard deviation over samples
        # conf_interval = 1.96 * std_RMSB_avg / np.sqrt(RMSB_avg.shape[0])  # 95% confidence interval
        # plot_global_avg(mean_RMSB_avg, models_titles, conf_interval, 'Bias', result_dir, f'Bias_test_global_avg_{region}')

        mean_RMSE_avg = np.mean(RMSE_avg.mean(np.s_[-1, -2]), axis=0)  # Mean over samples
        std_RMSE_avg = np.std(RMSE_avg.mean(np.s_[-1, -2]), axis=0)  # Standard deviation over samples
        conf_interval = 1.96 * std_RMSE_avg / np.sqrt(RMSE_avg.shape[0])  # 95% confidence interval
        plot_global_avg(mean_RMSE_avg, models_titles, conf_interval, 'RMSE', result_dir, f'RMSE_test_global_avg_{region}')

        mean_CRPS_avg = np.mean(CRPS_avg.mean(np.s_[-1, -2]), axis=0)  # Mean over samples
        std_CRPS_avg = np.std(CRPS_avg.mean(np.s_[-1, -2]), axis=0)  # Standard deviation over samples
        conf_interval = 1.96 * std_CRPS_avg / np.sqrt(CRPS_avg.shape[0])  # 95% confidence interval
        plot_global_avg(mean_CRPS_avg, models_titles, conf_interval, 'CRPS', result_dir, f'CRPS_test_global_avg_{region}')

        plot_prob_diags(np.nanmean(prob_avg, np.s_[2, 3]), 
                        np.nanmean(obs_freq, np.s_[2, 3]), 
                        np.nanmean(pred_marginal, np.s_[2, 3]), 
                        np.nanmean(rel, np.s_[2, 3]), 
                        np.nanmean(res, np.s_[2, 3]), 
                        models_titles, 
                        f'{result_dir}/prob_diags_global_{region}', 
                        nrows, ncols, fig_size_diags)

        # Plots
        for ii, i in enumerate(init_months):
            for jj, j in enumerate(leads):
                RMSE_ = np.nanmean(RMSE[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, RMSE_, models_titles, f'{result_dir}/RMSE_{i}_{j}_{region}', '', gs, 'RMSE', True, cbar_orientation='vertical', draw_rects=draw_rects)
                Bias_ = np.nanmean(Bias[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, Bias_, models_titles, f'{result_dir}/Bias_{i}_{j}_{region}', '', gs, 'Bias', True, cbar_orientation='vertical', draw_rects=draw_rects)
                RPS_ = np.nanmean(RPS[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, RPS_, models_titles, f'{result_dir}/RPS_{i}_{j}_{region}', '', gs, 'RPS', True, cbar_orientation='vertical', draw_rects=draw_rects)
                CRPS_ = np.nanmean(CRPS[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, CRPS_, models_titles, f'{result_dir}/CRPS_{i}_{j}_{region}', '', gs, 'CRPS', True, cbar_orientation='vertical', draw_rects=draw_rects)
                ranks_ = ranks[:, :, ii, jj]  # (nsample, nmodel, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_, models_titles, f'{result_dir}/rank_histogram_{i}_{j}_{region}', nrows, ncols, fig_size_diags)
                ranks_ext_ = ranks_ext[:, :, ii, jj]  # (nsample, nmodel, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_ext_, models_titles, f'{result_dir}/rank_histogram_ev_{i}_{j}_{region}', nrows, ncols, fig_size_diags)
                obs_freq_ = obs_freq[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                prob_avg_ = prob_avg[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                pred_marginal_ = pred_marginal[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                rel_ = rel[:, :, ii, jj]  # (nsample, nmodel, ncategs)
                res_ = res[:, :, ii, jj]  # (nsample, nmodel, ncategs)
                plot_prob_diags(prob_avg_, obs_freq_, pred_marginal_, rel_, res_, models_titles, f'{result_dir}/prob_diags_{i}_{j}_{region}', nrows, ncols, fig_size_diags)

        init_months_str = ['Feb', 'May', 'Aug', 'Nov']
        xlabels = {'Feb': ['MAM', 'AMJ', 'MJJ'],
                'May': ['JJA', 'JAS', 'ASO'],
                'Aug': ['SON', 'OND', 'NDJ'],
                'Nov': ['DJF', 'JFM', 'FMA']}
        scorebars(RMSE_avg[:], xlabels, models_titles, init_months_str, f'Avg_RMSE_{region}', f'{result_dir}', ylim=(0.5, 1.6))
        # scorebars(RMSB_avg[:], xlabels, models_titles, init_months_str, f'Avg_Bias_{region}', f'{result_dir}', ylim=(-0.5, 0.5))
        scorebars(RPS_avg[:], xlabels, models_titles, init_months_str, f'Avg_RPS_{region}', f'{result_dir}', ylim=(0.1, 0.6))

        scorebars(RMSESS[:], xlabels, models_titles[1:], init_months_str, f'RMSESS_{region}', f'{result_dir}', ylim=(-20, 20))
        scorebars(RPSS[:], xlabels, models_titles[1:], init_months_str, f'RPSS_{region}', f'{result_dir}', ylim=(-20, 20))
        scorebars(CRPSS[:], xlabels, models_titles[1:], init_months_str, f'CRPSS_{region}', f'{result_dir}', ylim=(-20, 20))
    
    model_predictors = []
    for version in models_versions:
        preds = np.loadtxt(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{version}.txt'), dtype=str)
        model_predictors.append(np.append(['ypred'], preds))
    varsel_dict = read_varsel_weights(seeds, models_versions, test_metrics_dir)
    for i in init_months:
        if i == 1:
            leads_str = ['MAM', 'AMJ', 'MJJ']
        elif i == 4:
            leads_str = ['JJA', 'JAS', 'ASO']
        elif i == 7:
            leads_str = ['SON', 'OND', 'NDJ']
        else:
            leads_str = ['DJF', 'JFM', 'FMA']
        xlabels = {version:leads_str for version in models_titles}
        plot_mn_varsel_wgts(varsel_dict[i], model_predictors, xlabels, models_versions, models_titles, f'varsel_weights_mn_{i}', f'{result_dir}', figsize=(10, 15), individual_legends=False)

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='Model test sampling')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-v','--versions', nargs='+', help='List of versions. Ex: -v 1_models 2_models 2_ensmn', required=True)
    args = vars(parser.parse_args())
    n = int(args['number'])
    v = list(args['versions'])
    
    init_time = datetime.now()
    main(n, v)
    print (f'Time elapsed: {datetime.now()-init_time}')
