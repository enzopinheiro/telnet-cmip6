import os
import h5py
import torch
import xarray as xr
import numpy as np
import pandas as pd
import torch.nn as nn
from typing import Dict, List
from random import choices, sample
from torch.utils.data import DataLoader
from models.model import TelNet, Trainer
from utilities.plots import plot_obs_ypred_maps
from utils import CreateDataset, DataManager, EvalMetrics, make_dir, preprocess_num_models
from utils import DEVICE, exp_data_pt_dir, exp_data_dir, exp_results_dir
from utils import month2onehot, set_seed, compute_anomalies, scalar2categ


def load_metric_array(seed_n, metric, result_dir):
 
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    if os.path.exists(checkpoint_file):
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        with h5py.File(checkpoint_file, 'r') as hf:
            arr = hf['dataset'][()]
    else:
        arr = None
   
    return arr

def save_metric_array(arr, seed_n, metric, result_dir):
    
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    with h5py.File(checkpoint_file, 'w') as hf:
        hf.create_dataset('dataset', data=arr)

def save_varsel_wgts(Ydm, VSweights, index_list, outdir, fname):

    dims_vs = ['time', 'lead', 'indices']
    dvars = {'VSweights': (dims_vs, VSweights)}
    coords = {'time': (['time'], Ydm['test']['time'].values),
              'lead': (['lead'], Ydm['test']['time_seq'].values),
              'indices': (['indices'], np.append(['ylag'], index_list))}   
    ds = xr.Dataset(data_vars=dvars, coords=coords)
    ds.to_netcdf(f'{outdir}/{fname}.nc')

    return ds

def preprocess_data(
        Xdm: Dict[str, DataManager], 
        Ydm: DataManager, 
        train_yrs: np.ndarray, 
        val_yrs: np.ndarray, 
        test_yrs: np.ndarray,
        time_steps: int = 2,
        lead: int = 6,
        use_era5: bool = False,
        cmip6_ensmn: bool=False,
    ):
    
    print ('Preprocessing data ...')
    if not use_era5:
        models_train = [i for i in Ydm['var'].model.values if i != 'ERA5']
    else:
        models_train = ['ERA5']

    stat_yrs = np.arange(1952, 1981)
    Xdm['auto'].monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_auto = Xdm['auto']['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['auto']['var'] = xr.concat([cmip6_ensmn_auto, Xdm['auto']['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Xdm['auto'].compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Xdm['auto'].to_anomalies('var', stdized=True)
    Xdm['auto'].apply_detrend()
    Xdm['auto'].add_seq_dim('var', time_steps)
    Xdm['auto'].replace_nan('var', -999.)

    if cmip6_ensmn:
        cmip6_ensmn_cov = Xdm['cov']['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['cov']['var'] = xr.concat([cmip6_ensmn_cov, Xdm['cov']['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'index_name')
    Xdm['cov'].apply_detrend()
    Xdm['cov'].add_seq_dim('var', time_steps)
    Xdm['cov'].replace_nan('var', -999.)
    
    Ydm.monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_Y = Ydm['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Ydm['var'] = xr.concat([cmip6_ensmn_Y, Ydm['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'lat', 'lon')
        models_train = ['ENSMN']
    Ydm.compute_statistics(stat_yrs, ['mean', 'std'], 'var') 
    Ydm.to_anomalies('var', stdized=True)
    Ydm.apply_detrend()
    Ydm.compute_statistics(stat_yrs, ['terciles'], 'var')
    Ydm.add_seq_dim('var', lead, 'lead')
    Ydm.replace_nan('var', -999.)

    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                               Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [j.to_datetime64() for i in train_yrs for j in time_range if j.year == i]
    Y_train_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in train_yrs for j in time_range if j.year == i]
    X_val_samples = [j.to_datetime64() for i in val_yrs for j in time_range if j.year == i]
    Y_val_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in val_yrs for j in time_range if j.year == i]
    X_test_samples = [j.to_datetime64() for i in test_yrs for j in time_range if j.year == i]
    Y_test_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in test_yrs for j in time_range if j.year == i]
    
    # Making sure no season is in both train and val
    X_train_samples = [i for i in X_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), X_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), X_val_samples).any()]
    Y_train_samples = [i for i in Y_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), Y_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), Y_val_samples).any()]

    Xdm['auto'].create_subsamples(['train', 'val', 'test'], [X_train_samples, X_val_samples, X_test_samples], 'var')
    Xdm['cov'].create_subsamples(['train', 'val', 'test'], [X_train_samples, X_val_samples, X_test_samples], 'var')
    Ydm.create_subsamples(['train', 'val', 'test'], [Y_train_samples, Y_val_samples, Y_test_samples], 'var')
    
    if 'ENSMN' in Ydm['var'].model.values:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=['ENSMN'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=['ENSMN'])
        Ydm['train'] = Ydm['train'].sel(model=['ENSMN'])
    else:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=models_train)
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=models_train)
        Ydm['train'] = Ydm['train'].sel(model=models_train)
    Xdm['auto']['val'] = Xdm['auto']['val'].sel(model='ERA5')
    Xdm['cov']['val'] = Xdm['cov']['val'].sel(model='ERA5')
    Ydm['val'] = Ydm['val'].sel(model='ERA5')

    Xdm['auto']['test'] = Xdm['auto']['test'].sel(model='ERA5')
    Xdm['cov']['test'] = Xdm['cov']['test'].sel(model='ERA5')
    Ydm['test'] = Ydm['test'].sel(model='ERA5')

    Xdm = {'auto': Xdm['auto'], 'cov': Xdm['cov']}

    return Xdm, Ydm

def read_sample_files(seed_n, train_yrs=None, val_yrs=None, test_yrs=None):

    if os.path.exists(f'{exp_data_dir}/test_years_{seed_n}.txt'):
        test_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/test_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/test_years_{seed_n}.txt', test_yrs, fmt='%i')
    if os.path.exists(f'{exp_data_dir}/val_years_{seed_n}.txt'):
        val_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/val_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/val_years_{seed_n}.txt', val_yrs, fmt='%i')
    if os.path.exists(f'{exp_data_dir}/train_years_{seed_n}.txt'):
        train_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/train_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/train_years_{seed_n}.txt', train_yrs, fmt='%i')
    return train_yrs, val_yrs, test_yrs

def split_sample():

    train_samples = np.arange(1851, 1982)  # Fixed
    val_samples = np.arange(1982, 2003)
    test_samples = np.arange(2003, 2023)
    test_samples = choices(test_samples, k=len(test_samples))  # Bootstrapped
        
    return train_samples, val_samples, test_samples

def training(X: Dict[str, DataManager], 
             Y: DataManager, 
             model_config: list,
             nmodels: int,
             load_init_state: bool = False):
    
    nunits, drop, weight_scale, epochs, lr, clip, batch_size, nfeats, time_steps, lead, nmembs = model_config
    B = Y['train'].shape[0]
    H = X['auto']['train'].shape[-2]
    W = X['auto']['train'].shape[-1]
    I = nfeats
    D = nunits
    T = time_steps
    L = lead
    
    lats2d = Y.lat[:, None].repeat(W, 1)
    lat_wgts = np.cos(np.deg2rad(lats2d))
    lat_wgts = lat_wgts / lat_wgts.mean()

    if 'ENSMN' in X['auto']['train'].model.values:
        sulfix = 'ensmn'
    else:
        if not 'ERA5' in X['auto']['train'].model.values:
            sulfix = 'models'
        else:
            sulfix = 'era5'
    
    X['auto']['train'] = X['auto']['train'].stack(samples=('time', 'model')).transpose('samples', ...)
    X['cov']['train'] = X['cov']['train'].stack(samples=('time', 'model')).transpose('samples', ...)
    Y['train'] = Y['train'].stack(samples=('time', 'model')).transpose('samples', ...)
    
    Xstatic = month2onehot(Y['train']['time.month'].values)
    Xstatic_val = month2onehot(Y['val']['time.month'].values)

    Xtrain = [X['auto']['train'].values, X['cov']['train'].values, Xstatic]
    Ytrain = Y['train'].values
    lat_wgts_train = np.tile(lat_wgts[None, None], ((Ytrain.shape[0], L, 1, 1)))
    train_dataset = CreateDataset(Xtrain, Ytrain, lat_wgts_train)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    Xval = [X['auto']['val'].values, X['cov']['val'].values, Xstatic_val]
    Yval = Y['val'].values
    lat_wgts_val = np.tile(lat_wgts[None, None], ((Yval.shape[0], L, 1, 1)))
    val_dataset = CreateDataset(Xval, Yval, lat_wgts_val)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    if torch.cuda.device_count() > 1:
        print (f'Training model with data parallelized into {torch.cuda.device_count()} GPUs ...')
        telnet = TelNet(nmembs, H, W, I, D, T, L, drop, weight_scale)
        if load_init_state:
            telnet.load_state_dict(torch.load(f'{exp_data_pt_dir}/telnet_init_{nmodels}_{sulfix}.pt', weights_only=True))
        telnet = nn.DataParallel(telnet, device_ids=[i for i in range(torch.cuda.device_count())], dim=0)
    else:
        telnet = TelNet(nmembs, H, W, I, D, T, L, drop, weight_scale)
        if load_init_state:
            telnet.load_state_dict(torch.load(f'{exp_data_pt_dir}/telnet_init_{nmodels}_{sulfix}.pt', weights_only=True))
    
    telnet.to(DEVICE)
    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, clip, lr, val_dataloader)

    return telnet

def inference(X: Dict[str, DataManager], 
              Y: DataManager,
              telnet: nn.ModuleList,
              dset_name: str='val'):

    Xstatic_val = month2onehot(Y[dset_name]['time.month'].values)
    Xval = [
        torch.as_tensor(X['auto'][dset_name].values.astype(np.float32), device=DEVICE), 
        torch.as_tensor(X['cov'][dset_name].values.astype(np.float32), device=DEVICE),
        torch.as_tensor(Xstatic_val.astype(np.float32), device=DEVICE)
    ]
    xmask = torch.where(Xval[0] == -999., 0., 1.).to(DEVICE)
    telnet.eval()
    with torch.no_grad():
        ypred, wgts = telnet(Xval, xmask)  # B, L, N, H, W
    Ypred = ypred.detach().cpu().numpy()
    Wgts = wgts.detach().cpu().numpy()

    return Ypred, Wgts

def evaluate_val(Y: DataManager, 
                 Ypred: np.ndarray,
                 init_months: list=[1, 4, 7, 10],
                 lead: int=6,):
    
    nmembs = Ypred.shape[2]

    RPS = np.full((4, 6), np.nan)

    for n, i in enumerate(init_months):
        idcs = np.where((Y['val']['time.month'].values == i))[0]
        Yval_i = Y['val'][idcs]
        Yval_i = xr.concat(
            [Yval_i.sel(time=j).drop('time').squeeze().assign_coords({'time_seq': pd.date_range(j, periods=lead, freq='MS')}).rename(time_seq='time') 
             for j in Yval_i.time.values], dim='time'
        )
        Yval_i = xr.where(Yval_i==-999., np.nan, Yval_i)

        Ypred_i = Ypred[idcs].reshape(-1, Ypred.shape[-3], Ypred.shape[-2], Ypred.shape[-1])
        Yq33 = Y.q33.sel(time=Yval_i.time.values, model='ERA5').values
        Yq66 = Y.q66.sel(time=Yval_i.time.values, model='ERA5').values
        Ymn = Y.mn.sel(time=Yval_i.time.values, model='ERA5').values
        Ystd = Y.std.sel(time=Yval_i.time.values, model='ERA5').values
        
        Yval_i_categ, _, _ = scalar2categ(Yval_i.values, 3, 'one-hot', Yq33, Yq66)
        Ypred_i_probs, _, _ = scalar2categ(Ypred_i, 3, 'one-hot', Yq33, Yq66, count=True)

        for l in range(lead):
            RPS[n, l] = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_i_probs[l::lead].transpose(1, 0, 2, 3), ax=np.s_[0, 1, 2])

    return np.nanmean(RPS)

def evaluate_test(Y: DataManager, 
                  Ypred: np.ndarray,
                  baseline_models: dict,
                  nmodels: int,
                  cmip6_ensmn: bool,
                  init_months: list=[1, 4, 7, 10],
                  lead: int=6,
                  seed_n: int=0,
                  varsel_wgts: np.ndarray=None,
                  target_region: str='',
                  var_names: List[str]=None,
                  use_era5: bool=False,
                  plot_ypred: bool=False):

    # North = (-5, 10), (-70, -50)
    # Northeast = (-20, 0), (-50, -45)
    # Southeast = (-35, -25), (-60, -50)
    if target_region == 'north':
        lat = (9.5, -5.5)
        lon = (-70.5, -49.5)
    elif target_region == 'northeast':
        lat = (-0.5, -20.5)
        lon = (-50.5, -44.5)
    elif target_region == 'southeast':
        lat = (-25.5, -34.5)
        lon = (-60.5, -49.5)
    else:
        lat = (12.5, -56.5)
        lon = (-82.5, -33.5)
    
    lat_idx = (np.where(Y['test'].lat.values == lat[0])[0][0], np.where(Y['test'].lat.values == lat[1])[0][0])
    lon_idx = (np.where(Y['test'].lon.values == lon[0])[0][0], np.where(Y['test'].lon.values == lon[1])[0][0])
    lats = Y['test'].lat.values[lat_idx[0]:lat_idx[1]+1]
    lons = Y['test'].lon.values[lon_idx[0]:lon_idx[1]+1]

    nyrs = Y['test'].shape[0]//12
    nvalid_points = np.where(Y['test'].sel(lat=lats, lon=lons).values[0, 0].reshape(-1)!=-999.)[0].shape[0]
    nmembs = Ypred.shape[2]
    x, y = np.meshgrid(lons, lats)
    models_names = ['TelNet', 'CCSM4', 'CanCM4i', 'GEM-NEMO', 'SEAS5']
    
    RMSE = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    Bias = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    RPS = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    CRPS = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    # Rank histogram
    ranks = np.full((len(baseline_models[11])+1, 4, 6, nyrs*nvalid_points), np.nan)
    ranks_ext = np.full((len(baseline_models[11])+1, 4, 6, nyrs*nvalid_points), np.nan)
    # Reliability and sharpness diagrams
    ncategs = 3
    # bins = np.linspace(0., 1., 11)
    bins = np.linspace(0., 1., 6)
    obs_freq = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    prob_avg = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    pred_marginal = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    rel = np.full((len(baseline_models[11])+1, 4, 6, ncategs), np.nan)
    res = np.full((len(baseline_models[11])+1, 4, 6, ncategs), np.nan)
    
    for n, i in enumerate(init_months):
        baseline_models_i = baseline_models[i+1]
        idcs = np.where((Y['test']['time.month'].values == i))[0]
        Yval_i = Y['test'].sel(lat=lats, lon=lons)[idcs]
        time_axis = np.concatenate([pd.date_range(j, periods=lead, freq='MS') for j in Yval_i.time.values])
        Yval_i = Yval_i.stack(time_stacked=('time', 'time_seq'), create_index=False).drop(('time', 'time_seq')).squeeze().rename(time_stacked='time').assign_coords({'time': time_axis}).transpose('time', 'lat', 'lon')
        Yval_i = xr.where(Yval_i==-999., np.nan, Yval_i)
        years = Yval_i[0::lead]['time.year'].values

        vsel_wgts_i = varsel_wgts[idcs].reshape(-1, varsel_wgts.shape[-1])

        Ypred_i = Ypred[idcs, :, :, lat_idx[0]:lat_idx[1]+1, lon_idx[0]:lon_idx[1]+1].reshape(-1, nmembs, len(lats), len(lons))
        Yq33 = Y.q33.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Yq66 = Y.q66.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Ymn = Y.mn.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Ystd = Y.std.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        
        Yval_i_categ, _, _ = scalar2categ(Yval_i.values, ncategs, 'one-hot', Yq33, Yq66)
        Ypred_i_probs, _, _ = scalar2categ(Ypred_i, ncategs, 'one-hot', Yq33, Yq66, count=True)
        Yval_i_total = compute_anomalies(Yval_i.values, Ymn, Ystd, reverse=True)
        Ypred_i_total = compute_anomalies(Ypred_i, np.tile(Ymn[:, None], (1, nmembs, 1, 1)), np.tile(Ystd[:, None], (1, nmembs, 1, 1)), reverse=True)
        for l in range(lead):
            rmse_i_l = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_i.mean(1)[l::lead])  # H, W
            RMSE[0, n, l] = rmse_i_l
            bias_i_l = EvalMetrics.Bias(Yval_i.values[l::lead], Ypred_i.mean(1)[l::lead])  # H, W
            Bias[0, n, l] = bias_i_l
            crps_i_l = EvalMetrics.CRPS(Yval_i.values[l::lead], Ypred_i[l::lead].transpose(1, 0, 2, 3))  # H, W
            CRPS[0, n, l] = crps_i_l
            rps_i_l = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_i_probs[l::lead].transpose(1, 0, 2, 3))  # H, W
            RPS[0, n, l] = rps_i_l
            ranks_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead])
            ranks[0, n, l] = ranks_i_l
            ranks_ext_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead], 1)
            ranks_ext[0, n, l] = ranks_ext_i_l
            obs_freq_i_l, prob_avg_i_l, pred_marginal_i_l, rel_i_l, res_i_l = EvalMetrics.calibration_refinement_functions(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           Ypred_i_probs[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           bins)
            obs_freq[0, n, l] = obs_freq_i_l
            prob_avg[0, n, l] = prob_avg_i_l
            pred_marginal[0, n, l] = pred_marginal_i_l
            rel[0, n, l] = rel_i_l
            res[0, n, l] = res_i_l

        for m, model in enumerate(baseline_models_i):
            model_time = [i for i in time_axis if i in model.time.values]
            Ypred_num_i = model.sel(time=model_time, lat=lats, lon=lons) #.values

            nmembs_num = Ypred_num_i.shape[1]
            Ymn = Y.mn.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
            Ystd = Y.std.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
            Ypred_num_anom_i = (Ypred_num_i.values - np.tile(Ymn[:, None], (1, nmembs_num, 1, 1)))/np.tile(Ystd[:, None], (1, nmembs_num, 1, 1))
            
            if nmembs_num > 1:
                Yq33 = Y.q33.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
                Yq66 = Y.q66.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
                Ypred_num_i_probs, _, _ = scalar2categ(Ypred_num_anom_i, 3, 'one-hot', Yq33, Yq66, count=True)
            for l in range(3, lead):
                rmse_i_l = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_num_anom_i.mean(1)[l-3::3])
                RMSE[m+1, n, l] = rmse_i_l
                bias_i_l = EvalMetrics.Bias(Yval_i.values[l::lead], Ypred_num_anom_i.mean(1)[l-3::3])
                Bias[m+1, n, l] = bias_i_l
                crps_i_l = EvalMetrics.CRPS(Yval_i.values[l::lead], Ypred_num_anom_i[l-3::3].transpose(1, 0, 2, 3))
                CRPS[m+1, n, l] = crps_i_l
                
                if nmembs_num > 1:
                    rps_i_l = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_num_i_probs[l-3::3].transpose(1, 0, 2, 3))
                    RPS[m+1, n, l] = rps_i_l
                    ranks_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_num_anom_i[l-3::3])
                    ranks[m+1, n, l] = ranks_i_l
                    ranks_ext_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_num_anom_i[l-3::3], 1)
                    ranks_ext[m+1, n, l] = ranks_ext_i_l
                    obs_freq_i_l, prob_avg_i_l, pred_marginal_i_l, rel_i_l, res_i_l = EvalMetrics.calibration_refinement_functions(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                                   Ypred_num_i_probs[l-3::3].transpose(1, 0, 2, 3), 
                                                                                                                                   bins)
                    obs_freq[m+1, n, l] = obs_freq_i_l
                    prob_avg[m+1, n, l] = prob_avg_i_l
                    pred_marginal[m+1, n, l] = pred_marginal_i_l
                    rel[m+1, n, l] = rel_i_l
                    res[m+1, n, l] = res_i_l
        if plot_ypred:
            if i == 10:
                title = 'Nov-DJF'
            elif i == 1:
                title = 'Feb-MAM'
            if i == 10 or i ==1:
                if cmip6_ensmn:
                    sulfix = 'ensmn'
                else:
                    if not use_era5:
                        sulfix = 'models'
                    else:
                        sulfix = 'era5'
                result_dir = f'{exp_results_dir}/test/{nmodels}_{sulfix}'
                make_dir(f'{result_dir}/forecasts_{seed_n}')
                for n, yr in enumerate(years):
                    plot_obs_ypred_maps(x, y, [yr], 
                                    Yval_i_total[3::lead][n:n+1], Ypred_i_total.mean(1)[3::lead][n:n+1], 
                                    Yval_i.values[3::lead][n:n+1], Ypred_i.mean(1)[3::lead][n:n+1], 
                                    Yval_i_categ[3::lead][n:n+1], Ypred_i_probs[3::lead][n:n+1],
                                    vsel_wgts_i[3::lead][n], var_names, '', 
                                    f'forecast_{yr}_{title}.png', f'{result_dir}/forecasts_{seed_n}', (13, 7))
        
    RMSESS = np.concatenate([((1-(np.nanmean(RMSE[0], axis=np.s_[2, 3])/np.nanmean(RMSE[i], axis=np.s_[2, 3])))*100)[None] for i in range(1, RMSE.shape[0])], 0)  # nmodels, ninits, nleads
    RPSS = np.concatenate([((1-(np.nanmean(RPS[0], axis=np.s_[2, 3])/np.nanmean(RPS[i], axis=np.s_[2, 3])))*100)[None] for i in range(1, RPS.shape[0])], 0)  # nmodels, ninits, nleads
    CRPSS = np.concatenate([((1-(np.nanmean(CRPS[0], axis=np.s_[2, 3])/np.nanmean(CRPS[i], axis=np.s_[2, 3])))*100)[None] for i in range(1, CRPS.shape[0])], 0)  # nmodels, ninits, nleads

    return RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, CRPSS

def main(arguments):

    seed_n, X, Y, model_config, model_predictors, seeds, baseline_models, init_months, cmip6_ensmn, use_era5 = arguments
    if seed_n % 10 == 0:
        plot_ypred = True
    else:
        plot_ypred = False
    
    if not use_era5:
        nmodels = Y['var'].model.size - 1  # Minus ERA5
    else:
        nmodels = 1
    if cmip6_ensmn:
        sulfix = 'ensmn'
    else:
        if not use_era5:
            sulfix = 'models'
        else:
            sulfix = 'era5'
    checkpoints_dir = f'{exp_data_dir}/checkpoints_model/{nmodels}_{sulfix}'
    metric_names = ['Yval_RPS', 'RMSE', 'Bias', 'RPS', 'CRPS', 'ranks', 'ranks_ext', 'obs_freq', 'prob_avg', 'pred_marginal', 'rel', 'res', 'RMSESS', 'RPSS', 'CRPSS']
    metrics_N = [None]*len(metric_names)
    metrics_SE = [None]*len(metric_names)
    metrics = [None]*len(metric_names)
    if os.path.exists(f'{checkpoints_dir}/varsel_{seed_n}.nc'):
        vs_ds = xr.open_dataset(f'{checkpoints_dir}/varsel_{seed_n}.nc')
    else:
        vs_ds = None
    for i, metric in enumerate(metric_names):
        metrics[i] = load_metric_array(seed_n, metric, checkpoints_dir)
        metrics_N[i] = load_metric_array(seed_n, metric+'_N', checkpoints_dir)
        metrics_SE[i] = load_metric_array(seed_n, metric+'_SE', checkpoints_dir)
    if all([metric is not None for metric in metrics]):
        print (f'All metrics already computed for seed {seed_n}, Yval_RPS={metrics[0]:.4f}')
        return metrics_N, metrics_SE, metrics, vs_ds['VSweights']

    seed_pos = np.argwhere(seeds == seed_n).flatten()[0]
    print (f'Running sample {seed_pos+1}/{len(seeds)} ...')
    set_seed(seed_n)
    
    print ('Sampling years ...')
    train_yrs, val_yrs, test_yrs = split_sample()
    if use_era5:
        train_yrs = train_yrs[train_yrs >= 1941]
    time_steps = model_config[-3]
    lead = model_config[-2]
    nmembs = model_config[-1]
    Xdm, Ydm = preprocess_data(X, Y, train_yrs, val_yrs, test_yrs, time_steps, lead, use_era5, cmip6_ensmn)
    telnet = training(Xdm, Ydm, model_config, nmodels, load_init_state=True)
    Ypred_val, _ = inference(Xdm, Ydm, telnet, 'val')
    Yval_RPS = evaluate_val(Ydm, Ypred_val, init_months, lead)
    Ypred_test, Wgts = inference(Xdm, Ydm, telnet, 'test')
    
    for i in init_months:
        dyn_totals = preprocess_num_models(baseline_models[i+1]['dyn'], test_yrs, i+1, Ydm['mn'].sel(model='ERA5'), Ydm['std'].sel(model='ERA5'))
        # dl_totals = preprocess_num_models(baseline_models[i+1]['dl'], test_yrs, i+1, Ydm['mn'].sel(model='ERA5'), Ydm['std'].sel(model='ERA5'))
        dyn_dl_totals = dyn_totals # + dl_totals
        baseline_models[i+1] = dyn_dl_totals
    
    RMSE_N, Bias_N, RPS_N, CRPS_N, ranks_N, ranks_ext_N, obs_freq_N, prob_avg_N, pred_marginal_N, rel_N, res_N, RMSESS_N, RPSS_N, CRPSS_N = evaluate_test(Ydm, Ypred_test, baseline_models, nmodels, cmip6_ensmn, init_months, lead, seed_n, Wgts, 'north', np.append(['ylag'], model_predictors), use_era5, False)
    metrics_N = [Yval_RPS, RMSE_N, Bias_N, RPS_N, CRPS_N, ranks_N, ranks_ext_N, obs_freq_N, prob_avg_N, pred_marginal_N, rel_N, res_N, RMSESS_N, RPSS_N, CRPSS_N]
    for i, metric in enumerate(metrics_N):
        save_metric_array(metric, seed_n, metric_names[i]+'_N', checkpoints_dir)

    RMSE_SE, Bias_SE, RPS_SE, CRPS_SE, ranks_SE, ranks_ext_SE, obs_freq_SE, prob_avg_SE, pred_marginal_SE, rel_SE, res_SE, RMSESS_SE, RPSS_SE, CRPSS_SE = evaluate_test(Ydm, Ypred_test, baseline_models, nmodels, cmip6_ensmn, init_months, lead, seed_n, Wgts, 'southeast', np.append(['ylag'], model_predictors), use_era5, False)
    metrics_SE = [Yval_RPS, RMSE_SE, Bias_SE, RPS_SE, CRPS_SE, ranks_SE, ranks_ext_SE, obs_freq_SE, prob_avg_SE, pred_marginal_SE, rel_SE, res_SE, RMSESS_SE, RPSS_SE, CRPSS_SE]
    for i, metric in enumerate(metrics_SE):
        save_metric_array(metric, seed_n, metric_names[i]+'_SE', checkpoints_dir)

    RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, CRPSS = evaluate_test(Ydm, Ypred_test, baseline_models, nmodels, cmip6_ensmn, init_months, lead, seed_n, Wgts, '', np.append(['ylag'], model_predictors), use_era5, plot_ypred)
    metrics = [Yval_RPS, RMSE, Bias, RPS, CRPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, CRPSS]
    for i, metric in enumerate(metrics):
        save_metric_array(metric, seed_n, metric_names[i], checkpoints_dir)
    vs_ds = save_varsel_wgts(Ydm, Wgts, model_predictors, checkpoints_dir, f'varsel_{seed_n}')

    del telnet
    torch.cuda.empty_cache()

    return metrics_N, metrics_SE, metrics, vs_ds['VSweights']

if __name__ == '__main__':

    main()
