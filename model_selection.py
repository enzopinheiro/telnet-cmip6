import os
import torch
import h5py
import xarray as xr
import numpy as np
import pandas as pd
import torch.nn as nn
from random import sample, choices
from typing import Dict, List
from copy import deepcopy
from torch.utils.data import DataLoader
from models.model import TelNet, Trainer
from modules.submodules import PMI
from utils import DataManager, CreateDataset, EvalMetrics
from utils import DEVICE, exp_data_dir, exp_results_dir
from utils import month2onehot, make_dir, compute_anomalies, scalar2categ, set_seed, printProgressBar, get_cmip6_names


def save_torch_model(model, config, n, model_dir, init_weights=False):

    if init_weights:
        torch.save(model.state_dict(), f'{model_dir}/telnet{n:04d}.init.pt')
    else:
        torch.save(model.state_dict(), f'{model_dir}/telnet{n:04d}.pt')
    with open(f'{model_dir}/telnet{n:04d}.conf', 'w') as t:
        t.write(config)

    del model

def load_torch_model(config, H, W, n):
     
    nunits, drop, weight_scale, epochs, lr, clip, batch_size, nfeats, time_steps, lead, nmembs = config

    telnet = TelNet(nmembs, H, W, nfeats, nunits, time_steps, lead, drop, weight_scale)
    telnet.load_state_dict(torch.load(f'{exp_data_dir}/pretrained/telnet{n:04d}.pt'))
    
    return telnet.to(DEVICE)

def identify_checkpoint(arr, seed_n, result_dir):
 
    n = 0
    checkpoint_file = [i for i in os.listdir(result_dir) if i.startswith(f'checkpoint_{seed_n}_')]
    if len(checkpoint_file) != 0:
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        checkpoint_file = checkpoint_file[-1]
        n = int(checkpoint_file.split('_')[-1].split('.')[0])
        with h5py.File(f'{result_dir}/checkpoint_{seed_n}_{n}.h5', 'r') as hf:
            data = hf['dataset'][:]
            arr[:] = data
        n+=1
   
    return arr, n
 
def update_checkpoint(arr, n, seed_n, result_dir):
 
    with h5py.File(f'{result_dir}/checkpoint_{seed_n}_{n}.h5', 'w') as hf:
        hf.create_dataset('dataset', data=arr)
   
    if os.path.exists(f'{result_dir}/checkpoint_{seed_n}_{n-1}.h5'):
        os.remove(os.path.join(result_dir, f'checkpoint_{seed_n}_{n-1}.h5'))

def preprocess_data(
        Xdm: Dict[str, DataManager], 
        Ydm: DataManager, 
        models_lists: Dict[str, List],
        cmip6_ensmn: bool=False,
    ):
    stat_yrs = np.arange(1952, 1981)
    sel_models = np.unique(np.append(models_lists['train'], models_lists['val']))
    Xdm['auto']['var'] = Xdm['auto']['var'].sel(model=sel_models)
    Xdm['auto'].monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_auto = Xdm['auto']['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['auto']['var'] = xr.concat([cmip6_ensmn_auto, Xdm['auto']['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Xdm['auto'].compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Xdm['auto'].to_anomalies('var', stdized=True)
    Xdm['auto'].apply_detrend()
        
    Xdm['cov']['var'] = Xdm['cov']['var'].sel(model=sel_models)
    if cmip6_ensmn:
        cmip6_ensmn_cov = Xdm['cov']['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['cov']['var'] = xr.concat([cmip6_ensmn_cov, Xdm['cov']['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'index_name')
    Xdm['cov'].apply_detrend()
    
    Ydm['var'] = Ydm['var'].sel(model=sel_models)
    Ydm.monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_Y = Ydm['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Ydm['var'] = xr.concat([cmip6_ensmn_Y, Ydm['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Ydm.compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Ydm.to_anomalies('var', stdized=True)
    Ydm.apply_detrend()
    Ydm.compute_statistics(stat_yrs, ['terciles'], 'var')

    return Xdm, Ydm, models_lists

def variable_selection(Xdm: Dict[str, DataManager],
                       Ydm: DataManager,
                       train_yrs: np.ndarray,
                       val_yrs: np.ndarray,
                       models_lists: Dict[str, List]):

    # Feature selection
    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                                Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [i.to_datetime64() for i in time_range if i.year in train_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    Y_train_samples = [(i+pd.DateOffset(months=4)).to_datetime64() for i in time_range if i.year in train_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]

    X_val_samples = [i.to_datetime64() for i in time_range if i.year in val_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    Y_val_samples = [(i+pd.DateOffset(months=4)).to_datetime64() for i in time_range if i.year in val_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    
    if 'ENSMN' in Ydm['var'].model.values:
        Xsel = Xdm['cov']['var'].sel(time=X_train_samples, model=['ENSMN']).mean('model').values
        Ysel = Ydm['var'].sel(time=Y_train_samples, model=['ENSMN']).mean(('model', 'lat', 'lon')).values
    else:
        Xsel = Xdm['cov']['var'].sel(time=X_train_samples, model=models_lists['train']).mean('model').values
        Ysel = Ydm['var'].sel(time=Y_train_samples, model=models_lists['train']).mean(('model', 'lat', 'lon')).values
    
    Xval = Xdm['cov']['var'].sel(time=X_val_samples, model=models_lists['val']).values
    Yval = Ydm['var'].sel(time=Y_val_samples, model=models_lists['val']).mean(('lat', 'lon')).values
    
    pmi_selection = PMI()
    pmi_selection.fit(Xsel, Ysel, Xdm['cov']['var']['index_name'].values, Xval, Yval)
    feat_order = list(pmi_selection.scores.keys())
    Xdm['cov']['var'] = Xdm['cov']['var'].sel(index_name=feat_order)

    return feat_order

def split_dataset(
        Xdm: DataManager, 
        Ydm: DataManager, 
        train_yrs: np.ndarray, 
        val_yrs: np.ndarray, 
        nfeats: int,
        time_steps: int, 
        lead: int,
        models_lists: Dict[str, List],
    ):

    Xdm['cov']['var'] = Xdm['cov']['var'].isel(index_name=slice(0, nfeats))

    Xdm['auto'].add_seq_dim('var', time_steps)
    Xdm['auto'].replace_nan('var', -999.)

    Xdm['cov'].add_seq_dim('var', time_steps)
    Xdm['cov'].replace_nan('var', -999.)

    Ydm.add_seq_dim('var', lead, 'lead')
    Ydm.replace_nan('var', -999.)

    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                               Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [i.to_datetime64() for i in time_range if i.year in train_yrs]
    Y_train_samples = [(i+pd.DateOffset(months=1)).to_datetime64() for i in time_range if i.year in train_yrs]
    X_val_samples = [i.to_datetime64() for i in time_range if i.year in val_yrs]
    Y_val_samples = [(i+pd.DateOffset(months=1)).to_datetime64() for i in time_range if i.year in val_yrs]
    
    # Making sure no season is in both train and val
    X_train_samples = [i for i in X_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), X_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), X_val_samples).any()]
    Y_train_samples = [i for i in Y_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), Y_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), Y_val_samples).any()]

    Xdm['auto'].create_subsamples(['train', 'val'], [X_train_samples, X_val_samples], 'var')
    Xdm['cov'].create_subsamples(['train', 'val'], [X_train_samples, X_val_samples], 'var')
    Ydm.create_subsamples(['train', 'val'], [Y_train_samples, Y_val_samples], 'var')
    if 'ENSMN' in Ydm['var'].model.values:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=['ENSMN'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=['ENSMN'])
        Ydm['train'] = Ydm['train'].sel(model=['ENSMN'])
    else:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=models_lists['train'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=models_lists['train'])
        Ydm['train'] = Ydm['train'].sel(model=models_lists['train'])
    Xdm['auto']['val'] = Xdm['auto']['val'].sel(model=models_lists['val'])
    Xdm['cov']['val'] = Xdm['cov']['val'].sel(model=models_lists['val'])
    Ydm['val'] = Ydm['val'].sel(model=models_lists['val'])

    Xdm = {'auto': Xdm['auto'], 'cov': Xdm['cov']}

    return Xdm, Ydm

def split_sample():

    train_samples = np.arange(1851, 1982)  # Fixed
    val_samples = np.arange(1982, 2003)
    test_samples = np.arange(2003, 2023)
        
    return train_samples, val_samples, test_samples

def training(X: Dict[str, DataManager], 
             Y: DataManager, 
             model_config:list):
    
    nunits, drop, weight_scale, epochs, lr, clip, batch_size, nfeats, time_steps, lead, nmembs = model_config
    H = X['auto']['train'].shape[-2]
    W = X['auto']['train'].shape[-1]
    I = nfeats
    D = nunits
    T = time_steps
    L = lead
    
    lats2d = Y.lat[:, None].repeat(W, 1)
    lat_wgts = np.cos(np.deg2rad(lats2d))
    lat_wgts = lat_wgts / lat_wgts.mean()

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
        telnet = nn.DataParallel(telnet, device_ids=[i for i in range(torch.cuda.device_count())], dim=0)
    else:
        telnet = TelNet(nmembs, H, W, I, D, T, L, drop, weight_scale)

    telnet.to(DEVICE)
    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, clip, lr, val_dataloader)

    return telnet

def inference(X: Dict[str, DataManager], 
              Y: DataManager,
              telnet: nn.ModuleList):
    
    Xstatic_val = month2onehot(Y['val']['time.month'].values)
    Xval = [
        torch.as_tensor(X['auto']['val'].values.astype(np.float32), device=DEVICE), 
        torch.as_tensor(X['cov']['val'].values.astype(np.float32), device=DEVICE),
        torch.as_tensor(Xstatic_val.astype(np.float32), device=DEVICE)
    ]
    xmask = torch.where(Xval[0] == -999., 0., 1.).to(DEVICE)
    telnet.eval()
    with torch.no_grad():
        ypred, wgts = telnet(Xval, xmask)  # B, L, N, H, W
    Ypred = ypred.detach().cpu().numpy()
    Wgts = wgts.detach().cpu().numpy()

    return Ypred, Wgts

def evaluate(Y: DataManager, 
             Ypred: np.ndarray):
    
    init_months = [1, 4, 7, 10]  # time step 3 is the second non-overlapping season [DJF, MAM, JJA, SON]
    lead = 6
    nmembs = Ypred.shape[2]

    RMSE = np.full((4, 6), np.nan)
    RPS = np.full((4, 6), np.nan)
    SSR = np.full((4, 6), np.nan)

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
            RMSE[n, l] = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_i.mean(1)[l::lead], ax=np.s_[0, 1, 2])
            RPS[n, l] = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_i_probs[l::lead].transpose(1, 0, 2, 3), ax=np.s_[0, 1, 2])
            SSR[n, l] = EvalMetrics.spread_skill_ratio(Yval_i.values[l::lead], Ypred_i[l::lead], ax=np.s_[0, 1, 2])

    return RMSE, RPS, SSR

def split_validation(
        X: Dict[str, DataManager], 
        Y: DataManager, 
        train_samples, 
        val_samples,
        model_config: list,
        models_lists: Dict[str, List],
        cmip6_ensmn: bool
    ):
    
    nfeats = model_config[-4]
    time_steps = model_config[-3]
    lead = model_config[-2]
    
    Xdm, Ydm = split_dataset(X, Y, train_samples, val_samples, nfeats, time_steps, lead, models_lists)

    telnet = training(Xdm, Ydm, model_config)
    Ypred, Wgts = inference(Xdm, Ydm, telnet)
    RMSE, RPS, SSR = evaluate(Ydm, Ypred)

    del telnet
    torch.cuda.empty_cache()

    return RMSE, RPS, SSR

def main(arguments):

    """
    seed_n: int, 
    X: Dict[str, DataManager], 
    Y: DataManager, 
    search_arr: np.ndarray,
    seeds: np.ndarray, 
    nmodels: int
    """

    seed_n, X, Y, search_arr, seeds, nmodels, cmip6_ensmn, use_era5 = arguments
    
    seed_pos = np.argwhere(seeds == seed_n).flatten()[0]
    set_seed(seed_n)

    print ('Sampling years ...')
    train_yrs, val_yrs, test_yrs = split_sample()
    if use_era5:
        train_yrs = train_yrs[train_yrs >= 1941]
        models_list = {'train': ['ERA5'], 'val': 'ERA5'}
    else:
        models_list = {'train': sample(get_cmip6_names(), nmodels), 'val': 'ERA5'}

    print (f'Preprocessing data n={seed_pos} ...')
    X, Y, models_list = preprocess_data(X, Y, models_list, cmip6_ensmn)
    print (f'Ranking variables n={seed_pos} ...')
    feat_order = variable_selection(deepcopy(X), deepcopy(Y), train_yrs, val_yrs, models_list)
    if cmip6_ensmn:
        sulfix = 'ensmn'
    else:
        if not use_era5:
            sulfix = 'models'
        else:
            nmodels = 1
            sulfix = 'era5'
    checkpoints_dir = f'{exp_data_dir}/checkpoints_sel/{nmodels}_{sulfix}'
    ERRORS = np.zeros((3, len(search_arr), 4, 6))  # 4 init_months, 6 lead times
    ERRORS, n = identify_checkpoint(ERRORS, seed_n, checkpoints_dir)
    for config in search_arr[n:]:
        rmse, rps, ssr = split_validation(deepcopy(X), deepcopy(Y), train_yrs, val_yrs, config, models_list, cmip6_ensmn)
        ERRORS[0, n] = rmse
        ERRORS[1, n] = rps
        ERRORS[2, n] = ssr
        update_checkpoint(ERRORS, n, seed_n, checkpoints_dir)
        printProgressBar(n+1, len(search_arr), f' - n:{seed_pos}', prefix='Progress:', suffix='Complete', length=50)
        n += 1
    
    top5_idx = []
    RPS_mn = np.mean(ERRORS[1, :, :, 3:], np.s_[1, 2])
    for rps in np.sort(RPS_mn)[0:5]:
        top5_idx.append(np.argwhere(RPS_mn==rps)[0][0])
    top_idx = top5_idx[0]
    top_RPS = RPS_mn[top_idx]

    return top_idx, top_RPS, feat_order, models_list['train']


if __name__ == '__main__':

    main()
