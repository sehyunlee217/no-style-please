"""Matched lag-aware adapters; validation selects checkpoints before test loading."""
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from forecasting.experiment import file_sha256
from models.spatial_adapter import SpatialAdapter
from models.lagged_spatial import lag_bank, design, local_matrix
from training.spatial import train_one, predict, tensors, metrics, write_json


def load_split(cfg, split, plan):
    cache_path = Path(cfg.cache_root)/f'{split}_cache.npz'
    cache = dict(np.load(cache_path))
    panel = Path(cfg.test_panel if split == 'test' else cfg.training_panel)
    expected = plan['test_panel_sha256' if split == 'test' else 'train_panel_sha256']
    if file_sha256(panel) != expected:
        raise ValueError('Panel differs from frozen forecast cache provenance')
    with np.load(panel) as p:
        values, times = p['values'], p['times']
        np.testing.assert_array_equal(p['station_ids'], cache['station_ids'])
        assert np.all(np.diff(times)==300)
        origins = np.searchsorted(times, cache['target_start'])-1
        np.testing.assert_array_equal(times[origins+1], cache['target_start'])
        truth = np.stack([values[o+1:o+289].T for o in origins])
        np.testing.assert_allclose(truth, cache['truth'], equal_nan=True)
        banks = np.stack([lag_bank(values,o,cache['scale'][i,:,0]) for i,o in enumerate(origins)])
    if not np.isfinite(banks).all():
        raise ValueError('Nonfinite adapter inputs')
    return cache, banks


def run(config, output):
    cfg = config.spatial_training
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    if (output/'plan.json').exists():
        raise FileExistsError('Use a new output directory')
    old = json.loads((Path(cfg.cache_root)/'plan.json').read_text())
    graph = dict(np.load(cfg.graph))
    if not cfg.allow_current_location_proxy:
        raise ValueError('Current-coordinate proxy must be explicitly acknowledged')
    train, tb = load_split(cfg,'train',old)
    val, vb = load_split(cfg,'validation',old)
    np.testing.assert_array_equal(graph['station_ids'], train['station_ids'])
    assert train['target_start'].max()+86400 <= val['target_start'].min()
    OmegaConf.save(config,output/'config.yaml',resolve=True)
    root = Path(__file__).parents[1]
    sources=['models/lagged_spatial.py','models/spatial_adapter.py','training/lagged_spatial.py',
             'training/spatial.py','scripts/train_lagged_spatial.py','configs/lagged_spatial.yaml']
    for name in sources:
        dest=output/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,dest)
    write_json(output/'plan.json',dict(protocol=OmegaConf.to_container(cfg,resolve=True),
        base_provenance=old, graph_sha256=file_sha256(Path(cfg.graph)),
        source_sha256={s:file_sha256(root/s) for s in sources},
        cache_sha256={s:file_sha256(Path(cfg.cache_root)/f'{s}_cache.npz') for s in ['train','validation','test']},
        feature_description='10 frozen forecast/calendar features + 15 own past lag features + 15 message features',
        lags_minutes=[0,5,15,30,60], parameters=1857,
        limitations=['Previously inspected test period','Retrospective cohort','Current geography proxy',
                     'Daily midnight issue, not intraday rolling forecasts','Mean aggregation, not directed travel-time inference']))
    selections=[]
    for variant in cfg.variants:
        tx,vx = design(train,tb,graph,variant),design(val,vb,graph,variant)
        for seed in cfg.seeds:
            selections.append(train_one(cfg,variant,seed,tx,vx,train,val,output/f'{variant}_seed{seed}'))
    write_json(output/'locked_selections.json',selections)
    test,bank = load_split(cfg,'test',old)
    np.testing.assert_array_equal(graph['station_ids'],test['station_ids'])
    assert val['target_start'].max()+86400 <= test['target_start'].min()
    np.savez_compressed(output/'test_reference.npz',**{k:test[k] for k in ['truth','quantiles','mase_scale','station_ids','target_start']})
    rows=[dict(variant='frozen_4m',seed=-1,**metrics(test,test['quantiles']))]
    first=dict(test);first['truth']=test['truth'][...,:12]
    early=[dict(variant='frozen_4m',seed=-1,**metrics(first,test['quantiles'][...,:12]))]
    for variant in cfg.variants:
        x=design(test,bank,graph,variant)
        for seed in cfg.seeds:
            directory=output/f'{variant}_seed{seed}'
            model=SpatialAdapter(hidden=cfg.hidden)
            model.load_state_dict(torch.load(directory/'adapter.pt',weights_only=True))
            start=time.perf_counter();q=predict(model,x,tensors(test)).numpy();seconds=(time.perf_counter()-start)/len(x)
            assert np.isfinite(q).all() and (np.diff(q,axis=1)>=-1e-6).all()
            selection=json.loads((directory/'selection.json').read_text())
            rows.append(dict(**selection,adapter_seconds_per_day=seconds,**metrics(test,q)))
            early.append(dict(variant=variant,seed=seed,**metrics(first,q[...,:12])))
            np.savez_compressed(directory/'test_forecasts.npz',quantiles=q,target_start=test['target_start'],station_ids=test['station_ids'])
    pd.DataFrame(rows).to_csv(output/'results.csv',index=False)
    pd.DataFrame(early).to_csv(output/'first_hour.csv',index=False)
    for shuffled in [False,True]:
        np.save(output/f'{"shuffled" if shuffled else "local"}_relations.npy',local_matrix(graph,shuffled))
    write_json(output/'completed.json',dict(status='complete',runs=len(selections),train_days=len(tb),validation_days=len(vb),test_days=len(bank)))
    print(pd.DataFrame(rows)[['variant','seed','mae_macro','wql_pooled']].to_string(index=False),flush=True)
