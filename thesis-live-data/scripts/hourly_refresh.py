"""Refresh existing 24-hour models hourly; evaluate freshest first-hour predictions."""
import json
import sys
import time
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from forecasting.rolling import fill_context
from forecasting.metrics import compute_metrics
from forecasting.experiment import file_sha256
from models.toto import build_toto
from models.geographic_attention import inject_geography
from models.spatial_adapter import SpatialAdapter,relations,aggregate_features
from models.tpatchgnn import build_tpatchgnn,patch_history,predict_patch
from training.spatial import features_for_day

OUT=ROOT/'outputs/hourly_refresh_20261105'
OUT.mkdir(exist_ok=False)
GEO=ROOT/'outputs/geographic_attention_20261105'
SPAT=ROOT/'outputs/spatial_adapter_20261105'
cfg=OmegaConf.load(GEO/'config.yaml')
panel=Path(cfg.spatial_training.test_panel)
ref=dict(np.load(ROOT/'outputs/lagged_spatial_20261105/test_reference.npz'))
with np.load(panel) as p:
    values,times,ids=p['values'],p['times'],p['station_ids']
np.testing.assert_array_equal(ids,ref['station_ids'])
starts=ref['target_start'];firsts=np.searchsorted(times,starts)
assert np.all(times[firsts]==starts) and firsts.min()>=4032
assert np.all(np.diff(times)==300) and firsts[-1]+288<=len(times)
truth=ref['truth'].transpose(0,2,1)
np.testing.assert_allclose(truth,np.stack([values[i:i+288] for i in firsts]),equal_nan=True)
graph=dict(np.load(cfg.spatial_training.graph));np.testing.assert_array_equal(ids,graph['station_ids'])
torch.set_num_threads(4);torch.manual_seed(0)
plan=dict(protocol='24h output recomputed hourly; retain first hour, compare same target timestamps to daily forecast',
    context_steps=4032,output_steps=288,refresh_steps=12,scored_steps_per_issue=12,stations=len(ids),days=len(starts),
    variants=['frozen_4m','h3_local','geographic_attention','tpatchgnn'],seed=0,
    device='cpu',threads=4,machine=platform.machine(),torch_version=torch.__version__,
    panel_sha256=file_sha256(panel),source_sha256=file_sha256(Path(__file__)),
    notes=['No retraining or checkpoint selection','Adapters originally trained on midnight-issued forecasts',
           'Hourly predictions have 5–60 minute lead versus 5min–24h for daily policy',
           'Fixed daily MASE denominators for both policies','First hour scored, full 24h computed',
           't-PatchGNN forecasts points only; no WQL','Current geographic proxy and previously inspected test'])
(OUT/'plan.json').write_text(json.dumps(plan,indent=2))
(OUT/'source.py').write_text(Path(__file__).read_text())
latencies=[];rows=[]

def evaluate(name,daily,hourly,point=False):
    assert daily.shape==hourly.shape
    assert np.isfinite(hourly).all()
    for policy,q in [('daily',daily),('hourly',hourly)]:
        if point:
            e=abs(truth-q.clip(0));scale=ref['mase_scale'][:,None,:]
            score=dict(mae_macro=float(np.nanmean(np.nanmean(e,axis=(0,1)))),
                       mase_pooled=float(np.nanmean(np.divide(e,scale,out=np.full_like(e,np.nan),where=np.isfinite(scale)&(scale>0)))),labels=int(np.isfinite(truth).sum()))
        else:score=compute_metrics(truth,q,ref['mase_scale'])
        rows.append(dict(model=name,policy=policy,**score))
    np.savez_compressed(OUT/f'{name}.npz',daily=daily,hourly=hourly,truth=truth,station_ids=ids,target_start=starts)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(latencies).to_csv(OUT/'latencies.csv',index=False)
    print(pd.DataFrame(rows).tail(2)[['model','policy','mae_macro']].to_string(index=False),flush=True)

@torch.inference_mode()
def execute(name):
    load=time.perf_counter()
    if name=='tpatchgnn':
        model=build_tpatchgnn(cfg.comparison.tpatch,len(ids))
        cp=ROOT/'outputs/tpatchgnn_20261105/tpatchgnn_seed0/checkpoint.pt'
        model.load_state_dict(torch.load(cp,weights_only=True));model.eval()
        daily=np.load(cp.with_name('test_forecasts.npz'))['point'];hourly=np.empty_like(daily)
        checkpoint_hash=file_sha256(cp)
    else:
        predictor=build_toto(cfg.model,4032,288)
        checkpoint_hash=file_sha256(Path(predictor.checkpoint)/'model.safetensors')
        if name=='geographic_attention':
            modules=inject_geography(predictor.model,graph['coordinates'],hidden=cfg.comparison.hidden)
            cp=GEO/'geographic_seed0/checkpoint.pt'
            for m,state in zip(modules,torch.load(cp,weights_only=True)):m.bias.load_state_dict(state)
            daily=np.load(cp.with_name('test_forecasts.npz'))['quantiles'];hourly=np.empty_like(daily)
            checkpoint_hash=file_sha256(cp)
        else:
            daily=ref['quantiles'].transpose(0,1,3,2);hourly=np.empty_like(daily)
            adapter=SpatialAdapter(hidden=32).eval()
            cp=SPAT/'local_seed0/adapter.pt';adapter.load_state_dict(torch.load(cp,weights_only=True))
            matrices=relations(graph,'local')
            local_daily=np.load(cp.with_name('test_forecasts.npz'))['quantiles'].transpose(0,1,3,2)
            local_hourly=np.empty_like(local_daily)
    print(f'{name}: loaded in {time.perf_counter()-load:.2f}s; checkpoint {checkpoint_hash[:12]}',flush=True)
    # One unrecorded warm-up. Preprocessing timing is reported separately.
    h=values[firsts[0]-4032:firsts[0]]
    if name=='tpatchgnn':predict_patch(model,patch_history(h))
    else:predictor.predict(fill_context(h))
    for d,first in enumerate(firsts):
        for hour in range(24):
            stop=first+hour*12;history=values[stop-4032:stop]
            assert history.shape==(4032,len(ids))
            before=time.perf_counter()
            x=patch_history(history) if name=='tpatchgnn' else fill_context(history)
            prep=time.perf_counter()-before
            before=time.perf_counter()
            q=predict_patch(model,x).numpy() if name=='tpatchgnn' else predictor.predict(x)
            elapsed=time.perf_counter()-before
            if hour==0:
                np.testing.assert_allclose(q,daily[d],rtol=1e-4,atol=.002)
            if name=='tpatchgnn':hourly[d,hour*12:(hour+1)*12]=q[:12]
            else:hourly[d,:,hour*12:(hour+1)*12]=q[:,:12]
            latencies.append(dict(model=name,day=d,hour=hour,preprocessing_seconds=prep,model_seconds=elapsed,total_seconds=prep+elapsed))
            if name=='frozen_4m':
                before=time.perf_counter()
                features,scale=features_for_day(history,q,288)
                # The old adapter's clock feature is absolute local time, not lead time.
                angle=2*np.pi*(np.arange(288)+hour*12)/288
                features[:,:,8]=np.sin(angle)[None];features[:,:,9]=np.cos(angle)[None]
                x=aggregate_features(features[None],matrices)
                aq=adapter(x,torch.as_tensor(q.transpose(0,2,1)[None]),torch.as_tensor(scale[None]))[0].numpy().transpose(0,2,1)
                extra=time.perf_counter()-before
                if hour==0:np.testing.assert_allclose(aq,local_daily[d],rtol=1e-4,atol=.002)
                local_hourly[d,:,hour*12:(hour+1)*12]=aq[:,:12]
                latencies.append(dict(model='h3_local',day=d,hour=hour,preprocessing_seconds=prep,model_seconds=elapsed+extra,total_seconds=prep+elapsed+extra,correction_seconds=extra))
        print(f'{name}: {d+1}/{len(firsts)} days refreshed hourly',flush=True)
    evaluate(name,daily,hourly,name=='tpatchgnn')
    if name=='frozen_4m':evaluate('h3_local',local_daily,local_hourly)

for name in ['frozen_4m','geographic_attention','tpatchgnn']:execute(name)
(OUT/'completed.json').write_text(json.dumps(dict(status='complete',hourly_issues=len(starts)*24,models=4)))
