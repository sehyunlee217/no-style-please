"""Chronological geographic-attention and official t-PatchGNN experiments."""
import copy
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.training_windows import window_origins, make_batch
from forecasting.experiment import file_sha256
from forecasting.metrics import compute_metrics, seasonal_scale
from models.checkpoint import resolve_checkpoint
from models.geographic_attention import inject_geography, cache_frozen_tail, forecast_cached_tail
from models.toto import build_toto
from models.toto_training import forecast_with_grad, observed_wql
from models.tpatchgnn import build_tpatchgnn, patch_history, predict_patch
from training.toto import native_forecast


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def load_windows(path, start, end, timezone, patch_steps, pack):
    with np.load(path) as p:
        values, times, ids = [p[k].copy() for k in ('values','times','station_ids')]
    if not np.all(np.diff(times) == 300):
        raise ValueError('This experiment requires the five-minute panel')
    origins = window_origins(times,start,end,timezone,4032,288,288)
    records=[]
    for o in origins:
        x,y=make_batch(values,[o],4032,288)
        history=values[o-4031:o+1]
        records.append(dict(x=torch.as_tensor(x),y=torch.as_tensor(y),
            scale=seasonal_scale(history,288)[0],
            packed=patch_history(history,patch_steps) if pack else None))
    return records, ids, times[origins+1]


def forecast(model, record, is_patch, train=False):
    if is_patch:
        return predict_patch(model,record['packed'])
    if 'tail' in record:
        return forecast_cached_tail(model,record['tail'])[:,0].permute(0,2,1)
    if train:
        return forecast_with_grad(model,record['x'],288)[:,0].permute(0,2,1)
    return native_forecast(model,record['x'],288)[:,0].permute(0,2,1)


@torch.no_grad()
def evaluate(model, records, is_patch):
    model.eval()
    predictions=[]; seconds=[]
    for record in records:
        before=time.perf_counter()
        predictions.append(forecast(model,record,is_patch).numpy())
        seconds.append(time.perf_counter()-before)
    q=np.stack(predictions)
    truth=np.stack([r['y'][0].numpy().T for r in records])
    scales=np.stack([r['scale'] for r in records])
    if not np.isfinite(q).all():
        raise FloatingPointError('Nonfinite predictions')
    if is_patch:
        absolute=np.abs(truth-q.clip(0))
        valid=np.isfinite(scales)&(scales>0)
        scaled=np.divide(absolute,scales[:,None],out=np.full_like(absolute,np.nan),where=valid[:,None])
        metrics=dict(mae_macro=float(np.nanmean(np.nanmean(absolute,axis=(0,1)))),
            mase_pooled=float(np.nanmean(scaled)), rmse=float(np.sqrt(np.nanmean((truth-q.clip(0))**2))),
            labels=int(np.isfinite(truth).sum()))
    else:
        metrics=compute_metrics(truth,q,scales)
    metrics['median_inference_seconds']=float(np.median(seconds))
    return metrics,q


def model_state(model, modules, is_patch):
    return copy.deepcopy(model.state_dict() if is_patch else [m.bias.state_dict() for m in modules])


def restore(model, modules, state, is_patch):
    if is_patch:
        model.load_state_dict(state)
    else:
        for m,s in zip(modules,state): m.bias.load_state_dict(s)


def run(config, output):
    cfg,s=config.comparison,config.spatial_training
    torch.set_num_threads(config.threads)
    if (output/'plan.json').exists():
        raise FileExistsError('Use a new output directory')
    if config.model.device != 'cpu':
        raise ValueError('This runner currently uses CPU tensors')
    dates=[pd.Timestamp(s[k],tz=s.timezone) for k in
        ('train_start','train_end','validation_start','validation_end','test_start','test_end')]
    if not dates[0]<dates[1]<=dates[2]<dates[3]<=dates[4]<dates[5]:
        raise ValueError('Train/validation/test intervals must be ordered and disjoint')
    variants=list(cfg.variants)
    if not set(variants)<= {'geographic','shuffled','tpatchgnn'}:
        raise ValueError('Unknown comparison variant')
    pack='tpatchgnn' in variants
    graph=dict(np.load(s.graph))
    graph_manifest=json.loads(Path(s.graph).with_name('manifest.json').read_text())
    if any(v!='tpatchgnn' for v in variants) and not graph_manifest['historical_locations_verified'] and not s.allow_current_location_proxy:
        raise ValueError('Exploratory current-location proxy requires explicit override')
    train,ids,_=load_windows(s.training_panel,s.train_start,s.train_end,s.timezone,cfg.tpatch.patch_steps,pack)
    val,val_ids,_=load_windows(s.training_panel,s.validation_start,s.validation_end,s.timezone,cfg.tpatch.patch_steps,pack)
    np.testing.assert_array_equal(ids,val_ids);np.testing.assert_array_equal(ids,graph['station_ids'])
    upstream=None
    if pack:
        upstream=subprocess.check_output(['git','-C',str(cfg.tpatch.repository),'rev-parse','HEAD'],text=True).strip()
        if upstream!=cfg.tpatch.revision:
            raise ValueError('Unexpected t-PatchGNN revision')
    OmegaConf.save(config,output/'config.yaml',resolve=True)
    save_json(output/'plan.json',dict(protocol=OmegaConf.to_container(cfg,resolve=True),
        data=OmegaConf.to_container(s,resolve=True),graph_manifest=graph_manifest,
        panel_sha256={k:file_sha256(Path(s[k])) for k in ('training_panel','test_panel')},
        station_ids=ids.tolist(),train_days=len(train),validation_days=len(val),
        base_model=OmegaConf.to_container(config.model,resolve=True),
        base_checkpoint_sha256=file_sha256(Path(resolve_checkpoint(config.model))/"model.safetensors"),
        tpatch_source_sha256=file_sha256(Path(cfg.tpatch.repository)/"tPatchGNN/model/tPatchGNN.py") if pack else None,
        training_losses={"geographic":"observed nine-quantile WQL", "shuffled":"observed nine-quantile WQL", "tpatchgnn":"observed per-window standardized MSE"},
        upstream_revision=upstream,selection_metrics={'geographic':'wql_pooled','shuffled':'wql_pooled','tpatchgnn':'mae_macro'},
        source_sha256={str(p.relative_to(Path(__file__).parents[1])):file_sha256(p) for p in
            [Path(__file__),*[Path(__file__).parents[1]/'models'/n for n in ('geographic_attention.py','tpatchgnn.py')]]}))
    if any(v!='tpatchgnn' for v in variants):
        base=build_toto(config.model,4032,288).model
        for group,records in [('train',train),('validation',val)]:
            for i,record in enumerate(records):
                record['tail']=cache_frozen_tail(base,record['x'])
                if (i+1)%10==0: print(f'Cached frozen prefix: {group} {i+1}/{len(records)}',flush=True)
        del base
    selections=[]
    for variant in variants:
        is_patch=variant=='tpatchgnn'
        for seed in cfg.seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            folder=output/f'{variant}_seed{seed}';folder.mkdir()
            modules=[];parity={}
            if is_patch:
                model=build_tpatchgnn(cfg.tpatch,len(ids))
            else:
                predictor=build_toto(config.model,4032,288);model=predictor.model
                with torch.no_grad(): original=native_forecast(model,train[0]['x'],288)
                modules=inject_geography(model,graph['coordinates'],variant=='shuffled',cfg.hidden)
                with torch.no_grad():
                    zero=native_forecast(model,train[0]['x'],288)
                    differentiable=forecast_with_grad(model,train[0]['x'],288)
                    cached=forecast_cached_tail(model,train[0]['tail'])
                # Adding head-specific masks changes float32 SDPA reduction kernels.
                # Allow at most 0.0002 bikes absolute error, plus 1e-5 relative error.
                torch.testing.assert_close(original,zero,rtol=1e-5,atol=2e-4)
                torch.testing.assert_close(zero,differentiable,rtol=1e-5,atol=2e-4)
                torch.testing.assert_close(zero,cached,rtol=1e-5,atol=2e-4)
                parity=dict(zero_bias_max_error=float((original-zero).abs().max()),
                            training_forward_max_error=float((zero-differentiable).abs().max()),
                            tail_cache_max_error=float((zero-cached).abs().max()))
            parameters=[p for p in model.parameters() if p.requires_grad]
            optimizer=torch.optim.AdamW(parameters,lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
            metric='mae_macro' if is_patch else 'wql_pooled'
            scores,_=evaluate(model,val,is_patch)
            best,best_step,best_state=scores[metric],0,model_state(model,modules,is_patch)
            history=[dict(step=0,validation=scores)]
            started=time.perf_counter()
            for step in range(1,cfg.steps+1):
                model.train(is_patch)  # Keep the frozen Toto backbone in evaluation mode.
                record=train[rng.integers(len(train))]
                optimizer.zero_grad(set_to_none=True)
                prediction=forecast(model,record,is_patch,train=True)
                if is_patch:
                    target=record['y'][0].T
                    valid=torch.isfinite(target)
                    scale=torch.as_tensor(record['packed'][-1])
                    loss=(((prediction-torch.nan_to_num(target))/scale)**2)[valid].mean()
                else:
                    loss=observed_wql(prediction.permute(0,2,1)[:,None],record['y'])
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                optimizer.step()
                if step%cfg.validate_every==0 or step==cfg.steps:
                    scores,_=evaluate(model,val,is_patch)
                    history.append(dict(step=step,loss=float(loss.detach()),validation=scores))
                    if scores[metric]<best:
                        best,best_step,best_state=scores[metric],step,model_state(model,modules,is_patch)
                    print(f'{variant} seed={seed} step={step} validation {metric}={scores[metric]:.6f}',flush=True)
            torch.save(best_state,folder/'checkpoint.pt')
            restore(model,modules,torch.load(folder/'checkpoint.pt',weights_only=True),is_patch)
            scores,_=evaluate(model,val,is_patch)
            np.testing.assert_allclose(scores[metric],best,rtol=1e-6)
            if not is_patch:
                with torch.no_grad():
                    a=native_forecast(model,train[0]['x'],288);b=forecast_with_grad(model,train[0]['x'],288)
                    c=forecast_cached_tail(model,train[0]['tail'])
                torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-4)
                torch.testing.assert_close(a,c,rtol=1e-5,atol=2e-4)
                parity['trained_forward_max_error']=float((a-b).abs().max())
                parity['trained_tail_cache_max_error']=float((a-c).abs().max())
            selection=dict(variant=variant,seed=int(seed),step=best_step,validation=scores,
                trainable_parameters=sum(p.numel() for p in parameters),
                total_parameters=sum(p.numel() for p in model.parameters()),
                training_seconds=time.perf_counter()-started,**parity)
            save_json(folder/'selection.json',selection);save_json(folder/'history.json',history)
            selections.append(selection)
            del model,optimizer,parameters,modules
    save_json(output/'locked_selections.json',selections)
    test,test_ids,target_start=load_windows(s.test_panel,s.test_start,s.test_end,s.timezone,cfg.tpatch.patch_steps,pack)
    np.testing.assert_array_equal(ids,test_ids)
    rows=[]
    for selection in selections:
        variant,seed=selection['variant'],selection['seed'];is_patch=variant=='tpatchgnn'
        folder=output/f'{variant}_seed{seed}'
        if is_patch: model=build_tpatchgnn(cfg.tpatch,len(ids));modules=[]
        else:
            model=build_toto(config.model,4032,288).model
            modules=inject_geography(model,graph['coordinates'],variant=='shuffled',cfg.hidden)
        restore(model,modules,torch.load(folder/'checkpoint.pt',weights_only=True),is_patch)
        scores,q=evaluate(model,test,is_patch)
        rows.append(dict(**{k:v for k,v in selection.items() if k!='validation'},**scores))
        np.savez_compressed(folder/'test_forecasts.npz',**({'point':q} if is_patch else {'quantiles':q}),
            station_ids=ids,target_start=target_start)
    pd.DataFrame(rows).to_csv(output/'results.csv',index=False)
    save_json(output/'completed.json',dict(status='complete',runs=len(rows)))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
