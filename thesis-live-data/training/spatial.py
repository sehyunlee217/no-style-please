"""Frozen Toto + matched spatial adapters, selected using validation WQL only."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.training_windows import window_origins
from forecasting.experiment import file_sha256
from forecasting.metrics import compute_metrics, seasonal_scale
from forecasting.rolling import fill_context
from models.spatial_adapter import SpatialAdapter, aggregate_features, relations
from models.toto import build_toto
from models.toto_training import observed_wql


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def features_for_day(history, quantiles, horizon):
    """Only observed history and frozen base forecasts enter adapter inputs."""
    filled = fill_context(history)
    scale = np.maximum(filled.mean(0), 1).astype(np.float32)
    days = filled.reshape(-1, horizon, len(scale))
    coverage = np.isfinite(history).reshape(days.shape).mean(0)
    angle = 2 * np.pi * np.arange(horizon) / horizon
    clock = np.broadcast_to(angle[:, None], (horizon, len(scale)))
    features = np.stack([quantiles[0] / scale, quantiles[4] / scale,
        quantiles[8] / scale, days[-1] / scale, days[-7] / scale,
        days.mean(0) / scale, days.std(0) / scale, coverage,
        np.sin(clock), np.cos(clock)], axis=-1)
    return features.transpose(1, 0, 2).astype(np.float32), scale[:, None]


def make_cache(panel, start, end, timezone, predictor, context, horizon, output, cached_run=None):
    with np.load(panel) as data:
        values, times, ids = [data[k].copy() for k in ('values', 'times', 'station_ids')]
    if not np.all(np.diff(times) == 300):
        raise ValueError('This pilot uses the existing five-minute grid')
    origins = window_origins(times, start, end, timezone, context, horizon, horizon)
    existing = None
    if cached_run is not None:
        run = json.loads((cached_run / 'run.json').read_text())
        if run['panel_sha256'] != file_sha256(panel) or run['checkpoint_sha256'] != file_sha256(Path(predictor.checkpoint) / 'model.safetensors'):
            raise ValueError('Cached frozen forecasts do not match panel/checkpoint')
        with np.load(cached_run / 'forecasts.npz') as data:
            np.testing.assert_array_equal(origins, data['origins'])
            existing = data['quantiles'].copy()
    collected = {k: [] for k in ('features', 'scale', 'quantiles', 'truth', 'mase_scale', 'seconds')}
    for i, origin in enumerate(origins):
        history = values[origin-context+1:origin+1]
        before = time.perf_counter()
        q = predictor.predict(fill_context(history)) if existing is None else existing[i]
        elapsed = time.perf_counter() - before
        x, scale = features_for_day(history, q, horizon)
        result = [x, scale, q.transpose(0, 2, 1), values[origin+1:origin+horizon+1].T,
                  seasonal_scale(history, horizon)[0], elapsed]
        for key, value in zip(collected, result):
            collected[key].append(value)
        if (i+1) % 10 == 0:
            print(f'{output.stem}: cached {i+1}/{len(origins)} days', flush=True)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in collected.items()}
    if not all(np.isfinite(arrays[k]).all() for k in ('features', 'scale', 'quantiles')):
        raise ValueError('Nonfinite model inputs or forecasts')
    arrays.update(station_ids=ids, target_start=times[origins+1])
    np.savez_compressed(output, **arrays)
    return arrays


def tensors(cache):
    return {k: torch.as_tensor(cache[k]) for k in ('quantiles', 'truth', 'scale')}


@torch.no_grad()
def predict(adapter, features, data, batch=4):
    adapter.eval()
    return torch.cat([adapter(features[i:i+batch], data['quantiles'][i:i+batch], data['scale'][i:i+batch])
                      for i in range(0, len(features), batch)])


def metrics(cache, quantiles):
    return compute_metrics(cache['truth'].transpose(0, 2, 1),
        np.asarray(quantiles).transpose(0, 1, 3, 2), cache['mase_scale'])


def train_one(cfg, variant, seed, train_x, val_x, train, val, directory):
    directory.mkdir()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adapter = SpatialAdapter(hidden=cfg.hidden)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    t, v = tensors(train), tensors(val)
    best_wql = float(observed_wql(v['quantiles'].transpose(0, 1), v['truth']))
    best, best_step = copy.deepcopy(adapter.state_dict()), 0
    history = [{'step': 0, 'validation_wql': best_wql}]
    started = time.perf_counter()
    for step in range(1, cfg.steps+1):
        adapter.train()
        ix = rng.choice(len(train_x), cfg.batch_size)
        optimizer.zero_grad(set_to_none=True)
        q = adapter(train_x[ix], t['quantiles'][ix], t['scale'][ix])
        loss = observed_wql(q.transpose(0, 1), t['truth'][ix])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % cfg.validate_every == 0 or step == cfg.steps:
            q = predict(adapter, val_x, v)
            score = float(observed_wql(q.transpose(0, 1), v['truth']))
            history.append(dict(step=step, validation_wql=score, training_wql=float(loss.detach())))
            if score < best_wql:
                best_wql, best_step, best = score, step, copy.deepcopy(adapter.state_dict())
            print(f'{variant} seed={seed} step={step} validation WQL={score:.5f}', flush=True)
    adapter.load_state_dict(best)
    torch.save(best, directory / 'adapter.pt')
    reloaded = SpatialAdapter(hidden=cfg.hidden)
    reloaded.load_state_dict(torch.load(directory / 'adapter.pt', weights_only=True))
    q = predict(reloaded, val_x, v)
    np.testing.assert_allclose(float(observed_wql(q.transpose(0, 1), v['truth'])), best_wql, rtol=1e-6)
    selection = dict(variant=variant, seed=seed, selected_step=best_step, validation_wql=best_wql,
        parameters=sum(p.numel() for p in adapter.parameters()), training_seconds=time.perf_counter()-started)
    write_json(directory / 'selection.json', selection)
    write_json(directory / 'history.json', history)
    return selection


def run(config, output):
    cfg = config.spatial_training
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    if (output / 'plan.json').exists():
        raise FileExistsError('Use a new output directory; this experiment does not silently resume')
    OmegaConf.save(config, output / 'config.yaml', resolve=True)
    train_panel, test_panel = Path(cfg.training_panel), Path(cfg.test_panel)
    graph = dict(np.load(cfg.graph, allow_pickle=False))
    manifest = json.loads(Path(cfg.graph).with_name('manifest.json').read_text())
    if not manifest['historical_locations_verified'] and not cfg.allow_current_location_proxy:
        raise ValueError('Historical geography is unverified; exploratory proxy requires explicit override')
    with np.load(train_panel) as panel:
        np.testing.assert_array_equal(panel['station_ids'], graph['station_ids'])
    with np.load(test_panel) as panel:
        np.testing.assert_array_equal(panel['station_ids'], graph['station_ids'])
    dates = [pd.Timestamp(cfg[k], tz=cfg.timezone) for k in
             ('train_start', 'train_end', 'validation_start', 'validation_end', 'test_start', 'test_end')]
    if not dates[0] < dates[1] <= dates[2] < dates[3] <= dates[4] < dates[5]:
        raise ValueError('Training, validation and testing must be disjoint and chronological')
    context, horizon = 14*288, 288
    predictor = build_toto(config.model, context, horizon)
    plan = dict(protocol=OmegaConf.to_container(cfg, resolve=True),
        graph_manifest=manifest, train_panel_sha256=file_sha256(train_panel),
        test_panel_sha256=file_sha256(test_panel), checkpoint=str(predictor.checkpoint),
        checkpoint_sha256=file_sha256(Path(predictor.checkpoint)/'model.safetensors'),
        frozen_parameters=predictor.parameter_count, station_ids=graph['station_ids'].tolist(),
        interpretation='Exploratory current-location proxy; previously inspected test and retrospective station cohort',
        source_sha256={str(p.relative_to(Path(__file__).parents[1])): file_sha256(p) for p in
                       [Path(__file__), Path(__file__).parents[1]/'models/spatial_adapter.py']})
    write_json(output / 'plan.json', plan)
    train = make_cache(train_panel, cfg.train_start, cfg.train_end, cfg.timezone, predictor, context, horizon, output/'train_cache.npz')
    val = make_cache(train_panel, cfg.validation_start, cfg.validation_end, cfg.timezone, predictor, context, horizon, output/'validation_cache.npz')
    selections = []
    for variant in cfg.variants:
        matrices = relations(graph, variant)
        train_x, val_x = (aggregate_features(c['features'], matrices) for c in (train, val))
        for seed in cfg.seeds:
            directory = output / f'{variant}_seed{seed}'
            selections.append(train_one(cfg, variant, seed, train_x, val_x, train, val, directory))
        del train_x, val_x
    write_json(output / 'locked_selections.json', selections)
    # All hyperparameters and checkpoints are locked before test forecasts are loaded.
    test = make_cache(test_panel, cfg.test_start, cfg.test_end, cfg.timezone, predictor, context, horizon,
                      output/'test_cache.npz', Path(cfg.frozen_runs)/'toto')
    rows = [dict(variant='frozen_4m', seed=-1, **metrics(test, test['quantiles']))]
    test_data = tensors(test)
    for variant in cfg.variants:
        matrices = relations(graph, variant)
        x = aggregate_features(test['features'], matrices)
        np.save(output / f'{variant}_relations.npy', matrices)
        for seed in cfg.seeds:
            directory = output / f'{variant}_seed{seed}'
            adapter = SpatialAdapter(hidden=cfg.hidden)
            adapter.load_state_dict(torch.load(directory/'adapter.pt', weights_only=True))
            start = time.perf_counter()
            q = predict(adapter, x, test_data).numpy()
            seconds = (time.perf_counter()-start)/len(x)
            selection = json.loads((directory/'selection.json').read_text())
            rows.append(dict(**selection, adapter_seconds_per_day=seconds, **metrics(test, q)))
            np.savez_compressed(directory/'test_forecasts.npz', quantiles=q, station_ids=graph['station_ids'], target_start=test['target_start'])
    for name in ('toto_22m', 'toto_313m'):
        directory = Path(cfg.frozen_runs)/name
        run_info = json.loads((directory/'run.json').read_text())
        if run_info['panel_sha256'] != file_sha256(test_panel):
            raise ValueError('Frozen comparison panel differs')
        with np.load(directory/'forecasts.npz') as data, np.load(Path(cfg.frozen_runs)/'toto/forecasts.npz') as base:
            np.testing.assert_array_equal(data['origins'], base['origins'])
            q = data['quantiles'].transpose(0, 1, 3, 2)
        rows.append(dict(variant=name.replace('toto_', 'frozen_'), seed=-1, **metrics(test, q)))
    pd.DataFrame(rows).to_csv(output/'results.csv', index=False)
    write_json(output/'completed.json', dict(status='complete', runs=len(selections),
        train_days=len(train['truth']), validation_days=len(val['truth']), test_days=len(test['truth'])))
    print(pd.DataFrame(rows)[['variant','seed','mae_macro','wql_pooled']].to_string(index=False), flush=True)
