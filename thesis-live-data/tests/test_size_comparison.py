"""Ensure different checkpoint sizes remain separate in shared-protocol reports."""

import hashlib
import json

import numpy as np
import pytest

from forecasting import diagnostics
from forecasting.metrics import evaluate


def test_checkpoint_labels_and_protocol_validation(tmp_path, monkeypatch):
    values = np.arange(1, 9, dtype=float)[:, None]
    ids, origins = np.array(['A']), np.array([3])
    directories = []
    for label in ['Timestral-5M', 'Timestral-28M']:
        directory = tmp_path / label
        directory.mkdir()
        np.savez_compressed(directory / 'panel.npz', values=values, times=np.arange(8) * 300, station_ids=ids)
        (directory / 'panel.json').write_text(json.dumps({'data': {'timezone': 'UTC'}}))
        q = np.broadcast_to(values[4:][None, None], (1, 9, 4, 1)).copy()
        point = np.full((1, 4, 1), 4.)
        np.savez_compressed(directory / 'forecasts.npz', origins=origins, quantiles=q,
                            persistence=point, seasonal_naive=point)
        evaluate(values, ids, origins, 4, 4, 1,
                 {'timestral': q, 'persistence': point, 'seasonal_naive': point}, directory)
        run = dict(status='complete', model='timestral', model_label=label, station_mode='joint',
                   panel_sha256=hashlib.sha256((directory / 'panel.npz').read_bytes()).hexdigest(),
                   context_steps=4, forecast_steps=4, seasonality_steps=1, step_seconds=300,
                   parameters=10, median_inference_seconds=.1)
        (directory / 'run.json').write_text(json.dumps(run))
        directories.append(directory)
    monkeypatch.setattr(diagnostics, 'plot_diagnostics', lambda *_: None)
    scores, _ = diagnostics.compare_runs(directories, tmp_path / 'comparison')
    assert {'Timestral-5M_joint', 'Timestral-28M_joint'} <= set(scores.model)
    assert len(scores) == 4
    run['context_steps'] = 5
    (directories[-1] / 'run.json').write_text(json.dumps(run))
    with pytest.raises(ValueError, match='identical panel'):
        diagnostics.compare_runs(directories, tmp_path / 'mismatched')
