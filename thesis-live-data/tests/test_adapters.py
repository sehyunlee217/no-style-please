"""Catch batch/station axis mistakes without downloading model weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.toto import TotoPredictor
from models.timestral import TimestralPredictor
from forecasting.diagnostics import label_rows, summarize


@pytest.mark.parametrize("mode", ["joint", "independent"])
@pytest.mark.parametrize("name", ["toto", "timestral"])
def test_adapters_preserve_station_and_quantile_axes(name, mode):
    class Toto(torch.nn.Module):
        def forecast(self, inputs, horizon, **kwargs):
            last = inputs['target'][..., -1:]
            return torch.stack([last.expand(*last.shape[:-1], horizon) + i for i in range(1, 10)])

    class Timestral:
        model = torch.nn.Linear(1, 1)
        def forecast(self, array, prediction_length, **kwargs):
            last = np.repeat(array[..., -1:], prediction_length, axis=-1)
            return SimpleNamespace(quantile=lambda q: last + round(q * 10))

    cfg = SimpleNamespace(station_mode=mode, device="cpu", batch_size=2, decode_block_size=0,
                          symmetric_averaging=True, clip_nonnegative=True)
    predictor = (TotoPredictor(Toto(), '.', cfg, 3) if name == 'toto'
                 else TimestralPredictor(Timestral(), '.', cfg, 3))
    context = np.array([[1., 20., 300.], [2., 40., 600.]], dtype=np.float32)
    actual = predictor.predict(context)
    expected = np.broadcast_to(context[-1][None, None] + np.arange(1, 10)[:, None, None], (9, 3, 3))
    np.testing.assert_array_equal(actual, expected)


def test_diagnostics_exclude_missing_labels_and_crossed_intervals():
    values = np.array([[1.], [6.], [np.nan], [0.]])
    q = np.zeros((1, 9, 3, 1))
    q[:, 8] = 10
    q[0, 0, 2, 0] = 11  # crossed interval, not silently sorted
    frame = label_rows(values, np.arange(4) * 300, np.array(['A']), np.array([0]), q, 'UTC', 300)
    result = summarize(frame)
    assert result['labels'] == 2 and result['valid_intervals'] == 1
    assert result['crossed_intervals'] == 1 and result['coverage80'] == 1
    assert frame.iloc[0].change == 5 and np.isnan(frame.iloc[1].change)
