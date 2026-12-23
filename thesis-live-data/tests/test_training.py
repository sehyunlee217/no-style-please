"""Training cutoffs, causal inputs and the differentiable scoring objective."""

import numpy as np
import pandas as pd
import pytest
import torch

from data.training_windows import make_batch, window_origins
from forecasting.metrics import compute_metrics
from models.toto_training import observed_wql


def test_training_targets_stop_before_validation():
    start = int(pd.Timestamp("2025-06-17", tz="America/Toronto").timestamp())
    times = start + np.arange(90 * 288) * 300
    origins = window_origins(times, "2025-07-01", "2025-09-01", "America/Toronto", 4032, 288, 36)
    boundary = int(pd.Timestamp("2025-09-01", tz="America/Toronto").timestamp())
    assert len(origins) == 489
    assert times[origins[0]+1] == int(pd.Timestamp("2025-07-01", tz="America/Toronto").timestamp())
    assert times[origins[-1]+288] == boundary - 300
    assert (times[origins+288] < boundary).all()
    val = window_origins(times, "2025-09-01", "2025-09-15", "America/Toronto", 4032, 288, 288)
    assert len(val) == 14 and times[val[0]+1] == boundary
    with pytest.raises(ValueError):
        window_origins(times, "2025-06-18", "2025-09-01", "America/Toronto", 4032, 288, 36)


def test_batch_fills_only_past_and_preserves_missing_targets():
    values = np.array([[np.nan], [2.], [np.nan], [8.], [np.nan]], dtype=np.float32)
    original = values.copy()
    x, y = make_batch(values, [2], 3, 2)
    np.testing.assert_array_equal(x, [[[0., 2., 2.]]])
    np.testing.assert_array_equal(y, [[[8., np.nan]]])
    np.testing.assert_array_equal(values, original)


def test_training_loss_matches_evaluation_and_masks_missing_gradients():
    target = torch.tensor([[[2., float("nan"), 6.], [3., 4., 8.]]])
    q = torch.arange(1, 10, dtype=torch.float32)[:, None, None, None].expand(9, 1, 2, 3).clone().requires_grad_()
    loss = observed_wql(q, target)
    expected = compute_metrics(target.numpy().transpose(0, 2, 1),
                               q.detach().numpy().transpose(1, 0, 3, 2), np.ones((1, 2)))
    assert loss.item() == pytest.approx(expected["wql_pooled"], rel=1e-6)
    loss.backward()
    assert torch.isfinite(q.grad).all()
    assert (q.grad[:, 0, 0, 1] == 0).all()
    assert q.grad.abs().sum() > 0
