"""Chronological windows with a strict cutoff for every training target."""

import numpy as np
import pandas as pd

from forecasting.rolling import fill_context


def window_origins(times, start, end, timezone, context, horizon, stride):
    begin = int(pd.Timestamp(start, tz=timezone).timestamp())
    stop = int(pd.Timestamp(end, tz=timezone).timestamp())
    step = int(times[1] - times[0])
    first, last = np.searchsorted(times, [begin, stop])
    if (first >= len(times) or times[first] != begin or stop > times[-1] + step
            or stop <= begin or first < context or stride < 1):
        raise ValueError("Panel must cover the history and complete requested target interval")
    origins = np.arange(first - 1, last - horizon, stride)
    if not len(origins) or times[origins[-1] + horizon] >= stop:
        raise ValueError("No complete forecast windows before the label cutoff")
    return origins


def make_batch(values, origins, context, horizon):
    """Input: filled past only. Target: original future counts, including NaNs."""
    x = np.stack([fill_context(values[o-context+1:o+1]).T for o in origins])
    y = np.stack([values[o+1:o+1+horizon].T for o in origins])
    return x, y
