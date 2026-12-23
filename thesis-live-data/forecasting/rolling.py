"""Daily forecast scheduling and the rolling history loop."""

import time

import numpy as np
import pandas as pd


def steps_for_days(days, step_seconds):
    steps = days * 86400 / step_seconds
    if days <= 0 or steps != int(steps):
        raise ValueError("Durations must be positive and align with the sampling grid")
    return int(steps)


def forecast_origins(times, experiment, timezone):
    """Issue one grid step before each target day, using only completed history."""
    step = int(times[1] - times[0])
    context = steps_for_days(experiment.context_days, step)
    horizon = steps_for_days(experiment.forecast_days, step)
    stride = steps_for_days(experiment.issue_every_days, step)
    start = pd.Timestamp(experiment.test_start, tz=timezone)
    end = pd.Timestamp(experiment.test_end, tz=timezone)
    if start != start.normalize() or end != end.normalize():
        raise ValueError("Test dates must be local calendar-day boundaries")
    if end <= start or experiment.forecast_days != 1 or experiment.issue_every_days != 1:
        raise ValueError("This experiment issues one complete next-day forecast each day")
    # Calendar-day forecasts must stay 24h long; fail explicitly at DST transitions.
    days = pd.date_range(start, end, freq="D")
    if not np.all(np.diff(days.asi8) == 86400 * 10**9):
        raise ValueError("This fixed 24-hour experiment cannot span a 23/25-hour DST day")
    first = int(np.searchsorted(times, start.timestamp()))
    stop = int(np.searchsorted(times, end.timestamp()))
    if first >= len(times) or times[first] != int(start.timestamp()):
        raise ValueError("test_start is outside the prepared grid")
    if int(end.timestamp()) > times[-1] + step or (stop - first) % horizon:
        raise ValueError("The prepared panel must cover every complete test day")
    origins = np.arange(first - 1, stop - horizon, stride)
    if not len(origins) or origins[0] - context + 1 < 0:
        raise ValueError("Not enough observations before test_start for the requested context")
    return origins, context, horizon


def fill_context(history):
    """Causal input filling only. Never fill the scored targets."""
    return pd.DataFrame(history).ffill().fillna(0).to_numpy(dtype=np.float32)


def run_forecasts(predictor, values, origins, context_steps, horizon, seasonality, output):
    quantiles, elapsed, persistence, seasonal = [], [], [], []
    for index, origin in enumerate(origins):
        # For Sep 16: use actual Sep 2–15 observations, not yesterday's predictions.
        history = values[origin - context_steps + 1:origin + 1]
        context = fill_context(history)
        started = time.perf_counter()
        prediction = predictor.predict(context)
        elapsed.append(time.perf_counter() - started)
        if prediction.shape != (9, horizon, values.shape[1]) or not np.isfinite(prediction).all():
            raise ValueError("The model returned invalid quantile forecasts")
        quantiles.append(prediction)
        persistence.append(np.repeat(context[-1:], horizon, axis=0))
        seasonal.append(context[np.arange(horizon) % seasonality - seasonality])
        np.savez_compressed(output / "forecasts.npz", quantiles=quantiles,
                            origins=origins[:index + 1], seconds=elapsed,
                            persistence=persistence, seasonal_naive=seasonal)
        print(f"Forecast {index + 1}/{len(origins)}: {elapsed[-1]:.2f}s", flush=True)
    return np.stack(quantiles), np.stack(persistence), np.stack(seasonal), elapsed
