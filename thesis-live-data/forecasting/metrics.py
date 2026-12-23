"""MAE, seasonal MASE, and nine-quantile WQL on observed labels only."""

import numpy as np
import pandas as pd

QUANTILES = np.arange(1, 10) / 10


def seasonal_scale(history, seasonality):
    differences = np.abs(history[seasonality:] - history[:-seasonality])
    count = np.isfinite(differences).sum(axis=0)
    scale = np.divide(np.nansum(differences, axis=0), count,
                      out=np.full(history.shape[1], np.nan), where=count > 0)
    return scale, count


def compute_metrics(truth, quantiles, scales):
    """truth=(issues, steps, stations), quantiles=(issues, 9, steps, stations)."""
    q = np.maximum(quantiles.astype(float), 0)
    error = truth[:, None] - q
    levels = QUANTILES[None, :, None, None]
    loss = 2 * np.maximum(levels * error, (levels - 1) * error)
    absolute = np.abs(truth - q[:, 4])
    valid_scale = np.isfinite(scales) & (scales > 0)
    scaled = np.divide(absolute, scales[:, None], out=np.full_like(absolute, np.nan),
                       where=valid_scale[:, None])
    mass = np.nansum(np.abs(truth))
    return dict(mae_macro=float(np.nanmean(np.nanmean(absolute, axis=(0, 1)))),
                mase_pooled=float(np.nanmean(scaled)),
                wql_pooled=float(np.nansum(loss) / (9 * mass)) if mass > 0 else np.nan,
                crps_quantile_approx_bikes=float(np.nanmean(loss)),
                labels=int(np.isfinite(truth).sum()), mase_labels=int(np.isfinite(scaled).sum()),
                invalid_scale_windows=int((~valid_scale).sum()),
                quantile_crossings=int(((np.diff(q, axis=1) < 0) & np.isfinite(truth[:, None])).sum()))


def evaluate(values, station_ids, origins, context_steps, horizon, seasonality, predictions, output):
    truth = values[origins[:, None] + np.arange(1, horizon + 1)].astype(float)
    scales, pairs = zip(*(seasonal_scale(values[o-context_steps+1:o+1].astype(float), seasonality)
                         for o in origins))
    scales, pairs = np.stack(scales), np.stack(pairs)
    rows, stations = [], []
    for name, q in predictions.items():
        if q.ndim == 3:  # Baselines are point-mass predictive distributions.
            q = np.repeat(q[:, None], 9, axis=1)
        rows.append(dict(model=name, **compute_metrics(truth, q, scales)))
        for j, station in enumerate(station_ids):
            stations.append(dict(model=name, station_id=station,
                                 **compute_metrics(truth[:, :, j:j+1], q[:, :, :, j:j+1], scales[:, j:j+1])))
    frame = pd.DataFrame(rows)
    baseline = frame.set_index("model").loc["seasonal_naive"]
    for metric in ["mase_pooled", "wql_pooled"]:
        frame["relative_" + metric] = frame[metric] / baseline[metric] if baseline[metric] > 0 else np.nan
    frame.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(stations).to_csv(output / "station_metrics.csv", index=False)
    pd.DataFrame(dict(origin=np.repeat(origins, len(station_ids)), station_id=np.tile(station_ids, len(origins)),
                      scale=scales.ravel(), observed_pairs=pairs.ravel())).to_csv(output / "mase_scales.csv", index=False)
    return frame
