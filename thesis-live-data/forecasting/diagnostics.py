"""Compare completed runs and locate errors on the same observed test labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import compute_metrics


def label_rows(values, times, ids, origins, q, timezone, step):
    """Build observed-label diagnostics; event categories use realized test outcomes."""
    horizon = q.shape[2]
    indices = origins[:, None] + np.arange(1, horizon + 1)
    truth = values[indices]
    previous = values[indices - 1]
    q = np.maximum(q, 0)
    shape = truth.shape
    dates = pd.to_datetime(times[indices.ravel()], unit="s", utc=True).tz_convert(timezone)
    frame = pd.DataFrame({
        "station": np.broadcast_to(ids, shape).ravel(),
        "timestamp": np.repeat(dates.astype(str), len(ids)),
        "day": np.repeat(dates.strftime("%Y-%m-%d"), len(ids)),
        "hour": np.repeat(dates.hour, len(ids)),
        "lead_hours": np.broadcast_to(np.arange(1, horizon + 1)[None, :, None] * step / 3600, shape).ravel(),
        "actual": truth.ravel(), "median": q[:, 4].ravel(),
        "lower": q[:, 0].ravel(), "upper": q[:, 8].ravel(),
        "change": np.abs(truth - previous).ravel(),
    }).dropna(subset=["actual"])
    frame["absolute_error"] = abs(frame.actual - frame["median"])
    frame["bias"] = frame["median"] - frame.actual
    valid = frame.lower <= frame.upper
    frame["covered80"] = np.where(valid, (frame.actual >= frame.lower) & (frame.actual <= frame.upper), np.nan)
    frame["width80"] = np.where(valid, frame.upper - frame.lower, np.nan)
    frame["crossed_interval"] = ~valid
    return frame


def summarize(frame):
    return dict(labels=len(frame), mae_pooled=frame.absolute_error.mean(), bias=frame.bias.mean(),
                coverage80=frame.covered80.mean(), width80=frame.width80.mean(),
                valid_intervals=int(frame.covered80.notna().sum()),
                crossed_intervals=int(frame.crossed_interval.sum()))


def compare_runs(directories, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scores, groups, worst, weekly, reference = [], [], [], [], None
    for number, directory in enumerate(map(Path, directories)):
        run = json.loads((directory / "run.json").read_text())
        if run["status"] != "complete":
            raise ValueError(f"Comparison requires complete runs: {directory}")
        metadata = json.loads((directory / "panel.json").read_text())
        with np.load(directory / "panel.npz") as panel, np.load(directory / "forecasts.npz") as forecasts:
            values, times, ids = (panel[k] for k in ["values", "times", "station_ids"])
            origins = forecasts["origins"]
            protocol = (run["panel_sha256"], run["context_steps"], run["forecast_steps"],
                        run["seasonality_steps"], tuple(origins))
            if reference is not None and protocol != reference:
                raise ValueError("Runs must use the identical panel, history, horizon, seasonality and origins")
            reference = protocol
            name = f"{run.get('model_label', run['model'])}_{run['station_mode']}"
            metrics = pd.read_csv(directory / "metrics.csv")
            row = metrics.loc[metrics.model == run["model"]].iloc[0].to_dict()
            row.update(model=name, parameters=run["parameters"],
                       median_inference_seconds=run["median_inference_seconds"],
                       peak_process_rss_mib=run.get("peak_process_rss_mib"),
                       load_seconds=run.get("load_seconds"), run_directory=str(directory))
            scores.append(row)
            predictions = {name: forecasts["quantiles"]}
            if number == 0:
                for baseline in ["persistence", "seasonal_naive"]:
                    predictions[baseline] = np.repeat(forecasts[baseline][:, None], 9, axis=1)
                    scores.append(metrics.loc[metrics.model == baseline].iloc[0].to_dict())
            scale_frame = pd.read_csv(directory / "mase_scales.csv")
            np.testing.assert_array_equal(scale_frame.origin, np.repeat(origins, len(ids)))
            scales = scale_frame.scale.to_numpy().reshape(len(origins), len(ids))
            for model, q in predictions.items():
                target_indices = origins[:, None] + np.arange(1, q.shape[2] + 1)
                truth = values[target_indices].astype(float)
                for start in range(0, len(origins), 7):
                    stop = min(start + 7, len(origins))
                    dates = pd.to_datetime(times[target_indices[[start, stop - 1], 0]], unit="s", utc=True).tz_convert(metadata["data"]["timezone"])
                    weekly.append(dict(model=model, week=start // 7 + 1,
                                       start=dates[0].strftime("%Y-%m-%d"), end=dates[1].strftime("%Y-%m-%d"),
                                       **compute_metrics(truth[start:stop], q[start:stop], scales[start:stop])))
                frame = label_rows(values, times, ids, origins, q, metadata["data"]["timezone"], run["step_seconds"])
                frame["lead_block"] = np.ceil(frame.lead_hours / 6).astype(int)
                for axis in ["station", "day", "hour", "lead_block"]:
                    for group, subset in frame.groupby(axis):
                        groups.append(dict(model=model, axis=axis, group=str(group), **summarize(subset)))
                regimes = {"all": np.ones(len(frame), bool), "near_empty_actual_le_1": frame.actual <= 1,
                           "other_actual_gt_1": frame.actual > 1,
                           "change_ge_5": frame.change >= 5, "change_lt_5": frame.change < 5,
                           "previous_missing": frame.change.isna()}
                for group, mask in regimes.items():
                    groups.append(dict(model=model, axis="regime", group=group, **summarize(frame.loc[mask])))
                worst.append(frame.nlargest(20, "absolute_error").assign(model=model))
    scores = pd.DataFrame(scores)
    if scores.model.duplicated().any():
        raise ValueError("Duplicate model/mode runs; compare a single run for each setting")
    scores.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(weekly).to_csv(output / "weekly_metrics.csv", index=False)
    grouped = pd.DataFrame(groups)
    grouped.to_csv(output / "diagnostics.csv", index=False)
    pd.concat(worst, ignore_index=True).to_csv(output / "largest_errors.csv", index=False)
    (output / "README.md").write_text(
        '# Comparison diagnostics\n\n'
        'All runs use identical observed labels, daily issue times and rolling contexts. '
        'comparison.csv uses the established MAE macro / pooled MASE / pooled WQL definitions. '
        'diagnostics.csv reports pooled MAE within each slice, with counts. '
        'weekly_metrics.csv recomputes MAE/MASE/WQL separately for each seven-issue block.\n\n'
        'Regimes are exploratory, defined from realized outcomes: near-empty means <=1 bike; '
        'change means an absolute difference >=5 bikes between consecutive observed grid slots. '
        'Pairs with missing previous counts are separate; these are changes in reported availability, '
        'not identified demand or rebalancing events.\n\n'
        'Coverage80 uses clipped q10–q90 intervals. Crossed endpoints are excluded and counted. '
        'Deterministic baselines have zero-width intervals. Lead blocks are (0,6], (6,12], '
        '(12,18], (18,24] hours. With one midnight target per day, forecast lead and time of day '
        'are confounded. No significance or causal claims follow from these slices.\n\n'
        'CPU latency excludes loading and preprocessing; model environments use different PyTorch '
        'versions. Treat this as observed runtime, not an isolated architecture speed comparison.\n')
    plot_diagnostics(grouped, output)
    print(scores[["model", "mae_macro", "mase_pooled", "wql_pooled"]].to_string(index=False))
    return scores, grouped


def plot_diagnostics(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in groups.model.unique() if m not in {"persistence", "seasonal_naive"}]
    selected = groups[groups.model.isin(models)]
    station = selected[selected.axis == "station"].pivot(index="group", columns="model", values="mae_pooled").reindex(columns=models)
    fig, axes = plt.subplots(1, 3, figsize=(16, max(5, len(station) * .35)), layout="constrained")
    image = axes[0].imshow(station.values, aspect="auto", cmap="YlOrRd")
    axes[0].set(yticks=range(len(station)), yticklabels=station.index,
                xticks=range(len(station.columns)), xticklabels=station.columns, title="MAE by station")
    axes[0].tick_params(axis="x", rotation=60)
    fig.colorbar(image, ax=axes[0], label="Bikes")
    for model in models:
        frame = selected[(selected.model == model) & (selected.axis == "lead_block")].sort_values("group")
        axes[1].plot([6, 12, 18, 24], frame.mae_pooled, marker="o", label=model)
    axes[1].set(xlabel="End of 6-hour lead block", xticks=[6, 12, 18, 24],
                ylabel="MAE (bikes)", title="Error across the next day")
    axes[1].legend(fontsize=8)
    overall = selected[(selected.axis == "regime") & (selected.group == "all")]
    axes[2].bar(overall.model, overall.coverage80)
    axes[2].axhline(.8, linestyle="--", color="black", label="Nominal 80%")
    axes[2].set(ylabel="Fraction of observations covered", ylim=(0, 1), title="q10–q90 coverage")
    axes[2].tick_params(axis="x", rotation=60)
    axes[2].legend()
    fig.savefig(output / "diagnostics.png", dpi=150)
    plt.close(fig)
