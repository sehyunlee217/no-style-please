"""Overlay completed model forecasts for all stations, with full-period and test-period views."""

import argparse
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_comparison(directories, output):
    output.mkdir(parents=True, exist_ok=True)
    models, reference = [], None
    names = {"moirai2": "Moirai 2", "toto": "Toto 2", "timestral": "Timestral"}
    for directory in directories:
        run = json.loads((directory / "run.json").read_text())
        if run["status"] != "complete":
            raise ValueError(f"Expected a complete run: {directory}")
        with np.load(directory / "panel.npz") as panel, np.load(directory / "forecasts.npz") as forecasts:
            values, timestamps, ids = (panel[k].copy() for k in ["values", "times", "station_ids"])
            origins, q = forecasts["origins"].copy(), forecasts["quantiles"].copy()
        protocol = (run["panel_sha256"], tuple(origins), q.shape, run["context_steps"])
        if reference is not None and protocol != reference:
            raise ValueError("Runs must use the same panel, forecast dates, and history length")
        reference = protocol
        label = f"{run.get('model_label', names[run['model']])} ({run['station_mode']})"
        models.append((label, np.maximum(q[:, 4], 0)))
    metadata = json.loads((directories[0] / "panel.json").read_text())
    timezone = metadata["data"]["timezone"]
    times = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(timezone)
    horizon = q.shape[2]
    first, last = origins[0] + 1, origins[-1] + horizon
    colors = ["#d55e00", "#0072b2", "#009e73", "#aa4499", "#cc9900"]
    for view in ["full_period", "test_period"]:
        begin = 0 if view == "full_period" else first
        for page, start in enumerate(range(0, len(ids), 10), 1):
            stations = range(start, min(start + 10, len(ids)))
            fig, axes = plt.subplots(len(stations), 1, figsize=(16, 2.25 * len(stations) + 1.6),
                                     sharex=True, squeeze=False)
            for ax, j in zip(axes[:, 0], stations):
                if view == "full_period":
                    ax.axvspan(times[first], times[last], color="#eaf1f8", zorder=0)
                ax.plot(times[begin:last + 1], values[begin:last + 1, j], ".", color="#252a31",
                        markersize=2.3, alpha=.65, label="Observed", zorder=3)
                for k, (label, prediction) in enumerate(models):
                    for day, origin in enumerate(origins):
                        ax.plot(times[origin + 1:origin + horizon + 1], prediction[day, :, j],
                                color=colors[k % len(colors)], linewidth=1.15,
                                linestyle="--" if k >= 3 else "-", alpha=.95,
                                label=label if day == 0 else None, zorder=4)
                for origin in origins:
                    ax.axvline(times[origin + 1], color="#b3beca", linewidth=.6, linestyle=":", zorder=1)
                ax.set_title(f"Station {ids[j]}", loc="left", fontsize=11, fontweight="bold")
                ax.set(ylabel="Bikes", ylim=(-1, None), xlim=(times[begin], times[last]))
                ax.grid(axis="y", alpha=.2)
                ax.spines[["top", "right"]].set_visible(False)
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(np.ceil((last - begin + 1) * run["step_seconds"] / 86400 / 12))),
                                                            tz=ZoneInfo(timezone)))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=ZoneInfo(timezone)))
                ax.tick_params(axis="x", labelbottom=True, labelsize=9)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .963),
                       ncol=min(len(labels), 4), frameon=False)
            history_days = run["context_steps"] * run["step_seconds"] / 86400
            title = (f"{history_days:g}-day rolling history · {len(origins)} daily forecasts"
                     if view == "full_period" else f"{len(origins)} next-day forecasts · test period")
            fig.suptitle(f"Toronto Bike Share · {title}", fontsize=17, y=.993)
            axes[-1, 0].set_xlabel(f"Date ({timezone}) · lines show forecast medians; dots show unfilled observations")
            fig.tight_layout(rect=(0, 0, 1, .94), h_pad=1.1)
            path = output / f"all_models_{view}_{page:02d}.png"
            fig.savefig(path, dpi=150, facecolor="white")
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_comparison(args.runs, args.output)
