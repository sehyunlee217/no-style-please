"""Plot observed counts and each daily median forecast for every selected station."""

from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_forecasts(values, timestamps, ids, origins, quantiles, timezone, output, model_name):
    times = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(timezone)
    horizon = quantiles.shape[2]
    # Paginate large station selections so a figure stays readable.
    for page, start in enumerate(range(0, len(ids), 10), start=1):
        chosen = range(start, min(start + 10, len(ids)))
        fig, axes = plt.subplots(len(chosen), 1, figsize=(14, 2 * len(chosen) + 1),
                                 sharex=True, squeeze=False)
        for ax, j in zip(axes[:, 0], chosen):
            ax.plot(times, values[:, j], ".", color="#444444", markersize=2, label="Observed")
            for i, origin in enumerate(origins):
                target_times = times[origin + 1:origin + horizon + 1]
                ax.axvspan(target_times[0], target_times[-1], color="#edf2f7")
                ax.plot(target_times, np.maximum(quantiles[i, 4, :, j], 0),
                        color="#d56723", linewidth=1, label=model_name if i == 0 else None)
            ax.set(title=f"Station {ids[j]}", ylabel="Bikes", ylim=(-1, None))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=ZoneInfo(timezone)))
            ax.grid(alpha=.15)
        axes[0, 0].legend(loc="upper right")
        axes[-1, 0].set_xlabel(f"Date ({timezone}); shaded periods are forecast targets")
        fig.suptitle(f"{model_name} · rolling next-day forecasts", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(output / f"forecasts_{page:02d}.png", dpi=140)
        plt.close(fig)
