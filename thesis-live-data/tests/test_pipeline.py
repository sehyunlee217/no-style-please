"""Small fixtures test causal alignment, daily windows, and metric definitions."""

import io
import json
import subprocess
import tarfile

import numpy as np
import pandas as pd
import pytest
from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
from omegaconf import OmegaConf

from data.prepare import prepare_panel
from data.download import download_snapshots
from forecasting.metrics import QUANTILES, compute_metrics, seasonal_scale
from forecasting.rolling import fill_context, forecast_origins, run_forecasts


def snapshot(folder, timestamp, stations):
    payload = json.dumps({"data": {"stations": stations}}).encode()
    with tarfile.open(folder / f"{timestamp}.tar.xz", "w:xz") as archive:
        info = tarfile.TarInfo("status.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))


def test_downloader_selects_dates_and_excludes_end(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(source)], check=True, capture_output=True)
    folder = source / "station_status"
    folder.mkdir()
    start = int(pd.Timestamp("2025-09-01", tz="America/Toronto").timestamp())
    for timestamp in [start - 1, start, start + 3600, start + 86400]:
        snapshot(folder, timestamp, [])
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Fixture", "-c",
                    "user.email=fixture@example.invalid", "commit", "-m", "Fixture"],
                   check=True, capture_output=True)
    target = tmp_path / "download/archive"
    download_snapshots(target, str(source), "2025-09-01", "2025-09-02", "America/Toronto")
    assert sorted(p.name for p in (target / "station_status").glob("*.tar.xz")) == [
        f"{start}.tar.xz", f"{start + 3600}.tar.xz"]


def test_alignment_and_history_only_selection(tmp_path):
    folder = tmp_path / "raw/station_status"
    folder.mkdir(parents=True)
    start = int(pd.Timestamp("2025-09-01", tz="America/Toronto").timestamp())
    def station(identifier, count, reported):
        return dict(station_id=identifier, num_bikes_available=count, last_reported=reported,
                    is_installed=1, is_renting=1)
    snapshot(folder, start + 60, [station("A", 2, start + 60)])
    snapshot(folder, start + 180, [])  # A later empty response removes the earlier value.
    snapshot(folder, start + 400, [station("A", 4, start + 400)])
    snapshot(folder, start + 700, [station("A", 8, start)])  # stale at its grid boundary
    snapshot(folder, start + 86400, [station("B", 9, start + 86400)])
    cfg = OmegaConf.create(dict(start="2025-09-01", end="2025-09-03", timezone="America/Toronto",
                                frequency="5min", selection_days=1, archive=str(folder.parent),
                                station_count=1, station_ids=None, min_coverage=0., min_std=0.,
                                max_age_minutes=10, panel=str(tmp_path / "panel.npz")))
    # Two finite historical values are needed for std; this one falls in bin 4.
    snapshot(folder, start + 1000, [station("A", 5, start + 1000)])
    panel = np.load(prepare_panel(cfg))
    assert panel["station_ids"].tolist() == ["A"]  # B appears only after selection ends.
    assert np.isnan(panel["values"][1, 0])
    assert panel["values"][2, 0] == 4
    assert np.isnan(panel["values"][3, 0])
    assert panel["values"][4, 0] == 5


@pytest.mark.parametrize("test_days", [7, 21])
@pytest.mark.parametrize("minutes", [5, 15, 60])
def test_daily_windows_at_multiple_frequencies(minutes, test_days):
    start = int(pd.Timestamp("2025-09-01", tz="America/Toronto").timestamp())
    times = np.arange(start, start + (14 + test_days) * 86400, minutes * 60)
    cfg = OmegaConf.create(dict(context_days=14, forecast_days=1, issue_every_days=1,
                               test_start="2025-09-15", test_end=(pd.Timestamp("2025-09-15") + pd.Timedelta(days=test_days)).strftime("%Y-%m-%d")))
    origins, context, horizon = forecast_origins(times, cfg, "America/Toronto")
    assert context == 14 * 1440 // minutes and horizon == 1440 // minutes
    assert len(origins) == test_days and origins[0] == context - 1
    targets = origins[:, None] + np.arange(1, horizon + 1)
    np.testing.assert_array_equal(targets.ravel(), np.arange(context, len(times)))


def test_dst_does_not_silently_change_daily_horizon():
    start = int(pd.Timestamp("2025-10-15", tz="America/Toronto").timestamp())
    times = np.arange(start, start + 30 * 86400, 300)
    cfg = OmegaConf.create(dict(context_days=14, forecast_days=1, issue_every_days=1,
                               test_start="2025-11-01", test_end="2025-11-04"))
    with pytest.raises(ValueError, match="DST"):
        forecast_origins(times, cfg, "America/Toronto")


def test_next_window_uses_actuals_and_never_mutates_labels(tmp_path):
    values = np.arange(12, dtype=np.float32)[:, None]
    values[1, 0] = np.nan
    original = values.copy()
    seen = []
    class Predictor:
        def predict(self, context):
            seen.append(context.copy())
            return np.full((9, 2, 1), 999.)
    run_forecasts(Predictor(), values, [5, 7], 6, 2, 2, tmp_path)
    assert seen[0][1, 0] == 0  # forward-filled from the preceding observation
    assert seen[1][-1, 0] == 7  # actual value, not the previous 999 prediction
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(fill_context(np.array([[np.nan], [4.]])), [[0.], [4.]])


def test_metrics_match_gluonts_with_missing_values():
    truth = np.array([[[0., 3.], [2., np.nan], [5., 8.]], [[1., 4.], [7., 2.], [6., 0.]]])
    q = np.broadcast_to(np.arange(9)[None, :, None, None], (2, 9, 3, 2)).astype(float)
    scales = np.array([[2., 3.], [4., 5.]])
    result = compute_metrics(truth, q, scales)
    data = {"label": np.ma.masked_invalid(truth), "seasonal_error": scales[:, None]}
    data.update({str(level): q[:, i] for i, level in enumerate(QUANTILES)})
    for metric, key in [(MASE(), "mase_pooled"), (MeanWeightedSumQuantileLoss(QUANTILES), "wql_pooled")]:
        assert result[key] == pytest.approx(float(metric(axis=None).update(data).get()))
    scale, count = seasonal_scale(np.array([[1.], [np.nan], [3.], [5.], [7.], [9.]]), 2)
    np.testing.assert_allclose(scale, [10 / 3])
    np.testing.assert_array_equal(count, [3])
