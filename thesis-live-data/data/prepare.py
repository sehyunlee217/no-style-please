"""Align raw observations to a causal grid and select stations from history."""

import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def grid_seconds(frequency):
    seconds = pd.Timedelta(frequency).total_seconds()
    if seconds < 1 or seconds != int(seconds) or 86400 % seconds:
        raise ValueError("frequency must be a positive fixed interval that divides 24 hours")
    return int(seconds)


def read_stations(path):
    """Read JSON in memory; return None for a response without a station list."""
    with tarfile.open(path, "r:xz") as archive:
        members = [m for m in archive if m.isfile() and m.name.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON document in {path}")
        payload = json.load(archive.extractfile(members[0]))
        data = payload.get("data") if isinstance(payload, dict) else None
        stations = data.get("stations") if isinstance(data, dict) else None
        return stations if isinstance(stations, list) else None


def prepare_panel(config):
    step = grid_seconds(config.frequency)
    begin = pd.Timestamp(config.start, tz=config.timezone)
    end = pd.Timestamp(config.end, tz=config.timezone)
    if end <= begin or config.selection_days < 1 or int(config.selection_days) != config.selection_days:
        raise ValueError("Dates and selection_days must define a nonempty history")
    if not 0 <= config.min_coverage <= 1 or config.min_std < 0 or config.max_age_minutes < 0:
        raise ValueError("Invalid station selection or freshness thresholds")
    times = np.arange(int(begin.timestamp()), int(end.timestamp()), step)
    selection_end = int((begin + pd.DateOffset(days=int(config.selection_days))).timestamp())
    if selection_end > end.timestamp():
        raise ValueError("Station selection history exceeds the downloaded period")
    archive = Path(config.archive)
    files = sorted((p for p in (archive / "station_status").glob("*.tar.xz")
                    if times[0] <= int(p.name.split(".")[0]) < end.timestamp()),
                   key=lambda p: int(p.name.split(".")[0]))
    if not files:
        raise ValueError("No snapshots found; run prepare_data with data.download=true")
    snapshots, station_ids, rejected = {}, set(), []
    for path in files:
        collected = int(path.name.split(".")[0])
        # Ceiling alignment: never make a response available before collection.
        index = (collected - times[0] + step - 1) // step
        if index >= len(times):
            continue
        response = {}
        stations = read_stations(path)
        if stations is None:
            rejected.append(path.name)
            snapshots[index] = {}  # A later error response must not preserve an earlier reading.
            continue
        for station in stations:
            station_id = str(station["station_id"])
            station_ids.add(station_id)
            age = times[index] - int(station.get("last_reported", -1))
            bikes = station.get("num_bikes_available")
            if (station.get("is_installed") == 1 and station.get("is_renting") == 1
                    and bikes is not None and bikes >= 0
                    and 0 <= age <= config.max_age_minutes * 60):
                response[station_id] = bikes
        snapshots[index] = response  # Latest full response replaces the earlier one.
    # Explicitly allow an established evaluation cohort to include not-yet-observed stations.
    allow_empty = config.get("allow_empty_stations", False)
    if allow_empty and config.station_ids is not None:
        station_ids.update(map(str, config.station_ids))
    ids = np.array(sorted(station_ids))
    lookup = {station: j for j, station in enumerate(ids)}
    values = np.full((len(times), len(ids)), np.nan, dtype=np.float32)
    for index, response in snapshots.items():
        for station, bikes in response.items():
            values[index, lookup[station]] = bikes
    history = values[times < selection_end]
    coverage = np.isfinite(history).mean(axis=0)
    variability = pd.DataFrame(history).std().to_numpy()
    eligible = np.flatnonzero((coverage >= config.min_coverage) & (variability >= config.min_std))
    if config.station_ids is not None:
        requested = list(map(str, config.station_ids))
        if len(set(requested)) != len(requested) or not requested:
            raise ValueError("station_ids must contain distinct station IDs")
        if set(requested) - set(lookup):
            raise ValueError(f"Requested stations absent from archive: {sorted(set(requested) - set(lookup))}")
        chosen = np.array([lookup[s] for s in requested])
        if not allow_empty and not np.isfinite(history[:, chosen]).any(axis=0).all():
            raise ValueError("Every requested station must have observations in the selection history")
    else:
        if config.station_count is not None and config.station_count < 1:
            raise ValueError("station_count must be positive or null")
        chosen = eligible if config.station_count is None else eligible[:config.station_count]
        if not len(chosen) or (config.station_count is not None and len(chosen) != config.station_count):
            raise ValueError(f"Only {len(eligible)} stations pass the history-only filters")
    path = Path(config.panel)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, values=values[:, chosen], times=times, station_ids=ids[chosen])
    try:
        revision = subprocess.check_output(["git", "-C", str(archive), "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        revision = None
    metadata = dict(data=OmegaConf.to_container(config, resolve=True), archive_revision=revision,
                    snapshot_files=[p.name for p in files], rejected_snapshot_files=rejected, step_seconds=step,
                    station_ids=ids[chosen].tolist(), selection_end=selection_end,
                    history_coverage=coverage[chosen].tolist(),
                    unobserved_station_ids=ids[chosen][~np.isfinite(history[:, chosen]).any(axis=0)].tolist(),
                    alignment="Ceil collection time; latest response per bin; unfilled labels")
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return path
