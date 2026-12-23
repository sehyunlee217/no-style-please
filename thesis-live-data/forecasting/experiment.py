"""The experiment's execution order: panel → model → rolling forecasts → metrics."""

import hashlib
import json
import shutil
import sys
import importlib.metadata
import resource
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.prepare import grid_seconds
from models import build_model
from .metrics import evaluate
from .rolling import forecast_origins, run_forecasts, steps_for_days


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run_experiment(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = Path(config.data.panel)
    if not path.is_file():
        raise FileNotFoundError(f"Run scripts/prepare_data.py first; missing {path}")
    metadata = json.loads(path.with_suffix(".json").read_text())
    expected = OmegaConf.to_container(config.data, resolve=True)
    for key in ["start", "end", "timezone", "frequency", "selection_days", "station_count",
                "station_ids", "min_coverage", "min_std", "max_age_minutes"]:
        if metadata["data"][key] != expected[key]:
            raise ValueError(f"Prepared panel differs from data.{key}; prepare it with the same overrides")
    with np.load(path) as panel:
        values, times, ids = (panel[key].copy() for key in ["values", "times", "station_ids"])
    step = grid_seconds(config.data.frequency)
    if len(times) < 2 or not np.all(np.diff(times) == step):
        raise ValueError("Panel timestamps do not match the configured grid")
    test_start = pd.Timestamp(config.experiment.test_start, tz=config.data.timezone).timestamp()
    if metadata["selection_end"] > test_start:
        raise ValueError("Station selection must finish before testing begins")
    origins, context, horizon = forecast_origins(times, config.experiment, config.data.timezone)
    total_origins = len(origins)
    if config.experiment.max_origins is not None:
        if config.experiment.max_origins < 1:
            raise ValueError("max_origins must be positive or null")
        origins = origins[:config.experiment.max_origins]
    seasonality = steps_for_days(config.experiment.seasonality_days, step)
    if context <= seasonality:
        raise ValueError("Context must exceed seasonality to compute MASE")
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    load_start = time.perf_counter()
    predictor = build_model(config.model, context, horizon)
    load_seconds = time.perf_counter() - load_start
    OmegaConf.save(config, output / "config.yaml", resolve=True)
    shutil.copyfile(path, output / "panel.npz")
    shutil.copyfile(path.with_suffix(".json"), output / "panel.json")
    q, persistence, seasonal, elapsed = run_forecasts(
        predictor, values, origins, context, horizon, seasonality, output)
    metrics = evaluate(values, ids, origins, context, horizon, seasonality,
                       {config.model.name: q, "persistence": persistence, "seasonal_naive": seasonal}, output)
    run = dict(status="complete" if len(origins) == total_origins else "partial_smoke_test",
               completed_origins=len(origins), total_origins=total_origins,
               context_steps=context, forecast_steps=horizon, step_seconds=step,
               checkpoint=predictor.checkpoint, parameters=predictor.parameter_count,
               median_inference_seconds=float(np.median(elapsed)), seed=config.seed,
               device=config.model.device, torch_version=torch.__version__,
               panel_sha256=file_sha256(path),
               checkpoint_sha256=file_sha256(Path(predictor.checkpoint) / "model.safetensors"),
               model=config.model.name, model_label=config.model.get("label", config.model.name),
               station_mode=config.model.station_mode, load_seconds=load_seconds,
               peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
               machine=platform.machine(),
               seasonality_steps=seasonality, python=sys.executable, threads=config.threads,
               packages={name: importlib.metadata.version(name) for name in
                         ["torch", "numpy", "pandas", "hydra-core"]},
               inputs="causal forward-fill, leading gaps zero",
               labels="unfilled observations", quantiles=[i / 10 for i in range(1, 10)])
    if config.model.name in {"toto", "timestral"}:
        package = "toto-2" if config.model.name == "toto" else "timestral"
        run["packages"][package] = importlib.metadata.version(package)
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    if config.experiment.plot:
        from .plot import plot_forecasts
        plot_forecasts(values, times, ids, origins, q, config.data.timezone, output, config.model.get("label", config.model.name))
    print(metrics.to_string(index=False))
    print(f"Saved {run['status']}: {output}")
    return run
