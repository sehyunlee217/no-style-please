"""Small, fixed-budget Toto 2 fine-tuning; select weights on validation only."""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.prepare import grid_seconds
from data.training_windows import make_batch, window_origins
from forecasting.experiment import file_sha256
from forecasting.metrics import compute_metrics, seasonal_scale
from models.checkpoint import resolve_checkpoint
from models.toto_training import forecast_with_grad, observed_wql


def native_forecast(model, context, horizon):
    return model.forecast(
        {"target": context, "target_mask": torch.ones_like(context, dtype=torch.bool),
         "series_ids": torch.zeros(context.shape[:2], dtype=torch.long, device=context.device)},
        horizon=horizon, has_missing_values=False, decode_block_size=0)


@torch.no_grad()
def validate(model, values, origins, context, horizon, device):
    model.eval()
    predictions, truth, scales = [], [], []
    for origin in origins:
        x, y = make_batch(values, [origin], context, horizon)
        q = native_forecast(model, torch.as_tensor(x, device=device), horizon)
        predictions.append(q[:, 0].permute(0, 2, 1).cpu().numpy())
        truth.append(y[0].T)
        scales.append(seasonal_scale(values[origin-context+1:origin+1], horizon)[0])
    predictions, truth = np.stack(predictions), np.stack(truth)
    return compute_metrics(truth, predictions, np.stack(scales)), predictions, truth


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def finetune(config, output):
    from safetensors.torch import save_model
    from toto2 import Toto2Model

    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["training_run.json", "history.jsonl"]):
        raise FileExistsError("Use a new output directory to preserve earlier training")
    cfg, device = config.training, config.model.device
    if config.model.name != "toto" or config.model.station_mode != "joint" or config.model.decode_block_size != 0:
        raise ValueError("This recipe uses joint Toto 2 with native single-block decoding")
    dates = [pd.Timestamp(cfg[k], tz=config.data.timezone) for k in
             ["train_start", "train_end", "validation_start", "validation_end", "test_start"]]
    if not (dates[0] < dates[1] <= dates[2] < dates[3] <= dates[4]):
        raise ValueError("Training, validation and test must be chronological and disjoint")
    panel = Path(config.data.panel)
    metadata = json.loads(panel.with_suffix(".json").read_text())
    expected = OmegaConf.to_container(config.data, resolve=True)
    for key in ["start", "end", "timezone", "frequency", "station_ids", "max_age_minutes"]:
        if metadata["data"][key] != expected[key]:
            raise ValueError(f"Prepared panel differs from data.{key}")
    with np.load(panel) as data:
        values, times, ids = (data[k].copy() for k in ["values", "times", "station_ids"])
    step = grid_seconds(config.data.frequency)
    if not np.all(np.diff(times) == step) or times[-1] >= dates[4].timestamp():
        raise ValueError("Training panel must be regular and end before test targets")
    context, horizon = (int(days * 86400 // step) for days in [cfg.context_days, cfg.forecast_days])
    stride = int(cfg.origin_stride_hours * 3600 // step)
    train = window_origins(times, cfg.train_start, cfg.train_end, config.data.timezone, context, horizon, stride)
    validation = window_origins(times, cfg.validation_start, cfg.validation_end, config.data.timezone, context, horizon, horizon)
    train = np.array([o for o in train if np.isfinite(values[o+1:o+horizon+1]).mean() >= cfg.min_target_fraction])
    if not len(train) or cfg.selection_metric != "wql_pooled":
        raise ValueError("Need usable training windows and validation WQL selection")
    OmegaConf.save(config, output / "config.yaml", resolve=True)
    shutil.copyfile(panel, output / "training_panel.npz")
    shutil.copyfile(panel.with_suffix(".json"), output / "training_panel.json")
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    base = Path(resolve_checkpoint(config.model))
    model = Toto2Model.from_pretrained(str(base)).to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    x, _ = make_batch(values, train[:1], context, horizon)
    x = torch.as_tensor(x, device=device)
    with torch.no_grad():
        expected_q = native_forecast(model, x, horizon)
        actual_q = forecast_with_grad(model, x, horizon)
        torch.testing.assert_close(actual_q, expected_q, rtol=1e-5, atol=1e-5)
        parity_error = float((actual_q - expected_q).abs().max())
    baseline, baseline_q, truth = validate(model, values, validation, context, horizon, device)
    np.savez_compressed(output / "validation_baseline.npz", quantiles=baseline_q, truth=truth, origins=validation)
    print(f"{len(train)} training windows; {len(validation)} validation days; baseline validation WQL={baseline['wql_pooled']:.6f}", flush=True)
    best = None
    checkpoint = output / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    for rate in cfg.learning_rates:
        # Reset weights AND sampled-window order for a comparable learning-rate trial.
        torch.manual_seed(config.seed)
        rng = np.random.default_rng(config.seed)
        model = Toto2Model.from_pretrained(str(base)).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=cfg.weight_decay)
        for iteration in range(1, cfg.steps + 1):
            x, y = make_batch(values, rng.choice(train, cfg.batch_size), context, horizon)
            x, y = (torch.as_tensor(a, device=device) for a in [x, y])
            optimizer.zero_grad(set_to_none=True)
            loss = observed_wql(forecast_with_grad(model, x, horizon), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            record = dict(learning_rate=float(rate), step=iteration, loss=float(loss.detach()),
                          gradient_norm=float(norm), elapsed_seconds=time.perf_counter()-started)
            if iteration % cfg.log_every == 0:
                print(f"lr={rate:g} step={iteration}/{cfg.steps} train WQL={record['loss']:.6f}", flush=True)
            if iteration % cfg.validate_every == 0 or iteration == cfg.steps:
                metrics, q, truth = validate(model, values, validation, context, horizon, device)
                record["validation"] = metrics
                print(f"  validation WQL={metrics['wql_pooled']:.6f}, MAE={metrics['mae_macro']:.4f}", flush=True)
                if best is None or metrics[cfg.selection_metric] < best["validation"][cfg.selection_metric]:
                    best = dict(learning_rate=float(rate), step=iteration, validation=metrics)
                    shutil.copyfile(base / "config.json", checkpoint / "config.json")
                    save_model(model, str(checkpoint / "model.safetensors"))
                    np.savez_compressed(output / "validation_best.npz", quantiles=q, truth=truth, origins=validation)
                    write_json(output / "selection.json", best)
                model.train()
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    # Check the saved artifact, not just the in-memory training model.
    del optimizer, model
    selected = Toto2Model.from_pretrained(str(checkpoint)).to(device).eval()
    reloaded, _, _ = validate(selected, values, validation, context, horizon, device)
    np.testing.assert_allclose(reloaded["wql_pooled"], best["validation"]["wql_pooled"], rtol=1e-6)
    original = Toto2Model.from_pretrained(str(base)).to(device)
    delta = sum(float((a.detach()-b.detach()).double().square().sum())
                for a, b in zip(selected.parameters(), original.parameters())) ** 0.5
    if not delta > 0:
        raise AssertionError("Selected weights did not change")
    run = dict(status="complete", recipe="Custom full-weight Toto 2 fine-tuning; not an official trainer",
               parameters=parameters, training_windows=len(train), validation_days=len(validation),
               station_ids=ids.tolist(), context_steps=context, forecast_steps=horizon,
               protocol=OmegaConf.to_container(cfg, resolve=True), baseline_validation=baseline,
               selected=best, weight_change_l2=delta, forward_parity_max_error=parity_error,
               total_steps=int(cfg.steps*len(cfg.learning_rates)), total_seconds=time.perf_counter()-started,
               base_checkpoint=str(base), checkpoint=str(checkpoint),
               base_checkpoint_sha256=file_sha256(base / "model.safetensors"),
               checkpoint_sha256=file_sha256(checkpoint / "model.safetensors"),
               panel_sha256=file_sha256(panel), torch_version=torch.__version__,
               source_sha256={str(p.relative_to(Path(__file__).parents[1])): file_sha256(p) for p in
                              [Path(__file__), Path(__file__).parents[1]/"models/toto_training.py",
                               Path(__file__).parents[1]/"data/training_windows.py"]})
    write_json(output / "training_run.json", run)
    print(f"Selected lr={best['learning_rate']:g}, step={best['step']}; checkpoint: {checkpoint}", flush=True)
    return run
