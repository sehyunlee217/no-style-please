"""Timestral: select nine shared quantiles from its native 21-quantile output."""

import numpy as np
import torch

from .checkpoint import resolve_checkpoint


class TimestralPredictor:
    def __init__(self, model, checkpoint, config, horizon):
        self.model, self.config, self.horizon = model, config, horizon
        model.model.eval().requires_grad_(False)
        self.checkpoint = str(checkpoint)
        self.parameter_count = sum(p.numel() for p in model.model.parameters())

    @torch.inference_mode()
    def predict(self, context):
        independent = self.config.station_mode == "independent"
        batch = self.config.batch_size if independent else context.shape[1]
        outputs = []
        for start in range(0, context.shape[1], batch):
            stations = context[:, start:start + batch].T
            array = stations[:, None] if independent else stations[None]
            result = self.model.forecast(array.copy(), prediction_length=self.horizon,
                                         symmetric_averaging=self.config.symmetric_averaging,
                                         clip_nonnegative=self.config.clip_nonnegative)
            # Each selected quantile has shape (batch, variates, horizon).
            q = [result.quantile(i / 10) for i in range(1, 10)]
            outputs.append(np.stack([a[:, 0].T if independent else a[0].T for a in q]))
        return np.concatenate(outputs, axis=2)


def build_timestral(config, context_steps, prediction_steps):
    from timestral import TimestralForecaster

    checkpoint = resolve_checkpoint(config)
    model = TimestralForecaster.from_pretrained(str(checkpoint), device=config.device)
    if context_steps > model.max_context:
        raise ValueError("Requested history exceeds Timestral's context capacity")
    return TimestralPredictor(model, checkpoint, config, prediction_steps)
