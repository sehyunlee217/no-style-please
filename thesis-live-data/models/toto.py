"""Toto 2: jointly forecast stations, or batch independent one-station series."""

import numpy as np
import torch

from .checkpoint import resolve_checkpoint


class TotoPredictor:
    def __init__(self, model, checkpoint, config, horizon):
        self.model = model.to(config.device).eval().requires_grad_(False)
        self.checkpoint = str(checkpoint)
        self.config, self.horizon = config, horizon
        self.parameter_count = sum(p.numel() for p in model.parameters())

    @torch.inference_mode()
    def predict(self, context):
        independent = self.config.station_mode == "independent"
        batch = self.config.batch_size if independent else context.shape[1]
        outputs = []
        for start in range(0, context.shape[1], batch):
            stations = context[:, start:start + batch].T
            array = stations[:, None] if independent else stations[None]
            target = torch.as_tensor(array.copy(), dtype=torch.float32, device=self.config.device)
            # Equal IDs allow attention among variates within a batch item.
            q = self.model.forecast(
                {"target": target, "target_mask": torch.ones_like(target, dtype=torch.bool),
                 "series_ids": torch.zeros(target.shape[:2], dtype=torch.long, device=target.device)},
                horizon=self.horizon, has_missing_values=False,
                decode_block_size=self.config.decode_block_size,
            ).cpu().numpy()  # (quantiles, batch, variates, horizon)
            outputs.append(q[:, :, 0].transpose(0, 2, 1) if independent else q[:, 0].transpose(0, 2, 1))
        return np.concatenate(outputs, axis=2)


def build_toto(config, context_steps, prediction_steps):
    from toto2 import Toto2Model

    checkpoint = resolve_checkpoint(config)
    model = Toto2Model.from_pretrained(str(checkpoint))
    return TotoPredictor(model, checkpoint, config, prediction_steps)
