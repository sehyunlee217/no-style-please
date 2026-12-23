"""Load Moirai 2 and adapt independent station batches to shared forecast shapes."""

import sys
import math
from pathlib import Path

import numpy as np
import torch
from .checkpoint import resolve_checkpoint


class Moirai2Predictor:
    def __init__(self, model, checkpoint, batch_size, device):
        self.model = model.to(device).eval().requires_grad_(False)
        self.checkpoint = str(checkpoint)
        self.batch_size = batch_size
        self.device = device
        self.parameter_count = sum(p.numel() for p in model.parameters())

    @torch.inference_mode()
    def predict(self, context):
        """(history, stations) -> (9 quantiles, future steps, stations)."""
        outputs = []
        for start in range(0, context.shape[1], self.batch_size):
            # Each station is a separate batch item: no cross-station attention.
            array = context[:, start:start + self.batch_size].T[:, :, None].copy()
            target = torch.as_tensor(array, dtype=torch.float32, device=self.device)
            result = self.model(
                past_target=target,
                past_observed_target=torch.ones_like(target, dtype=torch.bool),
                past_is_pad=torch.zeros(target.shape[:2], dtype=torch.bool, device=self.device),
            )
            outputs.append(result.cpu().numpy().transpose(1, 2, 0))
        return np.concatenate(outputs, axis=2)


def build_moirai2(config, context_steps, prediction_steps):
    if config.station_mode != "independent":
        raise ValueError("Moirai 2 uses independent station forecasts")
    # This project uses the user's local Uni2TS checkout, not a copied architecture.
    source = Path(config.source_dir).resolve()
    if not (source / "uni2ts").is_dir():
        raise FileNotFoundError(f"Set model.source_dir to the Uni2TS src directory: {source}")
    sys.path.insert(0, str(source))
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    checkpoint = resolve_checkpoint(config)
    module = Moirai2Module.from_pretrained(str(checkpoint))
    tokens = math.ceil(context_steps / module.patch_size) + math.ceil(prediction_steps / module.patch_size)
    if tokens > module.max_seq_len:
        raise ValueError("Context plus forecast exceeds this checkpoint's positional capacity; shorten context or use a coarser grid")
    if config.batch_size < 1:
        raise ValueError("model.batch_size must be positive")
    model = Moirai2Forecast(module=module, context_length=context_steps,
                           prediction_length=prediction_steps, target_dim=1,
                           feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
    return Moirai2Predictor(model, checkpoint, config.batch_size, config.device)
