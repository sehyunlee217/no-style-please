"""Differentiable next-day forecast using Toto 2's public forward method."""

import torch


def forecast_with_grad(model, context, horizon):
    """(batch, stations, history) -> (9, batch, stations, horizon).

    All future input values are zero and hidden by the contiguous-patch mask.
    A patch at position i predicts patch i+1, so the first output comes from
    the final context patch. This matches native single-block forecast().
    """
    patch = model.config.patch_size
    if context.shape[-1] % patch or horizon % patch or model.config.num_output_patches != 1:
        raise ValueError("This trainer requires patch-aligned history/horizon and one output patch")
    full = torch.cat([context, context.new_zeros(*context.shape[:-1], horizon)], dim=-1)
    cpm = torch.ones_like(full, dtype=torch.bool)
    cpm[..., -horizon:] = False
    result = model(target=full, target_mask=torch.ones_like(full, dtype=torch.bool),
                   cpm_mask=cpm, series_ids=torch.zeros(context.shape[:2], dtype=torch.long, device=context.device))
    q = result.quantiles[..., -(horizon // patch + 1):-1, :].flatten(-2)
    q = q.sinh() * result.scale[..., -horizon:] + result.loc[..., -horizon:]
    return q.sort(dim=0).values


def observed_wql(quantiles, target):
    """Nine-quantile pinball loss; never fill or score missing labels."""
    valid = torch.isfinite(target)
    actual = torch.nan_to_num(target)
    mass = actual.abs().masked_fill(~valid, 0).sum()
    if mass <= 0:
        raise ValueError("A training batch needs observed nonzero target mass")
    levels = torch.arange(1, 10, device=target.device, dtype=target.dtype).view(9, 1, 1, 1) / 10
    error = actual[None] - quantiles.clamp_min(0)
    loss = 2 * torch.maximum(levels * error, (levels - 1) * error)
    return loss.masked_fill(~valid[None], 0).sum() / (9 * mass)
