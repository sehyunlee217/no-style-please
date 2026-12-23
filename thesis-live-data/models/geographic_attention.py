"""Learn geographic biases inside Toto's existing variate attention."""
import numpy as np
import torch
from torch import nn


def relative_geography(coordinates, shuffled=False, seed=1729):
    """East/north offsets in a Toronto local projection; distance in kilometres."""
    coordinates = np.asarray(coordinates).copy()
    known = np.isfinite(coordinates).all(1)
    if shuffled:
        indices = np.flatnonzero(known)
        coordinates[indices] = coordinates[np.random.default_rng(seed).permutation(indices)]
    lat, lon = np.deg2rad(coordinates).T
    xy = np.stack([6371.0088 * lon * np.cos(np.deg2rad(43.65)), 6371.0088 * lat], -1)
    delta = xy[None] - xy[:, None]  # destination minus source
    distance = np.linalg.norm(delta, axis=-1)
    features = np.concatenate([delta / 5., np.log1p(distance)[..., None]], -1)
    valid = known[:, None] & known[None, :]
    return np.nan_to_num(features).astype(np.float32), valid


class GeographicAttention(nn.Module):
    def __init__(self, original, features, valid, hidden=16):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.register_buffer('features', torch.as_tensor(features))
        self.register_buffer('valid', torch.as_tensor(valid))
        self.bias = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, original.config.num_heads))
        nn.init.zeros_(self.bias[-1].weight)
        nn.init.zeros_(self.bias[-1].bias)

    def forward(self, state, seq_ids=None, **kwargs):
        n = self.features.shape[0]
        if state.shape[-2] != n:
            raise ValueError('Coordinate order/count must match the model station axis')
        bias = (self.bias(self.features) * self.valid[..., None]).permute(2, 0, 1)[None]
        mask = kwargs.get('attn_mask')
        if mask is not None:
            if mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=state.dtype).masked_fill(~mask, -torch.inf)
            bias = bias + mask  # Preserve every existing forbidden attention edge.
        kwargs['attn_mask'] = bias.to(state.dtype)
        return self.original(state, seq_ids=seq_ids, **kwargs)


def inject_geography(model, coordinates, shuffled=False, hidden=16):
    model.requires_grad_(False)
    features, valid = relative_geography(coordinates, shuffled)
    modules = []
    for layer in model.transformer.layers:
        if layer.attn.is_variate_layer:
            layer.attn = GeographicAttention(layer.attn, features, valid, hidden)
            modules.append(layer.attn)
    if not modules:
        raise ValueError('No variate attention layers found')
    return modules

@torch.no_grad()
def cache_frozen_tail(model, context, horizon=288):
    """Cache the frozen prefix for Toto 4M's single, final variate layer.

    Only the nine patch states predicting the next day are needed. This is exact
    because the final variate layer mixes stations, not time positions.
    """
    layers=model.transformer.layers
    indices=[i for i in range(len(layers)) if model.transformer._if_variate_layer(i)]
    if indices != [len(layers)-1] or context.shape[0] != 1:
        raise ValueError('Tail cache is restricted to batch-one Toto 4M with one final variate layer')
    count=horizon//model.config.patch_size
    captured={}
    def capture(module,args,kwargs):
        state=args[0]
        captured['state']=state[-count-1:-1].clone()
        mask=kwargs.get('attn_mask')
        captured['mask']=None if mask is None else (mask[-count-1:-1] if mask.shape[0]==state.shape[0] else mask).clone()
    hook=layers[-1].register_forward_pre_hook(capture,with_kwargs=True)
    full=torch.cat([context,context.new_zeros(*context.shape[:-1],horizon)],dim=-1)
    cpm=torch.ones_like(full,dtype=torch.bool);cpm[...,-horizon:]=False
    try:
        result=model(target=full,target_mask=torch.ones_like(full,dtype=torch.bool),cpm_mask=cpm,
                     series_ids=torch.zeros(context.shape[:2],dtype=torch.long))
    finally:
        hook.remove()
    captured['loc']=result.loc[...,-horizon:].clone()
    captured['scale']=result.scale[...,-horizon:].clone()
    return captured


def forecast_cached_tail(model, tail):
    state=model.transformer.layers[-1](tail['state'],attn_mask=tail['mask'])
    state=model.transformer.out_norm(state.permute(1,0,2)[None])
    q=model.output_head(state,q=None).flatten(-2)
    q=q.sinh()*tail['scale']+tail['loc']
    return q.sort(dim=0).values
