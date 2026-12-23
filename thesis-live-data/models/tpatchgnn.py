"""Run the pinned official t-PatchGNN, with CPU/import compatibility only."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np
import torch


def load_official(repository):
    source = Path(repository) / 'tPatchGNN/model/tPatchGNN.py'
    text = source.read_text()
    # These imports are unused by the official model; avoid its unrelated datasets/Reformer dependencies.
    for line in ('from model.Transformer_EncDec import Encoder, EncoderLayer',
                 'from model.SelfAttention_Family import FullAttention, AttentionLayer',
                 'import lib.utils as utils', 'from lib.evaluation import *'):
        if line not in text:
            raise ValueError('Unexpected upstream source; review compatibility changes')
        text = text.replace(line, '')
    if text.count('.cuda()') != 2:
        raise ValueError('Unexpected upstream CUDA allocations')
    text = text.replace('.cuda()', '.to(args.device)')
    module = ModuleType('_official_tpatchgnn')
    exec(compile(text, str(source), 'exec'), module.__dict__)
    return module.tPatchGNN


def build_tpatchgnn(cfg, stations, device='cpu'):
    args = SimpleNamespace(device=torch.device(device), hid_dim=cfg.hidden,
        ndim=stations, npatch=4032 // cfg.patch_steps, nlayer=1, te_dim=cfg.time_embedding,
        node_dim=10, nhead=1, tf_layer=1, hop=1, outlayer='Linear')
    return load_official(cfg.repository)(args).to(device)


def patch_history(history, patch_steps=72):
    """Pack real observations into six-hour patches; never forward-fill GNN input.

    A station's missing observations remain masked. Each window uses past-only
    station mean/std normalization. Timestamps retain their five-minute positions.
    """
    context, stations = history.shape
    if context != 4032 or context % patch_steps:
        raise ValueError('Expected 14 days at five-minute intervals')
    observed = np.isfinite(history)
    count = observed.sum(0)
    mean = np.divide(np.nansum(history, 0), count, out=np.zeros(stations), where=count > 0)
    variance = np.divide(np.nansum((history-mean)**2, 0), count, out=np.zeros(stations), where=count > 0)
    scale = np.maximum(np.sqrt(variance), 1.)
    patches = context // patch_steps
    mask = observed.reshape(patches, patch_steps, stations)
    length = max(int(mask.sum(1).max()), 1)
    x, times, valid = [np.zeros((patches, length, stations), dtype=np.float32) for _ in range(3)]
    normalized = (history-mean)/scale
    for p in range(patches):
        for s in range(stations):
            offsets = np.flatnonzero(mask[p, :, s])
            indices = p*patch_steps + offsets
            n = len(indices)
            x[p, :n, s] = normalized[indices, s]
            times[p, :n, s] = indices / (context+288-1)
            valid[p, :n, s] = 1
    return x, times, valid, mean.astype(np.float32), scale.astype(np.float32)


def predict_patch(model, packed):
    x, times, mask, mean, scale = [torch.as_tensor(a) for a in packed]
    queries = torch.arange(4032, 4320, dtype=x.dtype)[None] / 4319
    point = model.forecasting(queries, x[None], times[None], mask[None])[0, 0]
    return point * scale + mean  # (288, stations), counts
