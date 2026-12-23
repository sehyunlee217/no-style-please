"""Past-only lag banks for a matched frozen-Toto correction experiment."""
import numpy as np
import torch
from forecasting.rolling import fill_context

LAGS = (0, 1, 3, 6, 12)  # five-minute samples: 0, 5, 15, 30, 60 minutes


def lag_bank(values, origin, scale, context=4032):
    """Per station: level, five-minute change, pair-observation mask at each lag.

    Slice at the issue time before filling: future observations cannot enter.
    Each station is normalized with its own past-only cached scale.
    """
    history = values[origin-context+1:origin+1]
    if len(history) != context or context <= max(LAGS)+1:
        raise ValueError('Insufficient past context')
    filled = fill_context(history)
    bank = []
    for lag in LAGS:
        at = len(history)-1-lag
        valid = np.isfinite(history[at]) & np.isfinite(history[at-1])
        bank.extend([filled[at]/scale, (filled[at]-filled[at-1])/scale, valid.astype(float)])
    return np.stack(bank, -1).astype('float32')


def local_matrix(graph, shuffled=False, seed=1729):
    """Same/adjacent H3 r8 cells, excluding self; unknown stations use self."""
    matrix = graph['adjacency_r8'].astype('float32').copy()
    np.fill_diagonal(matrix, 0)
    if shuffled:
        permutation = np.arange(len(matrix))
        known = np.flatnonzero(graph['known'])
        permutation[known] = np.random.default_rng(seed).permutation(known)
        matrix = matrix[permutation][:, permutation]
    empty = np.flatnonzero(matrix.sum(1) == 0)
    matrix[empty, empty] = 1
    return matrix / matrix.sum(1, keepdims=True)


def design(cache, banks, graph, variant):
    """40 inputs in every arm: 10 base + 15 self-history + 15 messages."""
    if variant == 'nonspatial':
        messages = banks.copy()  # own lag bank, no other station information
    else:
        matrix = local_matrix(graph, shuffled=variant.startswith('shuffled'))
        source = banks if variant.endswith('lagged') else np.tile(banks[..., :3], (1, 1, 5))
        messages = np.einsum('ij,bjf->bif', matrix, source)
    shape = cache['features'].shape[:3] + (15,)
    return torch.from_numpy(np.concatenate([cache['features'],
        np.broadcast_to(banks[:, :, None], shape),
        np.broadcast_to(messages[:, :, None], shape)], -1).astype('float32'))
