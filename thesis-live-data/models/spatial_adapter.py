"""One mean-message-passing layer correcting a frozen Toto forecast."""

import numpy as np
import torch
from torch import nn


def relations(graph, variant, shuffle_seed=1729):
    """Three equally sized message channels for every ablation."""
    n = len(graph['station_ids'])
    same = graph['membership_r8'] @ graph['membership_r8'].T
    np.fill_diagonal(same, 0)
    local = graph['adjacency_r8']
    choices = {'stationwise': [np.eye(n)] * 3, 'same_cell': [same] * 3,
               'local': [local] * 3,
               'multiscale': [local, graph['adjacency_r7'], graph['adjacency_r6']]}
    matrices = np.stack(choices['multiscale' if variant == 'shuffled' else variant]).astype(np.float32)
    if variant == 'shuffled':
        # Shuffle only located stations; unmapped stations remain unmapped.
        permutation = np.arange(n)
        known = np.flatnonzero(graph['known'])
        permutation[known] = np.random.default_rng(shuffle_seed).permutation(known)
        matrices = matrices[:, permutation][:, :, permutation]
    for matrix in matrices:
        empty = np.flatnonzero(matrix.sum(1) == 0)
        matrix[empty, empty] = 1  # self-only fallback for isolated/unmapped nodes
        matrix /= matrix.sum(1, keepdims=True)
    return matrices


def aggregate_features(features, matrices):
    """features=(days, stations, horizon, features); mean messages are cacheable."""
    x = torch.as_tensor(features)
    messages = [torch.einsum('ij,bjtf->bitf', torch.as_tensor(a), x) for a in matrices]
    return torch.cat([x, *messages], dim=-1)


class SpatialAdapter(nn.Module):
    """Shared node update; a common quantile shift preserves quantile ordering.

    Graph means are computed before this network, algebraically equivalent to
    a mean-aggregation GNN layer. No station-ID embedding is learned.
    """
    def __init__(self, features=10, hidden=32):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(4 * features, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden // 2), nn.GELU(),
                                     nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, quantiles, scale):
        shift = self.network(features).squeeze(-1) * scale
        return quantiles + shift[:, None]  # (days, 9, stations, horizon)
