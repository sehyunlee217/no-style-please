"""Build and plot station relationships without modifying any forecast results."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h3
import hydra
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.spatial import build_graph


def plot_graph(graph, levels, output, date):
    xy = graph['coordinates'][:, ::-1]  # plotting longitude, latitude
    known = graph['known']
    fig, axes = plt.subplots(1, len(levels), figsize=(17, 6), sharex=True, sharey=True)
    for ax, level in zip(np.atleast_1d(axes), levels):
        cells = graph[f'cell_ids_r{level}']
        colors = plt.get_cmap('tab20', max(len(cells), 1))
        for i, cell in enumerate(cells):
            boundary = [(lon, lat) for lat, lon in h3.cell_to_boundary(str(cell))]
            ax.add_patch(Polygon(boundary, facecolor=colors(i), edgecolor='#9aa7b1', alpha=.17))
        edge = graph[f'adjacency_r{level}']
        a, b = np.where(np.triu(edge, 1))
        # Show edges only at the local scale; parent cliques obscure the map.
        if level == levels[0]:
            ax.add_collection(LineCollection(np.stack([xy[a], xy[b]], axis=1), colors='#758fa5', linewidths=.55, alpha=.4))
        for i, cell in enumerate(cells):
            selected = graph[f'cells_r{level}'] == cell
            ax.scatter(*xy[selected].T, s=24, color=colors(i), edgecolors='white', linewidths=.4, zorder=3)
        relation = 'Same or adjacent cell' if level == levels[0] else 'Shared logical parent'
        ax.set_title(f'Resolution {level} | {len(cells)} occupied cells\n{relation}', fontsize=12)
        ax.set_xlabel('Longitude')
        ax.set_aspect(1 / np.cos(np.deg2rad(np.nanmean(xy[:, 1]))))
        ax.grid(alpha=.12)
        ax.ticklabel_format(useOffset=False)
    axes[0].set_ylabel('Latitude')
    # Same bounds at every scale, including the coarsest parent-cell outlines.
    axes[0].autoscale_view()
    fig.suptitle(f'H3 relationships for {known.sum()} of {len(known)} benchmark stations', fontsize=18, y=.98)
    fig.text(.5, .025, f'Metadata dated {date}; exploratory geography, not a historical forecast result.\n'
             f'{(~known).sum()} stations unmapped. Parent cells are logical groups; child boundaries need not fit inside them.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .18, 1, .91))
    fig.savefig(output / 'station_relationships.png', dpi=180)
    plt.close(fig)


@hydra.main(version_base='1.3', config_path='../configs', config_name='spatial_graph')
def main(config):
    cfg = config.spatial
    panel = Path(config.data.panel)
    source = Path(cfg.metadata)
    payload = json.loads(source.read_text())
    rows = payload['data']['stations'] if isinstance(payload, dict) else payload
    with np.load(panel, allow_pickle=False) as data:
        graph = build_graph(data['station_ids'], rows, cfg.resolution, list(cfg.parents), cfg.rings)
    missing = graph['station_ids'][~graph['known']].tolist()
    if missing and not cfg.allow_missing:
        raise ValueError(f'Missing coordinates for {missing}; spatial.allow_missing=true is for exploratory maps only')
    if not graph['known'].any():
        raise ValueError('No station coordinates matched the panel')
    output = Path(HydraConfig.get().runtime.output_dir)
    levels = [cfg.resolution, *cfg.parents]
    np.savez_compressed(output / 'graph.npz', **graph)
    stations = []
    for i, sid in enumerate(graph['station_ids']):
        stations.append(dict(station_id=str(sid), panel_index=i,
            coordinates=graph['coordinates'][i].tolist() if graph['known'][i] else None,
            cells={str(r): str(graph[f'cells_r{r}'][i]) or None for r in levels}))
    updated = payload.get('last_updated') if isinstance(payload, dict) else None
    date = datetime.fromtimestamp(updated, timezone.utc).isoformat() if isinstance(updated, (int, float)) else str(updated)
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
        panel=str(panel), panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
        metadata=str(source), metadata_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source=cfg.source, source_last_updated=updated, h3_version=h3.__version__,
        config=OmegaConf.to_container(cfg, resolve=True), missing_station_ids=missing,
        historical_locations_verified=False, purpose='Exploratory graph only; not used for forecast evaluation',
        levels={str(r): dict(cells=len(graph[f'cell_ids_r{r}']),
            undirected_edges=int(graph[f'adjacency_r{r}'].sum()/2),
            isolated_mapped_stations=int(((graph[f'adjacency_r{r}'].sum(1)==0) & graph['known']).sum())) for r in levels})
    (output / 'stations.json').write_text(json.dumps(stations, indent=2))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    plot_graph(graph, levels, output, date[:10])
    print(json.dumps({'output': str(output), 'missing': missing, 'levels': manifest['levels']}, indent=2))


if __name__ == '__main__':
    main()
