"""H3 station relationships; array rows always follow the forecast panel order."""

import h3
import numpy as np


def build_graph(station_ids, metadata, resolution=8, parents=(7, 6), rings=1):
    """Local same/neighbor-cell edges plus logical parent-cell memberships.

    Unknown coordinates stay unmapped, with zero graph edges and memberships.
    H3 IDs are categorical identifiers, never numerical model features.
    """
    if not 0 <= resolution <= 15 or rings < 0:
        raise ValueError("Require H3 resolution 0..15 and nonnegative rings")
    levels = [resolution, *parents]
    if levels != sorted(set(levels), reverse=True) or min(levels) < 0:
        raise ValueError("Parent resolutions must be distinct, descending and coarser")
    ids = list(map(str, station_ids))
    if len(set(ids)) != len(ids):
        raise ValueError("Station IDs must be unique")
    rows = {str(row['station_id']): row for row in metadata}
    if len(rows) != len(metadata):
        raise ValueError("Provide one metadata version per station, valid for the chosen date")
    coords = np.full((len(ids), 2), np.nan)
    for i, sid in enumerate(ids):
        row = rows.get(sid, {})
        lat, lon = row.get('lat'), row.get('lon')
        if lat is not None and lon is not None:
            if not (np.isfinite(lat) and np.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Invalid coordinates for station {sid}")
            coords[i] = lat, lon
    known = np.isfinite(coords).all(axis=1)
    base = [h3.latlng_to_cell(*xy, resolution) if ok else '' for xy, ok in zip(coords, known)]
    arrays = {'station_ids': np.array(ids), 'coordinates': coords, 'known': known}
    for level in levels:
        # Derive parents from the base cell: preserve logical hierarchy exactly.
        cells = [h3.cell_to_parent(cell, level) if cell else '' for cell in base]
        unique = sorted(set(cells) - {''})
        membership = np.array([[cell == other for other in unique] for cell in cells], dtype=np.float32)
        adjacency = np.zeros((len(ids), len(ids)), dtype=np.float32)
        if level == resolution:
            neighbors = {cell: set(h3.grid_disk(cell, rings)) for cell in unique}
            for i, cell in enumerate(cells):
                if cell:
                    adjacency[i] = [other in neighbors[cell] for other in cells]
        else:
            adjacency = membership @ membership.T
        np.fill_diagonal(adjacency, 0)
        arrays[f'cells_r{level}'] = np.array(cells)
        arrays[f'cell_ids_r{level}'] = np.array(unique)
        arrays[f'membership_r{level}'] = membership
        # pool @ node_features gives an equally weighted mean for each occupied cell.
        arrays[f'pool_r{level}'] = membership.T / np.maximum(membership.sum(axis=0)[:, None], 1)
        arrays[f'adjacency_r{level}'] = adjacency
    return arrays
