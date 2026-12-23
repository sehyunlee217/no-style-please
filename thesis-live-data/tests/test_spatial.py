import h3
import numpy as np
import pytest
from data.spatial import build_graph


def test_neighbors_parents_missing_and_panel_alignment():
    cell = h3.latlng_to_cell(43.65, -79.38, 8)
    adjacent = next(c for c in h3.grid_disk(cell, 1) if c != cell)
    rows = [dict(station_id=sid, lat=xy[0], lon=xy[1]) for sid, xy in
            [('a', h3.cell_to_latlng(cell)), ('b', h3.cell_to_latlng(adjacent))]]
    graph = build_graph(['b', 'unknown', 'a'], rows)
    assert graph['station_ids'].tolist() == ['b', 'unknown', 'a']
    assert graph['known'].tolist() == [True, False, True]
    assert graph['adjacency_r8'][0, 2] == 1
    for r in (8, 7, 6):
        a = graph[f'adjacency_r{r}']
        assert np.array_equal(a, a.T)
        assert not np.diag(a).any() and not a[1].any()
        assert graph[f'cells_r{r}'][2] == h3.cell_to_parent(cell, r)
        np.testing.assert_equal(graph[f'membership_r{r}'].sum(1), [1, 0, 1])
        np.testing.assert_allclose(graph[f'pool_r{r}'].sum(1), 1)
    reordered = build_graph(['a', 'b', 'unknown'], rows)
    np.testing.assert_equal(reordered['adjacency_r8'], graph['adjacency_r8'][[2, 0, 1]][:, [2, 0, 1]])


def test_ambiguous_metadata_and_invalid_hierarchy_rejected():
    row = dict(station_id='a', lat=43.65, lon=-79.38)
    with pytest.raises(ValueError, match='one metadata version'):
        build_graph(['a'], [row, row])
    with pytest.raises(ValueError, match='Parent resolutions'):
        build_graph(['a'], [row], parents=(9,))
