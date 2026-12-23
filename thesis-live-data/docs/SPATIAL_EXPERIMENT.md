# H3 relationships for station forecasting

Research question: **Does hierarchical spatial structure improve the accuracy and data efficiency of a small pretrained time-series model?**

The target stays the number of rentable bikes at each station. Keep the existing
14-day input and daily 24-hour forecast schedule. Adding a graph changes which
station information is shared, not the target or forecast horizon.

## Completed pilot

The first adapter experiment is now complete: [results and limitations](../outputs/spatial_adapter_20261105/RESULTS.md).
It compared stationwise, same-cell, local, multiscale and shuffled relations with
three seeds each. Correct H3 relations did not provide a clear improvement over
the matched stationwise adapter in this pilot. This used unverified current-location
proxies and an already-inspected test period; it is not a confirmatory backtest.

The implemented adapter uses cached frozen Toto forecasts and past-only temporal
features. It averages features along each relation, then applies a shared MLP to
predict a common shift of all nine quantiles. It has 1,857 trainable parameters.
Toto weights stay frozen. Files: `models/spatial_adapter.py`, `training/spatial.py`,
`scripts/train_spatial.py`, `configs/spatial_experiment.yaml`.

Prepare earlier history for the established cohort with `scripts/prepare_spatial_data.py`.
The explicit `allow_empty_stations` option preserves unobserved stations as NaNs;
it never creates training labels. Two stations (7058, 7099) lack earlier observations.

## Graph construction

`data/spatial.py` builds relationships in exactly the forecast panel's station order.
`scripts/build_graph.py` is a Hydra entry point using `configs/spatial_graph.yaml`.
It saves arrays, metadata provenance and a three-panel geographic plot. It does
not change any forecasting model or produce new forecast scores.

This follows the existing `city_bike` project's resolution-8 indexing, using
`h3.latlng_to_cell(lat, lon, 8)`. That project's metadata also stores location
versions, which should be used for dated forecasting experiments.

| Relation | Meaning | Intended use |
|---|---|---|
| Resolution 8 local edges | Same cell or one adjacent cell; symmetric, no self edges | Exchange nearby station features, including across cell boundaries |
| Resolution 7 membership | Share a logical parent of the resolution-8 cell | Pool and broadcast area-level features |
| Resolution 6 membership | Share a larger logical parent | Pool and broadcast broader spatial features |

These are grid-defined areas, not administrative neighborhoods or known trip
connections. Geographic proximity need not imply predictive influence. Parent
cells are derived with `cell_to_parent`, not by independently reindexing coordinates.
H3 has exact logical ancestry but approximate geometric containment, so a station
can lie outside the drawn polygon of its logical parent. H3 strings are categorical
IDs: do not feed their integer encodings as continuous input features.

`graph.npz` contains:

- `station_ids`, `coordinates` (latitude, longitude), `known` in panel order.
- `adjacency_r8`: local binary station graph, without self loops.
- `adjacency_r7`, `adjacency_r6`: same-parent station graphs, without self loops.
- `membership_r*`: station-by-cell one-hot membership, zero for missing locations.
- `pool_r*`: cell-by-station weights for equally weighted feature means.
- `cells_r*`, `cell_ids_r*`: per-station assignments and ordered cell identifiers.

For node representations `H`, `pool_r7 @ H` gives area features; multiplying by
`membership_r7` broadcasts those features back to stations. This avoids materializing
all station-to-station connections inside large cells. Learned transformations and
gates would determine how much local and regional information each station uses.
Keep a self/temporal path for unmapped or isolated nodes. For raw series with missing
observations, pooling must explicitly mask and renormalize at each time step; the
static weights alone do not handle NaNs or establish complete area inventories.

## Current map and limits

The initial run uses today's public GBFS station information with the existing
100-station panel. It maps 95 stations. IDs 7009, 7012, 7022, 7047 and 7083 are absent
from that feed. Their coordinates remain unknown, and their spatial edges and
memberships are zero. The panel's station order and all 100 rows are preserved.

The panel covers September–October 2025; current metadata is dated November 2026.
Station IDs alone do not establish that coordinates were unchanged. This graph is
an exploratory illustration, **not a verified historical graph**. The manifest
records this explicitly, source timestamp and file hashes. Before scoring a spatial
model, obtain station metadata valid at each forecast date (and resolve relocations
and the five missing stations). Do not silently use current locations as historical
ground truth. The snapshot archive used for availability has station status only.

Reproduce the exploratory map from the project root:

```bash
../uni2ts/.venv/bin/python scripts/build_graph.py spatial.allow_missing=true
```

Override `spatial.metadata` for another saved GBFS station-information document or
a JSON list with one version per station. Missing coordinates fail by default.
The script always labels its output exploratory; historical validation is a separate
data audit. Install the optional dependency with `pip install -e '.[spatial]'`.

## Proposed model and controlled experiment

The current Toto joint adapter allows cross-station attention already, but receives
no coordinates or H3 relations. The hypothesis is that explicit spatial structure
helps beyond the relationships Toto can infer from time series alone.

Start with a small residual spatial adapter on top of the existing 4M predictor.
Encode each station's past and its base forecast using shared weights. Exchange
features along local edges and through parent-cell pooling, then produce a correction
for each station and forecast horizon. Initialize the correction at zero. Freeze
the temporal backbone first to measure the cost and benefit of the adapter. Preserve
ordered quantiles and evaluate with the same missing-target masks and WQL definition.
This describes the broader design; the completed pilot above implements a single
mean-message layer over raw temporal features, followed by a shared node-update MLP.

Compare under the same station set, train/validation/test dates and tuning budget:

1. Frozen 4M, 22M and 313M baselines.
2. Fine-tuned 4M without geography, trained on the same stations as the spatial model.
3. 4M plus a stationwise adapter with no message passing (extra-parameter control).
4. 4M plus the local resolution-8 graph.
5. 4M plus local and resolution-7/6 hierarchical relationships.
6. The same graph model with station-to-location assignments shuffled (preserves
   graph topology/degree distribution while removing correct geography), and a
   distance-neighbor graph to test whether H3 hierarchy itself is useful.

Report station MAE/MASE, WQL, training time, inference time and trainable parameter
count. Compare gains by station, daily forecast origin and lead time. Repeat training
with several seeds and use paired day/block uncertainty estimates. Select graph
scales and hyperparameters using validation only; use a new held-out period for
confirmatory claims, since the current test period has already been inspected.

The existing fine-tuned 4M checkpoint was trained on **10 stations**, then tested on
100. Training a graph model on 100 while retaining that baseline would mix gains
from geography with gains from additional training stations. Separate seen-station
and unseen-station transfer evaluations if transfer is part of the research question.

Later, add directed trip-flow edges from training-period departures/arrivals. Those
capture mobility connections that H3 misses. Use only trip data published and
available before each forecast origin in a live replay. Do not estimate edges or
correlations using future test targets. More graph layers and scales can also hurt
by mixing unrelated stations; improvement must be measured.

## Related work and thesis scope

- [H3 documentation](https://h3geo.org/docs/): hierarchy and logical versus geometric containment.
- [OpenCity](https://arxiv.org/abs/2408.10269): a pretrained spatiotemporal traffic model combining Transformers and GNNs.
- [UniST](https://arxiv.org/abs/2402.11838): a pretrained universal urban spatiotemporal prediction framework.
- [Graph WaveNet](https://arxiv.org/abs/1906.00121): a task-trained spatiotemporal model with adaptive graph dependencies; a possible conventional graph baseline.

Graph and spatiotemporal foundation models do exist, but their supported targets,
inputs and horizons must be checked before treating them as drop-in bike-availability
baselines. A GNN trained only on Toronto would be a task-specific spatial model,
not automatically a foundation model. Reusing a pretrained time-series backbone
with a spatial adapter keeps the thesis about efficient adaptation. H3 plus a GNN
alone is not a novelty claim; the controlled evidence and failure analysis matter.

## Direct attention and t-PatchGNN follow-up

See [the completed follow-up](GEOGRAPHIC_ATTENTION_RESULTS.md) for learned
geographic attention inside Toto and the official t-PatchGNN scratch baseline.
