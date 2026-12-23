# Geographic attention and t-PatchGNN

The completed [experiment report](../outputs/geographic_attention_20261105/comparison/RESULTS.md)
contains scores, uncertainty, source provenance and limitations. Its main finding
is a small Toto improvement that mostly persists with shuffled coordinates; a
geography-specific benefit is not established. The scratch-trained t-PatchGNN
baseline produces nearly flat within-day forecasts under the initial budget.

## Code walkthrough

1. `models/geographic_attention.py`: convert station coordinates to relative
   east/north offsets and distance; inject a zero-initialized learned bias into
   Toto's existing variate attention. The pretrained model stays frozen.
2. `models/tpatchgnn.py`: load the pinned official model with CPU/import fixes;
   pack actual observations and masks into six-hour patches. Normalize only from
   each window's past. This model learns its own graph; geography is not supplied.
3. `training/geographic_comparison.py`: create chronological windows, train three
   seeds, select checkpoints using validation only, then evaluate the following
   test period. Geographic training uses WQL; point-model training uses normalized
   MSE and selection uses validation MAE.
4. `configs/geographic_comparison.yaml` and `scripts/train_geographic_comparison.py`:
   Hydra configuration and entry point. Data/split paths inherit the spatial pilot.

The frozen-prefix cache is specific to the 4M architecture's single final
variate-attention layer. Cached/full forecasts and gradients were checked; test
inference runs the full native model. Do not reuse this cache for other Toto sizes
without checking their layer order and dependencies.

Outputs are in `outputs/geographic_attention_20261105` and
`outputs/tpatchgnn_20261105`. Each contains the pinned plan, source hashes/snapshots,
validation histories, selected model state, metrics and saved test predictions.
