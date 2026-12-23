# Run the bike forecasting experiments

The project root now contains `data/`, `models/`, `forecasting/`, `configs/`,
`training/`, `scripts/`, and `tests/`. There is no enclosing Python package directory.
Start with `docs/CODE_WALKTHROUGH.md` to follow the code.

```sh
cd /Users/seunghyunlee/Desktop/thesis-live-data
source ../uni2ts/.venv/bin/activate
python scripts/prepare_data.py
python scripts/run_all.py
```

`run_all.py` runs Moirai 2 Small, Toto 2 4m, and Timestral 5M sequentially,
then writes comparison tables and diagnostic plots. It uses the existing Uni2TS
environment for Moirai and `../uni2ts/.cache/bike_models_venv/` for Toto/Timestral.
The environments differ in PyTorch versions; Hydra is installed in both. Model
packages are imported only when their builder is called. No Moirai 1.1 or TimesFM runs.

The default is the same ten stations and five-minute panel: September 1–October 5, 2025,
with 14 days of context and 21 daily test forecasts for September 15–October 5. Every evening, the next day's
288 values are forecast using the preceding 4,032 actual observations. Weights
remain frozen. Missing inputs are forward-filled within the window, leading gaps
become zero, and missing test labels are never filled.

## Individual runs and Hydra overrides

```sh
python scripts/forecast.py model=moirai2
../uni2ts/.cache/bike_models_venv/bin/python scripts/forecast.py model=toto
../uni2ts/.cache/bike_models_venv/bin/python scripts/forecast.py model=timestral

# Controlled station-mode comparison; Moirai 2 always uses independent stations.
../uni2ts/.cache/bike_models_venv/bin/python scripts/forecast.py \
  --multirun model=toto,timestral model.station_mode=joint,independent

# Inspect settings; smoke test only one origin; sweep history durations.
python scripts/forecast.py --cfg job --resolve
python scripts/forecast.py experiment.max_origins=1
python scripts/forecast.py --multirun experiment.context_days=7,14
```

Toto and Timestral default to joint forecasts over all selected stations. Their
`model.batch_size` limits independent station batches only; it does not split a
joint multivariate panel. Moirai 2 always treats each station as a separate series.

## Data selection

`data/toronto.yaml` controls dates (end exclusive, Toronto time), station selection,
and the sampling grid. `data/download.py` fetches timestamped GitHub snapshots;
`data/prepare.py` places the latest response at/after collection on the requested
grid. It does not turn the original irregular collection into new observations.

```sh
python scripts/prepare_data.py data.download=true data.archive=storage/raw/archive \
  data.start=2025-09-01 data.end=2025-10-06 data.frequency=15min
python scripts/run_all.py data.frequency=15min

# All stations passing the initial-history selection criteria:
python scripts/prepare_data.py data.station_count=null
python scripts/run_all.py data.station_count=null
```

Use identical data overrides in preparation and forecasting. For new dates, also
set `experiment.test_start` and `experiment.test_end`; station selection must finish
before testing. Test days spanning a daylight-saving change are explicitly rejected
by the fixed 24-hour protocol. Cached data/checkpoints are reused by default;
`data.download=true` enables archive fetching and `model.offline=false` enables
fetching the pinned checkpoint. `data.refresh=true` refreshes an existing Git clone
when downloading. `model.checkpoint=/absolute/path` can select another local checkpoint.

## Outputs and interpretation

Each Hydra run saves `.hydra/`, `config.yaml`, `run.json`, its exact input panel,
`forecasts.npz`, metric tables, and station plots. Comparison outputs include:

- `comparison.csv`: MAE macro, pooled MASE/WQL, parameters, measured inference time.
- `diagnostics.csv`: errors and uncertainty coverage by station/day/hour/lead/regime.
- `weekly_metrics.csv`: MAE, MASE and WQL recomputed for each seven-day evaluation block.
- `largest_errors.csv`: the twenty largest observed errors per model or baseline.
- `diagnostics.png`: station errors, six-hour blocks, and interval coverage.

```sh
python scripts/compare.py outputs/RUN/moirai2 outputs/RUN/toto outputs/RUN/timestral \
  --output outputs/RUN/comparison
python -m pytest -q
```

The comparison requires completed runs with an identical evaluation protocol.
Do not pass a partial smoke test to it. Additional shared Hydra settings can be
passed to `run_all.py`; use `forecast.py` for model-specific settings.
Existing work remains under `legacy/`; previous result folders are untouched.

## Three-week evaluation

The current default uses 14 days of rolling history, a one-day horizon, and three
weeks of evaluation. To reproduce the earlier one-week run, pass
`data.end=2025-09-22` to preparation and forecasting. Changing the test duration
does not change the one-day forecast horizon. Existing run folders retain their
original configurations and results.

After `run_all.py`, overlay all station forecasts with:

```sh
python scripts/plot_comparison.py outputs/RUN/moirai2 outputs/RUN/toto outputs/RUN/timestral \
  --output outputs/RUN/comparison
```

## Frozen model-size comparison

The pinned `timestral_28m` and `timestral_123m` configs inherit the same inference
settings as `timestral` (5M). Run them together with the same joint station mode:

```sh
python scripts/run_all.py --models timestral,timestral_28m,timestral_123m
```

This runner starts a separate process per checkpoint. Use it for the reported
peak-process-memory comparison: a Hydra multirun in one process retains a shared
memory high-water mark across jobs. `peak_process_rss_mib` includes imports,
checkpoint loading, inference and scoring before plotting; it is not model-only
memory. `median_inference_seconds` excludes loading and preprocessing, and
`load_seconds` records loading separately. Measurements are observations from
one local run, not a repeated hardware benchmark.

Reports identify each checkpoint by its model label and station mode. The
November 4 size comparison is in `outputs/timestral_sizes_20261104/`. All three
models remain frozen; no fine-tuning or larger-model station-mode search was run.

## Toto sizes and Moirai checkpoint availability

```sh
python scripts/run_all.py --models toto,toto_22m,toto_313m
```

These configs use pinned Toto 2.0 checkpoints at 4M, 22M and 313M, with identical
joint-station inference, context, horizon and decoding settings. Each checkpoint
runs in a fresh process for resource measurements. The official family also has
1B and 2.5B checkpoints; those are outside this three-size local comparison.

As checked on November 4, 2026, Salesforce lists only `moirai-2.0-R-small` for
Moirai 2.0. The Base and Large checkpoints are from Moirai 1.0/1.1, and the MoE
models are a different architecture. They are not substitutes for a Moirai 2.0
size comparison. Moirai 1.1 remains excluded as previously requested.

Sources: [official Moirai collection](https://huggingface.co/collections/Salesforce/moirai-r-models),
[official Toto collection](https://huggingface.co/collections/Datadog/toto-20).

## Fine-tune Toto 2 Small

This is a custom full-weight trainer built on Toto 2's public differentiable
`forward()`, not an official Toto fine-tuning recipe. The released package's
forecast method disables gradients. `models/toto_training.py` recreates its
single-block forecast using `forward()`; the trainer checks numerical agreement
with native inference on a real input before optimizing.

```sh
# Preserve the existing benchmark snapshots while extending the raw archive.
../uni2ts/.venv/bin/python scripts/prepare_data.py data.download=true \
  data.start=2025-06-17 data.end=2025-10-06
../uni2ts/.venv/bin/python scripts/prepare_data.py --config-name finetune

../uni2ts/.cache/bike_models_venv/bin/python scripts/finetune.py \
  hydra.run.dir=outputs/MY_FINETUNE

# Run only after checkpoint selection is complete.
../uni2ts/.cache/bike_models_venv/bin/python scripts/forecast.py model=toto \
  model.checkpoint="$PWD/outputs/MY_FINETUNE/checkpoint" \
  model.label=Toto-2.0-4M-finetuned hydra.run.dir=outputs/MY_FINETUNE/test
```

The fixed ten-station cohort is inherited from the earlier benchmark. June 17–30
supplies initial context; training labels span July 1–August 31, validation labels
September 1–14, and test labels September 15–October 5. The training panel ends
before any test target. Training origins are three hours apart; validation and
test origins are daily. Every forecast uses 14 days of actual history to predict
one day. Missing targets never contribute to the loss. Station 7005 is absent from early
snapshots and returns during August; its earlier targets remain missing. Fixed
station availability is checked over the pre-validation period (`selection_days=76`).

`configs/training/toto.yaml` specifies two learning rates (1e-5, 5e-5), 300 updates
each, batch size 2, AdamW, and gradient clipping. Each trial resets pretrained
weights and the sampled-window order. Every 75 updates, the trainer measures
validation WQL using native inference. It selects the best positive-step trained
checkpoint across trials; baseline validation scores are retained separately.
A trained checkpoint can be worse than the baseline, and that remains a valid
negative result. No settings are selected using test scores. The current helper
requires history and horizon lengths divisible by Toto's 32-step patch size.

Outputs include `config.yaml`, the exact training panel and metadata,
`history.jsonl`, `selection.json`, baseline/selected validation forecasts,
`checkpoint/`, and `training_run.json` with data/weight/code hashes and runtime.
The selected weights remain frozen throughout testing: this is offline
fine-tuning, not continuous online adaptation. Reuse the comparison and plot
scripts above with the new test directory and the original frozen-model runs.

Because the existing test period has already been inspected in earlier work,
this is an exploratory comparison. A fresh future holdout and repeated seeds
are needed before making a general claim that small tuned models beat large ones.

## More historical data at a matched training budget

`configs/training/toto_longer.yaml` extends the pilot to 1,500 updates at 5e-5,
with validation every 150 updates. `data=toronto_training_extended` uses March 18
onward, supplying 14 days of initial context before April 1 training targets.
The default training start remains July 1; override it explicitly for the expanded arm:

```sh
../uni2ts/.cache/bike_models_venv/bin/python scripts/finetune.py \
  training=toto_longer hydra.run.dir=outputs/NEW/recent
../uni2ts/.cache/bike_models_venv/bin/python scripts/finetune.py \
  training=toto_longer data=toronto_training_extended training.train_start=2025-04-01 \
  hydra.run.dir=outputs/NEW/expanded
```

Prepare the expanded panel first using `scripts/prepare_data.py --config-name finetune
 data=toronto_training_extended` after fetching the necessary raw snapshots. Both
arms validate on September 1–14. The later evaluation uses `data=toronto_holdout`
and `experiment.test_start=2025-10-06`; prepare that panel separately. Use both
of these overrides for every comparator, including the frozen models.

The November 4 expanded-data study is saved in `outputs/toto_more_data_20261104/`.
Its `plan.json` records the protocol before training, and `test_selection.json`
records the preferred arm before evaluating the October 6–26 test period.
Malformed archived API responses are now recorded in panel metadata under
`rejected_snapshot_files` and treated as missing observations.
