# Follow one experiment through the code

Data preparation, model loading, forecasting and training have separate folders. Hydra selects settings; it does not
implement the forecasting algorithm.

## 1. Read the configuration

Start at `configs/config.yaml`. Its defaults combine three files:

- `data/toronto.yaml`: dates, sampling interval, station selection and raw/prepared paths.
- `model/moirai2.yaml`, `model/toto.yaml`, or `model/timestral.yaml`: pinned checkpoint, station mode, and device.
- `experiment/day_ahead.yaml`: history duration, target dates, forecast duration and issue frequency.

For the defaults, one day is 288 five-minute steps, the context is 4,032 steps,
and the 35-day panel has 10,080 rows. These counts are calculated from the sampling
interval; they are not hardcoded throughout the implementation.

## 2. Prepare observations: `data/`

`scripts/prepare_data.py` calls `download_snapshots()` only if `data.download=true`,
then calls `prepare_panel()`.

`download.py` selects timestamped `.tar.xz` files from the requested date interval
in the GitHub repository. It fetches raw observations, not a newly sampled feed.
The Git revision and requested file names are recorded.

`prepare.py` reads each JSON response in memory. For a response collected at 10:02,
the first available five-minute grid point is 10:05. If another response arrives
before that boundary, the later full response wins, including missing stations.
Reported counts must be nonnegative, from installed/renting stations, and fresh
at the grid boundary. The original station `last_reported` is used for freshness.

Station eligibility uses only the configured initial selection period. The saved
`values` array has shape **(timestamps, stations)**, with missing observations as NaN.
`times` contains UTC epoch seconds; display and calendar scheduling use Toronto time.
No missing evaluation target is filled during preparation.

## 3. Read the complete forecast flow

`scripts/forecast.py` receives Hydra's combined configuration and passes it to
`forecasting/experiment.py::run_experiment()`. Read that function top to bottom:

1. Load and validate the panel against the requested data settings.
2. Calculate daily issue indices and history/forecast lengths.
3. Build the model through `models.build_model()`.
4. Save a resolved configuration and a copy of the input panel.
5. Call the rolling forecast loop.
6. Compute metrics and write provenance and plots.

`models/__init__.py` contains a small registry, similar to SAM's model builder.
The active entries are `moirai2`, `toto`, and `timestral`. To add a future model, implement the same
`predict(context)` contract and register its builder; data preparation stays separate.

## 4. Load Moirai 2: `models/moirai2.py`

`build_moirai2()` imports the architecture from your local Uni2TS source and loads
the pinned pretrained weights. This project does not redefine transformer layers.
The underlying implementation is in `../uni2ts/src/uni2ts/model/moirai2/`.

`Moirai2Predictor.predict()` performs the shape conversion:

```text
Prepared history:       (4032, 10)          time × stations
Moirai input:           (10, 4032, 1)       batch × time × one variable
Native model output:    (10, 9, 288)        batch × quantiles × forecast time
Returned predictions:   (9, 288, 10)        quantiles × forecast time × stations
```

Stations are independent batch items. They do not attend to each other. Large
station sets are processed in chunks controlled by `model.batch_size`.
The nine quantiles are 0.1 through 0.9; index 4 is the median.

The network is in evaluation/inference mode and gradients are disabled. There
is no optimizer and no fine-tuning. Input masks are all true because the common
preprocessing has filled missing inputs; this does not test native missing-value handling.

## 5. Understand rolling prediction: `forecasting/rolling.py`

`forecast_origins()` converts the test calendar into issue indices. The first
issue is September 14 at 23:55. It predicts September 15, 00:00 through 23:55.

`run_forecasts()` then slices each history window:

```python
history = values[origin - context_steps + 1 : origin + 1]
context = fill_context(history)
prediction = predictor.predict(context)
```

`fill_context()` forward-fills within this past window and uses zero only for
leading missing inputs. It cannot see future rows. On the following evening,
the next slice contains actual September 2–15 observations. Previous predictions
are never appended to the panel. The 21 daily forecasts are separate calls,
each predicting one day rather than the entire evaluation period.

Toto and Timestral use their own native forecast calls in `models/toto.py` and
`models/timestral.py`. In joint mode their input is `(1, stations, history)`;
in independent mode it is `(station_batch, 1, history)`. All adapters return
`(9, horizon, stations)`, so this rolling loop and scoring are shared.

The two baselines are computed from the same filled history: repeat the last count,
or repeat the previous day's profile. Forecasts are saved after every origin so
partial progress survives interruption.

## 6. Score without filling targets: `forecasting/metrics.py`

Evaluation targets come directly from the sparse panel at `origin + 1` through
`origin + horizon`. Their NaNs remain excluded. The saved model quantiles remain
raw; scoring clips each quantile below at zero, with no rounding or upper clipping.

MAE uses the median and weights stations equally. MASE divides each error by that
station's historical daily-seasonal error. WQL scores all nine quantiles with a
shared denominator over observed targets. The metric code also records how many
labels have valid MASE scales and whether native quantiles cross.

These are one-task results. Relative columns compare to the test-period yesterday
baseline; geometric aggregation across multiple predefined tasks belongs in a later
benchmark summary. See `docs/METRICS.md` for the complete definitions.

## 7. Compare models and locate failures

`scripts/run_all.py` launches the same Hydra entry point in each model's compatible
environment, then invokes `scripts/compare.py`. The comparison refuses incomplete
runs or mismatched panels, contexts, horizons, seasonal lags, and issue indices.
`forecasting/diagnostics.py` reports station/day/hour/lead-block errors, near-empty
counts, observed changes, and q10–q90 coverage. It does not train or modify models.
See `docs/RUNNING.md` for commands and `docs/THESIS_DIRECTION.md` for the research design.

## 8. Fine-tune before forecasting: `training/`

Read `scripts/finetune.py`, then `training/toto.py::finetune()` top to bottom.
Hydra combines `configs/finetune.yaml`, `data/toronto_training.yaml`, the same
`model/toto.yaml`, and `training/toto.yaml`.

`data/training_windows.py` builds windows whose final labels precede their split
cutoff. `make_batch()` returns filled past inputs and unfilled future targets.
`models/toto_training.py` contains the model-specific differentiable forecast:
append hidden zero placeholders, call Toto's public forward method, select the
next-patch outputs, undo scaling, and sort quantiles as native inference does.
Future truth is used only in the loss, never passed to the model.

The loss is the same nine-quantile WQL used for evaluation, with negative forecasts
clipped to zero and missing targets excluded. Gradients update all parameters.
`training/toto.py` owns the optimizer, reproducible sampling, validation, and
checkpoint selection. It compares the helper to native inference before training
and reloads the saved checkpoint to verify its validation score afterward.
It never loads the test panel. The normal `scripts/forecast.py` subsequently
loads the chosen checkpoint through the existing model adapter and performs
exactly the same daily rolling test as the frozen larger models.
