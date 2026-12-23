# More historical data and longer Toto 4M fine-tuning

The experiment compares two versus five months of training targets with the same
1,500-update budget and learning rate. It uses a later three-week test period that
was not part of our earlier recorded test runs. This is fresh to this experiment;
we cannot establish that these dates were absent from model pretraining.

The validation-selected arm is **expanded**. On the new test it
changes MAE by **4.31% improvement** and WQL by **4.77% improvement**
relative to frozen 4M. Negative improvement means worse performance.

At the matched 1,500-update budget, five months improves WQL over two months by
only **0.066%**; their MAEs are almost identical. The observed gain
mainly comes from training longer in this experiment. This is one seed and a
fixed update budget, not evidence that additional data can never help. The selected
small model remains **1.01% higher in MAE** and **1.07% higher
in WQL** than frozen 22M on this period. Validation was still improving at the
budget limit; convergence has not been established.

## New October test results

| Strategy (months of training labels / update budget) | MAE ↓ | MASE ↓ | WQL ↓ |
|---|---:|---:|---:|
| 4M frozen | 3.0172 | 0.7877 | 0.3041 |
| 4M: 2mo / 300 | 2.9654 | 0.7740 | 0.2982 |
| 4M: 2mo / 1500 | 2.8866 | 0.7509 | 0.2898 |
| 4M: 5mo / 1500 | 2.8872 | 0.7499 | 0.2896 |
| 22M frozen | 2.8583 | 0.7367 | 0.2865 |
| 313M frozen | 2.7992 | 0.7167 | 0.2792 |

All rows use the identical panel, station cohort, forecast origins and observed
labels. The previous July–August 300-update checkpoint is evaluated again on this
new period; its scores must not be compared directly with its earlier September
scores. Frozen 22M/313M are also evaluated afresh. The 1,500-update labels denote
the budget, not necessarily the selected checkpoint's update number.

## Predeclared protocol

- Recent-data arm: training targets July 1–August 31, 2025 (62 days).
- Expanded-data arm: April 1–August 31, 2025 (153 days).
- Each panel includes 14 earlier days solely to supply initial context.
- Both validate on September 1–14. Neither fits on the earlier September 15–October 5 test.
- New test: October 6–26, with September 22–October 5 supplying initial history.
- Same fixed ten station IDs: 7000, 7001, 7002, 7003, 7005, 7007, 7008, 7009, 7010, 7012.
- Same five-minute grid, 14-day inputs, one-day forecasts and daily test issues.
- Both arms restart from the original pretrained checkpoint, not from the prior tuned weights.
- AdamW learning rate 5e-5, 1,500 updates, batch 2, seed 0, validation every 150 updates.
- Select each checkpoint and the preferred arm by validation WQL before test evaluation.
- Test all six predeclared strategies once. No test-driven retuning.

| Training arm | Eligible windows | Selected update | Validation WQL | Training + validation seconds |
|---|---:|---:|---:|---:|
| recent | 489 | 1500 | 0.333785 | 300.9 |
| expanded | 1217 | 1500 | 0.333521 | 319.4 |

The longer-training recent arm isolates training budget against the previous
300-update run. The two new arms hold maximum update budget fixed to study more
historical data. They do not hold epochs fixed: more data means fewer expected
visits per window. The dates also span different seasons, so this is an effect of
adding this older history, not a universal causal claim about dataset size.
Both arms have exactly the same validation input and target arrays. Data/source
hashes, per-step losses and validation scores are saved with each training run.

## Data quality

The older snapshot archive contains **3 response files without a valid station list**.
The loader now records their filenames in `rejected_snapshot_files` and treats
them as missing observations. A later malformed response clears any earlier
reading in the same grid bin; it cannot silently preserve a stale observation.
A regression test covers this behavior. All 21 tests pass. Saved-checkpoint
reload, native-forward equivalence, finite ordered quantiles and matched test
protocol are checked as part of the completed runs.

## Is the official trip dataset more suitable?

The [City's ridership dataset](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/)
records trips rather than station inventory. A byte-range inspection of the
[official 2025 archive](https://opendata.toronto.ca/toronto.parking.authority/bike-share-toronto-ridership-data/bikeshare-ridership-2025.zip)
found second-resolution timestamps, for example `2025-12-01 00:00:37`. In 8,966
complete sampled rows from its December member, IDs were unique, three end times
were missing, and the remaining timestamp differences matched reported durations.
This is a sample audit, not a complete-year quality guarantee. The timestamp
strings do not include a timezone offset; timezone/DST handling must be verified
before aggregation. The readme and observed CSV also use different column names,
so schema normalization is needed across files.

For departure or arrival forecasting, timestamped events can be counted in fixed
5-, 15- or 60-minute intervals. With a complete log and verified station coverage,
no events means zero recorded trips, whereas no station snapshot means unknown
inventory. Do not forward-fill trip counts. Missing endpoints, duplicate trips,
station changes and incomplete periods need explicit treatment. Recorded usage
also does not reveal unmet demand at empty/full stations.

Trip records cannot directly replace availability labels: inventory also depends
on operator rebalancing and bike status. We therefore kept availability as the
fine-tuning target. The trip files are a candidate for a separate arrivals/departures
task or for historical connectivity features. Monthly publication does not provide
a live trip feed; any operational replay must respect information availability.

## Reproduction and outputs

Commands from the project root after downloading March 18–October 26 snapshots:

```sh
../uni2ts/.venv/bin/python scripts/prepare_data.py --config-name finetune data=toronto_training_extended
../uni2ts/.venv/bin/python scripts/prepare_data.py data=toronto_holdout
../uni2ts/.cache/bike_models_venv/bin/python scripts/finetune.py training=toto_longer hydra.run.dir=outputs/NEW/recent
../uni2ts/.cache/bike_models_venv/bin/python scripts/finetune.py training=toto_longer data=toronto_training_extended training.train_start=2025-04-01 hydra.run.dir=outputs/NEW/expanded
```

See `plan.json` for the plan saved before training and `test_selection.json` for
selection saved before forecasting the new test period. Training artifacts and
checkpoints are in `recent/` and `expanded/`; all six new test runs are in `test/`.
The `comparison/` folder contains the summary figure, score table, weekly metrics
and diagnostic tables. `trip_data_check/sample_audit.json` records the limited
trip-file inspection. `source/` preserves the implementation and configurations.
