# Toto 2 Small fine-tuning: November 4, 2026

Fine-tuning improved the 4M model by **3.03% MAE** and **3.02% WQL**,
but did not beat the frozen 22M or 313M model in this experiment. Lower is better.

| Toto 2 checkpoint | MAE (bikes) | MASE | WQL | CRPS approximation (bikes) | Median inference (seconds) |
|---|---:|---:|---:|---:|---:|
| 4M | 2.919122 | 0.728697 | 0.301546 | 2.276270 | 0.0397 |
| 4M fine-tuned | 2.830581 | 0.706389 | 0.292454 | 2.207638 | 0.0397 |
| 22M | 2.660067 | 0.660399 | 0.274801 | 2.074376 | 0.1084 |
| 313M | 2.512618 | 0.625181 | 0.259623 | 1.959803 | 0.9716 |

MAE weights stations equally; MASE/WQL pool observed labels as in the existing
benchmark. CRPS is the existing nine-quantile approximation, not exact CRPS.
All four runs use the same 34,858 observed test labels, station order, panel hash,
21 daily issues, 14-day rolling context, one-day horizon, and joint station mode.
The three frozen checkpoints are reused from `outputs/toto_sizes_20261104`.
The fine-tuning base checkpoint hash matches that frozen 4M run exactly.

## Training and selection

- Initial history: June 17–30, 2025.
- Training targets: July 1–August 31, 2025.
- Validation targets: September 1–14, 2025.
- Test targets: September 15–October 5, 2025.
- Same ten fixed stations and five-minute grid as the earlier benchmark.
- 489 eligible training windows, issued three hours apart; each has 14 days of
  past inputs and one day of targets. Overlapping windows are not independent samples.
- Full-weight AdamW, batch size 2, weight decay 0.01, gradient norm clipped at 1.
- Two separately initialized trials: learning rates 1e-5 and 5e-5, 300 updates each,
  seed 0, four CPU threads. Each trial resets weights and uses the same window order.
- Native daily validation every 75 updates. Selection uses validation WQL only.
- Selected: learning rate **5e-5, update 300**. Validation WQL fell from
  0.357548 to 0.347897
  (2.70%). The selected checkpoint is reloaded and its score verified.
- Both trials plus validation took **120.9 seconds** locally,
  excluding raw-data preparation. This is a single timing observation.

The helper uses Toto 2's public differentiable forward method and reproduces its
single-block forecast. Its maximum absolute difference from native inference was
**0.0** on the pre-training real-input check.
All future model inputs are hidden zero placeholders; target values are used only
in the loss. The loss matches evaluation WQL, including nonnegative clipping and
exclusion of missing labels. The saved weights differ from pretrained weights
(L2 change 24.3305).

This is a **custom training recipe**. The
[official Toto 2 README](https://github.com/DataDog/toto/blob/main/toto2/README.md)
listed fine-tuning support as forthcoming when checked for this experiment;
this does not reproduce an officially released Toto 2 trainer.

## What improved, and what remains open

MAE and WQL improved in each of the three test weeks and at 8 of 10 stations.
Stations 7009 and 7010 became slightly worse. Station 7005's MAE improved by about
12%, although it has much less training history: it is absent from early snapshots
and returns during August. Most stations have labels on about 48% of the training
grid; station 7005 has about 15%. Missing targets are never filled. Missing past
inputs retain the existing causal forward-fill/leading-zero policy.

The training data panel includes one extra valid boundary observation per station
at September 1 midnight, inherited from an August 31 snapshot rounded up to the grid.
This explains its ten differing cells versus the beginning of the older September
panel. Both validation models use the same earlier panel, and final testing uses
the exact unchanged benchmark panel used by all frozen models.

This supports **domain fine-tuning improves a small model** for this run. It does
not establish **a fine-tuned small model beats a larger frozen model**. The selected
validation curve was still improving at the fixed 300-update limit, so the run also
does not establish the best achievable fine-tuned accuracy. A longer predeclared
training budget, multiple seeds, and a new future holdout are appropriate next tests.
The existing test period was inspected during earlier research and is exploratory,
not an untouched confirmatory holdout. No hyperparameters were changed after this
run's test scores were inspected. Weights stay fixed during testing: this does not
test rolling online adaptation or fine-tuning every five minutes.

## Files and reproduction

- `outputs/toto_finetune_20261104/checkpoint/`: selected model weights and config.
- `training_run.json`, `selection.json`, `history.jsonl`: provenance and training history.
- `validation_baseline.npz`, `validation_best.npz`: validation predictions and raw labels.
- `training_panel.npz` / `.json`: exact earlier panel and source metadata.
- `test/`: the completed normal rolling forecast run.
- `comparison/comparison.csv`, `weekly_metrics.csv`, `station_changes.csv`: results.
- `comparison/finetuning_summary.png` / `.pdf`: validation curve and test scores.
- `comparison/all_models_test_period_01.png`: all ten station overlays.
- `source/`: copies of the training code and configs used for this run.

See `docs/RUNNING.md` for commands and `docs/CODE_WALKTHROUGH.md` for the code path.
The training config is `configs/training/toto.yaml`; orchestration is
`training/toto.py`; differentiable forecasting/loss is `models/toto_training.py`;
chronological windows are `data/training_windows.py`. Twenty tests pass, including
cutoff, causal-input, missing-label gradient, and loss/evaluation agreement tests.
The full run also verifies native-forward parity and saved-checkpoint roundtrip.
