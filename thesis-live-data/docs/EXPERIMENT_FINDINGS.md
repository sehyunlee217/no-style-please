# Frozen-model findings — November 4, 2026

All five runs were executed from the flattened project. Each uses the identical
ten-station five-minute panel, 14 days of rolling actual history, and one next-day
forecast per day for September 15–21, 2025. The same 11,648 observed station-time
labels are scored out of 20,160 possible test slots (57.8% observed). No weights
were updated. Each saved quantile array matches its corresponding archived
experiment exactly; the refactor has not changed those model predictions.

| Model / station mode | Parameters | MAE macro | MASE pooled | WQL pooled | 80% interval coverage |
|---|---:|---:|---:|---:|---:|
| Moirai 2 / independent | 11,387,208 | 3.1081 | 0.7521 | 0.2892 | 65.2% |
| Toto 2 / joint | 4,144,448 | 2.8998 | 0.6869 | 0.2660 | 81.5% |
| Timestral / joint | 5,208,960 | 2.8740 | 0.6804 | 0.2587 | 81.9% |
| Toto 2 / independent | 4,144,448 | 2.9369 | 0.7020 | 0.2688 | 82.4% |
| Timestral / independent | 5,208,960 | 2.7532 | 0.6488 | 0.2509 | 79.6% |
| Seasonal naive | — | 3.8771 | 0.9248 | 0.4563 | — |
| Persistence | — | 5.1132 | 1.1763 | 0.6019 | — |

These are descriptive results for one week, not evidence of general superiority.
The Timestral checkpoint is named **5M**, rather than the previously mentioned 4M.

## Where the models struggle

- **Moirai 2 undercovers.** Its q10–q90 interval includes only 65.2% of observations,
  despite a nominal 80% target. Mean interval width is 7.26 bikes, versus 9.85 for
  Toto joint and 10.24 for Timestral joint. This motivates testing calibration or
  adaptation on separate validation data; it does not prove a cause or remedy.
- **A concrete miss:** station 7000 on September 19 at 22:15 Toronto had 10 reported
  bikes. Moirai's median was 39.09 and its q10–q90 interval was [35.92, 41.08]. This
  is both a large point error and an interval that misses the observed count.
- **Simple persistence still wins locally.** At stations 7009 and 7010 it has MAE
  2.70 and 2.08, below every foundation-model setting tested here. Station 7000 has
  the largest absolute errors (Moirai MAE 6.89); compare normalized scores too,
  because absolute-error differences also reflect station scale.
- **Near-empty predictions are optimistic.** On the 3,763 observations with 0–1
  bikes, mean signed errors (prediction minus actual) are +1.67 for Moirai,
  +1.53 for Toto joint, and +1.39 for Timestral joint. This is an outcome-conditioned
  diagnostic, not proof of a causal bias mechanism or stockout-probability quality.
- **Station interaction is not uniformly helpful.** Independent Timestral improves
  MAE from 2.874 to 2.753, while joint Toto improves over independent Toto. Moirai
  remains behind both independent counterparts. Lack of cross-station attention
  alone therefore does not explain its deficit on this panel.
- **Timing matters.** Moirai's pooled MAE by six-hour block is 1.82, 3.72, 3.79,
  and 3.03. Its September 21 MAE is 4.80, compared with persistence at 3.77. With
  daily issuance, lead time and clock time are confounded; one weekend cannot
  establish a systematic weekend effect or distribution-shift mechanism.
- **Abrupt-change evidence is limited.** Only 30 scored observations have an
  immediately preceding observed grid slot and a change of at least five bikes.
  Moirai's MAE there is 5.70; the count is too small for a strong event-level claim.
  These are availability changes, not identified rebalancing or demand events.

## Recommended next experiment

Use these slices to formulate hypotheses, then reserve a later untouched test
period. Compare a small frozen model against the same small adapted model, a
larger frozen sibling, and a larger adapted sibling if feasible. Also include a
cheap validation-fitted calibration/bias correction and a supervised small model
trained from scratch. Measure whether adaptation improves both errors and
uncertainty at a fixed total compute budget, including update costs.

Do not begin with the conclusion that small fine-tuned models beat large models.
No large model or fine-tuning was tested here. The proposed thesis and controls are
in `docs/THESIS_DIRECTION.md`.

## Reproduce and inspect

Run `python scripts/run_all.py` from the project root. Use the independent-mode
Hydra sweep in `docs/RUNNING.md` for the ablation. Recorded artifacts are under:

```text
outputs/three_models_20261104/
  moirai2/                  # complete seven-origin run
  toto/                     # joint
  timestral/                # joint
  independent/0/            # Toto independent
  independent/1/            # Timestral independent
  comparison/               # default three models + baselines
  comparison_with_ablation/ # all five settings + baselines
```

`comparison_with_ablation/diagnostics.csv` contains counts, bias, coverage and
width for every slice. `largest_errors.csv` identifies individual misses.
`diagnostics.png` visualizes station errors, forecast blocks and coverage.
All 13 tests pass, including adapter-axis, missing-label and crossed-interval
checks. The full runs validate actual checkpoint loading and output shapes.

Median measured inference times were 4.18 seconds for Moirai, 0.039 for Toto joint,
and 0.099 for Timestral joint over this ten-station panel. They exclude loading
and preprocessing; PyTorch versions and native decoding methods differ. These
are deployment observations, not a controlled measurement of parameter-size effects.
