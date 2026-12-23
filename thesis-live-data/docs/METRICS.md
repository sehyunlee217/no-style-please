MAE measures point error in bikes; the existing macro average gives every station equal weight.
MASE scales each error by historical seasonal forecast error. By default the season is one day (288 five-minute steps),
and each origin/station scale is the mean absolute difference between observed values one season apart in its
preceding context (14 days by default). The lag and context length follow the configured sampling frequency. Missing pairs are excluded. Earlier test observations can enter later historical
windows, but no future data enters a scale. Pooled MASE averages scaled errors over all valid targets;
the separate MAE macro average gives stations equal weight.

For each quantile q, let u = actual minus predicted quantile, and pinball(q,u) = max(q*u, (q-1)*u).
WQL = mean over q of [2 * sum(pinball(q,u)) / sum(abs(actual))]. All sums use the identical observed test labels.
We use q = 0.1, 0.2, ..., 0.9 for every model: native Moirai 2/Toto quantiles and a subset of Timestral's 21 quantiles. Deterministic baselines repeat their point prediction at every quantile.
Pooled WQL is equivalent to an absolute-target-mass-weighted average of station WQLs, rather than equal station weights.

GIFT-Eval reports this mean WQL under the name CRPS. Mathematically, exact CRPS integrates twice the pinball loss
over all quantile levels and is in the target's units. The separately saved `crps_quantile_approx_bikes` is mean
twice-pinball loss on the nine-point grid, without normalization. WQL equals this approximation divided by the
mean absolute observed target. They should not be counted as independent evidence on a fixed evaluation panel.
Only nine quantiles were saved, so neither metric is an exact continuous-distribution CRPS; tails are incompletely represented.
Sources: [GIFT-Eval metrics](https://arxiv.org/html/2410.10393v1#A3),
[official evaluation notebook](https://github.com/SalesforceAIResearch/gift-eval/blob/main/notebooks/naive.ipynb).

GIFT-Eval divides each task's metric by its Seasonal Naive metric, then takes a geometric mean across tasks:
GMean = exp(mean(log(model_score / baseline_score))). This is a separate aggregation for each metric;
it does not average MASE and WQL together. The leaderboard also has average-rank columns, which are different.
[Official leaderboard implementation](https://huggingface.co/spaces/Salesforce/GIFT-Eval/blob/main/src/utils.py).

Our task is one Toronto dataset/frequency/horizon configuration. Thus a one-task geometric mean would equal its baseline-relative score; the current runner saves those relative scores directly. The seven daily issues are evaluation windows, not seven independently
defined benchmark tasks. Additional periods/horizons/datasets should be specified before selecting a headline aggregate.
This task uses our deterministic yesterday baseline, represented as the same value at all quantiles. That is a valid
point-mass distribution but lacks calibrated uncertainty; it is not GIFT's probabilistic SeasonalNaive baseline.
These are custom bike-benchmark scores using related metric definitions, not official GIFT-Eval results.

A raw MASE below one means errors are smaller than the historical seasonal-error scale; it does not by itself
prove the model beats seasonal naive on the held-out test. `relative_mase_pooled` and `relative_wql_pooled`
compare against the actual test-week yesterday baseline; their baseline is exactly one.

Zero or missing seasonal scales are undefined and their label counts are disclosed, without arbitrary epsilon replacement.
WQL is undefined if the total absolute target mass is zero. Individual zero-bike observations remain valid.
All quantiles are clipped at zero consistently with the point evaluation; raw forecasts remain untouched.
Native quantile crossings are counted without silently sorting forecasts. Crossing outputs can still receive quantile loss,
but are not a coherent quantile function. Moirai 2 is evaluated as independent station batches.

For the thesis: use MASE and WQL as the point and probabilistic headline metrics, retain MAE for interpretation,
and add interval coverage alongside compute/memory/update costs. Keep per-station and per-period results so aggregate
scores do not conceal service failures. Test uncertainty and broader generalization on fresh periods.

Toto and Timestral default to joint station forecasts; Moirai 2 is independent.
The independent Toto/Timestral runs isolate access to other stations as an ablation.
Timestral retains its native symmetric averaging and nonnegative clipping; those
options are explicit in its YAML. Raw outputs mean the public forecasting API outputs.
