# Proposed thesis: efficient adaptation for changing bike availability

**Research question:** Under a fixed compute and data budget, when does adapting
a small time-series foundation model improve next-day station-level bike
availability forecasts, relative to frozen small and larger models?

This question can yield a useful result even if a fine-tuned small model does not
beat every larger model. Treat superiority as a hypothesis, not a promised conclusion.
The current three checkpoints are all small and frozen: they establish a baseline,
not a small-versus-large or fine-tuning experiment. Good average scores are compatible
with serious errors at particular stations, during changes, or near empty availability.

## A tractable experimental design

1. Establish failure patterns using frozen Moirai 2, Toto, Timestral, persistence,
   and seasonal naive. Diagnose station/time differences, abrupt observed changes,
   near-empty states, and calibration. Keep these exploratory results separate from
   a later confirmatory test period.
2. Choose one model family with multiple sizes. Compare small frozen, small adapted,
   large frozen, and (if feasible) large adapted. A comparison across different
   families confounds parameter count with architecture and pretraining.
3. Start with offline fine-tuning on a chronological training block and a separate
   validation block. Compare with a small supervised model trained from scratch to
   test whether pretraining itself helps. Fix the tuning budget and report it.
4. Compare a frozen adapted model against scheduled adaptation using only data
   already observed at each update. Begin with daily/weekly updates; five-minute
   ingestion does not imply five-minute weight updates. Add a more frequent update
   only as an explicit cost-benefit experiment.
5. Evaluate on multiple later periods and station groups, ideally spanning seasons
   and operational changes. Keep a final untouched holdout. Split chronologically;
   use paired period/block uncertainty estimates rather than treating every highly
   correlated five-minute observation as an independent sample.

For online training, a full 24-hour training example is available only after its
entire label horizon has elapsed. Partial-horizon updates need a separately stated
loss and censoring rule. Never update on tomorrow's targets before issuing tomorrow's
forecast. Log every checkpoint/update, data cutoff, and forecast issuance.

## What to measure

Keep MAE for interpretation, seasonal MASE and WQL for headline accuracy, and
interval coverage/width for uncertainty. Report near-empty availability errors as
a service-relevant slice; do not infer stockout probability from a median alone.
Count observations, missingness and station coverage for every slice. Actual bike
availability combines trips, rebalancing, capacity and outages; it is not a direct
measure of unconstrained demand. Do not label a sharp count change as rebalancing
without supporting operational data.

Measure update wall time, peak memory, inference latency, and total compute over
the evaluation period, including unsuccessful tuning trials. Compare accuracy at
matched budgets and show its tradeoff with cost. Evaluate data efficiency using
different training-history amounts at a controlled budget. Smaller models are not
automatically more data-efficient or more private. Local deployment may avoid
sending data to a provider, but small parameter count alone supplies no privacy
guarantee; public bike data cannot establish a privacy benefit empirically.

## Larger-model candidates and sources

Toto's family includes 4m, 22m, 313m, 1B and 2.5B checkpoints; Timestral includes
5M, 28M, 123M and 209M. A within-family 4m-versus-313m or 5M-versus-123M comparison
would test a meaningful size difference; choose the feasible pair after measuring
memory/runtime and confirming a supported adaptation recipe. No larger checkpoint
or fine-tuning job has been launched by this refactor.

Primary sources: [Toto 2 model card](https://huggingface.co/Datadog/Toto-2.0-4m),
[Timestral model card](https://huggingface.co/mistralai/Timestral-5M),
[Toto 2 paper](https://arxiv.org/abs/2605.20119),
[Timestral paper](https://arxiv.org/abs/2610.37585).

A reproducible live-data evaluation protocol is a useful secondary contribution.
Start with versioned historical snapshots and replayable rolling evaluation before
building an open submission leaderboard. The benchmark infrastructure should serve
the adaptation research question rather than become an unrelated second thesis.

The current public historical data predate these model releases; we have not
established that they were excluded from pretraining. For a stronger prospective
test, freeze checkpoint versions before collecting future evaluation snapshots.
See `docs/EXPERIMENT_FINDINGS.md` for the current exploratory results.
