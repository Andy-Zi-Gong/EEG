# Scored stage at notification delivery, 2026-12-03

The [frozen secondary-analysis protocol](../decisions/SIT_BSPC_stage_at_delivery_20261203.md) specifies the 60-s endpoint, reference duration classes, clock and layout checks, and operating-point analysis. See the [original replay entry](transition_evaluation_replay.md) for the signed evidence and library versions. Run the commands from the S5 root with fresh output directories.

## Regenerate the displays and test the scorer

The aggregate inputs suffice for main Table 5, the earlier unmatched-cap plot and Supplementary Sections S23–S25. The [notification and workload replay](destination_workload_replay.md) provides the current Figure 3. Use NumPy 1.23.5, SciPy 1.10.1 and Matplotlib 3.7.2 with Python 3.9.12. The existing stream renderer also produces the independently matched agreement table as a historical comparison. Use the Table 5 input from `replay_stage_products` in the current manuscript.

```powershell
python -B verify_s5.py
python -B -m unittest discover -s tests -p test_sit_bspc_stage_at_delivery.py
python -B -m scripts.sit_bspc_notification_products --out replay_stage_products
```

Use `scripts.sit_bspc_stage_at_delivery.evaluate(axis, reference, prediction, conditions, epoch_ms=30000, input_end_ms=..., delivered_ms=...)` for timestamped calls. The three aligned vectors give integer slot indices and stage codes `0` through `4` with `-1` for unknown. Optional integer millisecond arrays give each call's input cutoff and receipt. Default times use slot close. A condition gives a deadline and an added delay in milliseconds. The pair becomes available at the later receipt of its two labels. Each endpoint rematches the resulting candidates one to one. As a boundary example, an exact pair delivered at 30 s after a change can meet a 60-s deadline. If the target ends 30 s after that change, delivery is already at the next scored episode and the pair receives no current-stage credit. Censored follow-up enters the possible endpoint only. The 15-s replay uses inherited 30-s references and the scorer's `epoch_ms=15000` hop.

## Recount from authorized evidence

Set `$evidence`, `$mghVerification`, `$isruc` and `$costCounts` as in the original replay entry. For `replay`, `$traces` is the authenticated archive directory with `sealed.json` and its signed per-PSG files from the issued timing report. Obtain authorization to use the local inputs under their providers' terms. The default and global-strata programs use the frozen calls and references. The operating-point program recomputes logits from signed fixed weights on the reference CUDA path (PyTorch 1.12.1+cu113). It checks the frozen argmax calls and the issued count-bank values for every selected offset. It uses the MGH verification and ISRUC-I signals and the waveform fit in `round2/fits`. These commands evaluate the existing fits and offsets. A new host timing run has its own receipt and can be evaluated separately from the issued trace.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m scripts.sit_bspc_notification_analysis --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --transfer-report aggregate/transition_transfer.json --out recount_stage
python -B -m scripts.sit_bspc_notification_budget --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --cost-counts $costCounts --event-budget aggregate/event_budget.json --sensitivity-report aggregate/operating_sensitivity.json --out recount_fixed
python -B -m scripts.sit_bspc_notification_audits strata --evidence $evidence --isruc $isruc --transfer-report aggregate/transition_transfer.json --prior-report aggregate/clock_metrics.json --out recount_global
python -B -m scripts.sit_bspc_notification_audits replay --traces $traces --prior-report aggregate/stream_timing.json --out recount_timed
python -B verify_s5.py --replay recount_stage --reports stage_at_delivery.json
python -B verify_s5.py --replay recount_fixed --reports notification_budget.json
python -B verify_s5.py --replay recount_global --reports global_strata.json
python -B verify_s5.py --replay recount_timed --reports notification_replay.json
```

## Fields and denominators

- `stage_at_delivery.json` contains grid, reference and architecture panels. `levels` uses layout, condition, endpoint, metric and interval axes. `A_minus_D` omits the layout axis. `matched_count_ratio_pct` is the confirmed count divided by the strict count across PSG-seed replays, by layout and condition. The two endpoints have separate assignments. `changes_by_stratum` counts each reference once. `matched_by_stratum_across_seed_replays` sums matched counts over all PSG-seed combinations. `confirmed_recall_by_stratum` places duration stratum before interval and is conditional on PSGs with that duration stratum. Each seed's interaction subtracts its symmetric A−D recall contrast from its strict 60-s A−D recall contrast.
- `notification_budget.json` contains held-out reference and calibration-cap panels. Each selected arm stores its zero-based `offset`, `levels` (condition, endpoint, metric, interval) and observed `attainment` (condition, endpoint). Missing calibration arms are `null`. `A_minus_D` uses paired evaluation draws conditional on the chosen offsets. BA is balanced accuracy in percent. The earlier `event_budget.json` gives selection and reselection for the strict endpoint.
- `global_strata.json` gives conditional ordered recall by layout, assignment, clock, agreement stratum and interval. The deterministic global assignment and the two global tie extrema each partition the full match total. The independent assignments reproduce the earlier convention. `symmetric_minus_deadline` omits the clock axis. `gap_tie_extremes` gives the lower and upper gap over optimal assignments, along with the intervals for those extremizing scores, by layout, bound and stratum. These extrema keep the same cardinality and displacement objective at each clock.
- `notification_replay.json` gives the measured and nominal levels by stream, clock, deadline, endpoint, metric and interval. `measured_minus_nominal` uses paired differences and omits the clock axis. Each stream's `matched_by_stratum` has clock, deadline, endpoint and duration axes. The record-level comparison uses the same calls and exposure within each stream. The common reference anchors come from the 30-s annotations.

Recall, precision and F1 use percentages. Differences in those rates are in percentage points. Total and unmatched rates count changes per scored edge-hour, with exposure equal to eligible edges times the hop in hours. Recall and F1 require a reference change and precision requires a reference change and a predicted change. Workload requires positive exposure. We average within PSG over seeds before averaging across PSGs. The bootstrap samples PSGs with shared weights within cohort. The CSV files provide long-form estimates and 95% interval endpoints for the primary rate axes. Undefined values appear as `null` in JSON and `nan` where applicable in CSV.
