# Transition evaluation replay, version 2026-12-03

Run from the extracted S5 root. Python 3.9.12, NumPy 1.23.5 and SciPy 1.10.1 reproduce the worked example. Table and figure generation additionally uses Matplotlib 3.7.2. The PSG-level recount and CPU measurement use the versions in `requirements.txt`.

```powershell
python -B verify_s5.py
python -B -m scripts.score_ordered_transitions examples/transition_two_clocks.csv --deadline-ms 30000 60000
python -B -m scripts.score_ordered_transitions examples/transition_two_clocks.csv --deadline-ms 30000 60000 --extra-delay-ms 1
python -B -m unittest discover -s tests -p test_score_ordered_transitions.py
python -B -m scripts.sit_bspc_stream_products --out replay_products
```

## Worked example

The stage sequence is W, W, N1, N1, N2, N2 in the reference and W, N1, N1, N1, N1, N2 in the prediction. Both contain two changes. Five eligible 30-s edges give 150 s of scored exposure.

| Ordered pair | Reference boundary | Predicted annotation | Input cutoff and nominal pair delivery |
| --- | ---: | ---: | ---: |
| W → N1 | 60 s | 30 s | 60 s |
| N1 → N2 | 120 s | 150 s | 180 s |

Symmetric matching credits both. At a 60-s strict deadline with nominal times, it takes the full 60 s after the boundary to receive N1 → N2. W → N1 has no input from after its reference boundary. A uniform 1-ms overhead makes N1 → N2 arrive too late. It makes W → N1 eligible only under the delivery-only rule.

| Rule | Added delay | Matches | Recall, precision and F1 | Unmatched per scored edge-hour |
| --- | ---: | ---: | ---: | ---: |
| Symmetric ±60 s | either | 2 | 1.00 | 0 |
| Strict 60 s | 0 ms | 1 | 0.50 | 24 |
| Strict 60 s | 1 ms | 0 | 0.00 | 48 |
| Delivery-only 60 s | 1 ms | 1 | 0.50 | 24 |

## Full reference and prediction recount

Use the local, authorized MGH verification and ISRUC-I annotation files and the evidence tree listed in README under the cross-architecture comparison. Request inputs from the corresponding author at `yqxie@xidian.edu.cn` under the data providers' terms. The CPU recount verifies the published calls, reference receipts and aggregate clock contrasts. Set `$evidence`, `$mghVerification` and `$isruc` to their respective local roots. For matching the supplied aggregate report byte for byte, run with the same code and array-library versions and set BLAS thread counts as in README.

```powershell
python -B -m scripts.sit_bspc_clock_metrics --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --transfer-report aggregate/transition_transfer.json --out recount_clock
python -B verify_s5.py --replay recount_clock --reports clock_metrics.json
```

In `clock_metrics.json`, `levels` axes are layout, clock, metric and interval component. `A_minus_D` gives paired recall contrasts by clock. `deadline_minus_symmetric_A_minus_D` subtracts the within-draw symmetric contrast from its deadline counterpart. `scorer_strata` uses the original co-scored grid. Its `recall` axes are layout, reference stratum, clock and interval, and its gap subtracts deadline from symmetric recall within each subset. Subsets retain all predicted changes in each scored block and run separate assignments. The file records the order of each axis. Accuracy and latency gains or losses expressed in percentage points use percentage-scale rates.

## Clock and window controls and a shared event budget

The [secondary analysis protocol](../decisions/SIT_BSPC_clock_and_budget_20261203.md) specifies the eligible windows, tie audit, five unmatched-event caps and bootstrap procedure. Run the synthetic checks from the S5 root. For the clock recount, use the same authorized inputs as for `clock_metrics`. For the cap analysis, use the six local `$costCounts` files authenticated in the `operating_sensitivity.json` report. Only MGH initial selects offsets. No model fitting is needed for these commands.

```powershell
python -B -m scripts.sit_bspc_clock_budget_products --out replay_windows_tables
python -B -m unittest discover -s tests -p test_sit_bspc_clock_and_budget.py
python -B -m scripts.sit_bspc_clock_components --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --transfer-report aggregate/transition_transfer.json --out recount_windows
python -B verify_s5.py --replay recount_windows --reports clock_components.json
python -B -m scripts.sit_bspc_event_budget --cost-counts $costCounts --sensitivity-report aggregate/operating_sensitivity.json --out recount_budget
python -B verify_s5.py --replay recount_budget --reports event_budget.json
```

`clock_components.json` and `.csv` give ordered recall, precision, F1, unmatched events per scored edge-hour, paired A minus D recall contrasts and changes in those contrasts. The window limits are inclusive integer milliseconds, so `(0, 60000]` appears as `low_ms=1` and `high_ms=60000`. The `comparisons` are pairs of zero-based window indices, with the first subtracted from the second. The first seven windows are the primary sequence. `levels` axes are layout, window, metric and estimate or interval endpoint. Within each symmetric assignment tie audit, the matcher maximizes cardinality and minimizes total absolute annotation offset, then finds the minimum and maximum amount of early credit. `tie_levels` gives PSG-macro estimates and intervals by layout, extremizing solution and rate. `tie_counts` gives the corresponding totals across the four seed predictions, with the same axes except the interval. `tie_early_share_of_gross_pct` divides the early PSG-macro rate by the sum of the early and late rates at each extremizing assignment.

`event_budget.json` and `.csv` give the offset indices and actual performance, with rates and intervals by reference, layout, added delay (0 or 1 ms), metric and interval entry. A minus D entries omit layout. The scale is percent or percentage points for recall, precision, F1 and balanced accuracy, and events per scored edge-hour for unmatched burden. `reselected` refits the offsets on the resampled MGH initial set and `fixed` keeps the observed offsets. The 1-ms sensitivity uses the same selected offsets and counts exact ordered pairs under the strict deadline. `offset_indices` uses −1 for no feasible offset. The first number in each `rule_counts` array is the no-fit count, followed by indices 0 through 80. `null` in JSON and `nan` in CSV indicate undefined values. When an observed arm has no fit, any available reselection quantiles are conditional on having a defined rule and rate in that draw. Joint attainment counts require both arms to meet the cap and balanced-accuracy floor in the same draw and use all 1,000 draws as their denominator. Initial-stage rates use the same draws as selection. MGH verification and ISRUC-I rates use independent target-cohort draws, shared within cohort across layouts and references.

## Instrumented CPU replay

To time the software path, also supply the signed PhysioNet/CinC 2018 waveform files corresponding to the 24 selected PSGs and `round2/fits` from the local HMC fit evidence. The fit receipt at `round2/fits/fit.json` has SHA-256 `a6a8ff3106c22703c3a13958cce6f601bc60f5ea5214bd5d6109c6cfb9156bf5`. Scoring uses the held-out annotation files and original-grid waveform prediction receipts described in README. The reference run uses PyTorch 1.12.1+cu113 on CPU with one Torch thread. The archive retains the design in `decisions/SIT_BSPC_streaming_review_20261203.md`. Keep individual traces local. Use fresh output directories.

```powershell
python -B -m scripts.sit_bspc_stream_timing record --evidence $evidence --mgh-verification $mghVerification --out replay_local_traces
$receipt = (Get-FileHash -LiteralPath replay_local_traces/sealed.json -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m scripts.sit_bspc_stream_timing score --traces replay_local_traces --receipt-sha256 $receipt --out recount_stream
```

The software run provides synchronized sample cutoffs and a local monotonic ingest-to-consumer elapsed time. It decodes the file before timing. For the 15-s schedule, each reference epoch label covers two 15-s slots and preserves the original 30-s reference boundaries. The study compares score clocks within fixed predictions at each hop. Fresh timing runs depend on the host, library kernels and system load. For exact recount of the issued timing scores, the corresponding author can provide the authenticated per-call evidence under the providers' terms. Use the pinned `receipt_sha256` in `aggregate/stream_timing.json` and score that trace. The supplied `stream_timing.json` and `stream_timing.csv` allow inspection and figure generation with cohort-level data alone. `levels` gives estimates by clock, eligibility rule, deadline, metric and interval. `measured_minus_nominal` gives paired change and its interval on the same calls. The `latency_ms` quantiles use delivered calls on the common scoring support. Recall, precision and F1 are percentages. Unmatched event rates use scored edge-hours.

## Current-stage recovery and global agreement strata

See the [scored-stage replay entry](stage_at_delivery_replay.md) for the fixed-rule burden figure, updated main Table 5 and supplementary recovery results. It gives the four aggregate replay commands and axes. Use its product renderer for the main Table 5 input. The independent scorer strata described above are a sensitivity analysis.
