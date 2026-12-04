# Confirmed and symmetric F1 under the same constraints

The [analysis protocol](../decisions/BSPC_peer_review_revision.md) fixes the grid, candidate arms, deadlines, selection rules, evaluation limits and bootstrap before this rerun. MGH verification and ISRUC-I had been used in earlier analyses. The simulated 1-ms delay probes equality at the nominal deadline of 60 s.

## Rebuild the tables and run the synthetic cases

Run from the extracted S5 root in the environment in `requirements.txt`. The table generator uses the Python standard library. The five synthetic timelines exercise deadline equality, a known exit, a gap, a symmetric matching tie and destination-only credit. The tests also compare the fast symmetric max-cardinality scorer with the assignment-based scorer and verify selection ties and failure categories.

```powershell
python -B verify_s5.py
python -B -m scripts.sit_bspc_notification_example
python -B -m unittest discover -s tests -p test_sit_bspc_review_selection.py -v
python -B -m scripts.sit_bspc_review_products --out replay_review_tables
```

Compare the resulting `Review_selection_main.tex` and `Review_selection_results.tex` with the editable source packages. The first is the main 22/h selection table and the second generates Sections S29 and S30. The slot table uses the already verified `frozen_workload_clock.json`. It decomposes nominal recall into the first-slot contribution and recall lost on adding 1 ms.

## Report fields

- `review_selection.json` gives all three objectives and seven caps. `arms` and `panels` give axis labels. `caps[cap][role].objectives[objective]` records the observed offset and a length-82 histogram for each arm across 1,000 draws. Bin 0 counts missing calibration rules. Bin `j+1` counts rule `j`. `fixed` holds the full-sample offsets and `reselected` repeats their selection. `values.interval` is reference × arm × metric × `[estimate,low,high]`. `values.defined_draws` is the corresponding number of defined resamples per estimate. `null` denotes an undefined value. `status` reports the point classification and counts for each category over all 1,000 draws per arm and reference. `all_pass_draws` requires every arm to meet both limits in the same draw.
- `confirmed_minus_symmetric` reports within-arm paired differences after scoring both selected rules with the same confirmed endpoint. The `all` interval uses every defined draw. `both_pass` conditions on the two choices passing their evaluation cap and BA floor in the same draw. `different_offset_draws` counts draws with two defined and different choices. `waveform_A_minus_Markov_A` is a comparison under a common cap, with possibly unequal actual workloads.
- `legacy` preserves the earlier nominal confirmed recall choices and reports their failure categories and paired rates. The matched rate per scored edge-hour uses `m/H` inside each PSG and fit. Workload quantiles use the mean workload across the four fits per recording. `minimum_workload_at_floor` describes the evaluation grid using observed BA and workload. It does not select a transferable rule.
- `stage[role][reference_name]` uses the original common grid. The `reference` and `eligible` vectors give pooled counts and `opportunity` gives PSG-macro rates. `arms[arm][offset].rates.interval` is delivery condition × endpoint × target stage × metric × `[estimate,low,high]`. Condition order is nominal and +1 ms. Endpoint order is ordered and destination-only. `stage_metrics` labels the metric axis. Precision requires both reference entries and predicted entries to the stage and divides matches by all predicted entries to that stage. `continuation` summarizes pooled matched deliveries across four replays. It gives quantiles of documented remaining time and quantiles on the subset with an observed exit. Right-censoring occurs at block end or a support break. In those cases the documented remaining time is a lower bound.
- `review_selection.csv` is the long-form view of rates, with selected offsets and fixed-rule or reselected estimates. The included JSON carries the constraint outcomes and all paired and target-specific results.

## Recount from authorized inputs

Request the three issued cost-count banks, three destination banks and signed evidence described in the [destination replay entry](destination_workload_replay.md) and the [S5 README](../README.md). Set `$costCounts`, `$destinationCounts` and `$evidence` to those roots. `$mghInitial`, `$mghVerification` and `$isruc` are the authorized raw input roots. The recount uses the waveform checkpoints and CUDA path of the earlier count releases. It reconstructs Markov scores from the signed Current posterior banks and HMC transition parameters. It checks the original-grid event and stage counts for all arms, offsets and fits and checks Markov on the nine-lag support. The intermediate bank is an authorized local product containing per-PSG counts.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m scripts.sit_bspc_review_recount `
  --aggregate aggregate --cost-counts $costCounts --counts $destinationCounts `
  --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification `
  --isruc $isruc --out local_review_counts
python -B -m scripts.sit_bspc_review_selection `
  --aggregate aggregate --cost-counts $costCounts --counts $destinationCounts `
  --recount local_review_counts --out replay_review_results
python -B verify_s5.py --replay replay_review_results --reports review_selection.json
```

Use fresh output paths. The aggregation path runs on CPU if you have the issued recount banks and receipts. Compare the CSV alongside the report with the packaged copy. The archive ships cohort-level results and the synthetic timelines.

## Rebuild and verify the cadence comparison

Run with the same single-thread settings. The sealed 24-record CPU trace bank gives the saved nominal cutoffs, reference labels, delivered stage calls and measured local elapsed times. Obtain `$timedTraces` under the access conditions for the [timed replay](stage_at_delivery_replay.md). The retained calls preserve their original input and delivery times, and the coarser stream forms edges between consecutive retained calls. The analysis uses the original confirmed scorer and verifies both original A-stream reports.

```powershell
python -B -m scripts.sit_bspc_review_cadence --out replay_cadence_table
python -B -m scripts.sit_bspc_review_cadence --traces $timedTraces --out replay_cadence_results
python -B verify_s5.py --replay replay_cadence_results --reports cadence_recheck.json
```

`Cadence_recheck_results.tex` from this command gives the first two tables of Section S31. `cadence_recheck.json` and `cadence_summary.csv` give PSG-macro levels by stream, clock and deadline, and the paired contrasts. `eligible` gives pooled reference events with at least one qualifying scored slot. Opportunity in `levels` uses the PSG-macro rate. `lifetime` is scored exposure in milliseconds. The decimated and separately timed 30-s streams keep the same labels and may differ in delivery timestamps.

```powershell
python -B -m scripts.sit_bspc_cadence_opportunity --traces $timedTraces --out replay_opportunity
python -B verify_s5.py --replay replay_opportunity --reports cadence_opportunity_strata.json cadence_opportunity_strata.csv
```

The second command sequence generates `cadence_opportunity_rows.tex` for Table S86 and checks the accompanying JSON and CSV. Both deadlines use measured delivery. The opportunity check uses every scored edge, the later receipt time of its two calls, the current call's input cutoff and the documented end of the reference target. The program matches all ordered reference entries within each stream before it counts matches in each opportunity stratum. `both`, `only_15s` and `neither` indicate availability of a slot at both cadences, only with intermediate calls or at neither cadence. In the within-stratum columns, recall is a percentage averaged across PSGs with reference support in that stratum. The contribution divides the net match gain in the stratum by the total number of reference entries in each PSG and averages over PSGs. The intervals use the paired PSG draws from the cadence analysis. JSON `null` and blank CSV fields indicate undefined values. The archive contains only cohort aggregates from one fitted model.
