# Destination-stage notifications and actual workload

The [analysis protocol](../decisions/SIT_BSPC_destination_workload_20261204.md) fixes the two notification tasks and the rules for evaluating total workload. The same PSGs and frozen predictions contribute to the two endpoints. For the destination-only endpoint a predicted change qualifies if its new stage agrees with the reference destination and it meets the ordered endpoint's timing, support and episode-continuity constraints. The ordered endpoint additionally requires the correct preceding stage. Clock opportunity counts anchored changes with an eligible delivery slot before the target episode ends, independent of predicted stages.

## Display and synthetic checks

Run from the extracted S5 root using Python 3.9.12 and the scientific dependencies in [requirements](../requirements.txt). The package aggregates suffice for Figure 3 and Supplementary Sections S26–S27. The new test checks different predicted source stages, continuity and exclusive exit, and compares the optimized 30-s count against assignment on varied synthetic blocks. It also checks the total workload selector and disjoint BA-qualified ranges.

```powershell
python -B verify_s5.py
python -B -m unittest discover -s tests -p test_sit_bspc_destination_workload.py
python -B -m scripts.sit_bspc_destination_products --out replay_destination_products
```

## Recount on authorized inputs

Set `$evidence`, `$mghInitial`, `$mghVerification`, `$isruc` and `$costCounts` using the paths described in [the original replay entry](transition_evaluation_replay.md). Use all three role-specific cost count banks with their receipts. The default nine-lag counts also use the signed cross-architecture inputs specified there. For the original grid, the recount reads the signed waveform weights and authorized signals and runs the reference CUDA model with PyTorch 1.12.1+cu113. It authenticates the zero-offset calls and checks all 81 offsets against the issued stage, edge and ordinary ordered count columns. It saves the new role-specific count banks with their receipts. Run the second command in the same environment to reproduce the public aggregates. It checks the default ordered intervals against the previous stage-at-delivery reports and the earlier fixed rule intervals against the notification budget report.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m scripts.sit_bspc_destination_counts --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --cost-counts $costCounts --sensitivity-report aggregate/operating_sensitivity.json --event-budget aggregate/event_budget.json --out recount_destination_counts
python -B -m scripts.sit_bspc_destination_workload --counts recount_destination_counts --cost-counts $costCounts --sensitivity-report aggregate/operating_sensitivity.json --event-budget aggregate/event_budget.json --stage-report aggregate/stage_at_delivery.json --notification-budget aggregate/notification_budget.json --out recount_destination
python -B verify_s5.py --replay recount_destination --reports destination_workload.json
```

The role-specific `support` arrays count reference entries and entries with an eligible slot by PSG, reference, support type and target stage. `matched` uses PSG, reference, layout, offset, seed, condition, endpoint and target stage. The two conditions are a 60,000-ms deadline with 0 and 1 ms of added delivery delay. `nine_support` shares the support axes. `nine_matched` introduces an architecture axis before layout and includes only default calls, so it has no offset axis. Contact the corresponding author for access to the supporting inputs under their providers’ terms.

## Aggregate axes and units

- `destination_workload.json` stores the frozen protocol, code and count receipts and the paired results. Under `default`, each `grid/reference/model` panel gives counts by target with `all` first. `recall` uses layout, condition, matched endpoint, target and interval. `destination_minus_ordered` omits the endpoint axis. `clock_opportunity` is by target and interval. The 10,000 paired PSG draws within reference share weights across layouts, clocks, tasks and architecture, and across the two ISRUC-I references.
- `candidates` stores all 81 tested offsets per layout in each reference panel, with metric order given by `metrics`. `total_ranges` gives the observed minimum and maximum rates over BA-qualified candidates for each arm. The overlap is the intersection of these ranges. `common_cap_envelope` gives the best observed eligible recall of each arm for integer caps in the overlap. `nearby_pairs` records A offset, D offset, A minus D total rate and A minus D confirmed ordered recall for each evaluated pair within the overlapping range and within 0.5 changes/h. The candidate comparisons describe this measured rule grid on the same PSGs.
- `caps` contains choices made on MGH initial before applying them to the verification and ISRUC-I sets. An index of −1 denotes absence of an eligible choice. In the selection histograms, bin zero counts missing selections and bin `k+1` counts offset `k`. The evaluation has fixed-rule and reselected intervals, each ordered as point estimate, 2.5th and 97.5th percentiles. Reselection intervals use the defined contrasts among 1,000 paired evaluation draws with independent calibration resampling. Attainment uses all draws and counts a missing choice as unattained. The same calibration choices and evaluation weights apply to both ISRUC-I references. The two role-level result arrays have reference, layout if applicable, metric and interval axes.
- `destination_notifications.csv` gives the default endpoint and clock-opportunity summaries in long form. `workload_candidates.csv` gives the observed scores and floor for each offset in each reference. `workload_caps.csv` gives fixed and reselected intervals and attainment. Its `offset_index` labels the observed choice, while `defined_or_attaining_draws` gives the count used for the interval or the count that attained the limits as appropriate. Defined bootstrap quantiles can accompany an undefined point when the full calibration sample yields no fit. The per-cap count tells how many draws contribute.

Recall, precision and balanced accuracy are PSG-macro percentages, with four fits averaged within each PSG and undefined rates omitted from the corresponding averages. Contrasts in these rates are percentage points. Workload is changes per scored edge-hour. Total counts all predicted changes, while unmatched uses the confirmed ordered endpoint. Undefined values are `null` in JSON and `nan` where applicable in CSV.
