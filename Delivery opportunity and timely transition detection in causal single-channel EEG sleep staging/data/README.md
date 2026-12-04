# Aggregate results for delivery opportunity and timely transition detection in causal single-channel EEG sleep staging

**Related manuscript:** Delivery opportunity and timely transition detection in causal single-channel EEG sleep staging  
**Creators:** Zihao Gong, Jiran Li, Ke Huo, Yubin Han, Guangyu Shi, Yongqiang Xie  
**Original analysis code:** [EEG-BSPC paper directory, commit 5d3a3b850e2a2e7c9b6fe4a81ecf6a3f7e1dc695](https://github.com/Andy-Zi-Gong/EEG-BSPC/tree/5d3a3b850e2a2e7c9b6fe4a81ecf6a3f7e1dc695/Temporal%20context%20placement%20and%20boundary%20error%20trade-offs%20in%20single-channel%20EEG%20sleep%20staging)

## Contents

| File | Rows | Scope |
| --- | ---: | --- |
| `Supplementary_File_S2_Directed_transitions.csv` | 480 | Original-grid outcomes for all 20 ordered stage transitions by model and reference. |
| `Supplementary_File_S3_Policy_sensitivity.csv` | 2,160 | Deterministic operating points across the false-cut caps, balanced-accuracy floors and rule families in the manuscript. |
| `Supplementary_File_S4_Held_out_folds.csv` | 400 | Fold-level calibration and held-out metrics on the two ISRUC-I references. |
| `Joint_compliance_sensitivity.csv` | 8 | Adjacent MLP minus adjacent Markov stage and boundary differences at the 16% local calibration cap, with intervals conditional on both methods meeting the held-out targets. |
| `schedule_controls/schedules.json` | | Phase-balanced schedule contrasts for the shared-readout analysis in Supplementary File S1. |
| `schedule_controls/edges_holdout.json` | | Endpoint-disagreement rates and phase-specific results for MGH verification. |
| `schedule_controls/edges_isruc.json` | | Endpoint-disagreement rates and phase-specific results for the two ISRUC-I references. |
| `schedule_controls/operating_points.json` | | Attained rates, paired differences and rate-matching counts for the two jointly calibrated comparisons. |
| `waveform_controls/decision_clock.json` | | Decision-availability recall by reference, layout, match type and availability offset. |
| `waveform_controls/waveform_matched.json` | | Original-grid waveform CNN calibration profiles, attained rates, intervals and joint attainment. |
| `waveform_controls/post_boundary_typed.json` | | Ordered recall, precision and F1 after observing the new-stage epoch, at 30- and 60-s deadlines. |
| `waveform_controls/calibration_contrast.json` | | Paired changes in the layout contrast with fixed and reselected offsets. |
| `waveform_controls/calibrated_deadline.json` | | Held-out 30/60-s ordered recovery at default and matched calibration, with fixed and reselected intervals, contrast changes and achieved working points. |
| `waveform_controls/operating_sensitivity.json` | | Overlap, unmatched events per scored edge-hour, target sensitivity and same-grid Markov comparisons with absolute and paired estimates. See Supplementary File S5 for code and field definitions. |
| `SHA256SUMS.txt` | | SHA-256 checksums of this README, the twenty-three CSVs and the twenty-nine JSON reports. |

## Common definitions

`A` uses the current epoch and the two immediately preceding epochs, with lags `(2,1,0)`. `D` uses lags `(6,5,0)`. Each epoch spans 30 s. A PSG is a polysomnogram. MGH verification and MGH initial are separate groups of recordings from the same release. ISRUC-I R1 and R2 are two scorers on the same recordings. The directed outcomes in S2 pool reference edges across PSGs. S3, S4 and the joint sensitivity use PSG-macro aggregation. Percentages are on a 0–100 scale. Differences in rates are in percentage points (pp).

- `false_cut` divides predicted changes on reference-stable edges by all reference-stable edges.
- `miss`, `correct_pair` and `wrong_pair` divide no-change predictions, correctly directed changes and wrong ordered pairs by reference changes, respectively. `ba` is mean recall over the stages supported within each reference PSG.
- `typed_precision` divides correct pairs by predicted changes. `typed_f1` averages per-PSG F1 as described in the manuscript. `R` denotes REM sleep. `recall_*` and `predicted_*` denote stage recall and the percentage of epochs assigned to a stage, respectively.

## CSV columns

**S2.** `reference`, `model` and `direction` (for example, `N2->R`) identify the comparison. `wave` uses the default waveform CNN argmax. `nominal` uses the unshifted argmax of the shared score head fit on layouts A and D for the original-grid analysis. `n_edges` and `n_records` are the number of reference changes and supporting PSGs for that direction. `outcome` is `no_change`, `incorrect_directed_pair` or `correct_directed_pair`. `adjacent` and `displaced` are the corresponding pooled-edge rates. The selected-direction table in S1 weights supporting PSGs equally. `delta` is adjacent minus displaced in pp. Fields ending in `_lower` or `_upper` give paired-PSG percentile bounds for the corresponding estimates.

**S3.** `arm` identifies the readout and layout (`adjacent` and `displaced` are the MLP, `smooth_*` is averaging, `markov_*` is the Markov filter and `linear_*` is the affine readout). `reference` identifies the evaluation panel. `cap` gives the upper false-cut rate in percent. `floor` gives the absolute BA threshold in percent or `relative` for default BA minus 2 pp. `absolute_floor` gives the numerical BA threshold in both cases. `mode` is `expanded_miss` (minimize exact misses), `expanded_pair` (maximize correct-pair recall) or `single_class` (minimize exact misses using only unshifted and one-class shifts). `id` is the rule index. `-1` and blank outcome cells indicate no feasible rule. The last four columns give attained values.

**S4.** `setting` gives the nominal FC cap and the common or relative BA floor for selection. `fold` is an index from 0 to 4. `reference` is 1 or 2. `test_psgs` is the size of the held-out fold. `rule_id` indexes the selected candidate. `selection_*` metrics use the R1 calibration complement. Remaining metrics describe the held-out fold against the specified reference, using the same predictions for R1 and R2. The four direction columns give exact correct-pair recall among PSGs with the corresponding reference direction.

**Joint sensitivity.** The calibration and held-out thresholds appear in the column names and values. `paired_complete_draws` counts draws with both methods fitted on all five folds, and `jointly_compliant_draws` counts the subset with both methods attaining the two held-out targets for the stated reference. `mlp_minus_markov_pp` gives the observed paired difference. The two `conditional_percentile_95_*` columns give percentile bounds among jointly compliant draws. The analysis reused the 1,000 fold-stratified draws of the manuscript.

## Source data and reproducibility

- [Haaglanden Medisch Centrum sleep staging database v1.1](https://doi.org/10.13026/t79q-fr32)
- [PhysioNet/Computing in Cardiology Challenge 2018 training release v1.0.0](https://doi.org/10.13026/6phb-r450)
- [ISRUC-Sleep Cohort I](https://sleeptight.isr.uc.pt/)

S2 reproduces the frozen Round 6 directed-transition product. S3 and S4 reproduce the frozen Round 11 rule-sensitivity and held-out-fold products. The joint sensitivity reuses the authenticated Round 11 ISRUC-I counts, fold assignments and resampling seed 20261229, following the study's cross-fitting and percentile calculations. The two tested methods are `adjacent` and `markov_a` in the analysis code.

The schedule JSON files contain cohort-level results. Their percentile intervals list the point estimate, lower bound and upper bound in that order. The endpoint files give the rate of double disagreement among stable and changing edges, the event rates within those subsets and the rates for each track. In the calibration file, `difference` repeats joint rule selection on resampled MGH initial PSGs, while `difference_fixed` uses the observed choices. Each comparison reports the number of complete calibration fits, both-arm benchmark attainment and both-arm attainment with FC and BA gaps at most 1 pp. These counts use all 1,000 draws. ISRUC-I references share the evaluated recordings. Manuscript Supplementary File S5 supplies the corresponding code and replay instructions.

The waveform calibration report gives per-panel A and D rates, paired changes and fixed-rule intervals. Calibration profile columns follow the first four entries in `metric_order`. In the timing report, 0, 30 and 60 seconds partition the matches available in the 0–60-s window at epoch close. The total counts the same matches by cardinality as symmetric ±30-s boundary-index matching. 

The post-boundary report uses a new typed assignment at each deadline. Precision uses all eligible predictions of changes, including in the expert-agreed panel. Axis orders are given in the S5 replay instructions. The calibration contrast subtracts the default A − D from the calibrated A − D within the same draw. Its confidence intervals retain all complete draws with defined rates regardless of target attainment.

The files contain cohort-level, fold-level and paired aggregate estimates. Source EEG, hypnograms and recording identifiers are held by their original providers or the study archive. Access to recording-level inputs is subject to source-data terms and author approval.

The waveform reports also include `rule_selection.json` for constrained 60-s F1 and joint target results and `rater_agreement.json` for retrospective scorer agreement on the common grid. See S5 for the metrics and replay commands.

The `equal_objective.json` report compares waveform and Markov under a common 60-s F1 criterion and operating limits. The `symmetric_comparison.json` report uses the same typed symmetric tolerances for scorer and model comparisons on the co-scored grid. See S5 for the field definitions and replay commands.

`metric_clock.json` compares transition scores from the same frozen calls and decomposes the symmetric recall surplus by output time. The S5 README gives the field definitions and replay commands.

`transition_scoring/transition_transfer.json` gives cross-architecture transition scores at each delivery delay with paired PSG intervals and per-seed cohort estimates. `transition_scoring/metrics.csv` gives the six event scores, paired layout contrasts and symmetric-to-deadline recall components. `transition_scoring/delay_sensitivity.csv` gives ordered recall, precision, F1 and unmatched predictions per scored edge-hour by deadline, delivery policy and simulated delay. Both CSVs identify the reference, grid, architecture and layout. S5 includes the scoring protocol and field definitions.

The `clock_metrics` report and `ordered_clock_metrics.csv` give the absolute ordered event scores and paired recall contrasts. `scorer_strata.csv` gives ordered recall by exact inter-scorer agreement on the original grid. `stream_timing.json` and `stream_timing.csv` contain aggregate local CPU replay timings, paired score changes and deadline curves. The S5 replay entry gives the commands and identifies the authorized per-record inputs.

`transition_scoring/clock_components.json` and `.csv` give clock and window comparisons, absolute ordered event rates and symmetric-assignment tie extremes. `transition_scoring/event_budget.json` and `.csv` give the nominal and 1-ms shared-cap sensitivities, operating points and attainment across the five caps. Read the S5 transition evaluation replay entry for dimensions and selection details.

`transition_scoring/stage_at_delivery.json` and `.csv` give the strict, confirmed ongoing and censoring-inclusive event scores at the same exposure. The two `notification_budget` files give fixed-offset results under the original caps and BA floors, including recall and both total and unmatched changes per scored edge-hour. The two `global_strata` files report recall after allocating globally assigned matches to agreed and other transitions. `notification_replay.json` and `.csv` compare nominal and measured delivery on the same calls for each stream. Follow the S5 scored-stage replay entry for axis orders and source receipts.

`transition_scoring/destination_workload.json` contains default paired recall for destination-only and ordered notification credit, clock opportunity, all scores for the 81 offsets and total-cap selection and transfer. `destination_notifications.csv`, `workload_candidates.csv` and `workload_caps.csv` give corresponding long-form summaries. Read the S5 notification and workload replay entry for axes and authorized-input commands.

`transition_scoring/frozen_workload_clock.json` describes conditional recall, precision and the unchanged workload and balanced accuracy under nominal and delayed scoring of fixed rules. `frozen_endpoint_rates.csv` and `frozen_workload_attainment.csv` provide endpoint estimates and all-draw counts. See the fixed-clock replay entry in S5 for axes and commands.

## Additional notification analyses

`transition_scoring/review_selection.json` contains calibration and evaluation of three F1 objectives under a common cap. It includes fixed-rule and reselected intervals, failure categories, nightly workloads, matched notification rates and destination-specific results with continuation at delivery. `review_selection.csv` gives the long-form operating rates. `cadence_recheck.json` and `cadence_summary.csv` give the scores and paired contrasts after withholding alternate calls from the timed 15-s stream. `cadence_opportunity_strata.json` and `cadence_opportunity_strata.csv` give pooled counts and paired PSG-macro summaries at 30 and 60 seconds. The strata identify entries with a documented delivery slot at both cadences, only with intermediate calls or at neither cadence. `within_stratum_recall` averages recall over PSGs with entries in that stratum. `contribution_to_overall_recall_gain_pp` weights each stratum's net gain by the full reference denominator within each PSG. Bounds are 95% paired PSG intervals. Empty strata have undefined within-stratum recall, stored as `null` in JSON and blank in CSV. The accompanying S5 documentation gives the reproduction commands. These files contain cohort-level aggregates.
