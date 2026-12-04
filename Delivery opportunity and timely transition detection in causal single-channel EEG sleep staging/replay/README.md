# Supplementary File S5 · Analysis replay

## Symmetric and confirmed F1 at the same workload cap

The review replay entry provides commands for the primary selection table, Sections S29–S31, synthetic notification cases and the same-stream opportunity strata. The recount uses the issued operating-point inputs and timed traces. [Review replay instructions](docs/peer_review_replay.md)

## Frozen rules under nonzero delivery overhead

The [fixed-clock replay entry](docs/frozen_workload_clock_replay.md) defines the two endpoint denominators, regenerates the main fixed-rule and joint-attainment table and Section S28, and lists authorized-input commands.

## Destination-stage notifications and actual workload

See the [notification and workload replay entry](docs/destination_workload_replay.md) for tests, field definitions and authorized-input commands. Run `python -B -m scripts.sit_bspc_destination_products --out replay_destination_products` to regenerate the original workload plot and Sections S26–S27 from the aggregate results.

## Current-stage recovery and global agreement strata

See the [scored-stage replay entry](docs/stage_at_delivery_replay.md) for the new endpoint, authenticated inputs and the four new JSON/CSV summaries. Run `python -B -m scripts.sit_bspc_notification_products --out replay_stage_products` from the S5 root to generate the main Table 5 input, the earlier unmatched-cap plot and Sections S23–S25. The earlier independent agreement scores remain available for comparison.

## Clock-window and event-budget analyses

Sections S21–S22 use `aggregate/clock_components.json` and `aggregate/event_budget.json`. The matching CSVs contain window effects and the actual rates under each cap. Run `python -B -m scripts.sit_bspc_clock_budget_products --out replay_windows_tables` from this directory to regenerate the two sections from the supplied aggregates. The [replay entry](docs/transition_evaluation_replay.md) documents the axes, tests and exact recount commands. Analyze the same authorized inputs under the data providers' terms.

## Transition evaluation replay

Run the six-call example, regenerate the clock tables and plot, or recount using authorized inputs. The [versioned replay entry](docs/transition_evaluation_replay.md) gives the commands and explains the clock and support fields. These tables cover the absolute event metrics and paired interaction in Table 3, the instrumented replay in Table 4 and the independently matched strata reported as a sensitivity in S19/S25.

```powershell
python -B verify_s5.py
python -B -m scripts.score_ordered_transitions examples/transition_two_clocks.csv --deadline-ms 30000 60000 --extra-delay-ms 1
python -B -m scripts.sit_bspc_stream_products --out replay_products
```

This supplement accompanies *Delivery opportunity and timely transition detection in causal single-channel EEG sleep staging*. It includes code, protocols, synthetic checks and cohort-level reports for the schedule, calibration and decision-availability analyses in the manuscript and Supplementary File S1. Exact replay uses authenticated inputs. Contact the corresponding author for access under the providers’ terms.

The manuscript LaTeX archive includes `figure_source/Render_main_figures.py` for the current Figures 3–7. With Matplotlib 3.7.2, pass `--aggregate` the path to the extracted S5 `aggregate` directory, `--directed-transitions` the S2 CSV and `--out` the figure output directory. The product commands in the analysis entries use the filenames assigned to those analyses at the time of replay.

## Verify the archive and synthetic checks

Extract the archive and run the commands from its root. The reference environment used Python 3.9.12, NumPy 1.23.5, SciPy 1.10.1, PyTorch 1.12.1+cu113, h5py 3.14.0 and WFDB 4.1.2. Use the indicated versions and single-thread settings for byte comparisons. Summary replay and matching run on CPU. Waveform inference uses CUDA with the original model and mixed-precision call path. For dependency details, see `requirements.txt`.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B verify_s5.py
python -B -m scripts.sit_bspc_revision_controls demo
python -B -m scripts.sit_bspc_review_clock demo
```

The schedule check covers equality of edge outcomes when one endpoint agrees, disagreement at both endpoints, calibration ties and absence of a fit. The timing check compares the matcher with exhaustive search on small schedules and verifies that candidate edges can lie outside the set of expert-agreed reference changes, within a contiguous scored block.

## Replay schedules and paired calibration

Set `$evidence` to the authorized evidence root containing `round10/layout_score.json`, `round10/layout_counts/`, `round11/score.json` and `round11/counts/`. Set `$run` to the directory with the issued `schedule_counts/` banks and `schedules.json`. The latter is available in `aggregate/`. Use fresh output paths.

```powershell
New-Item -ItemType Directory -Path replay
python -B -m scripts.sit_bspc_round13_schedules score --evidence $evidence --counts "$run/schedule_counts" --out replay/schedules.json
python -B -m scripts.sit_bspc_revision_controls transport --evidence $evidence --run $run --out replay/operating_points.json
python -B verify_s5.py --replay replay --reports schedules.json operating_points.json
```

For the endpoint diagnostic, the evidence root also needs the frozen posteriors and score banks and the eight-layout fit. With authorized R9–R11 archives, `python -B -m scripts.sit_bspc_round13_reproduce prepare --archives $archives --out recount/inputs` reconstructs that evidence subset. Set `$mghVerification` to the installed MGH verification labels and headers from PhysioNet/CinC 2018 v1.0.0. Set `$isruc` to ISRUC-Sleep Cohort I. Waveform inference is unnecessary for this diagnostic.

```powershell
python -B -m scripts.sit_bspc_revision_controls edges --role holdout --raw $mghVerification --evidence $evidence --run $run --out replay/edges_holdout.json
python -B -m scripts.sit_bspc_revision_controls edges --role isruc --raw $isruc --evidence $evidence --run $run --out replay/edges_isruc.json
python -B verify_s5.py --replay replay --reports edges_holdout.json edges_isruc.json
```

In endpoint JSON, support columns give the proportions among stable and changing reference edges. Within-subset rates follow the listed metric order and fixed/alternating order. The phase rates use the listed even/odd layout order.

## Replay the decision-availability and waveform results

For decision availability, add the original receipts and banks under `round3/{discovery,holdout}`, `round6/predictions/holdout`, `round6/predictions_isruc_final`, `round6/counts/` and `round8/counts/` to the evidence root. The waveform transport summary uses the three waveform count banks and receipts provided separately as `$waveCounts`, plus `round6/counts/`. Set `$mghInitial` to the MGH initial release root. Use the original MGH release catalogs and matching reference and signal files as required by each command.

```powershell
python -B -m scripts.sit_bspc_review_clock score --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --out replay/decision_clock.json
python -B -m scripts.sit_bspc_review_waveform summarize --evidence $evidence --counts $waveCounts --out replay/waveform_matched.json
python -B verify_s5.py --replay replay --reports decision_clock.json waveform_matched.json
```

To regenerate those three waveform count banks, also supply the frozen eight-model HMC fit under `round2/fits/`, `round6/predictions/discovery`, and the signed EEG and scoring releases. Count into a new local directory. The scorer requires exact equality of the archived epoch calls for both layouts and all seeds at zero offsets. It verifies class totals, stable and changing edge counts and exact typed matches against the original counts before emitting a receipt. The ISRUC-I waveform path extracts the authenticated EDF reading and screening functions from the archived parser source. A GPU environment with different precision or kernels may fail the zero-offset equality check. The counts-only replay uses the issued banks.

```powershell
python -B -m scripts.sit_bspc_review_waveform count --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --out recount/wave_counts
```

Decision-clock offsets of 0, 30 and 60 seconds refer to the label availability at epoch close relative to the expert-scored reference boundary. The columns partition the 0–60-s matches. The total equals symmetric ±30-s index matching because the admissible pairs coincide. Each interval array gives its point, 2.5th percentile and 97.5th percentile in that order. In waveform calibration profiles, rate columns follow the first four entries in `metric_order`. Paired intervals repeat selection on MGH initial or use the observed rules on the same evaluation resamples. Benchmark and gap counts use all 1,000 draws. Membership in a reselected interval depends on a complete fit and defined rates. ISRUC-I references share PSG resample weights.

## Replay post-boundary ordered recovery and the calibration contrast

Use the same authenticated evidence, raw label roots and waveform count banks described above.

```powershell
python -B -m pytest -q tests/test_sit_bspc_review_followup.py
python -B -m scripts.sit_bspc_review_followup calibration --evidence $evidence --counts $waveCounts --waveform-report aggregate/waveform_matched.json --out replay/calibration_contrast.json
python -B -m scripts.sit_bspc_review_followup recovery --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --out replay/post_boundary_typed.json
python -B verify_s5.py --replay replay --reports calibration_contrast.json post_boundary_typed.json
```

The `calibration_contrast` tables contain `(A_cal − D_cal) − (A_default − D_default)` in pp. The `estimates` axes are panel, metric and interval component (point, lower bound and upper bound). The `defined_draws` counts apply to each panel and metric. The fixed interval conditions on the observed calibration pair. The reselected interval uses independently resampled calibration PSGs and retains the draws with a fit and all four rates defined. Both conditions use the same target weights within each draw. Attainment counts are separate.

The `post_boundary_typed` report includes one-to-one ordered assignments for the default rules at 30 and 60 seconds, with a 30-second minimum eligibility. `absolute` axes are panel, layout, deadline, metric and interval component. `A_minus_D` omits the layout axis. Rates are percentages and their differences are pp. Each precision denominator counts all eligible predicted changes. The expert-agreed panel restricts the reference anchors and preserves the prediction denominator. The tests check the 30-s exact result, ordered stages, physical gaps and the within-draw calibration contrast.

## Replay ordered recovery after waveform calibration

Use the same evidence, including the frozen HMC checkpoints, original holdout and ISRUC-I prediction archives and original timing count banks; use the signed holdout and ISRUC-I waveforms and reference labels. Reuse the three issued waveform count banks (`$waveCounts`). The `count` step replays only the frozen CNNs, scoring the default offset and the offsets selected on any initial-sample bootstrap draw. Waveform argmax and exact-edge and stage counts must reproduce the archived inputs. It does not refit a CNN or choose offsets on an evaluation cohort. Keep timing banks local; as an alternative to recounting, obtain authorized copies from the corresponding author and set `$timingCounts` to their directory.

```powershell
$timingCounts = 'recount/deadline_counts'
python -B -m pytest -q tests/test_sit_bspc_calibrated_deadline.py tests/test_sit_bspc_review_followup.py
python -B -m scripts.sit_bspc_calibrated_deadline count --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --counts $waveCounts --waveform-report aggregate/waveform_matched.json --out $timingCounts
python -B -m scripts.sit_bspc_calibrated_deadline summarize --evidence $evidence --counts $waveCounts --timing-counts $timingCounts --waveform-report aggregate/waveform_matched.json --default-report aggregate/post_boundary_typed.json --out replay/calibrated_deadline.json
python -B verify_s5.py --replay replay --reports calibrated_deadline.json
```

In `calibrated_deadline.json`, `timing.default`, `timing.fixed` and `timing.reselected` use common evaluation draws. Inside each block, `absolute.estimates` uses the panel, layout (A/D), deadline (30/60), metric (recall/precision/F1) and interval (point/low/high) axes. `A_minus_D.estimates` and `contrast_change.*.estimates` omit the layout axis. `defined_draws` omits the interval axis. `contrast_change` subtracts the default contrast from the calibrated contrast within each draw. `operating_points` uses waveform metrics and the two full ISRUC-I references, not the expert-agreed anchor subset. Rate intervals do not condition on target attainment. Receipt hashes bind the report to the counted inputs. A full recount on other hardware can change receipt fields such as GPU name, even if the estimates match; compare the `results` arrays if the receipt hash differs.

## Replay overlap, event cost, target sensitivity and the same-grid Markov comparison

Use the same signed evidence and waveform counts as above. `$costCounts` holds the three new authorized count banks. For a full recount set `$markovFit` to the authenticated `round11/fit/` parameter directory (receipt `c826456f…`, available from the authorized Round 11 addendum). The evidence root must also include `round11/{score.json,counts/}`, `round3/{discovery,holdout}` and `round10/isruc_prediction/` for the frozen Current posteriors. Supply all three raw signal and reference roots. The earlier `$timingCounts` banks serve as equality anchors on the full-reference panels; use the issued banks for byte comparison. All 81 normalized offsets are recounted for each of the three arms. Markov counts on the nested nine-lag grid are checked against the Round 11 bank before the original-grid evaluation. No new weights are fitted.

```powershell
$costCounts = 'recount/deadline_cost_counts'
python -B -m pytest -q tests/test_sit_bspc_operating_sensitivity.py
python -B -m scripts.sit_bspc_deadline_cost_counts --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --counts $waveCounts --waveform-report aggregate/waveform_matched.json --timing-counts $timingCounts --markov-fit $markovFit --out $costCounts
python -B -m scripts.sit_bspc_operating_sensitivity --evidence $evidence --counts $waveCounts --waveform-report aggregate/waveform_matched.json --cost-counts $costCounts --baseline-report aggregate/calibrated_deadline.json --out replay/operating_sensitivity.json
python -B verify_s5.py --replay replay --reports operating_sensitivity.json
```

Definitions and selection rules are in `decisions/SIT_BSPC_operating_sensitivity_20261203.md`. Only `discovery` (MGH initial) selects offsets. The `settings` entries are the three FC targets, unmatched-event cost (`unmatched`), and the same-slot waveform/Markov contrast (`markov`). `estimates` contains per-arm and first-minus-second rates. `changes` subtracts the same draw at default from each calibrated run. For each role, the `arms.estimates` axes are reference panel, arm, metric and [point, 2.5th percentile, 97.5th percentile]. The `difference.estimates` arrays omit arm. `draws` omits the interval axis. FC, BA, miss, recall, precision, F1 and overlap shares are percentages (differences in percentage points); suffix `_h` denotes events per scored edge-hour. `null` denotes an undefined rate. `rule_counts` has two arrays, one per arm, with the no-fit count first and candidate indices 0 to 80 following. Attainment counts use all 1,000 draws, not just defined fits. An observed BA gap can exceed the tolerance even when the resampled offsets meet it in some draws.

`support.eligible_edges` totals edges once per reference, and `event_totals` audits count numerators and denominators summed over the four model seeds and PSGs at observed offsets. These totals do not determine the macro rates in `estimates`, which weight PSGs equally after forming ratios. For hardware-dependent recounts, compare the numerical `settings` and `support`, since count receipts include runtime environment fields. The released archive contains cohort-level reports. Request the signed model and recording-level inputs through the corresponding author under the providers’ terms.

## Replay constrained selection and joint matching

Use the issued `discovery`, `holdout` and `isruc` count banks and JSON receipts from the operating-sensitivity analysis. Set `$costCounts` to the directory containing those files. The published sensitivity report pins the receipts. All 81 offsets for both layouts are evaluated on MGH initial, maximizing PSG-macro 60-s ordered F1 under the per-layout FC and BA limits. The CLI then reports held-out results for the two layout-specific rules, the selected layout, and default adjacent history.

```powershell
python -B -m pytest -q tests/test_sit_bspc_rule_selection.py
python -B -m scripts.sit_bspc_rule_selection --cost-counts $costCounts --sensitivity-report aggregate/operating_sensitivity.json --out replay/rule_selection.json
python -B verify_s5.py --replay replay --reports rule_selection.json
```

In `rule_selection.json`, `selected_layout` uses 0 for A and 1 for D. The layout-count vector uses no fit, A and D. Rule-count vectors use no fit followed by indices 0–80. For `evaluation`, arm order is A, D and the rule of the initial-set winner. Interval entries give point, lower and upper bounds. `fixed` holds the rule and selected layout fixed across evaluation draws. `reselected` repeats both choices on MGH initial. The paired contrasts from default use the same evaluation weights in each draw. `matched_and_both_higher` requires both operating constraints per arm, both between-arm gaps within 1 percentage point, and positive A-minus-D contrasts in both recall and precision. Attainment and joint counts use all 1,000 draws. Marginal intervals use defined contrasts.

The supplied split and grid implementations include `scripts/sit_bspc_mgh_release.py`, `scripts/sit_bspc_round3_cohort.py` and the authenticated original-grid reader `scripts/sit_bspc_review_inputs.py`. The verification rule also uses the recorded exclusions from its sealed cohort evidence.

## Review inputs for Table 6 and the supplementary operating-point tables

Request the issued full-grid count banks and their JSON receipts from the corresponding author at `yqxie@xidian.edu.cn`, specifying “BSPC Table 6 and the supplementary operating-point tables CPU replay.” Access follows the providers' terms and the authors' authorization. Put the three `.npz` and three `.json` files in `$costCounts` without renaming them. The embedded `bank_sha256` in each authenticated receipt pins the corresponding `.npz`.

| Cohort | Bank and receipt stem | JSON receipt SHA-256 |
| --- | --- | --- |
| MGH initial | `discovery` | `141e537410b6f374a71f102c57dbed1d2489f08f67efe1fe8379551d9a25134d` |
| MGH verification | `holdout` | `c67e7142b36dad785a83e2acb0e63ab7c5911f65e46ae8d3b3e65f3ad5c2ce9a` |
| ISRUC-I | `isruc` | `c78799afb4d83a1a06f7df1e7a2f72f0eea290e24f4be7b2a4bc63378282e3c4` |

The matched-target analysis in Section S20 uses `joint_target_comparison` from `rule_selection.json` and `settings.fc16`, `settings.fc17` and `settings.fc18` from the issued `operating_sensitivity.json`. The rule-selection command above verifies the matched operating-point rate and contrast intervals against that issued report. Table 6 and the equal-objective differences use `equal_objective.json`. For these checks the supplied reports and the six files above suffice. The commands read counts and run on a CPU. The signal recount instructions identify the additional inputs for rebuilding those counts.

```powershell
python -B -m scripts.sit_bspc_equal_objective --cost-counts $costCounts --sensitivity-report aggregate/operating_sensitivity.json --selection-report aggregate/rule_selection.json --out replay/equal_objective.json
python -B verify_s5.py --replay replay --reports rule_selection.json equal_objective.json
```

In `equal_objective.json`, `arms` lists waveform A, waveform D and Markov A. `default` uses zero offsets. `fixed` uses the observed optimal offset of each arm, and `reselected` fits each arm again in each MGH initial draw. The contrast fields use paired evaluation weights. `waveform_A_minus_markov` subtracts Markov A from waveform A, and `change_from_default` uses each arm's own default. `both_A_attained_and_waveform_higher_f1` counts draws where both A rules attain the limits and waveform A has higher F1. Differences in percentages are percentage points. Differences in unmatched events retain units of events per scored edge-hour.

## Replay two-scorer ordered agreement

Set `$evidence` to the root with the three `round6/counts` banks and receipts and `round6/predictions_isruc_final`. Set `$isruc` to the ISRUC-I release root that contains the two scorer text files within each subject folder. The replay authenticates the grid and scorer files and checks the counts for each PSG against the original expert count bank. It uses the frozen grid and annotations, with no signal inference.

```powershell
python -B -m scripts.sit_bspc_rater_agreement --evidence $evidence --isruc $isruc --out replay/rater_agreement.json
python -B verify_s5.py --replay replay --reports rater_agreement.json
```

The axes of `macro_pct` follow tolerances 0, 30 and 60 seconds, then `metric_order`, then point estimate and marginal percentile bounds. Tolerances are symmetric about each boundary. The reported matched fractions use the R1 and R2 event counts, respectively. Symmetric event F1 divides twice the matched count by their sum. The PSG averages weight each of the 97 recordings equally. `matched_totals` and `reference_totals` give pooled audit counts.

## Replay the same-prediction comparison in Table 2 and Section S17

Use the authenticated Round 6 default CNN predictions, Round 6 and Round 8 count banks and receipts, MGH verification release catalog and label files, and the paired ISRUC-I scoring files described in the decision-availability section. Only the Round 6 discovery count bank and receipt are needed from MGH initial to reproduce the bootstrap RNG sequence. This replay needs neither signal inference nor offset fitting. The `inputs` entries in `aggregate/metric_clock.json` record the evaluation receipts. Authorized inputs are available by request as described above.

```powershell
python -B -m scripts.sit_bspc_metric_clock demo
python -B -m scripts.sit_bspc_metric_clock score --evidence $evidence --mgh-initial $mghInitial --mgh-verification $mghVerification --isruc $isruc --out replay/metric_clock.json
python -B verify_s5.py --replay replay --reports metric_clock.json
```

Each metric has adjacent (`A`), displaced (`D`) and paired contrast (`A_minus_D`) entries in point, lower and upper percentile order. `symmetric_at_*` records contributions to ordered recall at each assigned availability time. `symmetric_rematch` measures recall regained when reoptimizing within the deadline. The surplus equals the contributions at −30, 0 and +90 s less that regain. `available_0_to_60` is the sensitivity with the 0-s call permitted. `unmatched_*_h` gives rates per scored edge-hour. Read the denominator and tie conventions in `decisions/SIT_BSPC_metric_clock_20261203.md`.

## Replay common-window model and scorer comparisons

For Table S47 and the model–scorer F1 values in the default transition results, set `$evidence` to the directory containing `round6/counts/{discovery,holdout,isruc}.npz` and the three matching `.json` receipts. Request these authenticated original-grid counts separately from the Table 6 and the supplementary operating-point tables inputs. The receipt pins are in `aggregate/symmetric_comparison.json` under `inputs`. This CPU replay uses these six files and the supplied code.

```powershell
python -B -m scripts.sit_bspc_symmetric_comparison --evidence $evidence --out replay/symmetric_comparison.json
python -B verify_s5.py --replay replay --reports symmetric_comparison.json
```

`typed_F1` reports PSG-macro ordered event F1 for each model and reference at absolute tolerances 0, 30 and 60 seconds. Each list contains a point estimate and lower and upper 95% bounds in that order. Read scorer–scorer F1 in `isruc.agreement.intervals`. All ISRUC-I series use the same paired PSG draws and common co-scored grid. Each comparison uses its own reference and predicted event counts within that grid.

## Cross-architecture comparison and delivery replay in Table 3 and Section S18

The [transition scoring protocol](docs/ordered_transition_scoring_protocol.md) and `scripts.score_ordered_transitions` apply to any aligned epoch predictions. The small CSV example and synthetic checks run with only Python, NumPy and SciPy.

```powershell
python -B -m scripts.score_ordered_transitions examples/transition_clock.csv --extra-delay-ms 1
python -B -m unittest discover -s tests -p test_score_ordered_transitions.py
```

For full recount, request the authenticated evidence listed below from the corresponding author under the providers’ terms. Use the local MGH verification catalog, headers and two annotation exports and the two scorer files per admitted ISRUC-I subject. The recount verifies their hashes, reads frozen calls and runs on CPU. Set `$evidence`, `$mghVerification` and `$isruc` as above. Use a fresh output path.

| Evidence path | Scope |
| --- | --- |
| `round3/holdout` and `round4/predictions/holdout` | Frozen CNN–GRU and spectral-attention calls for MGH verification |
| `round6/predictions/holdout` and `round6/predictions_isruc_final` | Default waveform CNN calls |
| `round6/counts/{discovery,holdout,isruc}` | Issued exact counts and annotation receipts, plus MGH initial roster length for bootstrap compatibility |
| `round7/predictions/{holdout,isruc}` and `round8/predictions/{holdout,isruc}` | Issued physical grid bindings |
| `round8/counts/{holdout,isruc}` | Original symmetric counts and timing bins |
| `round10/isruc_prediction` | Frozen ISRUC-I GRU and spectral-attention calls |
| `round10/layout_counts/{holdout,isruc}` | Issued exact and stage metrics on matched nine-lag support |

```powershell
python -B -m scripts.sit_bspc_transition_transfer --evidence $evidence --mgh-verification $mghVerification --isruc $isruc `
  --holdout-layout-pin 02807023d1d498551b9e6c537762da0917e6dd68757630890a6b0b1badf9e747 `
  --isruc-layout-pin 01465d13dedfac7c59cf33932651bb334240e81fe19e979c973d49c3d20c1681 `
  --out replay/transition_transfer
python -B verify_s5.py --replay replay/transition_transfer --reports transition_transfer.json
python -B -m scripts.sit_bspc_transition_transfer_products aggregate/transition_transfer.json --out replay/transfer_products
```

The optional product renderer uses Matplotlib 3.7.2. `transition_transfer.json` gives input and code hashes, marginal percentile intervals and seed-level PSG averages. In each grid, reference and model panel, the axes for `deadlines` are layout, window definition, deadline, added delay, metric and interval entry. The report lists the order of each axis. `deadline_delay_loss` is input-qualified zero-overhead minus delayed performance. `delivery_minus_post_input` compares window definitions at identical delays. `delivery_delay_change` is delayed minus nominal delivery-only performance. The paired contrasts use common PSG weights. `per_seed` keeps the same order with seed after layout and without intervals. `metrics.csv` gives the six scores and recall components, and `delay_sensitivity.csv` gives the window-by-delay levels. Values use percentages or pp for recall, precision and F1. `unmatched_per_hour` uses changes per scored edge-hour.
