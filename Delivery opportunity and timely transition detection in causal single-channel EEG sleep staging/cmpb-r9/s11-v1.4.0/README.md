# Sleep-stage notification replay toolkit, version 1.4.0

Software and aggregate companion to *Receipt-aware replay of sleep-stage notifications for closed-loop system design*. The toolkit implements receipt-aware sleep-stage evaluation. N2 and N3 are target-entry cases, not limits on the general scoring rule. See `CITATION.cff` and `MANIFEST.json` to identify the bundle. The public replay dependency is [the GitHub commit e206e86a149a6684dcc20da9a5d5abf9d85cdc62](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62). The version here is distributed as S11. DOI registration is pending any public deposit. The copied earlier scoring source retains its MIT notice in `demo/LICENSE.earlier_release`. The scope of that notice is the applicable earlier scoring code. New code redistribution and asset access follow author and provider terms.

The manuscript first evaluates timing and delivery requirements on unchanged calls across all stages. The N2 case reports both previously used deadlines, an exact scan of those policies on observed support, and the actual workload. The software includes conventional epoch agreement on the timed banks. The earlier archived scoring kernel and results retain their checksums.

## Run the examples and recreate the graphics

The tested environment uses Python 3.9.12, NumPy 1.23.5, SciPy 1.10.1 and Matplotlib 3.7.2 on Windows x64. `environment.yml` specifies those versions. `requirements.txt` is available for an existing Python 3.9 environment. The synthetic commands and figure render run offline after installing dependencies.

```text
conda env create -f environment.yml
conda activate sleep-stage-replay-toolkit
python -B verify_companion.py --out reproduced
```

This checks the manifest, reproduces the expected JSON for the frozen N2 trace, missing-output fixture and target-switching fixture, runs the replay, arithmetic and annotation-bound tests, and produces the five manuscript figures, the earlier 60.000-s forest plot and Figs. S7–S9 from aggregates. The archive contains no participant records, clinical call traces or model checkpoints. On a different platform, font builds can change PDF bytes and Python version metadata can change the example file. The conformance check compares JSON content apart from the runtime version field. Within the tested environment, the build also checks PDF bytes.

The earlier scoring examples can be run independently. `demo/replay_demo.py` scores a complete timed trace with a configurable cutoff gate. `validation/schedule_audit.py` audits planned versus realized opportunities for an ungated N2-entry rule and retains blank planned outputs. Each uses milliseconds on a shared EEG/receipt clock. Procedures and the CSV schema are given in the bundled S7 and S10 README files. The examples evaluate replay scoring semantics. A deployment would require clock-aligned input logs, controller timing and action testing.

```text
python -B demo/replay_demo.py demo/examples/two_entries.csv --deadline-ms 60000 60024
python -B validation/schedule_audit.py validation/example_missing_outputs.csv --deadline-ms 60000
python -B render_n2.py --data results/N2_replay_summary.json --grid results/workload_grid.csv --out artwork
```

## Select a target on the same recorded calls

```text
python -B demo/score_stage_target.py --target N2
python -B demo/score_stage_target.py --target N3
python -B demo/score_stage_target.py PATH_TO_ALIGNED_CSV --target N3 --deadline-ms 60000 --gate-30-s 0 --gate-15-s 150
```

The first two commands use the same synthetic timed trace. Only the target stage changes. The 30-s arm is a subset of the 15-s calls. The target selector accepts `W`, `N1`, `N2`, `N3` or `REM` and reports the entry ledger, measured opportunity, matches and workload. The CSV schema and complete paired-block constraints are those described in `demo/README.md`. This entry point does not infer a planned grid for missing calls or train a stager. The bundled `validation/schedule_audit.py` demonstrates planned versus realized support under missing outputs separately. The ordered scorer requires the source and destination; see S5 for that interface and its clinical grid checks.

## N3 timed case and all-stage evidence

`N3_case_protocol.md` specifies the exploratory second target task. The independently calibrated N3 gates are in `results/N3_frozen.json`. `results/N3_timed_case.json` and the corresponding CSV give both deadlines, both references for the same ISRUC-I recordings, and frozen versus ungated rules. The JSON reports actual nightly workload quantiles, opportunity strata and pointwise paired intervals. Workload is calculated on all exposed PSGs; recall excludes only those without a target entry. The measured analyses do not estimate independent output-loss rates.

The clinical N3 recount requires the authorized 192-PSG MGH calibration, 24-PSG timed MGH verification and 97-PSG ISRUC-I replay banks, and the unchanged S5/S6 files. Use the exact source seals in the result and run separate calibration and evaluation commands:

```text
python -B stage_case.py calibrate --supplements SUPPLEMENT_DIRECTORY --calibration AUTHORIZED_MGH_192_CAL --out recovered_gates.json
python -B stage_case.py evaluate --supplements SUPPLEMENT_DIRECTORY --calibration AUTHORIZED_MGH_192_CAL --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --frozen recovered_gates.json --frozen-sha256 FROZEN_SHA256 --out recovered_n3.json
```

Use the SHA-256 printed by calibration (the archived digest is `314947655a922af8d56b566dc2eb354703c6590d5eac375f5ad1c529c70b06e8`). Both reported N2 deadlines are checked against the sealed S6 counts and paired intervals before the equivalent N3 task is scored. A chronological independent recount checks the N3 entry, slot and matched counts. Only aggregates are exported by these commands.

Recreate the restored all-stage evidence from the unchanged, pinned S5 archive with `python -B allstage_evidence.py --s5 PATH_TO_S5_REPLAY_ZIP --out allstage.json`. The all-stage figure uses the nominal-receipt clock control on all verification PSGs and a separate measured-receipt check on 24 MGH PSGs. Neither is the N2 or N3 target-only workload comparison.

## Supporting figures, tables and assumptions

| Item | Contents |
|---|---|
| `results/N2_replay_summary.json` | Paired scores (all CIs pointwise), absolute and pooled counts, gate histories, nightly exceedances, both deadlines for all fits, latency, reserves, before-end vs deadline-only, and linked frozen input hashes. Workload is per scored edge-hour. Cadence pairs read 30 s / 15 s. Contrasts read 15 s minus 30 s. |
| `results/workload_grid.csv`, `matched_mean_workload.csv` | All 81 gates for each cadence and ceiling-independent recall–workload curves at the two deadlines for MGH timed, ISRUC-I R1 transfer and HSL. Equal-mean interpolation uses only bracketed targets and lists the paired bootstrap support fraction. |
| `supporting/FigS7.pdf` | Paired N2 recall differences at 5/h, 6/h and 7/h calibration ceilings and both deadlines. Bars are pointwise 95% participant bootstrap intervals. The frozen R1 holdout overlaps the transfer. HSL is the affine-conversion sensitivity. |
| `supporting/FigS8.pdf` | Complete fixed-cutoff gate sweep at 60.024 s, using the same gates as the lead curves at 60.000 s. Large markers are the frozen MGH 6/h choices. The line at 5/h marks a comparison of interpolated mean rates. |
| `supporting/N2_deadline_only_and_before_end.csv` | Absolute PSG-macro recall and unmatched workload with each of two deadlines under deadline-only, before documented end, or the before-end rule with at least 30 s reserve. The same alerts are rescored within each title pair. `N2_absolute_timed.csv` gives counts, denominators and achieved rates for each cohort or reference. It also gives unmatched rates for the two lead timed comparisons. |
| `supporting/Table_S88_nominal_and_measured.csv` | Supporting all-stage comparison formerly displayed as Table A.4. Nominal means receipt at cutoff. Measured includes CPU processing and local handoff delay. A call ending at exactly +30 or +60 s qualifies at nominal receipt under the inclusive deadline. Positive processing time removes that cutoff from the eligible slots at the same deadline. For the full-epoch 30-s grid, the measured +60-s condition therefore uses the phase eligible at nominal +30 s on these traces. This is a post-entry ordered, deadline-only score using separate instrumented streams and different endpoint conditions from the N2 analysis. The displayed change uses underlying unrounded values. |
| `results/N2_boundary_stress_exact.json` | S9's ±15-s stress grid, reapplied at 60.000 s with the same safeguards. The script reproduces the S9 comparison at 60.024 s for each grid cell and checks the zero-shift exact result against S10. The grid moves entry, observed exit, or both boundaries while fixing alerts, censoring limits and entry counts. Offsets do not estimate plausible physiological boundaries. |
| `results/N2_timing_sensitivity.json` and `.csv` | Fixed-admission replay over millisecond and second-scale offsets at 60.000 and 60.024 s. The signed receipt stream uses a common offset relative to the EEG clock. Positive offsets add latency. Negative offsets can place displayed receipts before cutoffs. The boundary runs shift entry, observed exit, or both and retain the same denominators. The JSON gives exact first-loss delay breakpoints, timing guard counts, and directly paired changes from the aligned result. |
| `supporting/FigS9.pdf` | Exact-deadline paired point estimates for signed receipt bias, nonnegative added latency and common boundary shift at two scales. Lines join evaluated points. The intervals and additional reference variants are in the timing aggregates. |
| `results/N2_annotation_choice.json` | Sharp endpoints for the paired fine-minus-coarse score if R1 or R2 can be chosen per common entry, with the same choice for both policies. Choice acts on hits determined by full-timeline matching. Entry times are held fixed. Both rater-documented ends, including limits due to censoring, define the initial scored hits. One sensitivity requires observed exits for both. Another conditions on equal entry and equal observed exit and has identical bounds. Each bound has a paired pointwise bootstrap interval, distinct from the rater-choice interval. These ranges are conditional on the two annotations and address reference choice among shared entries. |

The current hierarchy leads with 60.000 s and retains 60.024 s as the frozen S6 setting. The original protocol set 60.024 s before N2 counting, using a maximum from the prior all-stage measurement on the same MGH subset. Exact 60.000 s is an engineering setting selected in manuscript revision. All comparisons should be interpreted as retrospective. The bootstraps preserve paired policies and, for HSL, keep the two nights of each participant together.

## Reproduce the numerical inputs with authorization

`release_data.py` rebuilds `results/N2_replay_summary.json` from S8–S10 and `supporting/ceiling_cells.csv`. Its checks include frozen count and interval parity, fixed-delay identities and reserve nesting. `validation/README.md` gives S10's independently checked commands to rescore the archived calls and to replay the four frozen fits on all EEG recordings. Supporting all-stage experiments use S1–S5. For the new rater-choice recount, use the same trace and supplement directories as for S10:

```text
python -B -X utf8 r4_boundary.py --supplements PATH_TO_S5_S6 --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --hsl-traces AUTHORIZED_HSL_AFFINE --parity-reference validation/results/N2_replay_sensitivity.json --out recomputed_annotation_choice.json
```

The recount authenticates the sealed traces, checks agreement and matched counts against S10, and writes aggregates. Reuse the same arguments with `boundary_stress.py` and change `--out` to a fresh stress-results pathname. This command also reads S9 from the supplement directory. The corresponding author holds the archived inputs subject to data-provider terms. Independent inference from EEG uses compatible PyTorch and WFDB versions, the authorized data release and frozen model files specified in S10. CPU performance and timing can vary across environments. Published aggregate scoring and plotting can be inspected independently of those controlled assets.

## Recount the millisecond-to-second sensitivity

Use the same trace arguments as above with the full supplement directory containing S9. The recount authenticates the timed banks and checks the unperturbed cells against S10 and the coarse boundary-offset grid against S9 and the supplied exact-deadline stress results.

```text
python -B -X utf8 timing_sensitivity.py --supplements SUPPLEMENT_DIRECTORY --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --hsl-traces AUTHORIZED_HSL_AFFINE --parity-reference validation/results/N2_replay_sensitivity.json --exact-stress results/N2_boundary_stress_exact.json --out recount_timing.json
python -B render_timing.py --data results/N2_timing_sensitivity.json --out timing_figure.pdf
```

## Exact N2 deadline scan and epoch agreement

`results/N2_deadline_scan.csv` includes every update in the aggregate opportunity and confirmation curves between 1 ms and 120 s, plus the plot grid. Between listed rows the included counts and PSG-macro values stay constant, with the left endpoint included. `results/N2_deadline_scan.json` reports the two deadline anchors, opportunity-stratum contributions, the slot and candidate-stage miss counts, achieved workload, comparison checks and input seals. The scan holds the issued alerts fixed, so neither the alert count nor the scored exposure changes with deadline. Its pointwise intervals condition on the frozen fit, support, receipts, admissions and reference. The calculation and interpretation are specified in `deadline_sweep_protocol.md`. The output contains only cohort aggregates.

The staged EEG calls used for N2 and N3 also yield conventional epoch agreement. `R8_stage_agreement_protocol.md` defines the native end-labelled epoch sample. `results/R8_stage_agreement.json` and the accompanying CSVs give pooled matrices, class support and PSG-macro agreement. The 15-s half-epoch diagnostic duplicates annotation labels by design. Its rows are reported separately from counts of native 30-s epochs.

From the toolkit directory:

```text
python -B render_deadline_scan.py --data results/N2_deadline_scan.csv --out deadline_scan.pdf
python -B deadline_sweep.py --supplements SUPPLEMENT_DIRECTORY --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --out NEW_SCAN_DIRECTORY
python -B stage_agreement.py --supplements SUPPLEMENT_DIRECTORY --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --out NEW_AGREEMENT_DIRECTORY
```

## Readout-phase control

`phase_protocol.md` specifies a fixed-cadence comparison of the original and 15-s-shifted 30-s readouts, keeping both phases on identical trimmed block support. `results/N2_phase_control.json` and the two accompanying CSVs give counts, paired results, and checks at both N2 reporting deadlines. Gates and observed calls come from the sealed analysis. Reproduce the cohort results with authorized traces from the unpacked toolkit directory:

```text
python -B phase_control.py --toolkit . --supplements SUPPLEMENT_DIRECTORY --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --out NEW_PHASE_DIRECTORY
```

## Request access to timed traces or checkpoints

Contact the corresponding author listed in the manuscript. Give the cohort, task, intended use and exact artifact requested. Include provider authorization for any controlled recording source and identify the S5/S6 trace seal or the S10 fit seed and checkpoint hash. The author can confirm which requested artifacts can be transferred under the applicable terms or arrange a recount in an authorized environment. Use the dataset provider's access channel for source EEG. The present aggregate bundle is versioned for citation and deposit. DOI registration is pending.
