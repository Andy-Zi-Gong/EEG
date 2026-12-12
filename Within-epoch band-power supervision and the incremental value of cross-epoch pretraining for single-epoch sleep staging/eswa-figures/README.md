# Band-power and cross-epoch change prediction for single-epoch EEG sleep staging

**A factorial study — figure gallery.** With the same masked triplet and endpoint waveforms in every arm, the gain from predicting signed slow-activity changes was smaller if the recipe already predicted patch-level band power. The frozen scoring model used only the complete current 30 s EEG epoch from one derivation. The comparison tests auxiliary targets in a matched convolutional encoder, not superiority over other classifiers.

## Architecture and main results

![Shared patch encoder, training-only heads, the matched factorial and frozen single-epoch inference](figures/fig01_matched_design.png)

| Figure | What to read | Vector PDF |
|:--|:--|:--|
| 1 | Shared patch encoder, mask and training-only targets; matched recipes; frozen scoring. The mask sketch is schematic, not EEG data. | [Architecture](figures/fig01_matched_design.pdf) |
| 2 | Four-arm balanced accuracy (BA), gains from adding change prediction, and their interaction. | [Factorial](figures/current_factorial.pdf) |
| 3 | BA-weighted contributions of the reference stages, corrected epochs and newly incorrect epochs. | [BA accounting](figures/fig03_stage_attribution.pdf) |
| 4 | Joint-arm row-normalized confusion rates and the signed cellwise interaction on OA1 and HMC. Boxes highlight reference REM classified as N2 or REM; they do not denote significance. | [Confusion and interaction](figures/fig_stage_confusion_interaction.pdf) |
| 5 | Overlap on pairs that change prediction corrected, and correction differences on pairs both baselines misranked. | [Conditional pair contrasts](figures/fig04_pair_correction.pdf) |
| 6 | Signed pair-cell contributions to the REM–N2 AUC interaction; the diamond is the net sum. | [Pair accounting](figures/fig05_pair_decomposition.pdf) |

![Absolute joint-arm confusion matrices and signed interaction heatmaps for OA1 and HMC](figures/fig_stage_confusion_interaction.png)

## Supplementary views

| Figure | What to read | Vector PDF |
|:--|:--|:--|
| S1 | Source-locked REM offsets and ordered-block versus repeated-mean readout contrasts. | [Decision and readout checks](figures/figs01_decision_and_blocks.pdf) |
| S2 | Original joint ridge minus each archived comparator. OA1 and OA2 score the same predictions with different references. | [Archived comparators](figures/figs02_archived_comparators.pdf) |
| S3 | All four confusion matrices per cohort on a shared 0–100% scale. Labels round to whole percentages. | [All-arm confusions](figures/figs03_all_arm_confusions.pdf) |
| S4 | Six-axis profiles: five recalls and the separate REM–N2 AUC on a fixed 0–100% scale. There is no area score. | [Six-axis profiles](figures/figs04_six_axis_profiles.pdf) |

![Four matched arms on five stage-recall axes and one REM–N2 AUC axis, shown separately for OA1 and HMC](figures/figs04_six_axis_profiles.png)

### Estimands

Reference rows, predicted columns: each confusion row is normalized within evaluation unit and schedule before taking the fixed-schedule and stage-present-unit means. The five row counts in W/N1/N2/N3/REM order are 96/96/96/95/95 participants (OA1) and 151/151/151/149/150 recordings (HMC). Figure 4 takes `(A+P+B − A+P) − (A+B − A)` in each cell (percentage points); its recall diagonal does not use the within-unit stage weights of BA. The AUC spoke uses 95 OA1 participants and 150 HMC recordings containing both REM and N2, separately from recall. All values plotted in S4 are given by the confusion diagonals and AUC values in the aggregate source. Neither the heatmap nor the radar is cellwise inference.

Whiskers on the other figures are pointwise 95% intervals conditional on fitted schedules, pairing OA participants or HMC recordings as applicable. The two panels in Figure 5 have different pair denominators, which can also differ between the two readouts. The external cohorts had already informed hypothesis development. Stage and pair diagnostics do not identify a physiological mechanism or a common learned representation. The [historical unequal-exposure replication](../) is a separate result.

## Redraw offline

From this directory (checked with Python 3.9.12, NumPy 1.23.5 and Matplotlib 3.7.2):

```sh
python -m pip install -r ../requirements.txt
python -B figure_panels.py --data figure_data.json --output rebuilt
```

Keep [study_visuals.py](study_visuals.py) alongside [figure_panels.py](figure_panels.py). It renders PDF, SVG and PNG from the protocol and [aggregate coordinates](figure_data.json), verifying row sums and signed accounting before rendering. It does not re-estimate uncertainty or train or score a model. This gallery shares no waveforms, fitted weights, raw output sequences, participant identifiers, unit-level arrays or submission draft.
