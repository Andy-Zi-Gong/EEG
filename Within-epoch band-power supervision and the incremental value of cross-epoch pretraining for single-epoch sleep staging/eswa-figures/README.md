# Matched four-arm EEG pretraining: figure gallery

With the same masked triplet and endpoint inputs in all four training arms, the increment from predicting signed cross-epoch slow-activity changes was smaller when patch-level band-power prediction was also used. The scoring model used one complete current 30 s EEG epoch from one derivation. The result is a contrast between auxiliary objectives in this matched CNN, not a superiority claim against other classifiers.

## Main figures

| Figure | What it shows | Vector file |
|:--|:--|:--|
| 1 | Matched training paths and one-epoch scoring. This is a schematic, not example EEG. | [PDF](figures/fig01_matched_design.pdf) |
| 2 | Primary four-arm staging scores and paired conditional gains in balanced accuracy (BA). | [PDF](figures/current_factorial.pdf) |
| 3 | Reference-stage contributions and the split into corrected epochs and new errors. | [PDF](figures/fig03_stage_attribution.pdf) |
| 4 | REM–N2 overlap among pairs the change objective corrected, and correction differences among pairs both baselines misranked. The two panels have different denominators. | [PDF](figures/fig04_pair_correction.pdf) |
| 5 | Signed pair-cell contributions and the net REM–N2 AUC interaction. The diamond is the signed sum, not a proportion of the negative bars. | [PDF](figures/fig05_pair_decomposition.pdf) |

![Primary factorial: the gain from adding the cross-epoch change objective was smaller with band-power supervision](figures/current_factorial.png)

## Supplementary figures

| Figure | What it shows | Vector file |
|:--|:--|:--|
| S1 | Source-locked REM offsets and ordered-block versus repeated-mean readout contrasts. Changes in BA are not equivalent to changes in REM–N2 ordering. | [PDF](figures/figs01_decision_and_blocks.pdf) |
| S2 | The original joint CNN ridge minus the archived baselines. OA1 and OA2 score the same predictions with different human references. | [PDF](figures/figs02_archived_comparators.pdf) |

Whiskers are pointwise 95% resampling intervals conditional on the fitted schedules and matched units. Contrasts pair either OA participants or HMC diagnostic recordings. Figure 4 conditions on different eligible pair sets in its two panels; these sets can also differ between readouts. Figures 4–5 and the readout checks are exploratory and do not demonstrate a shared learned representation. The old unequal-exposure replication in the [parent directory](../) is a separate release.

## Render the figures offline

From this directory, using the same NumPy and Matplotlib versions as the historical companion (`numpy==1.23.5`, `matplotlib==3.7.2`, checked on Python 3.9.12):

```sh
python -m pip install -r ../requirements.txt
python -B figure_panels.py --data figure_data.json --output rebuilt
```

The script renders PDF, SVG and PNG from the aggregate estimator coordinates in [figure_data.json](figure_data.json). The coordinates and confidence limits come from the frozen matched CNN, REM-offset, block and pair-accounting estimates, plus the paired comparison of the original joint CNN ridge with the archived baselines. It checks the signed accounting identities before plotting. This release rerenders the coordinates; it does not reconstruct the cohort data or calculate confidence intervals anew. No raw waveforms, epoch-level outputs, fitted weights, record identifiers or subject-level arrays are needed or included here.
