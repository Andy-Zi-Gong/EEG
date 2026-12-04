# Frozen waveform rules and eligible-event denominators

This follow-up adds the fixed-rule main table and Supplementary Section S28. Figure 3 and Sections S26–S27 retain nominal delivery. No raw EEG, individual labels, per-PSG counts or new fitted parameters are included in these aggregate results.

## Check the package and regenerate the tables

Run from the extracted S5 root with Python 3.9 and the [pinned dependencies](../requirements.txt). Table generation needs only Python's standard library.

```powershell
python -B verify_s5.py
python -B -m unittest discover -s tests -p test_sit_bspc_frozen_workload_clock.py -v
python -B -m scripts.sit_bspc_frozen_workload_products --out replay_frozen_products
```

`Frozen_workload_main.tex` is the two-panel main table body. `Frozen_workload_clock_results.tex` is Section S28. Both are read from the hash-checked `aggregate/frozen_workload_clock.json` and can be compared directly with the editable LaTeX packages.

## Definitions and file axes

- `conditions` stores `[deadline_ms, added_delivery_ms]`. Both clocks require post-boundary input and confirmed receipt before the exclusive end of the same documented reference episode. With nominal 30-s closed-epoch delivery, available delays are +30 and +60 s before imposing episode continuity; at 1 ms the remaining slot is +30.001 s. Moving the second slot beyond the deadline does not change the set of reference changes with at least one slot. The 1-ms test is a synthetic boundary check and is not related to measured replay timing.
- `default[grid][reference][model]` gives scored reference and eligible event counts (once per recording/reference), supporting PSG counts and the PSG-macro opportunity. `levels` is layout × condition × endpoint × metric × `[estimate, low, high]`. Metrics are overall recall `m/R`, precision `m/P` and conditional recall `m/Q`, in percent. `R` counts all reference changes, `P` all predicted changes and `Q` reference changes with at least one slot that could qualify independently of the predicted stage. The issued precision convention uses `R>0` and `P>0`; conditional recall uses `Q>0`. Means average the defined ratios over fitting seeds within each PSG and then over PSGs. `predicted_across_seeds` and `unmatched_across_seeds` are pooled counts across four separate seed replays and are not the denominators of the reported macro estimates. `destination_minus_ordered` uses paired differences on the same notifications. `frozen_endpoint_rates.csv` is the long-form view of `levels`.
- `caps[cap]` gives zero-based waveform offsets and the number of nominal calibration draws yielding each layout's rule. `evaluation[role][mode]` gives `layouts` (reference × layout × condition × metric) and `A_minus_D` (reference × condition × metric). Each `interval` appends `[estimate, low, high]`; `defined_draws` counts successful estimates among 1,000 resamples. `contrast_change` subtracts the nominal contrast from the delayed contrast in each paired draw. `fixed` uses the full-sample nominal selections in every draw. `reselected` repeats selection on MGH initial under the nominal scorer and applies the same choices to both scoring clocks. The full-sample estimate is the same in both modes. A missing rule (`offset=-1`) has no estimates and cannot attain the constraints. `frozen_workload_attainment.csv` gives the point and all-draw joint attainment counts. The per-30-s-grid exposure and all prediction labels are unchanged by overhead, so workload and BA do not change.

## Recompute the report from authorized inputs

Request the three issued destination banks and the three issued cost-count banks described in the [destination/workload replay](destination_workload_replay.md), and the signed default predictions and reference inputs in the [S5 README](../README.md). The count banks supply all 81 original-grid offsets. To obtain the prediction denominators on the nine-lag grid, the scorer reads frozen calls for the three architectures and checks every recalculated reference support and match count against the issued bank. This path uses CPU, requires no new inference or access to waveform samples, and reads local (not downloaded by the command) MGH verification and ISRUC-I references. Set `$destinationCounts`, `$costCounts`, `$evidence`, `$mghVerification` and `$isruc` to the authorized local roots.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m scripts.sit_bspc_frozen_workload_clock `
  --counts $destinationCounts --cost-counts $costCounts `
  --destination-report aggregate/destination_workload.json `
  --stage-report aggregate/stage_at_delivery.json --sensitivity-report aggregate/operating_sensitivity.json `
  --evidence $evidence --mgh-verification $mghVerification --isruc $isruc --out replay_frozen_workload
python -B verify_s5.py --replay replay_frozen_workload --reports frozen_workload_clock.json
```

The paired draw streams reproduce prior nominal rates, selections, interval endpoints and attainment counts. The two CSV files are written alongside the JSON and can be compared with their packaged copies. No calibrated rule is selected on MGH verification or ISRUC-I for this comparison.
