# S10 — Extended replay validation and opportunity audit

**Version:** 1.0, CMPB companion archive. `MANIFEST.json` fingerprints the files in this archive. This is a supplement to, not a replacement for, S1–S9 and the earlier fixed [GitHub release](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62). The earlier release has an MIT notice for the applicable earlier code; the notice does not grant rights to the datasets, checkpoints, or every new file in this supplement. Do not equate any supplement with a live controller.

## What can be reproduced without clinical data?

| Task | Inputs and outputs |
|---|---|
| Check the independently specified schedule with missing outputs | `schedule_audit.py`, `example_missing_outputs.csv`, `expected_missing_outputs.json`, `test_schedule_audit.py`. Standard library only, input/expected example is fully synthetic. |
| Review the fixed-clock cases, alternative gate clock and reserves | `results/N2_replay_sensitivity.json` has counts, recall, pointwise intervals and nightly workload summaries. Keys `mgh`, `isruc`, `isruc_r2`, `isruc_local`, `hsl` denote the 24 timed MGH PSGs, ISRUC-I R1 and R2 transfer, overlapping R1 local holdout, and HSL affine sensitivity. `analyses` is keyed by deadline in ms. Paired arrays are 30 s, 15 s; contrast is 15 s minus 30 s. |
| Reproduce Fig. 6 from published points | `results/workload_grid.csv` and `render_workload.py`. `results/matched_mean_workload.csv` gives 3/4/5/6 alerts/h interpolation, paired percentiles and the fraction of supporting draws (no extrapolation). PSGs are weighted equally; the 30 HSL nights are sampled by participant. Gate intervals are in seconds. |
| Inspect boundary agreement and censoring | `annotator_agreement` in the same JSON gives exact N2 entry and observed exit counts, both/either-rater outcomes among common entries, and outcome on shared complete episodes after the full timeline is scored. `observed_exit_only` and `reserve_s` retain the specified reporting distinctions. No physiological precision is inferred. |
| Inspect the 192-night MGH check | `results/MGH_full_fixed_delay.json` gives the timed 24, other 168 and all 192, with four fits, both fixed delays and deadlines, and comparisons to earlier calls. These are batch predictions with fixed receipt offsets, **not** 192 nights of measured delivery. |

Use Python 3.9.12 as tested; version differences in the example's `software.python` field are expected. From this archive's root:

```text
python -B schedule_audit.py example_missing_outputs.csv --deadline-ms 60000 --out report.json
python -B -m unittest test_schedule_audit -v
python -B -m unittest test_revision_counts -v
python -B render_workload.py --input results/workload_grid.csv --out artwork
```

Rows denote **planned** cutoffs on a shared recording clock. Leave prediction and receipt **both** empty for a missing call, and use the optional EEG support flag or an unscored reference to mark input-side unavailability. Keep the 15-s steps and both halves of a 30-s annotation consistent. The script refuses incompatible scored blocks and does not backfill predictions. Without a scheduled row or an independently logged input-readiness indicator the audit cannot attribute a missing output. In the example at 60 s the planned counts remain one/two at 30/15 s; only zero/one are realized. `P` uses an ungated destination-change rule; use S7 for the frozen adjustable cutoff gate. The ledger returned on user-supplied input is for local authorized use, not a record export to publish. Nominal receipt assumes zero delay to give an upper bound on same-grid opportunity under nonnegative processing times. A nonzero design delay is not supported by this example.

## Authorized recount of the aggregates

Use the sealed trace banks (not a fresh timing run), Supplementary Files S5 and S6, and the versions in `requirements-analysis.txt`. NumPy arrays are loaded without pickle. S5 and S6 have the signed input and preparation protocols; source data providers' terms apply. Request authorized access to archived receipts/traces and checkpoints from the corresponding author. No clinical traces, patient identifiers, weights, rosters or PSGs are in this archive. Any new timing run on different hardware would have different receipt times. To reproduce the recorded aggregates, use a fresh destination:

```text
python -B -X utf8 clinical_sensitivity.py --supplements PATH_TO_S5_S6 --mgh-traces AUTHORIZED_MGH_24 --isruc-traces AUTHORIZED_ISRUC --hsl-traces AUTHORIZED_HSL_AFFINE --include-boundaries --out NEW_OUTPUT_DIRECTORY
```

For the four-fit **fixed-delay** check, use the authorized complete MGH v1.0.0 verification release, the frozen working structure from S5 (`round2/fits`, `round3/holdout`, `round6/predictions/holdout` and `round6/counts` inside `AUTHORIZED_EVIDENCE`), and the S5 timed 24 trace bank. The S5 scripts' archived decision records are loaded from the unchanged archive. WFDB 4.1.2 and any platform-specific dependencies must already be installed or available under the specified import directory. Run in Python 3.9.12 with CPU PyTorch; the analyzed host used PyTorch 1.12.1+cu113 in CPU mode (float32), not CUDA inference. Use a single BLAS thread for the matrix summaries (set `OPENBLAS_NUM_THREADS=1`) and retain `--threads 3` for the CPU inference. Slight numeric differences may occur on other hardware/library builds; compare label parity and aggregates, not timing. The script writes no participant-level outputs.

```text
python -B -X utf8 mgh_full_replay.py --supplements PATH_TO_S5_S6 --evidence AUTHORIZED_EVIDENCE --mgh-verification AUTHORIZED_MGH_192 --timed-traces AUTHORIZED_MGH_24 --wfdb-deps WFDB_IMPORT_DIRECTORY --threads 3 --out NEW_MGH_SUMMARY.json
```

See `R3_protocol.md` and `R3_MGH_protocol.md` for the fixed analysis specifications. The 60.024-s column remains the original S6 working point derived from the prior MGH timing replay; 60.000 s is an exact engineering sensitivity. A positive fixed delay shifts receipt beyond a cutoff exactly at the deadline. The workload sweep is descriptive, not a new held-out calibration. The N2 gates were not refit, and the same fit-level estimates are not independent replications within a site. See S9 for the synthetic downstream timing test and physiological-boundary limitations.
