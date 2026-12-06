# S7 · Timed sleep-stage notification replay — demo 0.1.0

Companion to *A replay toolkit for evaluating timely sleep-stage notifications from causal single-channel EEG*. This command-line example runs the study's destination-only N2 matcher on a small timed trace. It changes the update cadence and receipt deadline without changing the model outputs available at shared cutoffs. The example is wholly synthetic. This software is for **offline research evaluation**, not an online stager, a stimulation controller or a medical device.

## Run the example

The demo was tested on Python 3.9.12 with NumPy 1.23.5 and SciPy 1.10.1. From the extracted archive root, use an environment with these two dependencies (`python -m pip install -r requirements.txt` if needed). No EEG download, model checkpoint, GPU, or network access is needed to run it once the dependencies are present.

```text
python -B replay_demo.py
python -B replay_demo.py examples/two_entries.csv --deadline-ms 60000 60024 --out trial.json
python -B replay_demo.py examples/two_entries.csv --gate-15-s 100
python -B -m unittest discover -s tests -v
```

The first command prints JSON and defaults to no refractory gate. The second writes the same report to a **new** file. An expected report is in `examples/expected.json`. At 60,000 ms and 60,024 ms the two schedules see the same two N2 entries and four minutes of scored edge exposure. The 30-s stream has one eligible entry and confirms zero and one, respectively. The 15-s stream has two eligible entries and confirms both at either deadline. One of its three alerts is unmatched. The 15-s stream receives the alert for the one-epoch episode at 45,010 ms, before the observed exit at 60,000 ms; the 30-s stream has no such slot. The longer episode begins at 90,000 ms. The 30-s alert at cutoff 150,000 ms arrives at 150,024 ms, qualifying only at the extended deadline. The third command illustrates a refractory rule that suppresses the 15-s alert for the longer episode without changing which entries have a slot. These numbers illustrate the scorer; they are not clinical estimates or recommended controller parameters.

## Use another call stream

Pass a CSV containing **one already aligned recording**. It represents the 15-s stream after applying the study's common-support logic. Each row describes a call for the interval immediately before its cutoff. Timestamps are integers in milliseconds on the same origin. Positive compute or handoff latency recorded at finer resolution should be rounded up to milliseconds before export.

| Column | Meaning |
|---|---|
| `cutoff_ms` | Right endpoint of the newest EEG input window. Positive, increasing multiples of 15,000 ms. |
| `received_ms` | Time the consumer receives the call, at or after cutoff and increasing across rows. Do not substitute the annotation-boundary timestamp for receipt. |
| `reference` | Label of the 30-s reference epoch containing the interval directly before cutoff. Repeat its label for both 15-s halves if both appear. |
| `prediction` | Label issued by any causal stager. The demo scores labels; it does not train a model or verify causality of input preparation. |

Use 0 (wake), 1 (N1), 2 (N2), 3 (N3), or 4 (REM). Leave gaps between supported blocks rather than inserting placeholder labels. Each block must start and end at a cutoff shared with the 30-s stream. The first call seeds the block; there is no scored entry from before it. This matches the manuscript's paired support: retained calls at multiples of 30,000 ms carry the same labels and timestamps; each cadence recomputes edges from its own adjacent calls. The demo checks the shared exposure and reference episodes and fails on incompatible input. It does not derive support from raw EEG or resample gaps. Neither the demo nor the clinical work treats a scored boundary as a measured physiological onset.

Pass fixed, separately chosen refractory intervals with `--gate-30-s` and `--gate-15-s` (in seconds). The gate uses cutoff spacing, including across gaps. The same frozen interval at a given cadence is used across deadlines. To calibrate gates and estimate paired intervals for multiple recordings, use the separate research protocol in File S6. Do not choose a gate on the synthetic output or on evaluation recall.

The JSON exposes each deadline and cadence, scored edge-hours, reference entries, eligible entries, confirmed matches, sent and unmatched alerts and confirmed matches with at least 30 s remaining documented. It reports achieved and unmatched alerts per scored edge-hour, recall over all entries, recall conditional on opportunity, a paired recall difference in percentage points, shared/new/missing opportunity counts and an entry ledger with matched cutoff and receipt times. Undefined rates are `null`. The arrival time of an edge uses the later of its endpoint receipts. The cutoff must be strictly after entry, the receipt deadline is inclusive and the end of documentation is exclusive. A support gap or recording end censors an episode; reported remaining time to the censoring boundary is a lower bound. Only the first qualifying admitted N2 alert per entry is credited. Other admitted alerts still contribute to workload. Do not share recording-level ledgers without checking data-use terms.

## Source, reuse and limits

- `replay_demo.py` is the review interface. `score_n2_budget.py` and `N2_budget_protocol.md` are unchanged research copies from File S6. The CLI calls the same functions for reference episodes, eligible edges, gates and confirmed matches. This demo does not include participant traces or replay receipts.
- `scripts/score_ordered_transitions.py`, `scripts/sit_bspc_stage_at_delivery.py` and their two tests are unchanged files from [the replay release at `e206e86a`](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/replay). `LICENSE.earlier_release` preserves the earlier scoring software's MIT notice. This companion does not alter that license or extend it to clinical data or model assets.
- `PROVENANCE.json` lists the origin and SHA-256 of every other file in this archive, including the fixture and expected output. The earlier MIT notice applies to the copied scoring software; no new license grant for the remaining files is asserted here.
- File S5 contains the all-stage ordered matcher, further conformance examples and aggregate reproductions. File S6 contains the fixed-gate calibration/evaluation code and external clinical replay results. An exact clinical recount additionally requires authorized traces or data and the frozen model assets specified there. S7 does not replace S5 or S6.
- To adapt the evaluation design to another monitor, define supported reference episodes, timestamp the last input and downstream receipt on a common clock, choose task-specific deadlines and follow-up, and prespecify event matching and workload. The bundled CSV interface implements the sleep-specific paired cadence and N2 rule only; transfer to a different clinical task requires adaptation and separate validation.
