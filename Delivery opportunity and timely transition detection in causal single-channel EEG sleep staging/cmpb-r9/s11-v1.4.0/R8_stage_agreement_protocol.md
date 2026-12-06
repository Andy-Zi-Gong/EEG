# R8 addendum protocol: conventional five-stage epoch agreement on the sealed replay banks

Written and hashed **before** any R8 stage-agreement number was computed. The file
`R8_stage_agreement.json` records this protocol's SHA-256, so the ordering is auditable.
This document is a reporting addendum. It introduces no model, no training, no gate, no
calibration and no new endpoint; it re-expresses the *already frozen* per-epoch calls of the
sealed replay banks in the conventional sleep-staging language reviewers asked for.

## 1. Question, and what it is not

Question: on exactly the predictions and exactly the scored support that the N2 and N3
timed replays already use, what is the conventional five-stage (W, N1, N2, N3, REM)
epoch-by-epoch agreement between the frozen classifier and the human reference?

It is **not** the transition/notification endpoint. Recall, precision, deadline satisfaction,
admission gating and receipt latency remain defined, unchanged, in Files S5, S6, S9 and S10.
Nothing here may be read as a delivery-opportunity result, and no stage-by-cadence or
stage-by-policy interaction is implied.

It is also not a re-derivation of the model's published staging performance: no R8 number may
be compared with a literature staging benchmark unless that benchmark uses the same epoch
sample. Section 8 states every way in which this sample differs from a full-night scoring.

## 2. Authorized inputs and seals (read-only)

| role | alias | path | pinned by |
|---|---|---|---|
| replay toolkit | `S5` | `CMPB/闭环软件框架修订稿/03_Supplements/Supplementary_File_S5_Replay.zip` | file SHA-256 `8a7f20f7…c98773` |
| N2 budget toolkit | `S6` | `CMPB/闭环软件框架修订稿/03_Supplements/Supplementary_File_S6_N2_budget.zip` | file SHA-256 `1830d6cd…d7fc1` |
| MGH timed verification bank | `mgh` | `CMPB/核验/R2_gate/_mgh/` (24 PSG `.npz` + `sealed.json`) | `sealed.json` SHA-256 `14188f1b…af3e7a2` |
| ISRUC-I timed transfer bank | `isruc` | `CMPB/核验/R2_gate/_isruc/` (97 PSG `.npz` + `sealed.json`) | `sealed.json` SHA-256 = `sealed.json` digest recorded as `isruc_trace_sha256` in `external/N2_external_results.json` |

Members read from the archives (each verified against the digest the sealed chain declares):

- `S6:score_n2_budget.py`, `S6:external/score_external.py`, `S5:scripts/score_ordered_transitions.py`,
  `S5:scripts/sit_bspc_stage_at_delivery.py` — imported as the sealed scorer, so loaders,
  geometry validation, `Stream`/`ends`/`right` semantics, `BOOTSTRAP_SEED`, `BOOTSTRAP_DRAWS`
  and the participant-cluster design are *the same code objects* the N2/N3 replays used;
- `S6:N2_budget_extension_results.json`, `S6:external/N2_external_results.json`,
  `S6:N2_budget_extension_frozen.json`, `S6:external/N2_external_frozen.json`,
  `S6:N2_budget_frozen.json` — the anchored counts and the frozen gate choices;
- the two `sealed.json` trace receipts — roster, per-file digests, weights digest, seed.

Every `.npz` is digest-checked against its receipt before it is opened, and each array pair is
re-validated by the sealed loader (`score_n2_budget.load_pair(..., verification=True)` for MGH,
`score_external.load_trace` for ISRUC-I). No file outside these two banks is opened, nothing is
written outside `CMPB/核验/R8/staging/`, and no R6/R7 file or package is modified.

## 3. The epoch sample and its label alignment

### 3.1 Native grid and end labelling

The native (coarse) grid is the archive's `A_30s_*` stream (MGH) or the odd half-step index of
the ISRUC-I trace. Both give one row per **30-s epoch**; epoch index `c` covers
`[c·30 s, (c+1)·30 s)` and its call is issued at cutoff `ends[c] = (c+1)·30 s`, i.e. **the call
carries the label of the epoch that ends at that cutoff** (end labelling). Verified in code:
`ends == (axis+1)·step`, coarse indices are the *second* 15-s half of each epoch
(`axis % 2 == 1`, `coarse.axis == fine.axis[odd]//2`), and `coarse.ends == fine.ends` at those
positions, so the coarse cutoff is a genuine 15-s cutoff of the same physical stream.

### 3.2 Prediction label

`prediction[c] = calls[c]`, the classifier call issued at epoch `c`'s own cutoff. This is the
same array the N2/N3 replay scores; those analyses then ask *when* a call is admitted and
*when* its receipt arrives. Latency, admission and deadline therefore do **not** enter the
classification label: a call's stage label is a property of the call, not of its transport.
The measured-receipt alternative is recorded as uncertainty in §8.2, not as a second primary
sample.

### 3.3 Reference label

`reference[c]` is the human annotation of the same 30-s epoch. For MGH it is `A_30s_ref`; for
ISRUC-I it is `refs[reference_index]` restricted to the odd half-step. Because the reference is
a 30-s annotation, it must be constant across the two 15-s halves of an epoch; the loader
asserts this for ISRUC-I (`score_external.load_trace`), and R8 re-asserts it for MGH and reports
the count of epochs at which both halves are available. R1 is the primary ISRUC-I reference and
R2 is descriptive on the identical recordings and sample (the two references are never pooled
and never treated as independent).

### 3.4 Common scored support and the deduplicated sample

Support is taken from the *same* definition the replay uses: an emittable boundary exists only
between two chronologically **consecutive** epochs of the archive axis. With
`right = flatnonzero(diff(axis) == 1) + 1` and `edges = len(right)`:

- **Primary sample (`scored_edge_epochs`)** = the epochs `c ∈ right`. Each row is one 30-s epoch,
  it is never duplicated, and it carries exactly one prediction (`calls[c]`) and one reference
  (`reference[c]`). The row count equals the replay's own exposure unit,
  `scored_edge_hours × 3600 / 30` — 20,716 epochs for the 24 MGH PSGs and 84,906 for the 97
  ISRUC-I PSGs (identical for R1 and R2) — so agreement is computed on precisely the support
  whose hours the N2/N3 tables report. Blocks are not bridged across gaps, and the first
  supported epoch of each block has no preceding boundary and is therefore outside this sample.
- **Sensitivity sample (`all_supported_epochs`)** = every epoch present in the supported coarse
  stream, which additionally keeps that first epoch of each block. It is reported alongside the
  primary sample so the truncation in §3.4 is visible and quantified.

Both samples are defined before any label is compared; neither is selected by its result.

## 4. Confusion matrix and missing-stage convention (explicit)

For one cohort and one reference label the confusion matrix `C` is 5×5 over
`(reference, prediction)` in the order W, N1, N2, N3, REM on the sample rows of §3.4,
with `Σ C = N = rows` (a count check, §7.1).

For any class `s`:

- `support_s = row_s = Σ_t C[s,t]` (reference epochs of that stage);
- `pred_s = col_s = Σ_t C[t,s]` (epochs predicted as that stage);
- `recall_s = C[s,s] / row_s`; `precision_s = C[s,s] / col_s`;
- **a class is reference-supported iff `row_s > 0`.** Only reference-supported classes enter
  macro averages and balanced accuracy. `support_s` is always reported, so the reader can see
  which classes were averaged.
- **if `row_s > 0` and `col_s == 0`, then `precision_s = 0` and `F1_s = 0`** — a class that is
  never predicted is a total miss, not missing data. `F1_s = 0` also when `precision+recall = 0`.
- a class with `row_s == 0` is **excluded** from macro averages (its recall and F1 are
  undefined) but is **retained as an all-zero row** in the printed matrix.
- Cohen's κ uses the unweighted 5×5 matrix: `κ = (p_o − p_e)/(1 − p_e)` with
  `p_e = Σ_s row_s·col_s / N²`. κ is **undefined** (`null`) when `N = 0` or `p_e = 1`
  (single-class reference); such units are excluded from the PSG-macro κ and the number of
  exclusions is reported as `kappa_defined_psgs` / `psgs`.

## 5. Metrics and aggregation

Per PSG: accuracy, macro-F1 (over reference-supported classes), balanced accuracy (mean recall
over reference-supported classes), Cohen's κ (unweighted, 5×5), and precision/recall/F1 for
**N2** and **N3** specifically (and, for completeness, all five stages).

- **Unit of inference = PSG = participant.** One recording per participant in both banks.
- **Primary estimator = PSG-macro**: the unweighted mean over PSGs of the within-PSG ratio, over
  PSGs with a defined denominator for that metric; `supported_psgs` is always reported.
- **Interval**: 10,000 paired participant bootstrap draws with the frozen design and seed
  (`BOOTSTRAP_SEED = 20261205`; MGH draws over the 24 participants of the verification roster,
  ISRUC-I draws over the 97 participant clusters from `score_external.bootstrap`), percentile
  2.5/97.5, pointwise, exploratory, no multiplicity correction — identical to the manuscript's
  stated convention. Intervals are descriptive, not equivalence or non-inferiority tests.
- **Secondary = pooled**: the cohort-summed confusion matrix with point estimates only. Its role
  is the arithmetic check of §7.1 and an equal-epoch weighting of the counts; it is not a second
  inferential claim.
- Cohorts are reported separately (24 MGH and 97 ISRUC-I, R1 primary and R2 descriptive). Nothing
  is pooled across banks or across references.

## 6. Half-step phase diagnostic (separate, optional)

A separate diagnostic repeats the same comparison on the **15-s call grid** (`A_15s_*` / the full
ISRUC-I axis), again on that grid's own consecutive support. It asks whether the 30-s agreement
depends on *when inside the epoch* the call is read. Because the reference is a 30-s annotation
that is constant within an epoch, these rows are **not independent epochs** and the diagnostic
**does not double** the 30-s denominator. It is reported in its own block, labelled
`phase_diagnostic_15s`, its row count is stated explicitly, and neither it nor any derived ratio
enters a primary claim. If half-epoch reference labels disagreed within an epoch anywhere, the
run would fail instead of averaging them.

## 7. Independent checks

1. **Pooled count conservation.** `Σ C = N`; `Σ_s row_s = Σ_s col_s = N`; and `N` equals the
   independently derived edge count in §3.4 and the anchored
   `scored_edge_hours × 3600 / 30`.
2. **Independent chronological recount.** A second, deliberately naive walk over each array
   (no vectorised mask reuse) re-derives block boundaries, `edges`, the per-row
   `(reference, prediction)` pair and the per-stage reference-change counts, and must equal the
   primary path exactly (`np.testing.assert_array_equal`, no tolerance) — the same
   "independent recount" standard Files S5/S6 apply to the transition score.
3. **Sealed anchors on the label join.** The recount's reference-change counts must reproduce the
   sealed pipeline's own entry counts, which validates that R8's epoch/reference join is the same
   join the transition scoring uses:
   - MGH: all-stage changes `3247` (File S5 `allstage`), N2 entries `984` (File S6), N3 entries `311`;
   - ISRUC-I R1: all-stage `15080`, N2 `4591`, N3 `1021`; R2: all-stage `14322`, N2 `4702`, N3 `701`.
   (N3 anchors are quoted from `CMPB/核验/R6/N3_timed_case.json`, `cohorts.*.entries`; they are
   constants in the program, not read from that path at run time.)
4. **Roster and identity checks.** PSG counts 24 / 97, one participant per PSG, disjoint MGH
   calibration and verification rosters, identical weights digest in both receipts, identical
   exposure for R1 and R2, and `coarse`/`fine` sharing `edge_ms`.
5. **Synthetic fixture unit test** with a hand-computed 5×5 example, asserting exact accuracy,
   macro-F1, balanced accuracy, κ and per-class values, the missing-stage conventions of §4, the
   end-labelling and support-boundary guards, and refusal of an inconsistent half-epoch label.

## 8. Stated uncertainties and limits

1. **Support truncation.** Agreement is measured only on consecutive supported stretches of the
   archive axis; unsupported gaps are excluded rather than bridged, and the first epoch of each
   block is excluded from the primary sample. Limited to the scored support of the same replay;
   the sensitivity sample in §3.4 quantifies the effect.
2. **Latency alignment.** The primary label is the epoch's own call (`calls[c]`), which is what a
   stager *concludes* about epoch `c`. If a downstream consumer only sees a call after its
   receipt, the label it can act on at a boundary may be the previous epoch's call; the size of
   that shift is already quantified by the measured-receipt analyses (Files S9/S10) and is *not*
   recomputed here as a second agreement number. R8 therefore states an upper-side alignment
   (own-epoch call) and does not claim a delivery-time agreement.
3. **End labelling.** Verified structurally: `ends[c] = (c+1)·step`, and the coarse row is the
   epoch's second 15-s half. A stager that instead labelled the epoch *beginning* at the cutoff
   would shift every row by one epoch; R8 reports the check rather than assuming it.
4. **Reference granularity.** The 30-s annotation is treated as one label per epoch; where both
   15-s halves are present they are checked to agree, and the count of checked epochs is
   reported. The half-step diagnostic in §6 is the only place where the 15-s grid is used.
5. **Human ceiling on a different sample.** The published inter-rater epoch agreement
   (`epoch_agreement_macro_pct = 81.79` in File S5, `eligible_edges = 85,515`) is computed on the
   all-eligible original grid, which is **not** the R8 sample. R8 therefore also reports
   R1-vs-R2 agreement *on its own sample* as a descriptive human reference row; the two figures
   are not interchangeable and must not be quoted as one number.
6. **Not a benchmark comparison.** These are 30-s epochs of a causal single-channel real-time
   classifier inside the replay's supported windows, not full-night hypnogram scoring; kappa and
   macro-F1 are therefore not directly comparable to full-night staging benchmarks.

## 9. Outputs (aggregate only)

`R8_stage_agreement.json` (all metrics, intervals, counts, matrices, seals and digests),
`R8_stage_agreement.csv` (long-format metric rows), `R8_pooled_confusion.csv` and
`R8_per_class.csv`. No PSG identifier, no per-participant row, no raw signal, no checkpoint and
no individual sequence is written; only cohort-level aggregates and counts.
