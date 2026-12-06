# Exploratory control: the two 30-s readout phases of the same 15-s calls

This note fixes a small exploratory control before it is computed. It compares the two ways a 30-s
readout can be taken from the same observed 15-s calls, at the two already reported deadlines, on the
sealed timed MGH verification bank and the sealed ISRUC-I frozen transfer bank. It is descriptive. It
selects no operating point, chooses no phase, and does not rescore, replace or reinterpret any sealed
cell. Neither phase is a new stager: both read the same recorded stage calls.

## Known before this run

The published anchor cells at 60.000 s and 60.024 s, the exact integer-deadline scan, and the paired
deadline contrast are known and reported elsewhere in this revision. An earlier exploratory probe of
unmatched support on the same sealed banks showed that the half-phase readout reaches nearly all
reference entries as realised opportunities, whereas the epoch-aligned readout reaches about seven in
ten in MGH and seven in ten in ISRUC-I R1. The direction and rough size of the difference are
therefore already known. This control is reported as a descriptive property of readout alignment, not
as a new finding, and no deadline or phase is chosen on the basis of its result.

## Inputs

Sealed MGH timed verification bank (24 PSGs, one participant each) and the sealed ISRUC-I frozen
transfer bank (97 PSGs, one participant each), reference R1 only. R2 is excluded so that raters are
not treated as independent recordings; the paired annotation question is reported elsewhere. The
frozen adjacent-waveform fit, the recorded calls, the measured per-epoch receipt latencies and the
reference annotations are used exactly as sealed. The analysis imports the sealed helpers from an
explicit toolkit root, whose scorer digest is checked against the frozen receipt before any count is
made. No participant identifier, key or trace row is written.

## Unit of analysis

A **native block** is a maximal run of native 30-s grid samples: odd 15-s epochs whose epoch indices
differ by exactly 2, so no gap is bridged. Write its samples as `o_0 ... o_K` with native cutoffs
`C_i = (o_i + 1) x 15 s`, so consecutive native cutoffs are 30 s apart and `K` counts the 30-s
intervals in the block. Blocks with `K < 2` are dropped.

Both readout phases are compared inside one **shared interval** `(T0, T1] = (C_0 + 30 s, C_K]`. The
first native cutoff `C_1` equals `T0`, so it defines the open bound and is not scored by either phase:

- **Native phase**: right cutoffs `C_2 ... C_K`, each taken with its predecessor `o_{i-1}`, i.e. an
  actual call 30 s earlier in the same block. That is `K - 1` cutoffs.
- **Half phase**: right cutoffs `C_i + 15 s` for `i = 1 ... K - 1`, taken from the even epoch
  `o_i + 1` with its predecessor `o_i - 1`, again an actual call 30 s earlier in the same block. That
  is also `K - 1` cutoffs.

The two phases therefore contribute the same number of right cutoffs, over the same interval, from the
same block, from the same observed calls; inside the interval they interleave as
`C_1 + 15 s < C_2 < C_2 + 15 s < ... < C_K`. A block is excluded from both phases when a required
even epoch is missing from the bank, so the symmetry is never broken by an asymmetric gap. Exposure
for a block is `T1 - T0 = (K - 1) x 30 s` and is identical for the two phases by construction; total
exposure and the entry roster are checked for exact equality across phases rather than assumed.

## Reference entries

Entries are the canonical fine/reference destination entries for the target stage, taken unmodified
from the sealed episode function. An entry is counted when its documented entry time `b` satisfies
`T0 <= b < T1`, so each entry belongs to one block only. Its documented end `d` is clipped to `T1`;
an entry whose end is shortened by the clip is retained and flagged as censored for that block. The
before-end rule is kept: credit requires receipt strictly before the clipped end.

## Receipts, alerts, gate and credit

Receipts use the measured latency of the epoch that supplies the call, rounded up to whole
milliseconds, and the later of the two adjacent receipts of the alert — the same clock and the same
"later of adjacent receipts" rule as the sealed scorer. An alert is an emitted prediction change into
the target stage, i.e. source `!=` target and destination `==` target, unchanged from the sealed
endpoint definition. The frozen 75-s refractory interval on cutoff times is applied without any
recalibration, over the phase's alert cutoffs pooled chronologically across the blocks of a recording
and carried across gaps.

Credit follows the sealed rule: cutoff strictly after documented entry, alert receipt strictly after
documented entry and at or before the deadline, alert receipt strictly before the clipped documented
end, at most one credit per entry, and the earliest qualifying admitted alert. Nominal deadlines are
60.000 s and 60.024 s. No sweep is run and no new deadline is introduced.

## Aggregation

Percentages are PSG-macro means of within-record ratios. Recall uses records with at least one
selected entry; alert rates use every record with positive exposure, so records with zero entries are
excluded only from recall and are retained in workload. Pooled counts are reported beside the macro
means. Intervals for the phase differences use 10,000 paired participant bootstrap draws with seed
20261205, shared between phases and across the two deadlines within a cohort, as pointwise 95%
percentile intervals conditional on the frozen fit, gates, receipts and reference. All estimates are
exploratory, with no multiplicity adjustment and no confirmatory or clinical interpretation.
Opportunity and confirmation strata (both phases, native only, half only, neither) are reported with
per-entry signed contributions divided by all entries of the record, so the strata reconcile to the
paired difference.

## Checks, and why two independent implementations

Implemented and asserted on every run:

1. Segment identity: per block, `K - 1` right cutoffs in each phase, every cutoff strictly inside
   `(T0, T1]`, every required predecessor call present in the same block, and equal exposure.
2. Roster identity: identical entry starts, identical clipped ends and identical censoring flags for
   the two phases, record by record, plus denominator conservation against the per-record entry count.
3. Nesting and clock checks: `matches <= opportunity <= entries` per cell, and identical alert counts
   at both deadlines (the cutoff gate never depends on the deadline).
4. Tolerance-free implementation oracle: an independent array-level representation of the 30-s grid,
   built from the same arrays and then re-expressed through the sealed stream origin, must reproduce
   the sealed scorer's opportunity, confirmed and alert counts exactly at both deadlines, on every
   recording. Cohort totals are additionally checked against the issued sealed counts.
5. Independent scalar recount: a literal double loop over entries and cutoffs, evaluating the credit
   inequalities one pair at a time, must reproduce the vectorised counts of both phases at both
   deadlines. This guards the offset representation rather than restating it.

## Limitations

- The two arms are two readout phases of one 15-s classifier, not two stagers. The half phase cannot
  be realised by a 30-s-window model without new inference, which these banks do not contain.
- The 75-s interval was calibrated on the epoch-aligned readout. It is reused unchanged, which is the
  conservative choice, but no phase-specific calibration exists.
- Reference annotations are quantised to the 30-s scoring grid while model calls are 15-s resolved, so
  phase alignment is a property of the annotation grid as much as of the device.
- One measured latency series per epoch is available, so both phases share the same latency stream by
  construction; a device that measured delivery separately per phase could differ by a few
  milliseconds.
- Results are conditional on the frozen fit, gates, receipts and reference, and are exploratory.

## Outputs

The cohort aggregates give paired phase contrasts at both deadlines, the checks above and input digests.
The integrated script requires scored support for every participant in each sealed roster.
Integration retains the target-entry gate specified before execution. The first draft of the protocol
also listed an all-readout gating diagnostic, which counted readouts and is outside the entry-alert
comparison. Its protocol SHA-256 was `25368ebfc9329bef61f19799968cc68a7db49862cba47eb4f5961ad26e726265`.
