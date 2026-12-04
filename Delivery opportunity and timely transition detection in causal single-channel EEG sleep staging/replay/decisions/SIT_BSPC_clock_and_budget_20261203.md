# Presubmission analysis of clock, candidate windows and event burden

The analyses use previously evaluated cohorts and frozen outputs. The comparisons and the rule-selection criterion below were set before calculating these new results. They are secondary analyses.

## Ordered matching on the nine-lag support

Use the three existing causal architectures, four frozen seeds, the 192 MGH verification PSGs and both references on the same 97 ISRUC-I PSGs. Keep the calls, directed stage pairs, eligible edges, PSG weights and reference denominators fixed. Within each scored block and ordered pair, maximize match count, then minimize absolute time displacement. For positive delays the latter is total delay. Let τ be the right label's epoch start, e its newest input cutoff, a the time both predicted labels have arrived and b the reference boundary. At nominal full-epoch cadence e = a = τ + 30 s. For the constant 1-ms sensitivity a = e + 1 ms.

| Row | Signed offset or delay | Eligible interval (s) | Extra input criterion | Added delay |
| --- | --- | --- | --- | --- |
| 1 | τ − b | [−60, 60] | — | 0 |
| 2 | a − b | [−60, 60] | — | 0 |
| 3 | a − b | (−30, 30] | — | 0 |
| 4 | a − b | (0, 60] | — | 0 |
| 5 | a − b | (0, 60] | e > b | 0 |
| 6 | a − b | (0, 60] | — | 1 ms |
| 7 | a − b | (0, 60] | e > b | 1 ms |

At zero delay, rows 1 and 2 admit five possible grid positions. Rows 3 and 4 each admit two. The row-3 endpoint convention favors including +30 s over −30 s. Repeat the width-matched comparison for [−30, 30) versus [0, 60), and for the closed windows [−30, 30] versus [0, 60]. On this nominal grid those versions admit two and three positions respectively. They are specified alternative windows rather than substitutes for the two positive deadlines. Report consecutive paired changes in the A-minus-D recall contrast and absolute recall for each row. Report precision, F1 and unmatched changes per scored edge-hour alongside recall in the accompanying data. The full comparison uses the original 10,000 paired PSG draws with seed 20261225. Consume the 192-PSG initial-cohort draws first. Reuse weights across layouts, architectures, windows and references on the same PSGs. Estimates average seeds within PSG and then PSGs. Intervals are marginal 95% percentiles. Require both published endpoint counts and absolute scores to agree with the earlier authenticated report.

On both the nine-lag and original waveform support, audit the sensitivity of the early-match attribution to assignment ties. Among maximum-cardinality, minimum-total-absolute-offset symmetric assignments, minimize and maximize the number of pairs with nominal availability at or before b. Report the resulting early counts, early share of gross excluded matches for each solution and the invariant net recall gap. The two solutions bound the number of early pairs. Their ratio estimates are evaluated at those solutions.

## Rule selection under a common event budget

Use nominal 60-s ordered recovery and the previously authenticated 81 score-offset rules for the waveform CNN layouts A and D on the original common grid. For each PSG and seed let U = 120(P − m)/E, where P is predicted changes, m is matched changes and E is scored 30-s edges. Use PSG-macro estimates on the same support as the original rule comparison. Select each layout's offset on MGH initial by maximizing ordered recall with U ≤ 18 changes per scored edge-hour and balanced accuracy ≥65%. The budget is an illustrative analysis setting. Ties favor lower U, then higher balanced accuracy, then the smaller existing rule index. Use the same independent selection at the prespecified 16, 20, 22 and 24/h budgets to show operating-point sensitivity. Keep an infeasible arm unavailable at that cap.

Apply each selected rule once to MGH verification and each ISRUC-I reference without target retuning. Report recall, U, precision, F1 and balanced accuracy with paired A-minus-D contrasts. Use the same U cap and study BA floors of 65% for MGH verification and 55% for ISRUC-I. Report actual burdens and joint attainment. A second held-out evaluation keeps the selected offsets and imposes a fixed 1-ms delay to check transport of the nominal budget. At this cadence the strict 60-s window then credits only on-time ordered pairs. Use the existing two-sample resampling procedure with 1,000 draws and seed 20261230. Reselect on each independent MGH initial resample and evaluate on a paired PSG resample, with shared draws across settings, arms and paired scorers. Also report intervals conditional on the observed selected offsets in the archive. Report selection and definition counts alongside interval estimates. A joint attainment indicator is zero when any required rate or rule is undefined.

Keep individual predictions, references, counts and selected-record identifiers in local evidence. The replay archive will contain cohort aggregates, the executable analysis and input receipts. Required validation includes the earlier nominal default scores, the published nine-lag clock comparison and unit cases covering equal-cardinality windows, assignment ties and an infeasible operating budget.
