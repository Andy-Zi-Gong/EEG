# Constrained selection and joint comparison on the frozen waveform grid

This retrospective analysis addresses two decisions with frozen HMC checkpoints. The first chooses a waveform layout and offset under a common per-arm constraint. The second compares layouts near specified false-cut targets. The MGH initial sample selects rules. MGH verification and the two ISRUC-I references evaluate those choices. The 192 initial and 192 verification PSGs are disjoint. The two ISRUC-I references score the same 97 PSGs. All calls use the original co-scored physical grid. The four seeds, inference rules and 81 candidates come from the issued counts and operating-point analysis.

## Choice of layout and offset

For each arm separately, maximize 60-s ordered event F1 over offsets with FC at most 18% and BA at least 65% on MGH initial. F1 is 100 times 2m/(P+R) per PSG and seed. A defined F1 needs at least one reference change. Average defined seeds within PSG, then weight PSGs equally. Retain the lowest candidate index for equal F1. Candidate 0 is the unchanged argmax. The per-arm limits are those of the reference matching analysis. The search imposes no between-arm gap or target FC. Choose the higher-F1 layout on MGH initial, with A first for ties. Report the selected rule and both arm-specific winners. An infeasible fit has no candidate and stays in the denominator of attainment summaries. Report default A as the fixed comparator. Evaluate the same choices on ISRUC-I using the existing evaluation floor of 55% BA and cap of 18% FC.

## Joint stability at matched targets

Repeat the previous paired selectors with FC target/cap pairs 16/17%, 17/18% and 18/19%. The calibration BA floor is 65%. The FC and BA gaps are at most one percentage point. Evaluation BA floors are 65% on MGH and 55% on ISRUC-I. For each of the 1,000 issued common draws, record whether both arms attain the per-arm benchmarks and the gaps and whether A has strictly higher 60-s recall and precision in that same draw. Include failures to fit and draws with undefined ordered metrics in the denominator. Report matched draws, draws with both differences positive, and their intersection. These are empirical resampling frequencies. Assess rate and difference intervals over complete fits with defined metrics.

## Paired uncertainty and evidence

Use the original seed 20261230 and independent two-sample PSG resampling of MGH initial and the evaluation cohort. The first row evaluates the observed rules on the observed samples. Both arms, all selectors and both ISRUC-I references use the same evaluation draws per cohort. The 95% percentile intervals compare fixed or reselected rules using the same draw weights. Report F1 and other paired differences from the default A. Hold subject sample sizes, model weights and acquisition sites fixed. Benchmarks and offsets describe these cohorts under the chosen rule family. Clinical operating limits and prospective alert timing would require application-specific evidence.

Use the three authenticated full-grid deadline cost banks and the issued `operating_sensitivity.json`. Check the count receipts and reproduce the issued target-specific calibration indices, fitted-draw counts, observed rates, reselection intervals and joint attainment before reporting new quantities. Emit cohort-level summaries, rule frequencies and audit counts.
