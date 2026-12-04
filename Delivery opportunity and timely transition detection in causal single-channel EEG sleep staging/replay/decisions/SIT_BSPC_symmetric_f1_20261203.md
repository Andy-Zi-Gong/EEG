# Default waveform recovery read beside ISRUC-I scorer agreement

This retrospective comparison puts two quantities on one scale. The first is the recovery of the default, unshifted waveform layouts from each ISRUC-I scorer. The second is the agreement of the two scorers with each other. Both use the same ordered one-to-one matcher and the same PSGs.

Use the 97 admitted ISRUC-I PSGs of the issued Round 6 comparison, the original common co-scored physical grid and the frozen zero-offset waveform calls for `A` (2,1,0) and `D` (6,5,0) with seeds 20261215--20261218. No refitting, no waveform change and no new admission decision occurs here. The issued Round 6 count receipts and packets are the only numerical inputs.

For a reference change at the right end of a supported edge and a candidate predicted change, match one to one inside each contiguous co-scored block. Maximise the number of matches, then minimise the total absolute offset, at tolerances of 0, 30 and 60 s. Typed matches require the same ordered stage pair; untyped matches compare only the times. Both scorer panels and both model panels use this matcher on the same block structure.

For arm $a$, reference $r$ and tolerance $\tau$, let $m$ be the matched changes, $P$ the eligible predicted changes and $R$ the reference changes. Recovery is the ordered F1, $100\cdot 2m/(P+R)$, defined on PSGs with $R>0$. Let $M_\tau$ be the one-to-one matches between R1 and R2, $N_1$ and $N_2$ their reference changes. Agreement adds the matched fractions $100M_\tau/N_1$ and $100M_\tau/N_2$ and the symmetric event F1, $100\cdot 2M_\tau/(N_1+N_2)$. Compute every rate within PSG and seed, average the defined seeds within PSG, then give PSGs equal weight. A PSG with no defined value is dropped from the finite-weighted average, and no model output enters the agreement quantity.

Reuse the 1,000 independently resampled ISRUC-I cohorts of the waveform analysis, seed 20261230, in role order initial, verification, ISRUC-I. All arms, both references and the agreement quantity share the draw weights. Report marginal 95\% percentile intervals. The only formal paired contrast is `A` minus `D` within a reference, over the same draws. Differences between a model panel and the agreement panel are descriptive: their denominators are different by construction.

The agreement columns must reproduce the issued agreement report on the same draws: reference change totals 15154 and 14386, matched totals 5688, 7304 and 7971, and PSG-macro symmetric F1 37.82\%, 48.67\% and 53.05\%.

MGH has one reference per PSG, so a dual-scorer symmetric F1 is undefined there. The available MGH reading is the same matcher's model-to-reference F1 at 30 and 60 s on MGH initial and verification with the same resampling design, reported so the tolerance ladder can be read without a scorer-agreement counterpart.

An optional audit may reopen the frozen calls and the signed scorer files. It repeats the typed and untyped match counts with the scorer-agreement matcher at all three tolerances and requires identity with the issued packets. The audit is not part of the reported aggregate, so the aggregate replays from the count receipts alone.