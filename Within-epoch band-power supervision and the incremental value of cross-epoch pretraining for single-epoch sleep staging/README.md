# Within-epoch band-power supervision and the incremental value of cross-epoch pretraining for single-epoch sleep staging

Numerical companion v2.0.0 by Zihao Gong, Jiran Li, Jiayi Fang, Weidong Li, Xiaoyi Ge and Yongqiang Xie. This version is pinned by the Git tag `sit-jepa-pxb-v2.0.0`. The previous companion is available at commit `8ed057427ec986a98d1592a8960a0b6db6f4625d`.

All four recipes share masked latent prediction (`A`). `P` adds masked log band-power prediction. The cross-epoch recipe (`B`) adds two complete endpoint encodings with gradient and predicts measured slow-activity differences. The tested coefficients are 1.0 on `A` and `P` and 0.30 on each side of `B`. Inference uses a single 30 s EEG waveform and a ridge fitted only on labelled FIT16 epochs.

```text
I_B = [BA(A+P+B) − BA(A+P)] − [BA(A+B) − BA(A)]
```

| Population grid | Units | B increment without P | B increment with P | I_B and paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Wearanize+ OA, scorer 1 | 96 participants | +6.30 | +1.93 | −4.38 [−5.21, −3.56] |
| HMC | 151 recordings | +3.12 | +0.53 | −2.59 [−3.26, −1.92] |
| Wearanize+ OA, scorer 2 | same 96 participants | +5.97 | +1.64 | −4.33 [−5.08, −3.59] |

Values are percentage points. This retrospective article foregrounds the first two rows. Both populations were previously examined. The OA references score identical predictions and 89,627 common epochs. HMC intervals assume independent diagnostic recordings. The estimates use paired resampling conditional on the fitted models.

## Recompute the tables and figures

Use Python 3.9 with the pinned requirements. The companion was checked with Python 3.9.12, NumPy 1.23.5 and Matplotlib 3.7.2. Run in this folder.

```sh
python -m pip install -r requirements.txt
python -B replay.py --out ./rebuilt
python -B population_replay.py --out ./rebuilt
```

- `replay.py` verifies the input digests and recomputes the archived results, including the four-arm BA contrasts, matched target experiments and reference analyses.
- `population_replay.py` verifies reconstructed OA counts against the overlapping integer archive, reduces the counts to unit-level metrics, and uses matched seeds and 20,000 paired unit resamples. `population_metrics.csv` contains BA, reference-present macro-F1, accuracy, Cohen’s κ, stage recalls and their paired contrasts and intervals. `n1_confusion.csv` gives the prediction distributions on reference N1. Every row of N1 probability differences sums to zero before rounding.
- `outputs/population_counts.npz` contains integer population confusion matrices in coded analysis units. The outputs folder also holds the cross-metric table, the N1 table, the cost table and the two vector figures.
- `provenance/` contains three original local analysis protocols and their matching training and scoring receipt fields, including the native HMC prescore identity. See the [protocol guide](provenance/README.md), [array layouts](ARRAYS.md), and `SHA256SUMS` for the release bytes.

## Data and code scope

The [dataset guide](DATASETS.md) links the original EEG and manual score releases. The numerical companion uses count, rate and receipt arrays. The epoch prediction and label sequences, recording-ID crosswalk and trained checkpoints remain in the research archive. The [selected training and scoring entry points](implementation_reference/README.md) document the objectives and scoring. The full waveform-to-model workflow requires project dependencies, initial tensors and input caches outside this package. The [references](REFERENCES.md) document the related literature and public source releases.
