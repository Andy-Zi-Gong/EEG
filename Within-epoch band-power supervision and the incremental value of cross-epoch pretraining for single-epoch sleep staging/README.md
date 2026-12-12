# Band-power and cross-epoch change prediction for single-epoch EEG sleep staging: A factorial study

Figure and numerical replication materials. The directory URL is unchanged to preserve existing links.

## Matched four-arm CNN: current figures

The current CNN comparison holds triplet and endpoint waveform exposure fixed across all four training arms. Only the auxiliary targets vary. At scoring the frozen CNN and source-fitted ridge use one complete 30 s EEG epoch from one derivation, with no target fitting. Adding the signed change objective improved five-stage balanced accuracy under either background, but the improvement was smaller when patch-level band power was predicted during pretraining.

| Evaluation grid | Units | Change gain without power (pp) | Change gain with power (pp) | Interaction (pp; paired 95% interval) |
|---|---:|---:|---:|---:|
| Wearanize+ OA, scorer 1 | 96 participants | +8.24 | +1.30 | −6.93 [−7.88, −5.98] |
| HMC | 151 recordings | +6.75 | +1.62 | −5.12 [−5.92, −4.33] |

The joint recipe had the highest BA within the factorial; the matched comparisons do not establish superiority over Rich46 ridge. Both cohorts were examined before the focal contrast was selected. The REM–N2 analyses are exploratory and concern predicted ordering, not identity of learned features. See the [ten-figure gallery](eswa-figures/) for the architecture, stage confusion and interaction heatmaps, six-axis profiles, paired estimates, and offline plotting instructions.

## Historical unequal-exposure replication companion

The previous release by Zihao Gong, Jiran Li, Jiayi Fang, Weidong Li, Xiaoyi Ge and Yongqiang Xie remains available below. Its reductions, replay code and data files have not changed. Its results are distinct from the matched CNN figures above.

All four factorial recipes use masked latent prediction (`A`). The two added objectives are within-epoch log band-power prediction (`P`) and measured cross-epoch slow-activity differences (`B`). Every recipe classifies one 30 s EEG waveform per decision. The retrospective interaction is

```text
I_B = [BA(A+P+B) − BA(A+P)] − [BA(A+B) − BA(A)]
```

The population readout fits and selects its ridge setting using labelled Sleep-EDF recordings. The Wearanize+ OA reference columns score the same predictions and 89,627 query epochs using two human scorers. HMC supplies a separate set of diagnostic recordings. Both populations had been examined before selection of the focal contrast. The `B` arms include two extra complete endpoint encoder passes during pretraining.

| Evaluation grid | Units | `B` increment without `P` | `B` increment with `P` | `I_B` and paired 95% interval |
|---|---:|---:|---:|---:|
| Wearanize+ OA, scorer 1 | 96 | +6.30 | +1.93 | −4.38 [−5.21, −3.56] |
| Wearanize+ OA, scorer 2 | 96 | +5.97 | +1.64 | −4.33 [−5.08, −3.59] |
| HMC | 151 | +3.12 | +0.53 | −2.59 [−3.26, −1.92] |

The table reports percentage points. Replay computes the interaction before rounding. It uses participant-macro balanced accuracy over reference stages present, with 20,000 paired participant resamples conditional on fitted seeds and support draws. HMC resamples diagnostic recordings.

## Recompute the exhibits on CPU

Use Python 3.9 with the pinned dependencies. The release was checked with Python 3.9.12, NumPy 1.23.5 and Matplotlib 3.7.2. Run from this directory.

```sh
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on POSIX shells), then run

```sh
python -m pip install -r requirements.txt
python -B replay.py --out ./rebuilt
```

The replay checks the input digests and reruns the paired reductions and intervals from archived counts and rates. A completed run reports `524 reference and stage estimates verified against same-grid counts.` Its outputs include `spectral_population.tex`, `spectral_population_effects.tex` and `spectral_interaction.pdf` for the population table and interaction figure, TeX fragments for other results and CSV files with numerical estimates. See [array layouts and provenance](ARRAYS.md) for the statistical units and the data keys. Use `SHA256SUMS` to check the release files and `data/manifest.json` for the provenance of numerical inputs. Bytes of regenerated PDF figures can differ with timestamps and plotting libraries.

## Datasets and scope

Use the source repository links for EEG waveforms and human stage labels. The numerical replay needs only the files in `data/`, which contain rates, confusion counts and training or scoring summaries. Participant slots have no crosswalk to source recording identifiers. The replay starts from these reductions. Raw waveform ingestion, training, feature extraction and inference require the original study inputs and model artifacts. Selected original training and scoring entry points are included for code inspection. The compact follow-up results on warm starts, the AMRI common-grid refit, three supervised CNN fits and prefSLEEP-8 come from the archived study reports. [Dataset releases and access](DATASETS.md) · [Implementation notes](implementation_reference/README.md) · [Related literature](REFERENCES.md)
