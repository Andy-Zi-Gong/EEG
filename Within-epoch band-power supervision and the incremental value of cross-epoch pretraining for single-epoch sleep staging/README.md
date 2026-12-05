# Within-epoch band-power supervision and the incremental value of cross-epoch pretraining for single-epoch sleep staging

Numerical replication materials for the study by Zihao Gong, Jiran Li, Jiayi Fang, Weidong Li, Xiaoyi Ge and Yongqiang Xie.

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
