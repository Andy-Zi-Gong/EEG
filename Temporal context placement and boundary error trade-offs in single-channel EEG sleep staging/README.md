# Temporal context placement and boundary error trade-offs in single-channel EEG sleep staging

Analysis code accompanying the manuscript by Zihao Gong, Jiran Li, Ke Huo, Yubin Han, Guangyu Shi, and Yongqiang Xie, prepared for *Biomedical Signal Processing and Control*.

The comparison fixes the observation budget at the current 30 s EEG epoch and two historical epochs. This release contains the code and protocol files for replaying the reported analyses and recounting outcomes from the archived predictions. The waveform model definitions are in [CNN](scripts/sit_bspc_causal_cnn_model.py), [CNN–GRU](scripts/sit_bspc_round3_fit.py), and [spectral attention](scripts/sit_bspc_round4_fit.py). See the [final analysis protocol](decisions/SIT_BSPC_round11_20261202.md) for the readouts, calibration targets and resampling design. Archived filenames and bytes are part of the evidence checks. The hash-bound protocol files retain their original text, including references to reviews held in the research archive.

## Install and run synthetic tests

Run the commands from this paper directory. From the repository root, enter it with

```sh
cd "Temporal context placement and boundary error trade-offs in single-channel EEG sleep staging"
```

Use a clean 64-bit Python 3.9 environment. Install the [PyTorch 1.12.1 wheel](https://pytorch.org/get-started/previous-versions/#v1121) for your platform, then install the pinned packages. The reference run used Python 3.9.12 and PyTorch 1.12.1+cu113. The tests, numerical replay and reference-label recount can run on the CPU.

```sh
python -m pip install -r requirements.txt
python -B -m pytest -q -p no:cacheprovider tests
```

The tests use constructed inputs for physical-index masks, boundary matching, equal-budget readouts, and held-out rule selection. If the environment autoloads unrelated pytest plugins, set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` before running the tests.

## Replay the manuscript's numerical results

Obtain the authenticated count banks and their JSON receipts from the corresponding author subject to the source-data terms and author approval. These files include recording-level results linked to provider identifiers. Use an evidence root with the subdirectories below. Each count bank consists of the role-specific `.json` receipt and `.npz` arrays for `discovery`, `holdout`, and `isruc`. Use a new output directory.

```sh
python -B -m scripts.verify_paper --evidence /path/to/evidence --out replay/verified
```

| Location under the evidence root | Analysis |
| --- | --- |
| `round6/counts` | Original waveform contrasts, replication checks and S2 directed transitions |
| `round7/counts`, `round8/counts` | Expert agreement and timing tolerance |
| `round10/policy_counts`, `round10/layout_counts` | Layout, architecture and policy comparisons |
| `round11/counts` | Held-out calibration, S3 and S4, and S1 Tables S4 and S10 |

The verifier checks the scores and numerical exhibit hashes in [verification.json](verification.json). It regenerates the plots and reports PDF byte differences due to rendering or metadata. The expected final score SHA-256 is `50e73da3c0551271cd4e7d2c325a8ed89b4baf4d120e58c3a69856d348c9b9e9`. The manuscript supplements provide the cohort and fold summaries.

## Recount outcomes from frozen predictions

The count-generation commands check provider annotations, the physical epoch grid and the archived prediction and fit receipts. For the final readout comparison, use the issued `round11/fit` and `round10/policy_counts` subdirectories plus the predecessor prediction and count folders used by the [cohort loader](scripts/sit_bspc_round10_counts.py). Set `EVIDENCE` to the evidence root and `RAW_RELEASE` to the dataset root for the indicated role. For MGH, `RAW_RELEASE` contains the PhysioNet release's `training/` tree and top-level catalog files. For ISRUC-I, it contains the numbered recording directories with both annotation files.

```sh
python -B -m scripts.sit_bspc_round11_counts \
  --role holdout --raw "$RAW_RELEASE" --evidence "$EVIDENCE" \
  --fit "$EVIDENCE/round11/fit" \
  --fit-sha256 c826456f0d604217118d9aac73e9cd13c1504c90c5d5f0d9e1ccf374173803a7 \
  --r10-counts "$EVIDENCE/round10/policy_counts" --out replay/recount
```

Use `discovery` for the MGH initial sample and `holdout` for MGH verification. For `isruc`, also supply `--isruc-prediction "$EVIDENCE/round10/isruc_prediction" --isruc-sha256 c6d8ea526ab7018c988eb70840d27ec6a827abacfb57d67061cadb621b341661`. For earlier bank-generation options, see `--help` on `sit_bspc_round6_counts`, `sit_bspc_round7_counts`, `sit_bspc_round8_counts`, `sit_bspc_round10_counts` and `sit_bspc_round10_layouts`. The final affine and Markov fitting entry point is `scripts.sit_bspc_round11_fit`, with authenticated HMC source inputs. Historical filenames shared by these entry points are retained for dependency and receipt checks. End-to-end retraining and fresh inference require the original inputs and training environment.

## Data and license

- [HMC Sleep Staging Database v1.1](https://doi.org/10.13026/t79q-fr32)
- [PhysioNet/Computing in Cardiology Challenge 2018 v1.0.0](https://doi.org/10.13026/6phb-r450)
- [ISRUC-Sleep Cohort I](https://sleeptight.isr.uc.pt/)

The code is available under the [MIT license](LICENSE). Source datasets and separately held study artifacts are subject to their applicable terms. Cite the manuscript and the specific Git commit used.
