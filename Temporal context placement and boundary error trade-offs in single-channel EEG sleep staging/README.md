# Temporal context placement and boundary error trade-offs in single-channel EEG sleep staging

Zihao Gong, Jiran Li, Ke Huo, Yubin Han, Guangyu Shi, and Yongqiang Xie. Research code accompanying the R11 manuscript prepared for *Biomedical Signal Processing and Control*.

The study compares the timing of two historical EEG epochs at a fixed three-epoch budget. The code implements the waveform and score readouts, stage-boundary counts on physical epoch indices, and operating-point selection across MGH and two ISRUC-I references. The [R11 analysis design](decisions/SIT_BSPC_round11_20261202.md) specifies the model budgets, decision rules, and recording-level resampling.

## Installation and synthetic tests

Run commands from this directory, the one containing `scripts/`. The verification environment used 64-bit Python 3.9.12 and the numerical versions in [requirements.txt](requirements.txt). Select a [PyTorch 1.12.1 installation](https://pytorch.org/get-started/previous-versions/#v1121) compatible with your system. The unit tests and the score-to-table replay run on CPU. The original waveform model training uses CUDA.

```sh
python -m pip install -r requirements.txt
python -B -m pytest -q -p no:cacheprovider tests
```

The tests use constructed inputs to check physical-index masking, score normalization, exact and tolerant matching, Markov transitions, affine optimization, feasibility and held-out rule selection.

## Reproduce manuscript scores from authenticated counts

Exact replay requires the study's authenticated R11 evidence. Access to the study-specific fitted weights, posterior banks and recording-level counts depends on author approval and the applicable dataset terms.

The replay expects `pins.json`, `counts/{discovery,holdout,isruc}.{json,npz}` and the reference `products/` directory from that evidence. It binds the count input to the issued fit receipt and checks the regenerated score and numerical exhibits against the original digests. Use a new output directory.

```sh
python -B -m scripts.sit_bspc_round11_replay \
  --evidence /path/to/evidence/round11 --out replay/round11
```

In the verified environment the score SHA-256 is `50e73da3c0551271cd4e7d2c325a8ed89b4baf4d120e58c3a69856d348c9b9e9`. The figure bytes can depend on the font and plotting environment. Code and design files retain their archived bytes because the receipts check their hashes.

## Fit the R11 readouts and recount policies

The affine and Markov fit uses the authenticated HMC source index in `round4/source` and matching Current-CNN training posteriors in `round5/cache`. The R11 recount uses authenticated waveform prediction seals and the target reference annotations. It checks the shared policy subset against the issued R10 count banks in `round10/policy_counts`. The prediction pipeline uses the issued source and predecessor manifests recorded in the corresponding modules. Select explicit dataset and output directories when invoking legacy entry points.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m scripts.sit_bspc_round11_fit --evidence /path/to/evidence --out replay/fit11
python -B -m scripts.sit_bspc_round11_counts --help
python -B -m scripts.sit_bspc_round11_score --help
python -B -m scripts.sit_bspc_round11_products --help
```

Pass the printed fit digest to `--fit-sha256`. Run `counts` for each role (`discovery`, `holdout`, `isruc`) with the corresponding `--raw` release root and shared `--evidence`, `--fit`, `--r10-counts`, and `--out` paths. For `isruc`, supply `--isruc-prediction` and `--isruc-sha256` for the issued waveform-only seal. Pass the resulting directory to `score --counts`. The original CNN, CNN–GRU, and spectral-attention implementations are in `sit_bspc_causal_cnn_model`, `sit_bspc_round3_fit`, and `sit_bspc_round4_fit`. The R6–R10 modules provide the comparative and calibration analyses. The inherited R2 HMC waveform preparation entry point is `scripts.sit_bspc_round2_prepare_portable`. Some legacy tools use broader project archives, and the inherited Sleep-EDF refit requires MNE. R11 fitting, recount, replay and synthetic tests use the entry points above.

## Data and license

Obtain the recording and stage files from the providers under the respective access and use terms.

- [Haaglanden Medisch Centrum sleep staging database v1.1](https://doi.org/10.13026/t79q-fr32)
- [PhysioNet/Computing in Cardiology Challenge 2018 v1.0.0](https://doi.org/10.13026/6phb-r450)
- [ISRUC-Sleep, Cohort I](https://sleeptight.isr.uc.pt/)

The research code uses the repository's [MIT license](LICENSE). Dataset releases and separately held research artifacts have their own terms. Cite the manuscript title and authors above and the commit used for your analysis.
