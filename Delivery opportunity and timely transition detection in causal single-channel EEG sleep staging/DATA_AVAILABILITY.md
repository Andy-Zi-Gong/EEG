# Data and code availability

[Supplementary File S11 v1.4.0](cmpb-r9/s11-v1.4.0/) provides the receipt-aware replay code, documented synthetic inputs, tests, and aggregate figure data for *Receipt-aware replay of sleep-stage notifications for closed-loop system design*. Start with the [offline verification command](README.md#run-the-offline-checks) or [download the S11 archive](cmpb-r9/Supplementary_File_S11_Sleep_Stage_Replay_Toolkit.zip?raw=true). The earlier [S5 replay](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/replay) and [BSPC aggregates](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/data) remain available at the [cited scoring commit](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62).

## Source datasets

Obtain recordings and manual sleep-stage annotations directly from the study data providers under their terms.

| Dataset | Role in the replay study | Provider and citation |
| --- | --- | --- |
| Haaglanden Medisch Centrum sleep staging database v1.1 | Model fitting and signal scaling | [PhysioNet release](https://physionet.org/content/hmc-sleep-staging/1.1/) · [DOI](https://doi.org/10.13026/t79q-fr32) |
| PhysioNet/Computing in Cardiology Challenge 2018 training release v1.0.0 | Separate MGH calibration and verification rosters. Twenty-four PSGs from the verification roster supply measured timing. | [PhysioNet release](https://physionet.org/content/challenge-2018/1.0.0/) · [DOI](https://doi.org/10.13026/6phb-r450) |
| ISRUC-Sleep Cohort I | Frozen external transfer to 97 PSGs. R1 and R2 are references on the same recordings. | [Provider](https://sleeptight.isr.uc.pt/index.html@p=48.html) · [Dataset paper](https://doi.org/10.1016/j.cmpb.2015.10.013) |
| Tsukuba Mobile Sleep Lab v2, Human Sleep Lab condition | Affine voltage-conversion sensitivity across 30 laboratory nights from 15 participants | [Zenodo DOI](https://doi.org/10.5281/zenodo.14020530) |

## Recording-level recount

An exact timed recount uses authorized sealed call traces, frozen scoring inputs and the versions specified in the [S11 toolkit guide](cmpb-r9/s11-v1.4.0/README.md). Re-running inference requires the original authorized waveforms and frozen model artifacts; measured timings can vary with the environment. The corresponding author, Yongqiang Xie, can advise on access to specific inputs or an authorized recount, subject to provider terms. The public download contains group summaries and synthetic examples. Access to original EEG, trained weights, and clinical call traces is managed separately.

Earlier scoring source included in S11 carries its applicable [MIT notice](cmpb-r9/s11-v1.4.0/demo/LICENSE.earlier_release). Permissions for additional code and data follow the authors' and providers' terms. Use the [citation metadata](cmpb-r9/s11-v1.4.0/CITATION.cff) and Git revision to reference this version.
