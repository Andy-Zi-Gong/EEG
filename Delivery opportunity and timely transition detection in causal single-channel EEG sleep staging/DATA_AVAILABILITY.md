# Data and code availability

## Source datasets

Obtain the EEG recordings and sleep-stage annotations from the providers under their respective terms.

| Dataset and release | Role in the study | Provider and dataset citation |
| --- | --- | --- |
| Haaglanden Medisch Centrum sleep staging database v1.1 | Model fitting and signal scaling | [PhysioNet download and terms](https://physionet.org/content/hmc-sleep-staging/1.1/) · [Dataset DOI](https://doi.org/10.13026/t79q-fr32) |
| PhysioNet/Computing in Cardiology Challenge 2018 training release v1.0.0 | MGH initial and verification cohorts | [PhysioNet download and terms](https://physionet.org/content/challenge-2018/1.0.0/) · [Dataset DOI](https://doi.org/10.13026/6phb-r450) |
| ISRUC-Sleep Cohort I | External evaluation against two expert scorings of the same recordings | [Provider download and citation](https://sleeptight.isr.uc.pt/index.html@p=48.html) · [Dataset paper DOI](https://doi.org/10.1016/j.cmpb.2015.10.013) |

## Public study outputs

The [aggregate results](data/) include cohort-level and cross-validation-fold summaries of directed transitions, calibration, workload, decision time and delivery opportunity. The [data dictionary](data/README.md) describes the files and defines their axes and units. The [reproduction code](replay/) includes the analysis commands and synthetic checks. The [figure source](figures/) regenerates the main figures from the published results.

## Recording-level recount

The repository distributes study aggregates and synthetic examples. The providers distribute source EEG and annotations. A recording-level recount also requires authenticated predictions, count banks and run receipts. The timed replay requires the sealed traces or the frozen checkpoints and authorized waveforms for a fresh run. The [replay instructions](replay/README.md) list the dependencies and required inputs. Researchers may request the study inputs from the corresponding author, Yongqiang Xie (yqxie@xidian.edu.cn), subject to the providers’ terms.
