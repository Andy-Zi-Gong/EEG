# Receipt-aware replay of sleep-stage notifications for closed-loop system design

Zihao Gong, Jiran Li, Ke Huo, Yubin Han, Guangyu Shi, and Yongqiang Xie

Software and aggregate results accompanying the manuscript prepared for *Computer Methods and Programs in Biomedicine*. The replay evaluates when a consumer receives a sleep-stage notification, given a reference entry and exit, a time limit, and a fixed notification rule. It includes same-output comparisons across sleep stages, a frozen N2 policy case, and an exploratory N3 case.

| Resource | Contents |
| --- | --- |
| [S11 toolkit v1.4.0](cmpb-r9/s11-v1.4.0/) | Source, frozen aggregate results, synthetic examples, figure scripts, tests, and a pinned environment |
| [Download the S11 ZIP](cmpb-r9/Supplementary_File_S11_Sleep_Stage_Replay_Toolkit.zip?raw=true) | Exact copy of Supplementary File S11 for the current manuscript |
| [Data and code availability](DATA_AVAILABILITY.md) | Dataset releases, analysis roles, and access for a recording-level recount |
| [Toolkit citation](cmpb-r9/s11-v1.4.0/CITATION.cff) · [SHA-256 manifest](cmpb-r9/s11-v1.4.0/MANIFEST.json) | Version metadata and individual file hashes |

## Run the offline checks

Download and extract S11, then run these commands from the extracted directory. Use a fresh output directory.

```sh
conda env create -f environment.yml
conda activate sleep-stage-replay-toolkit
python -B verify_companion.py --out reproduced
```

The verifier checks the manifest, scores the synthetic examples, runs the tests, and recreates nine vector figures from aggregate inputs. The [toolkit guide](cmpb-r9/s11-v1.4.0/README.md) gives separate commands for target selection, deadline scans, stage agreement, and authorized recounts. The archive SHA-256 is `197e2de644e2ffa8197c4b0cd4e72007bde4ca0bbfc34e64daf3f53bc877af49`.

The clinical replay compares policies on common blocks with emitted calls. The 24 timed MGH verification recordings assess local processing, inference, and handoff, and the 97 ISRUC-I PSGs provide frozen external transfer. Two expert references score the same ISRUC-I recordings. The independent scheduled-output example uses synthetic data. See the [data statement](DATA_AVAILABILITY.md) for access to the clinical inputs.

## Earlier replay and figures

The original BSPC companion for *Delivery opportunity and timely transition detection in causal single-channel EEG sleep staging* remains available as [S5 replay](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/replay), [aggregate results](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/data), and [figure source](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/figures). The manuscript pins the [public scoring dependency to commit `e206e86`](https://github.com/Andy-Zi-Gong/EEG/tree/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging). Use its [original overview](https://github.com/Andy-Zi-Gong/EEG/blob/e206e86a149a6684dcc20da9a5d5abf9d85cdc62/Delivery%20opportunity%20and%20timely%20transition%20detection%20in%20causal%20single-channel%20EEG%20sleep%20staging/README.md) for the earlier paper's exhibit numbering and commands. Cite S11 v1.4.0 and the Git revision for the receipt-aware toolkit.
