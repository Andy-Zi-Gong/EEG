# Delivery opportunity and timely transition detection in causal single-channel EEG sleep staging

Zihao Gong, Jiran Li, Ke Huo, Yubin Han, Guangyu Shi, and Yongqiang Xie

Reproduction materials for the manuscript prepared for *Biomedical Signal Processing and Control*. This version includes the same-stream 15-s update replay and the decomposition of matches by delivery opportunity (Table S86).

| Resource | Contents |
| --- | --- |
| [Data availability](DATA_AVAILABILITY.md) | Source datasets, public study outputs and access to the inputs for a recording-level recount |
| [Aggregate results](data/) | Supplementary Files S2–S4, 29 JSON reports, 23 CSV files in total, field definitions and SHA-256 checksums |
| [Reproduction code](replay/) | Supplementary File S5 with the scorer, protocols, synthetic timelines, tests, aggregate inputs and replay instructions |
| [Figure source](figures/) | TikZ for Figures 1–2 and plotting code for Figures 3–7 |

## Run the public checks

Download the repository ZIP from the cited Git commit and enter this paper directory. The first command verifies the S5 files using Python 3.9. The next two regenerate the main rule-selection table and the cadence summaries from the published aggregates. Install the [pinned dependencies](replay/requirements.txt) before running the cadence generator or the matching tests.

```sh
cd replay
python -B verify_s5.py
python -B -m scripts.sit_bspc_review_products --out table_replay
python -B -m scripts.sit_bspc_review_cadence --out cadence_replay
```

Use the pinned [dependencies](replay/requirements.txt) for the matching tests and other analyses. See the [review and cadence replay instructions](replay/docs/peer_review_replay.md) for Table S86 and the authorized trace bank. The [original layout and calibration release](https://github.com/Andy-Zi-Gong/EEG-BSPC/tree/5d3a3b850e2a2e7c9b6fe4a81ecf6a3f7e1dc695/Temporal%20context%20placement%20and%20boundary%20error%20trade-offs%20in%20single-channel%20EEG%20sleep%20staging) includes the MIT license for the original code and commands to regenerate the original-grid scores from authenticated inputs.

Cite the manuscript and the Git commit used. The repository's [aggregate results](data/) and [reproduction code](replay/) can be cited separately at that commit.
