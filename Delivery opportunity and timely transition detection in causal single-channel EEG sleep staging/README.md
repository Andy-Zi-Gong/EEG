# Sleep-stage notification replay toolkit

Version 1.4.0 provides the code and aggregate inputs for reproducing receipt-aware sleep-stage replay. It includes scoring and plotting scripts, synthetic examples, a pinned Python environment and tests.

[Download the public toolkit ZIP](cmpb-r9/Sleep_Stage_Replay_Toolkit_v1.4.0_public.zip?raw=true) · [Browse the source and usage guide](cmpb-r9/s11-v1.4.0/) · [Data availability and dataset links](DATA_AVAILABILITY.md)

## Run the offline checks

Extract the ZIP and run the following from the extracted directory. Choose a fresh output directory.

```sh
conda env create -f environment.yml
conda activate sleep-stage-replay-toolkit
python -B verify_companion.py --out reproduced
```

The command checks the file hashes, scores the synthetic examples, runs the tests and generates nine vector figures from the cohort aggregates. The [usage guide](cmpb-r9/s11-v1.4.0/README.md) lists the replay commands and the authorized inputs required for a recording-level recount.

ZIP SHA-256 `3a3180da5afa042b27df15abfe584faacdc717d086ab07288b5ca528dc8a1f73`

[Citation metadata](cmpb-r9/s11-v1.4.0/CITATION.cff) · [File manifest](cmpb-r9/s11-v1.4.0/MANIFEST.json)
