# Selected implementation entry points

These source files document the executed native factorial and endpoint-target follow-ups. Their contents are copied unchanged from the original experiment archive and the matched endpoint-level source snapshot. The top-level `replay.py` is the supported standalone entry point in this release.

| Files | Role |
|---|---|
| `sit_bspc_jepa_spectral_factorial.py`, `sit_bspc_jepa_revision_train.py`, `sit_bspc_jepa_review_train.py` | Masked latent and band-power losses, measured and interpolated target formulas, paired schedule and seed controls, and validation selection. |
| `sit_bspc_jepa_spectral_factorial_evaluate.py`, `sit_bspc_jepa_revision_evaluate.py`, `sit_bspc_jepa_review_factorial.py` | Frozen-feature scoring, matched cohorts and four- or six-arm reductions. |
| `sit_bspc_jepa_endpoint_level.py` | Training and target scaling for the matched endpoint-level substitution. |
| `sit_jbhi_sc_spectral.py`, `sit_jbhi_dual_trend_readout.py`, `sit_bspc_jepa_hmc_stage_pairs.py` | The spectral feature reference, ridge and calibration calculation, and HMC stage diagnostics. |

The runners import the original project modules and verify data, schedule and model identities. Their archived workflow requires Sleep-EDF FIT and VAL admission plans, a native baseline receipt, matched initial tensors, an experiment ledger, target intake manifests and pre-existing caches or checkpoints for the requested stage. These host inputs and the larger source checkout are outside the standalone CPU distribution. Original native training used PyTorch 2.5.1 on an RTX 4090. Native inference and HMC scoring used PyTorch 1.12.1+cu113 on an RTX 3050. The receipts in `../data/manifest.json` record the identities of the original outputs.

The v2.0.0 snapshot also includes `sit_bspc_jepa_revision_hmc.py`, the native HMC scorer and prediction-seal procedure. Its historical receipt and the matching run protocol are described in `../provenance/`. The public files illustrate training and scoring logic; the project dependencies and weights needed to run that workflow are outside this release.
