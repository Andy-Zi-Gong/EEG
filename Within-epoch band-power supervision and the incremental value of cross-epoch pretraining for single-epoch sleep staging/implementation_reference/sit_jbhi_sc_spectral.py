"""Evaluate the fixed 24-feature spectral baseline on the JBHI SC grid."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts import sit_jbhi_sc_score as paired
from scripts import sit_q1_sc_handcrafted_ridge as i5
from scripts import sit_sb_train as sb

ARM = "SCSPECTRAL"
ROOT = paired.SC_ROOT.parent / "sit_jbhi_sc_spectral_20261125"
CHUNK_EPOCHS = 128
SUBWINDOWS = 6
QUANTILES = (25, 50, 75)
LOW = replace(i5.SPECTRAL_CONFIG, bands_hz=((0.5, 2.0), (2.0, 4.0)),
              band_names=("low_0p5_2", "low_2_4"))
SUBWINDOW = replace(i5.SPECTRAL_CONFIG, samples=1000, epoch_seconds=5,
                    nperseg=256, noverlap=128)
FEATURE_NAMES = (*i5.SPECTRAL_CONFIG.feature_names(), "phi_e", "phi_r", *LOW.feature_names(),
                 *(f"sub5s_{band}_q{q}" for band in i5.BAND_NAMES for q in QUANTILES))


def enhanced_features(windows):
    """Return features and one phi quality code per epoch (empty means valid)."""
    epochs = i5._as_epoch_matrix(windows, i5.SAMPLES)
    powers = i5.log_band_power(epochs)
    phi, reasons = sb._phi_chunk(epochs)
    invalid = reasons != ""
    paired.require(np.array_equal(invalid, ~np.isfinite(phi).all(axis=1)), "phi quality mismatch")
    phi[invalid] = 0.0
    low = i5.log_band_power(epochs, LOW)
    subwindows = epochs.reshape(-1, SUBWINDOW.samples)
    subpowers = i5.log_band_power(subwindows, SUBWINDOW).reshape(len(epochs), SUBWINDOWS, -1)
    quantiles = np.percentile(subpowers, QUANTILES, axis=1, method="linear")
    summary = quantiles.transpose(1, 2, 0).reshape(len(epochs), -1)
    return np.column_stack((powers, phi, low, summary)), reasons


def extract(*, test, nights, audit):
    tables = {}
    for night, (ids, windows) in nights.items():
        values = np.empty((len(ids), len(FEATURE_NAMES)), dtype=np.float64)
        reasons = Counter()
        for start in range(0, len(ids), CHUNK_EPOCHS):
            stop = min(start + CHUNK_EPOCHS, len(ids))
            values[start:stop], quality = enhanced_features(windows[start:stop])
            reasons.update(quality.tolist())
        n_valid = reasons.pop("", 0)
        audit[f"{test}/{night}"] = {
            "n_rows": len(ids), "n_phi_valid": n_valid, "n_phi_invalid": len(ids) - n_valid,
            "invalid_phi_reasons": dict(reasons), "feature_sha256": i5.sha256_array(values)}
        tables[(test, night, paired.score.ARM_SLOT)] = (ids, values)
    return paired.score.sc.ArrayFeatureProvider(tables)


def synthetic_check():
    t = np.arange(i5.SAMPLES) / i5.SR_HZ
    x = np.stack([20 * np.sin(2 * np.pi * t) + 4 * np.sin(2 * np.pi * 11 * t),
                  6 * np.sin(2 * np.pi * 3 * t) + 7 * np.sin(2 * np.pi * 14 * t),
                  np.zeros_like(t)])
    features, reasons = enhanced_features(x)
    assert features.shape == (3, 24) and np.isfinite(features).all()
    np.testing.assert_array_equal(features[:, :5], i5.log_band_power(x))
    assert not reasons[0] and not reasons[1] and reasons[2] == "E_FLAT"
    for row in range(2):
        scalar = sb.sc.phi_mod.channel_phi(x[row], float(i5.SR_HZ))
        np.testing.assert_array_equal(features[row, 5:7], [scalar.e, scalar.r])
    np.testing.assert_array_equal(features[2, 5:7], [0.0, 0.0])
    np.testing.assert_allclose((10 ** features[:2, 7:9]).sum(axis=1), 10 ** features[:2, 0], rtol=1e-10)
    assert (features[:, 9::3] <= features[:, 10::3]).all()
    assert (features[:, 10::3] <= features[:, 11::3]).all()
    singles = np.concatenate([enhanced_features(row)[0] for row in x])
    np.testing.assert_allclose(features, singles, rtol=0, atol=2e-14)
    np.testing.assert_array_equal(features.astype(np.float32), singles.astype(np.float32))
    print("Spectral checks passed: 24 features, I5 and phi parity, low-band additivity, ordering and invalid phi")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic-check", action="store_true")
    mode.add_argument("--run-real", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.synthetic_check:
        synthetic_check()
        return
    audit = {}
    provenance = {
        "code_sha256": sb._sha256_file(__file__), "i5_code_sha256": sb._sha256_file(i5.__file__),
        "phi_implementation_sha256": sb._sha256_file(sb.__file__),
        "phi_config": sb.sc.phi_mod.PHI_PARAMS, "invalid_phi_fill": [0.0, 0.0],
        "feature_names": list(FEATURE_NAMES), "full_epoch_welch": i5.SPECTRAL_CONFIG.as_dict(),
        "low_band_welch": LOW.as_dict(), "subwindow_welch": SUBWINDOW.as_dict(),
        "subwindows": SUBWINDOWS, "quantiles_pct": list(QUANTILES), "quantile_method": "linear",
        "n_training_updates": 0, "training_seed": None, "audit": audit,
    }
    receipt = paired.run_methods(out=args.out, extractors={ARM: lambda **kwargs: extract(**kwargs, audit=audit)},
                                 provenance={ARM: provenance})
    paired.require(len(audit) == 2 * len(receipt["subjects"]), "incomplete feature quality audit")


if __name__ == "__main__":
    main()
