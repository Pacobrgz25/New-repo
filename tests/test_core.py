import numpy as np
from biosignal_qc import artifact_mask, eeg_band_powers, hrv_metrics, signal_quality

FS = 250


def sine(freq, seconds=10, amp=1.0):
    t = np.arange(seconds * FS) / FS
    return amp * np.sin(2 * np.pi * freq * t)


def test_alpha_dominates_for_10hz():
    powers = eeg_band_powers(sine(10), FS)
    assert powers["alpha"] > 0.8
    assert abs(sum(powers.values()) - 1.0) < 1e-6


def test_beta_dominates_for_20hz():
    assert eeg_band_powers(sine(20), FS)["beta"] > 0.8


def test_artifact_mask_flags_spike():
    x = sine(10)
    x[1000] = 50.0
    mask = artifact_mask(x, FS)
    assert mask[1000]
    assert mask.mean() < 0.05


def test_signal_quality_flatline():
    assert signal_quality(np.zeros(1000), FS)["flatline"] is True


def test_hrv_known_values():
    m = hrv_metrics([800, 820, 780, 800])
    assert abs(m["mean_rr_ms"] - 800) < 1e-9
    assert abs(m["mean_hr_bpm"] - 75) < 1e-9
    assert m["rmssd_ms"] > 0
