"""Core functions: spectral features, artifact detection, HRV.

Pure NumPy/SciPy functions with no I/O, so they can be unit-tested on
synthetic signals and reused in EEG/ECG pipelines.
"""
import numpy as np
from scipy import signal

EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def bandpower(x, fs, fmin, fmax):
    """Power in [fmin, fmax] Hz via Welch's method (trapezoidal integral)."""
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(len(x), int(fs * 4)))
    mask = (freqs >= fmin) & (freqs <= fmax)
    return float(np.trapz(psd[mask], freqs[mask]))


def eeg_band_powers(x, fs, relative=True):
    """Power per EEG band; relative powers sum to 1 across bands."""
    powers = {band: bandpower(x, fs, lo, hi) for band, (lo, hi) in EEG_BANDS.items()}
    if relative:
        total = sum(powers.values()) or 1.0
        powers = {band: p / total for band, p in powers.items()}
    return powers


def artifact_mask(x, fs, amp_threshold=None, grad_threshold=None):
    """Boolean mask of artifact samples (True = artifact).

    Flags samples whose amplitude or sample-to-sample jump exceeds a
    robust threshold (median + 6 * MAD) unless thresholds are given.
    """
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) or 1.0
    if amp_threshold is None:
        amp_threshold = 6 * 1.4826 * mad
    grad = np.abs(np.diff(x, prepend=x[0]))
    if grad_threshold is None:
        grad_threshold = 6 * 1.4826 * (np.median(np.abs(grad - np.median(grad))) or 1.0)
    return (np.abs(x - med) > amp_threshold) | (grad > grad_threshold)


def signal_quality(x, fs):
    """Simple QC summary: artifact fraction, flatline, clipping, SNR proxy."""
    x = np.asarray(x, dtype=float)
    mask = artifact_mask(x, fs)
    return {
        "artifact_fraction": float(mask.mean()),
        "flatline": bool(np.std(x) < 1e-9),
        "clipping_fraction": float(np.mean(np.abs(x) >= 0.999 * np.max(np.abs(x)))),
        "std": float(np.std(x)),
        "peak_to_peak": float(np.ptp(x)),
    }


def hrv_metrics(rr_ms):
    """Time-domain HRV from RR intervals in milliseconds."""
    rr = np.asarray(rr_ms, dtype=float)
    return {
        "mean_hr_bpm": float(60000.0 / rr.mean()),
        "mean_rr_ms": float(rr.mean()),
        "sdnn_ms": float(rr.std(ddof=1)) if len(rr) > 1 else 0.0,
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) > 1 else 0.0,
    }
