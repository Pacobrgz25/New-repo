"""Demo on a synthetic EEG-like signal: alpha rhythm + artifact spike."""
import numpy as np
import matplotlib.pyplot as plt
from biosignal_qc import artifact_mask, eeg_band_powers, signal_quality

FS = 250
rng = np.random.default_rng(42)
t = np.arange(10 * FS) / FS
eeg = np.sin(2 * np.pi * 10 * t) + 0.3 * rng.standard_normal(len(t))
eeg[1500] += 8.0  # movement artifact

print("Relative band powers:", {k: round(v, 3) for k, v in eeg_band_powers(eeg, FS).items()})
print("Signal quality:", {k: round(v, 4) if isinstance(v, float) else v
                           for k, v in signal_quality(eeg, FS).items()})

mask = artifact_mask(eeg, FS)
plt.figure(figsize=(12, 3.5))
plt.plot(t, eeg, lw=0.7, label="Synthetic EEG (10 Hz alpha + noise)")
plt.plot(t[mask], eeg[mask], "ro", ms=4, label="Detected artifacts")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (a.u.)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("demo_result.svg")
print("Saved demo_result.svg")
