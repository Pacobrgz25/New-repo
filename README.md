# Biosignal QC Toolkit

Small, tested Python toolkit for quality control and feature extraction
from EEG/ECG biosignals: spectral band powers, artifact detection,
signal-quality summary and heart-rate variability (HRV) metrics.

Built as a reusable building block for neurotech/biosignal projects:
pure NumPy/SciPy functions, no I/O, unit-tested on synthetic signals
with known ground truth.

![Demo: artifact detection on synthetic EEG](demo_result.svg)

## What it does

- `eeg_band_powers(x, fs)` — relative delta/theta/alpha/beta/gamma power
  (Welch PSD). On a synthetic 10 Hz signal, alpha power is 0.92.
- `artifact_mask(x, fs)` — flags amplitude/gradient outliers with a
  robust median + MAD threshold.
- `signal_quality(x, fs)` — artifact fraction, flatline and clipping
  checks for quick recording QC.
- `hrv_metrics(rr_ms)` — mean heart rate, SDNN and RMSSD from RR
  intervals.

## Run it

```bash
pip install -r requirements.txt
python demo.py        # synthetic EEG demo, saves demo_result.svg
pip install -r requirements-dev.txt
pytest -q             # 5 unit tests
```

## Limitations

- Thresholds are heuristic (median + 6·MAD), not clinically validated.
- Single-channel only; no ICA or spatial filtering.
- Research/education tool — not a medical device, not for diagnosis.

## Skills

Python · NumPy · SciPy · signal processing · EEG bandpower ·
artifact detection · HRV · unit testing · GitHub Actions CI
