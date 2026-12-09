# Chunked QC, Closed-Loop Demotion, Line Noise & Drift Audit Guide

## 1. Two-Stage Streaming QC (`qc.py`)
- **Stage 1a (`compute_channel_qc`)**: Samples windows lazily across the recording and computes **DC-removed AC RMS** (`x - median`), robust `MAD`, finite fraction (`>= 0.999` enforced in ALL profiles), and adjacent stuck-sample fraction (`low_resolution`). In `standard` profile (`>= 4` channels), also checks stationary baseline `robust_sd` MAD ratio (`[0.05, 12.0]`) to reject dead/shorted (`0.1 µV`) and broken-hum (`2000 µV`) contacts without prematurely dropping transiently bursty channels.
- **Stage 1b (`scan_artifacts_closed_loop`)**: Streams 10-second chunks across 100% of frames:
  - High-passes WBC (>300 Hz) inside each chunk so slow LFP waves never inflate spike-band MAD or trigger false WBC masks.
  - Protects isolated high-SNR single-unit spikes (0.5–1.5 ms) from triggering contact-local masks by requiring sustained duration (`>= 3.0 ms`), cross-channel synchrony, ADC rail clipping, or non-finite samples.
  - **Closed-loop demotion**: Any contact with `full_scan_local_bad_fraction > 5%` or `full_scan_noise_drift_fraction > 25%` is demoted in `channel_qc_effective.parquet` and removed from shared-artifact voting.
- **Depth-uniform sampling**: Both `audit_line_noise` and `audit_recording_drift` sample up to 32 channels uniformly across probe depth (`np.linspace`) rather than only the first 8 channels.

## 2. Domain-Scoped Masks (`intervals.py`)
- `GLOBAL` applies everywhere (blank/empty `stream_id` normalizes to `GLOBAL`); `WBC` applies to spike sorting / MUA / SUA; `LFP` applies to LFP spectra; spike-field coupling uses `JOINT` (`GLOBAL + WBC + LFP`).
- Finite-bound validation rejects `NaN`/`Inf` intervals; `total_interval_duration` merges overlaps first.

## 3. Line Noise & Drift Interpretation (`drift_audit.py`)
- Uses local trough peak detection (`scipy.signal.find_peaks(-x)`) instead of threshold-crossing samples so true amplitude drops (e.g. `-30%`) are accurately measured; `ref_sd` falls back to the first valid bin rather than `1.0 µV`.

| `primary_status` | Mechanism | Recommended Action |
|---|---|---|
| `STABLE` | Stable noise MAD, spike amplitude, and MUA | Proceed directly to `ephys upstream` |
| `AMPLITUDE_DRIFT_OR_MICROMOTION` | `spike_amp_p90` dropped >=14% with fixed-5σ MUA drop | Inspect probe stability; avoid interpreting raw rate decline as pure pharmacology without Vehicle DiD |
| `THRESHOLD_NOISE_DRIFT` | Background `MAD` drifted >=25% | Rely on curated template-matched SUA rather than fixed-threshold MUA |
| `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION` | Noise & amplitude stable while rates declined | Separate treatment effect from rundown using Vehicle DiD (`SubjectInferenceEngine.difference_in_differences`) |
