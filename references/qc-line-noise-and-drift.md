# Chunked QC, Closed-Loop Demotion, Line Noise & Drift Audit Guide

## 1. Two-Stage Streaming QC (`qc.py`)
- **Stage 1a (`compute_channel_qc`)**: Samples windows lazily across the recording, median-centering each window and checking BOTH broadband and spike-band (`> spike_low_hz`, default `300 Hz`) robust `MAD` ratios (`[0.05, 12.0]` in `standard` profile for `>= 4` channels) alongside DC-removed AC RMS, finite fraction (`>= 0.999` in ALL profiles), and adjacent stuck-sample fraction (`low_resolution`, relaxed to `lfp_max_stuck_sample_fraction: 0.35` for low-rate quantized LFP). Rejects dead/shorted (`0.1 µV`) and 50/60 Hz open-circuit hum (`2000 µV`) contacts without falsely dropping channels with low-frequency LFP power or transient bursting.
- **Stage 1b (`scan_artifacts_closed_loop`)**: Streams 10-second chunks across 100% of frames:
  - High-passes WBC (`> spike_low_hz`) inside each chunk and uses per-chunk local finite median (supporting DC-coupled Neuropixels 2.0) so slow LFP waves or DC baseline offsets never trigger false WBC masks.
  - Protects isolated high-SNR single-unit spikes (`0.5–1.5 ms`) and quantized LFP theta peaks from false masks via sustained duration (`>= 3.0 ms`), cross-channel synchrony, amplitude/duration-gated ADC rail clipping (`>= max(32, 25 ms)` or `>= 3.5 * MAD` from chunk median), and preserved short `< 3 ms` global `NaN` dropouts across closed-loop demotion.
  - **Contact-unique closed-loop demotion**: Subtracts stream-wide `shared_merged` movement/electrocautery spans BEFORE computing each channel's `full_scan_local_bad_fraction`, so an 8% animal-movement artifact does NOT falsely demote every channel on the probe! Demotion candidates (`> 5%` unique local bad or `> 25%` noise drift) are ranked by descending severity before applying the minimum-1-usable-channel guard.
- **Depth-uniform sampling**: Both `audit_line_noise` and `audit_recording_drift` sample up to 32 channels uniformly across probe depth (`np.linspace`).

## 2. Domain-Scoped Masks (`intervals.py`)
- `GLOBAL` applies everywhere (blank/empty `stream_id` normalizes to `GLOBAL`); `WBC` applies to spike sorting / MUA / SUA; `LFP` applies to LFP spectra; spike-field coupling uses `JOINT` (`GLOBAL + WBC + LFP`).
- `mask_times_to_intervals` uses vectorized `np.searchsorted` on merged intervals ($O((N+M)\log M)$); finite-bound validation rejects `NaN`/`Inf` intervals.

## 3. Line Noise & Drift Interpretation (`drift_audit.py`)
- Uses local trough peak detection (`scipy.signal.find_peaks(-x)`) with stream-wide shared masking and computes **per-channel relative `p90` amplitude change** (preventing multi-channel Simpson's paradox), detecting bidirectional micromotion, high-SNR micromotion (`|amp_change| >= 2 * warn`), **rigid axial silicon-probe translation** (opposite-sign amplitude shifts across `>= 4` channels), and $5\sigma_0$ active-channel survivorship drift.

| `primary_status` | Mechanism | Recommended Action |
|---|---|---|
| `STABLE` | Stable noise MAD, per-channel spike amplitude, and MUA | Proceed directly to `ephys upstream` |
| `AMPLITUDE_DRIFT_OR_MICROMOTION` | Per-channel relative `spike_amp_p90` shifted `>= 14%` (up or down) with concordant fixed-5σ MUA shift | Inspect probe stability via `ephys status --json`; avoid interpreting raw rate shifts as pure pharmacology without Vehicle DiD |
| `THRESHOLD_NOISE_DRIFT` | Background `MAD` drifted `>= 25%` | Rely on curated template-matched SUA rather than fixed-threshold MUA |
| `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION` | Noise & amplitude stable while rates shifted | Separate treatment effect from rundown using Vehicle DiD (`SubjectInferenceEngine.difference_in_differences`) |
