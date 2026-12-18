# Chunked QC, Closed-Loop Demotion, Line Noise & Drift Audit Guide

## 1. Two-Stage Streaming QC (`qc.py`)
- **Stage 1a (`compute_channel_qc`)**: Samples windows lazily across the recording, median-centering each window and checking BOTH broadband and spike-band (`> spike_low_hz`, default `300 Hz`) robust `MAD` ratios (in `standard` with at least four channels, the low cutoff is 0.10 times the upper quartile after excluding high-hum contacts, and the high cutoff is 12 times the median) alongside DC-removed AC RMS, finite fraction (`>= 0.999` in ALL profiles), and adjacent stuck-sample fraction (`low_resolution`, relaxed to `lfp_max_stuck_sample_fraction: 0.35` for low-rate quantized LFP). Rejects dead/shorted (`0.1 µV`) and 50/60 Hz open-circuit hum (`2000 µV`) contacts without falsely dropping channels with low-frequency LFP power or transient bursting.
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


### Reading the QC report

Check WB and LFP line-noise results separately. For moderate or high interference, inspect `bundle.lfp_notch_sensitivity(rid)` after locking or the corresponding precheck table before sorting. The off/on comparison holds channel selection and masks fixed. A lower 1–100 Hz denominator alone can increase the relative power of a band away from the mains peak. Record the primary notch policy and the change in absolute power. Treat drift labels as screening evidence. A shift in threshold counts with stable background noise cannot establish a treatment effect.

## Neuropixels integer AP recordings

Inspect the AP table in `qc_report.html` and the effective decisions in `artifacts/channel_qc_effective.parquet`. Use the explicit profile in the [review guide](sua-taxonomy-and-curation.md). The default audit preserves the configured repeat threshold. Guarded selection is opt-in and exploratory.

- The digital step estimate uses the first percentile of nonzero absolute changes in raw counts. The zero ratio divides the frequency of zero changes by the mean frequency near either signed step. Runs are measured within windows. Adjacent chunks are joined during the full scan.
- With at least 5% equal samples, a zero ratio above 1.5 or fewer than 100 one-step observations raises an alert. Continuous holds of at least 0.5 ms also raise an alert. Any such alert blocks an exception.
- Spectral checks compare the upper 20% of the Nyquist band to the probe median and to up to ten physical neighbors within 200 µm on the same shank. A ratio of at least four triggers inspection. A spectral warning alone does not discard an otherwise usable contact.
- Only the stock 10% gate can be relaxed. Both raw and scaled repeats must be in [10%, 15%). Require integer counts, at least 20 kHz, 20,000 sampled transitions, 100 one-step observations, a probe repeat lower quartile in [1%, 15%), at least three eligible physical neighbors and no warning. A full-scan hold revokes the exception. Always verify the final channel roster.
- Keep primary and sensitivity projects separate. Report channel coverage and reference changes by region. Do not infer precision from usable channel counts or independent ground truth from agreement with another sorter.

## Microwire wideband interference

Inspect `microwire_spectrum` in the upstream sorting folder and the corresponding review cards. The shared-peak scan needs 3–64 usable contacts and 12 common clean seconds. The 2–8 kHz search is restricted to the waveform passband and sampling rate. Read the recording-wide peak frequency, prominence (≥15 dB), median squared coherence (≥0.8) and sampled RMS together. A missing peak cannot certify a clean channel. Distinguish high-frequency WB ripples from 50/60 Hz LFP interference.

Compare the matched original and the residual against the offset control. Other contacts predict the shared waveform with gains estimated in the opposite recording half. Unstable halves, offline rereferencing or insufficient data can prevent the preview. Record exact times of any step change and check instrument logs before attributing a cause. Leave the native reference, filtering and waveform decisions unchanged. Any reprocessing belongs in a separate, re-reviewed project.
