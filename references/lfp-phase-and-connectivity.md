# LFP Spatial Re-referencing, Unbiased Coupling, Spike-Field PPC & Causal Phase Guide

## 1. Explicit LFP Spatial Re-referencing & Spectral Estimation (`lfp.py`)
- `lfp.rereference_mode` supports `none` (default), `car`, `cmr`, `bipolar_adjacent`, and `local_laplacian_1d` (depth-ordered when `Geometry` is present), attaching `volume_conduction_risk` (`high` vs `mitigated`) to coupling outputs.
- Per-channel notch (`apply_per_channel_notch`, float32-safe) runs independently on each contact's clean spans; `fit_aperiodic_1f` excludes `±2 Hz` around active notch frequencies, applies `Δ(log10 f)` density weights, and asymmetrically downweights negative spectral dips.
- Supports both Welch (`psd_method: welch`) and Multitaper DPSS (`psd_method: multitaper`); `integrate_band_power` emits `covered_band_power_fraction` (sum over Nyquist-covered bands) alongside strict `band_power_fraction` (1–100 Hz).
- Epoch-resolved LFP spectra (`lfp_epoch_band_power.parquet`) are computed strictly inside each epoch's unmasked clean spans.

## 2. Unbiased Multi-Span Coupling & Complexity Safeguards
- **Vectorized $O(C)$ STFT + `next_fast_len` Hilbert** combines ALL valid jointly clean spans per pair (duration-weighted, `max_coupling_channels=128`), outputting:
  - Volume-conduction-robust **`wpli_debiased`** (Vinck et al. 2011), **`imaginary_coherence`**, and Hipp-orthogonalized **`orth_amplitude_envelope_correlation`** (Hipp et al. 2012),
  - Sample-size-unbiased **`ppc`** alongside `coherence`, `plv`, and `amplitude_envelope_correlation`.
- **Per-channel LZC & sideband-checked PAC (`window_lzc_pac_states`)**: LZC is computed per channel and averaged (channel-count invariant; flat signal returns `0.0`); PAC enforces `amp_bandwidth >= 2 * phase_hi_hz` (`pac_sideband_valid`), returning `NaN` when violated or when phase bins are empty.

## 3. Persisted 1 kHz Trace, Spike-Field PPC & Arbitrary-Band Causal Onset Phase
- `ephys precheck` persists compressed float32 `lfp_trace_1khz.npz` (SHA-256 locked in `bundle_lock.json`), unlocking **Zero-Fork** downstream analyses:
  - `bundle.compute_event_pre_onset_phases(rid, band_hz=(lo, hi), event_name=...)`: strictly causal linear-phase FIR (`filter_cycles=3.0`) + ridge AR forecast on ANY custom band (`< 0.5°` error at 70 Hz from 30 kHz -> 1 kHz; zero post-onset sample reads!).
  - `bundle.spike_field_ppc(rid)` & `bundle.compute_spike_field_ppc(rid, bands=...)`: unbiased Vinck et al. (2010) Spike-Field PPC with spike-bleed-mitigated hierarchical unit-to-LFP pairing (`same_region_other_channel -> same_channel -> same_region -> recording_fallback`, with `R > 1e-6` anti-phase cancellation guard and artifact-interpolated clean-span filtering).
- Phase convention: `0° = peak`, `180° = trough`, increasing through the falling flank, `[0, 360)`.
