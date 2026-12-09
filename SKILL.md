---
name: ephysflow-agent
description: AI research agent for in-vivo electrophysiology (Plexon .plx/.pl2, SpikeGLX, Open Ephys, NWB, Intan, Blackrock, Neuralynx, EDF, binary/npy; single electrodes, microwires, tetrodes, and 64-384ch silicon probes). Powered by the locked scientific core `ephysflow>=2.0.1` (zero algorithm fork). Use for requests in any language involving in-vivo electrophysiology analysis, spike sorting, electrode topology and explicit CAR/CMR referencing, mains line-noise and drift QC, mandatory human SUA waveform curation, repeated-stimulus adaptation/sensitization kinetics, pharmacological phase sliding-window dynamics, region-aware LFP spectral and 1/f decomposition, unbiased connectivity (debiased wPLI, PPC, orthogonalized AEC), Spike-Field PPC, and strictly causal pre-onset phase analysis.
---

# EphysFlow Agent (`ephysflow-agent`)

This skill pairs **deterministic, bit-identical upstream signal processing** (via the locked core package `ephysflow>=2.0.1`) with **bespoke, study-design-aware downstream modeling** built strictly on invariant-enforcing primitives (`ephysflow.downstream`, including `CustomAnalysisWriter`).

> **Zero-Fork Rule**: Never write ad-hoc raw-signal filtering, homemade spike sorters, or unmasked rate calculations. Upstream always runs through `ephys` (`ephysflow.cli`) to produce a SHA-256-locked `derivatives/bundle_lock.json` (which also locks `lfp_trace_1khz.npz`, `lfp_epoch_band_power`, `spike_field_ppc`, and optional `channel_mua_*`). All personalized downstream scripts must consume `load_canonical_bundle()` and `ephysflow.downstream` primitives, write atomically with `CustomAnalysisWriter`, then pass `scripts/validate_custom_analysis.py --script <script.py>`.

---

## 1. Route the Task & Read Topic References

- **Electrode Hardware Topology, Tetrode/Shank Groups & CAR/CMR Referencing**: Read [references/hardware-and-referencing.md](references/hardware-and-referencing.md).
- **Chunked QC, Closed-Loop Channel Demotion, Line Noise & Drift Audit**: Read [references/qc-line-noise-and-drift.md](references/qc-line-noise-and-drift.md).
- **Writing Custom Downstream Python Scripts (`ephysflow.downstream` & `CustomAnalysisWriter` API)**: Read [references/downstream-primitives-api.md](references/downstream-primitives-api.md).
- **Mandatory Human SUA Curation, Group-Blind `W*` Taxonomy (LOAO-ARI) & MUA Fallback**: Read [references/sua-taxonomy-and-curation.md](references/sua-taxonomy-and-curation.md).
- **LFP Spatial Re-referencing, Unbiased Coupling (`wpli_debiased`/`ppc`/`orth_aec`), Spike-Field PPC & Custom-Band Causal Phase**: Read [references/lfp-phase-and-connectivity.md](references/lfp-phase-and-connectivity.md).
- **Animal-Level Statistics, Small-N Power Diagnostics, 0%-Preserving Composition & Figures**: Read [references/statistics-and-figures.md](references/statistics-and-figures.md).

---

## 2. Four-Gate Conversational Operating Protocol

### Gate 1 — Hardware Topology & Study-Design Alignment (Before Compute)
1. Run `ephys doctor --dir <project>` and `ephys init --raw-dir <raw_dir> --out <project>` (supports `--file-glob` and SpikeGLX `ap/lf` auto-pairing) to inspect durations, sampling rates, channel counts, and estimated cache GiB.
2. **Hardware First (Mandatory)**: Ask the user to explicitly declare `electrode_type` as `single`, `microwire`, `tetrode`, `silicon_probe`, or `other` (NEVER infer from channel count/names), then offer only compatible `sorting_mode` (`per_channel`, `tetrode`, `grouped`) and referencing options (never silently choose `auto`). For `tetrode`, collect every four-contact group inline (`TT1=WB01,WB03,WB05,WB07`).
3. Confirm study-design declarations before populating `experiment_sheet.xlsx` (enter times as numeric seconds or Text `'05:00'`/`'5m'`, never Excel Time-formatted cells):
   - **Experimental Design**: Explicit `independent` or `paired` (never silently default).
   - **Biological Replicate (`animal_id`)**: Authoritative recording → animal mapping (`recording_is_animal=true` only after explicit confirmation; forbidden for paired designs).
   - **Acquisition Reference & LFP Re-referencing**: `wb_input_reference` / `lfp_input_reference` plus optional `lfp_rereference_mode` (`none`, `car`, `cmr`, `bipolar_adjacent`, `local_laplacian_1d`) and `enable_channel_mua`.
   - **Protocol Events & Windows**: Exact `event_name`, PSTH `pre/post`, `baseline`, and `response` windows (seconds), plus `Epochs` (`END` supported) or `Regions`/`Geometry`.

### Gate 2 — Pre-Sorting QC, Line-Noise & Drift Co-Pilot (Minutes, CPU)
Run `ephys precheck <project>`, inspect `derivatives/qc_report.html`, `artifact_scan_summary.json`, `line_noise_summary.json`, and `drift_audit_summary.json`, and report:
1. **Channel Health & Closed-Loop Demotion**: Usable channels before/after demotion (including stationary MAD screening) and shared mask fraction.
2. **Line Noise & LFP Re-referencing**: Dominant mains frequency (50/60 Hz), prominence (dB), and `volume_conduction_risk`.
3. **Longitudinal Drift (`drift_audit`)**: Distinguish `STABLE`, `AMPLITUDE_DRIFT_OR_MICROMOTION`, `THRESHOLD_NOISE_DRIFT`, and `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION`.

### Gate 3 — Whole-Recording Tapered Sorting & Mandatory Human SUA Review
Run `ephys upstream <project>` (verifies `precheck` freshness against `experiment_sheet.xlsx` & `qc`/`lfp` config):
- When sorting finishes and exports **`derivatives/cohort_unit_review.html`** (one unified browser page for all recordings, with `0 µV` scale ticks, P2P badge, and `0–25 ms` ISI histogram) plus per-recording `unit_review.html`, **STOP and ask the user to inspect every candidate card, enter their reviewer name, and export `curation_overrides.csv`**.
- **Hard Prohibition**: Never fabricate a review CSV, never invent a reviewer name, and never bypass manual curation.
- Lock the immutable `CanonicalEphysBundle`:
```bash
ephys resume <project> --review-csv /path/to/curation_overrides.csv
```

### Gate 4 — Personalized Downstream Modeling & Mandatory Exit Audit
Once `derivatives/bundle_lock.json` is frozen:
- **Standard 80% paradigms**: Run `ephys analyze <project> --recipe <evoked-psth | repeated-stim | phase-pharmacology | phenotype-compare | lfp-spectral>` (optional `--use-mua-fallback` when curated SUA is 0; optional `--inference-level animal|sub_animal|both` to retain exploratory neuron/channel-level tests with mandatory pseudoreplication cautions) followed by `ephys report <project>`.
- **Personalized 20% paradigms**: Adapt a playbook in [`playbooks/`](playbooks) or author a project script under `<project>/custom_analysis/` using **only** `ephysflow.downstream` + `CustomAnalysisWriter`:
  - [`playbooks/repeated_stim_adaptation.py`](playbooks/repeated_stim_adaptation.py): Per-trial & per-minute slopes, group-stratified first-vs-last contrasts, and omnibus interaction.
  - [`playbooks/phase_sliding_dynamics.py`](playbooks/phase_sliding_dynamics.py): Exact epoch phase rates + sliding-window kinetics (`t50_onset_s`, `steady_state_delta_hz`, `plateau_iqr_hz`) + optional Vehicle DiD.
  - [`playbooks/region_coupling_phase_evoked.py`](playbooks/region_coupling_phase_evoked.py): Region-aware LFP bands, region 1/f, unbiased coupling (`wpli_debiased`/`ppc`/`orth_aec`), hierarchical causal phase-evoked response (supports custom `--phase-band-lo/--phase-band-hi`), and Spike-Field PPC.
- **Mandatory Exit Check**: Before reporting any output, run:
```bash
python "$SKILL_DIR/scripts/validate_custom_analysis.py" <output_dir> --bundle <project>/derivatives --script <script.py>
```
Every custom directory (and all 5 standard `ephys analyze` recipes) MUST pass all exit contracts (`bundle_lock.json` SHA-256 bound, animal-level primary inference or explicitly cautioned sub-animal exploratory tests with `PSEUDOREPLICATION_CAUTION`, complete `animal × label` grids, exact `valid_duration_s` denominators, `alpha_0p05_achievable` / power gating, zero-fork AST script check, and figures paired with `.csv` source data). When `PSEUDOREPLICATION_CAUTION` warnings are present, ALWAYS relay the non-independence / pseudoreplication caution prominently to the user alongside animal-level summaries.
