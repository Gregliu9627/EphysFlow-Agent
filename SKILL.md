---
name: ephysflow-agent
description: AI research agent for in-vivo electrophysiology (Plexon .plx/.pl2, SpikeGLX ap/lf/nidq/obx, Open Ephys, NWB, Intan, Blackrock, Neuralynx, EDF/BDF, Maxwell HDF5, binary/npy; single electrodes, microwires, tetrodes, and 64-384ch silicon probes). Powered by the locked scientific core `ephysflow>=2.0.4` (zero algorithm fork). Use for requests in any language involving in-vivo electrophysiology analysis, spike sorting, electrode topology and explicit CAR/CMR referencing, mains line-noise and drift QC, mandatory human SUA waveform curation (HTML workbench or Phy import), repeated-stimulus adaptation/sensitization kinetics, pharmacological phase sliding-window dynamics, region-aware LFP spectral and 1/f decomposition, unbiased connectivity (debiased wPLI, PPC, orthogonalized AEC), Spike-Field PPC, and strictly causal pre-onset phase analysis, publication figures, advanced waveform and activity clustering, population dynamics, prediction and relative CSD. Follow references/publication-presets.md and references/advanced-analysis.md for these analyses.
---

# EphysFlow Agent (`ephysflow-agent`)

This skill pairs **deterministic, bit-identical upstream signal processing** (via the locked core package `ephysflow>=2.0.4`) with **bespoke, study-design-aware downstream modeling** built strictly on invariant-enforcing primitives (`ephysflow.downstream`, including `CustomAnalysisWriter`).

> **Zero-Fork Rule**: Never write ad-hoc raw-signal filtering, homemade spike sorters, or unmasked rate calculations. Upstream always runs through `ephys` (`ephysflow.cli`) to produce a SHA-256-locked `derivatives/bundle_lock.json` (which also locks `lfp_trace_1khz.npz`, `lfp_epoch_band_power`, `spike_field_ppc`, and channel MUA `channel_mua_*`, enabled by default via `sorting.enable_channel_mua: true`). All personalized downstream scripts must consume `load_canonical_bundle()` and `ephysflow.downstream` primitives, write atomically with `CustomAnalysisWriter(..., script_path=Path(__file__).resolve())`, then pass `scripts/validate_custom_analysis.py <output_dir> --bundle <project>/derivatives --script <script.py>`.

---

## 1. Route the Task & Read Topic References

- For event rasters, trial trajectories, animal summaries, editable plates and offline galleries, read [publication presets](references/publication-presets.md).
- For waveform and activity groups, demixed PCA, decoding, regional prediction and probe-axis CSD, read [advanced analysis](references/advanced-analysis.md).

- **Electrode Hardware Topology, 6-Sheet Workbook, Config Hierarchy & Referencing**: Read [references/hardware-and-referencing.md](references/hardware-and-referencing.md).
- **Chunked QC, Closed-Loop Channel Demotion, Line Noise & Drift Audit**: Read [references/qc-line-noise-and-drift.md](references/qc-line-noise-and-drift.md).
- **Writing Custom Downstream Python Scripts (`ephysflow.downstream` & `CustomAnalysisWriter` Exact API)**: Read [references/downstream-primitives-api.md](references/downstream-primitives-api.md).
- **Mandatory Human SUA Curation (HTML + Phy Import), Group-Blind `W*` Taxonomy & MUA Fallback**: Read [references/sua-taxonomy-and-curation.md](references/sua-taxonomy-and-curation.md).
- **LFP Spatial Re-referencing (Shank/Irregular Laplacian), Unbiased Coupling, Spike-Field PPC & Causal Phase**: Read [references/lfp-phase-and-connectivity.md](references/lfp-phase-and-connectivity.md).
- **Animal-Level Statistics, Hotelling GEE F-Tests, Small-N Power Diagnostics & Publication Figures**: Read [references/statistics-and-figures.md](references/statistics-and-figures.md).

---

## 2. Four-Gate Conversational Operating Protocol

### Gate 1 — Hardware Topology & Study-Design Alignment (Before Compute)
1. Run `ephys doctor --dir <project>` (checks Python, `statsmodels`, SpikeInterface, sorters, CUDA, disk) and `ephys init --raw-dir <raw_dir> --out <project>` (supports repeatable `--raw-dir`, `--jobs` parallel multi-`.plx` inspection, `--file-glob`, SpikeGLX `ap/lf` auto-pairing, Open Ephys folders, and Neuralynx `.ncs` per-folder collapsing) to inspect durations, sampling rates, channel counts, and estimated cache GiB.
2. **Hardware First (Mandatory)**: Ask the user to explicitly declare `electrode_type` as `single`, `microwire`, `tetrode`, `silicon_probe`, or `other` (NEVER infer from channel count/names), then offer only compatible `sorting_mode` (`per_channel`, `tetrode`, `grouped`) and referencing options (never silently choose `auto`). For `tetrode`, collect every four-contact group inline (`TT1=WB01,WB03,WB05,WB07`). `ephys init` also accepts `--events-csv`, `--epochs-csv`, `--regions-csv`, and `--geometry-csv` (and auto-extracts SpikeGLX `.meta` `~snsGeomMap` into `Geometry` when present).
3. Confirm study-design declarations before populating the 6-sheet `experiment_sheet.xlsx` (`Recordings`, `Hardware`, `Events`, `Epochs`, `Regions`, `Geometry` — ID and time columns are Text-formatted `@`; enter times as numeric seconds or Text `'05:00'`/`'5m'`, never Excel Time-formatted cells):
   - **Experimental Design**: Explicit `independent` or `paired` (paired supports `>= 2` crossover conditions; never silently default).
   - Verify group direction in `Recordings.group_index` and the reported reference and comparison. For PLX, confirm whether events use acquisition seconds (`event_timebase=plx`, default) or already use WB sample zero (`recording`). Epochs default to WB time. Document any manual marker delay separately.
   - **Biological Replicate (`animal_id`)**: Authoritative recording → animal mapping (`recording_is_animal=true` only after explicit confirmation; forbidden for paired designs).
   - **Acquisition Reference & LFP Re-referencing**: `wb_input_reference` / `lfp_input_reference` plus optional `lfp_rereference_mode` (`none`, `car`, `cmr`, `bipolar_adjacent`, `local_laplacian_1d`) and `enable_channel_mua` (default `true`).
   - **Protocol Events & Windows**: Exact `event_name`, PSTH `pre/post`, `baseline`, and `response` windows (seconds), plus `Epochs` (`END` supported) or `Regions`/`Geometry`.

### Gate 2 — Pre-Sorting QC, Line-Noise & Drift Co-Pilot (Minutes, CPU)
Run `ephys precheck <project>` (supports repeatable `--recording-id <rid>`, reuses fresh per-recording caches automatically by default via `--skip-completed`, and accepts `--force` to recompute), inspect `derivatives/qc_report.html`, `ephys status <project> --json`, `artifact_scan_summary.json`, `line_noise_summary.json`, and `drift_audit_summary.json`, and report:
1. **Channel Health & Closed-Loop Demotion**: Usable channels before/after contact-unique demotion (per-window median-centered broadband + spike-band MAD screening) and shared mask fraction.
2. **Line Noise & LFP Re-referencing**: Dominant mains frequency (50/60 Hz), prominence (dB), and `volume_conduction_risk`.
   Review `lfp_notch_sensitivity` when present and report absolute power, relative power and the 1–100 Hz denominator together. Fix the primary preprocessing rule across groups before interpretation.
3. **Longitudinal Drift (`drift_audit`)**: Distinguish `STABLE`, `AMPLITUDE_DRIFT_OR_MICROMOTION` (bidirectional per-channel relative `p90` change), `THRESHOLD_NOISE_DRIFT`, and `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION`.

For explicit Neuropixels profiles, inspect the AP contact table in `qc_report.html`. Keep `quality.neuropixels_adc_mode: audit` by default. Reserve `guarded` for a separate, documented sensitivity run with native integer counts and geometry. Report the number of exceptions kept after scanning, the affected regions and spectral warnings.

### Gate 3 — Whole-Recording Tapered Sorting & Mandatory Human SUA Review
Run `ephys upstream <project>` (supports repeatable `--recording-id <rid>`, reuses fresh per-recording sorting caches by default via `--skip-completed`, and accepts `--force` to re-sort; verifies `precheck` freshness against `experiment_sheet.xlsx` & `qc`/`lfp` config):
- **First check for pending split pairs.** If present, STOP and give the user the absolute path to `derivatives/split_review.html`. Only the reviewer may choose Separate or Merge. After receiving their complete `pair_decisions.csv`, run `ephys apply-pairs <project> --pair-csv <csv> --out <new-project>`. Continue in that new project. Resolve any newly flagged pairs before waveform review. Never transfer old waveform decisions or infer a decision from the grade, reference sorting or downstream responses.
- For an older graded project with intact source files, `ephys split-review <project>` screens the complete automatic roster without replacing a lock. A missing historical screen means unknown coverage. See [split review](references/sua-taxonomy-and-curation.md).
- Once there are no pending pairs and the current project exports **`derivatives/cohort_unit_review.html`** (one unified browser page for all recordings with keyboard navigation `J`/`K`/`E`/`R`, search, SNR/ISI/spike sorting, recording filter, explicit Pending decisions and A/B/C filters, per-recording `localStorage` autosave, `0 µV` ticks, P2P badge, and `0–25 ms` ISI histogram) plus per-recording `unit_review.html`, **STOP and ask the user to inspect every candidate card, enter their reviewer name, and export `curation_overrides.csv`** (or curate in Phy and pass `--phy-dir <dir> --reviewer <name>`).
- For new graded projects, confirm `quality.profile: neuropixels` only for known Neuropixels recordings with declared silicon_probe hardware. All cards start Pending. Inspect local waveforms, correlograms, time stability, PCA, sorter labels and refractory evidence. Never infer isolation from a silent refractory bin.
- For microwire v5 open **Cross-contact matches**, **Shared peak** and **Phase preview**. Report pair denominators, time-shift controls, unavailable evidence and time-varying interference. Preserve human decisions and original signals. See [microwire review](references/sua-taxonomy-and-curation.md).
- On Neuropixels v4, inspect all flagged pairs using **Overlapping spikes** and **View peer**, report insufficient refractory evidence separately from failed bounds and keep threshold previews descriptive. Never choose a cutoff based on a stimulus result. For historical locks, `python -m scripts.neuropixels_audit --derivatives <derivatives>` reports overlap within the reviewed roster. It cannot recover an excluded peer.
- **Hard Prohibition**: Never fabricate a review CSV, never invent a reviewer name, and never bypass manual curation.
- Lock the immutable `CanonicalEphysBundle`:
```bash
ephys resume <project> --review-csv /path/to/curation_overrides.csv
# Or import manual Phy labels (unidirectional exclusion only; never promotes auto-excluded units):
ephys resume <project> --phy-dir /path/to/phy_dir --reviewer "J. Smith"
```
- `resume` defaults to the primary analysis of retained A units. For explicit sensitivity analyses use `resume --unit-scope extended` in a separate project with the same verified review inputs. Re-freezing changes the analysis lock. Never pool C or D into SUA. Report included counts and retained-by-grade counts separately. Legacy ungraded bundles retain their old selection.
- Check lock, drift, line-noise, and SHA-256 review freshness anytime with `ephys status <project> --json`. Once locked, reclaim `prepared_wbc` / `sorter_work_*` caches via `ephys clean <project>` (dry-run) / `ephys clean <project> --apply`. Locked bundles remain verifiable offline even after raw recording files are archived off local disk (`verify_bundle_lock_status(..., allow_archived_raw_sources=True)`).

### Gate 4 — Personalized Downstream Modeling & Mandatory Exit Audit
Once `derivatives/bundle_lock.json` is frozen:
- Report retained counts by automatic tier and flag refractory warnings and Kilosort `mua` labels separately. Mark absent labels as unavailable. Where both tiers are present, compare the primary animal-level result with a strict-only sensitivity analysis when estimable. Neither review nor a tier proves isolation or stimulus responsiveness. Preserve the review and thresholds throughout.
- **Standard 80% paradigms**: Run `ephys analyze <project> --recipe <evoked-psth | repeated-stim | phase-pharmacology | phenotype-compare | lfp-spectral>` (supports `--bin-sec`, `--primary-test`, `--min-n`, `--use-mua-fallback`, and `--inference-level animal|sub_animal|both`) followed by `ephys report <project>`.
- **Personalized 20% paradigms**: Adapt a playbook in [`playbooks/`](playbooks) (the three statistical playbooks support `--primary-test`) or author a project script under `<project>/custom_analysis/` using **only** `ephysflow.downstream` + `CustomAnalysisWriter`:
  - For waveform, activity or response clustering, simultaneous population models, cross-region prediction and relative CSD, use [advanced_analysis.py](playbooks/advanced_analysis.py) with the [advanced analysis guide](references/advanced-analysis.md). Check coverage and assignment diagnostics, use a confirmed probe axis for CSD and keep analyses within each review scope. Treat predictions as exploratory.
  - For event figures, run [`playbooks/publication_figures.py`](playbooks/publication_figures.py) with the locked event name and optional comparison. Use [publication presets](references/publication-presets.md) to select panels, report example selection and retain source tables.
  - [`playbooks/repeated_stim_adaptation.py`](playbooks/repeated_stim_adaptation.py): Per-trial & per-minute slopes, `own_valid_trial_span`/`own_delta_hz_per_trial_span`, group-stratified first-vs-last contrasts, ragged-trial `own_last_minus_first_statistics`, omnibus interaction, and optional `--use-mua-fallback`.
  - [`playbooks/phase_sliding_dynamics.py`](playbooks/phase_sliding_dynamics.py): Exact epoch phase rates + overlap-scaled sliding-window kinetics (`t50_onset_s`, `t50_peak_onset_s`, `steady_state_delta_hz`, `plateau_iqr_hz`, `peak_delta_hz`, `t_peak_s`, per-arm `t50_responder_fraction_by_group`) + optional Vehicle DiD & `--use-mua-fallback`.
  - [`playbooks/region_coupling_phase_evoked.py`](playbooks/region_coupling_phase_evoked.py): Region-aware LFP bands (excluding unmapped wires from regional FDR when mapped regions exist; bipolar constituent region lookup), region 1/f, unbiased coupling (`wpli_debiased`/`ppc`/`orth_aec`), single-channel (`cap=1`) Euclidean-nearest causal phase-evoked response + `phase_evoked_ppc_statistics` + `stimulus_phase_ppc` (supports custom `--phase-band-lo`/`--phase-band-hi`, both required together), and Spike-Field PPC.
- **Mandatory Exit Check**: Resolve `<skill_dir>` as the parent directory of this `SKILL.md` file (do NOT rely on an unexported `$SKILL_DIR` environment variable) and run before reporting any output:
```bash
python <skill_dir>/scripts/validate_custom_analysis.py <output_dir> --bundle <project>/derivatives --script <script.py> --require-script
```
After all contributing analyses pass, use [the gallery script](scripts/publication_gallery.py) for one review scope at a time. Link the HTML, PDF, editable SVG and CSV sources. Check the rendered panels and give the number of animals, eligible units and usable trials.

For causal phase-evoked responses, report the selected `paired_lfp_channel` and require `n_paired_lfp_channels=1`. When multiple candidates lack a resolvable match, report the exclusions in `unpaired_phase_units` and omit those pairs from inference. For repeated stimuli, distinguish the same trial labels across records from each unit’s own first and last valid trials. Report `trial_pair_coverage` and losses from incomplete panels.

Every custom directory (and all 5 standard `ephys analyze` recipes) MUST pass all exit contracts (`bundle_lock.json` SHA-256 bound, animal-level primary inference or explicitly cautioned sub-animal exploratory tests with `PSEUDOREPLICATION_CAUTION` + recomputed p/q checks, complete `animal × label` grids, exact `valid_duration_s` denominators, `alpha_0p05_achievable` / power gating, zero-fork AST script check, and figures paired with `.csv` source data). When `PSEUDOREPLICATION_CAUTION` warnings are present, ALWAYS relay the non-independence / pseudoreplication caution prominently to the user alongside animal-level summaries.
