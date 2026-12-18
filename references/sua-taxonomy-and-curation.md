# Mandatory Human SUA Curation, Group-Blind Taxonomy & MUA Fallback

## 1. Mandatory Manual SUA Review Gate (`review.py`)

**Check for pending split pairs before proceeding to waveform decisions.** See [the pair workflow](#possible-split-units-before-waveform-review).

- Automatic screening (`strict_sua`, `usable_responsive`, `excluded`) is triage only — NEVER confirmed single-unit isolation.
- Isolation metrics (`l_ratio`, `isolation_distance`, `d_prime`) use inverse-subsampling weights ($N_{\text{total}} / n_{\text{sampled}}$) with full clean background window scaling for `isolation_distance` (preventing fast-firing isolated units from collapsing to `NaN`), active-subspace `eigh` covariance inversion (eliminating null-space inflation), ISI violation counts including all within-span intervals below the refractory threshold (effective dead time adjusts the denominator), NaN-safe `dc_offset_uV` centering prior to bandpass filtering, and 60 µm / 2-contact spatial proximity competitor inclusion on `> 8`-channel probes.
- `ephys upstream` (supports repeatable `--recording-id`, automatic fresh-cache reuse via default `--skip-completed`, and `--force`) generates BOTH a single unified **`derivatives/cohort_unit_review.html`** AND per-recording `unit_review.html` + `curation_overrides_template.csv`:
  - **Workbench features**: `content-visibility: auto`, cached DOM card map (`O(U)` updates), debounced `localStorage` autosave with `pagehide`/`beforeunload` flush keyed **per recording `quality_metrics_sha256`**, recording dropdown filter, search box, SNR / ISI / spike-count sort dropdown, explicit per-card Retain / Exclude buttons, and keyboard navigation (`J`/`K`/arrows, `R` retain, `E` exclude).
  - **Waveform & ISI cards**: Mean ± 10–90% waveform envelope (NaN-safe) with **`0 µV` dashed baseline**, **`µV` y-axis scale ticks**, **`P2P µV` badge**, and inline **`0–25 ms` ISI histogram SVG** honoring `curation.isi_threshold_ms`.
- Review isolation distance and L-ratio alongside the waveform. The optional `kilosort_label` comes from the sorting job's KSLabel property. Use the Kilosort mua filter and the independent high-ISI filter (fraction > 2% or normalized ratio > 0.5) to inspect disagreements. Missing labels mean unavailable. Report overlaps, preserve human decisions and compare animal summaries across fixed quality subsets. A cross-sorter match measures agreement only. The `usable_responsive` name implies no event-response test.
- **Phy import bridge (`--phy-dir`)**: `ephys resume <project> --phy-dir <dir> --reviewer <name>` imports manual Phy labels (`cluster_group.tsv` / `cluster_info.tsv` ONLY — refuses automatic `cluster_KSLabel.tsv` and ambiguous multi-group bare `unit_id`s) via `import_phy_curation` under the strict unidirectional exclusion rule (`good -> retain` ONLY for auto-eligible units; `mua`/`noise`/`unsorted`/unlabeled -> `excluded`; never promotes auto-excluded units).
- **Rules & Offline Bundle Verification**: Zero-candidate recordings require explicit `decision=confirm_empty` + reviewer; `ephys status <project> --json` verifies `require_current_review` hashes (reporting `locked` vs `stale` vs `pending`), drift status, and line-noise severity. After `bundle_lock.json` is frozen, `verify_bundle_lock_status(..., allow_archived_raw_sources=True)` permits archiving raw recording files off local disk while still flagging any in-place file modification or `experiment_sheet.xlsx` edit as `pending_relock`.

### Hardware-specific review
- New runs retain the legacy screening floor. The independent `quality_grade` field controls analysis scope. D is excluded before manual review. C covers refractory, KS or target-overlap warnings and stays review-only. B denotes uncertain evidence. A is the primary candidate grade. Review decisions can only remove eligible units. A or B never proves responsiveness.
- New HTML starts Pending with separate draft storage. Inspect the strongest competitor, inspect both percentages of coincident spikes, and inspect amplitude and rate stability before deciding. The two directions need not agree. An incomplete CSV must fail. Starting over with new metrics invalidates earlier decisions.
- **Next pending** or **P** outside text fields clears search and recording filters and focuses a missed card. An incomplete export jumps to the first pending waveform without changing decisions or notes. Use **R** or **E** to decide and advance, then export again when the counter reaches zero.
- The refractory bound tests four windows with a Bonferroni correction under an independent Poisson contamination model. It is a screening aid and can underestimate contamination. Low event counts frequently give insufficient evidence. Avoid using a single global cutoff for all probe types.
- For real sorting, use a hardware profile from the workbook. Set `quality.profile: neuropixels` explicitly when appropriate. A dense probe needs physical geometry and local competition. For a multi-contact `microwire` or `single` sorting group, grade A also requires `strict_sua` and a measured local separation at or above the configured threshold. A missing score in these groups limits a candidate to B or lower. Review the chosen `quality.min_local_separation` before seeing stimulus responses. Do not optimize for yield or a preferred effect. Report a small calibration as exploratory.
- Count reviewed decisions by grade separately from the locked analysis population. Primary includes retained A. Extended includes retained A+B only. A separate extended lock uses `ephys resume <project> --review-csv <csv> --unit-scope extended`. Do not overwrite primary outputs. Compare at animal level. Do not treat a zero-A recording as a zero response.

### Microwire review

For real microwire sorts under v5, inspect **Cross-contact matches** after all jobs complete. Check both unit keys in the same recording, counts on the same clean exposure, and the maximum of eight segment-wise circular time shifts. With at least 50 detections per train, ≥50% one-to-one matches within ±0.1 ms and hits ≥2 times that control maximum cap the matched side at C, and its less-overlapping peer at B. Only segments of at least 200 ms contribute. A match cannot establish cell identity. Never auto-merge, use the residual to accept an excluded unit or copy decisions across changed evidence.

**Shared peak** is a recording-level warning. Follow the [WB diagnostics](qc-line-noise-and-drift.md#microwire-wideband-interference). A shared line alone does not change eligibility. Treat missing evidence as unknown. If onset or loss of interference coincides with trials or phases, flag that confound before interpreting differences.

After review, use the existing directory validator on the locked scope. It checks the v5 policy, retained grades and flags, and repeats the timing screen on retained trains only. Older locks lack this evidence and remain readable. Never reconstruct unreviewed or rejected units from adjacent files in downstream analysis.

### Possible split units before waveform review

Check the upstream message first. When a run reports pending pairs, open `derivatives/split_review.html`. Each pair starts pending. Compare the common contacts, cross-correlogram and time-binned rates. Choose **Separate** or **Merge**, enter your name and export `pair_decisions.csv`. Use **Next pending** to find missed cards. Leave unresolved pairs pending if the evidence is unclear. A unit can enter only one merge per round.

For an older graded project with the original sorting evidence, run the first command to create or refresh the page. A retrospective screen leaves the previous lock unchanged. The second command requires a complete human export, the source workbook, the matching pipeline configuration and access to the original recordings.

```bash
ephys split-review ./my_study
ephys apply-pairs ./my_study --pair-csv /path/to/pair_decisions.csv --out ./my_study_round2
```

The output must be a new project. Re-extraction uses the same masks and exact spike times. Merges pool the two spike trains without shifting or discarding spikes. Each merged unit has a new identifier, two recorded parents and no inherited Kilosort label. Recompute isolation against the updated roster, refractory evidence, overlap screens and grades. Even if every pair stays separate, use the new project for the next review. If new pairs appear, resolve them first. Otherwise inspect **every** waveform in its new `derivatives/cohort_unit_review.html` and export a fresh `curation_overrides.csv` before running `ephys resume`. Pair decisions confer no SUA approval.

The split screen is exploratory. Within one recording and one sorting mask, it compares grade A/B clusters with at least 50 clean spikes each. Both peak contacts must be present in the common spatial evidence. Template and peak-to-peak footprint cosine similarities must each reach 0.85. Alignment up to 0.10 ms only affects template comparison. A coincidence within ±0.5 ms rules out this merge route. The existing overlap screen remains separate.

The expected count for |lag| < 2 ms uses local rates in one-second bins within each clean span. At least eight expected pairs are required. The pooled fraction of ISIs below 2 ms must be at most 1%. Central counts must be at most 20% of the smaller of the local expectation and the width-scaled 4–24 ms flanks. For a flank estimate below eight, a **weak flanks** advisory additionally requires zero short pooled ISIs and zero central pairs. Common inhibition, changing rates and sparse data can mimic a trough. These thresholds are review heuristics. They do not establish identity or calibrated error rates. Low-rate units, excluded clusters, different masks and waveforms with insufficient contact overlap may escape screening.

The lock records the screening policy and counts before analysis-scope filtering. For reviewed pairs it also pins the evidence, decisions, parent identities and pooled spike hashes. A missing historical screen is reported as unavailable. For background on template-based sorting and curation see [Kilosort4](https://www.nature.com/articles/s41592-024-02232-7) and [SpikeInterface](https://spikeinterface.readthedocs.io/en/0.103.2/api.html). The thresholds above are specific to EphysFlow.

### Neuropixels AP quality and SUA review

For a confirmed Neuropixels recording, use `silicon_probe` in the hardware sheet. Keep coordinates in µm and identify shanks where applicable. Set the pipeline configuration before precheck.

```yaml
quality:
  profile: neuropixels
  neuropixels_adc_mode: audit
  min_local_separation: 0.90
```

- **Audit** preserves the 10% repeat gate by default. Open `derivatives/qc_report.html` for continuous holds, excess zero steps and high-frequency power relative to the probe and nearby contacts. Digital quantization can produce frequent consecutive equal values.
- **Guarded** is experimental. Set `neuropixels_adc_mode: guarded` only for a separate comparison with integer AP data and physical geometry. This can rescue contacts between 10% and 15% repeats under the stock threshold. Other rejection criteria still apply. The full scan revokes exceptions with continuous holds of at least 0.5 ms. Changing the contact set can change local reference neighbors, spike sorting and unit identifiers.
- **Neuropixels policy v4** screens all clusters within a recording, including separate sorting jobs. It counts one-to-one matches within ±0.5 ms on common clean spans. Both trains need at least 50 spikes there. At least 50% coverage of a train limits that unit to C or D and its partner to B or lower. The time-shift counts are descriptive controls. A coincidence flag alone cannot establish that two clusters represent one cell.
- In `cohort_unit_review.html`, choose **Overlapping spikes** and **View peer** to inspect peak waveforms on shared scales. **RP insufficient** means the available sample could not support the specified refractory bound even with zero violations. **RP not supported** means the observed violations failed the bound with sufficient opportunity. The 0.90, 0.85 and 0.80 previews change only the local separation cutoff. They leave grades, decisions and CSV exports intact.
- The sorting directory contains `unit_overlaps` and `quality_sensitivity` as CSV and Parquet. The first includes flagged pairs only. The second includes all clusters before human review. Only reviewed A units enter primary analyses. Extended analyses also allow reviewed B units. Regrading requires an independent project, fresh precheck, upstream processing and a new human review. Never transfer labels across sorts using numeric IDs.

## 2. Default-Enabled Channel-Level MUA Fallback (`enable_channel_mua: true`)
- `sorting.enable_channel_mua` defaults to `true` (configurable in `config.yaml` or `Hardware` sheet). Padded-chunk vectorized `extract_channel_mua_products` honors `spike_reference` and extracts clean-span threshold crossings (`channel_mua_spikes.parquet` & `channel_mua_summary.parquet`), SHA-256 locked in `bundle_lock.json`.
- Standard recipes (`evoked-psth`, `repeated-stim`, `phase-pharmacology`) and Playbooks 1 & 2 accept `--use-mua-fallback` to fall back explicitly (never silently!) on recordings with 0 curated SUA units, labeling rows `entity_type = channel_mua`.

## 3. Anonymous Core Taxonomy (`taxonomy.py`) & Quality Sentinel Exclusion
- Core clustering is strictly **group-blind** and **row-order-invariant** (sorted by `unit_key`), using **per-fold `StandardScaler()`** inside 80% subsample and Leave-One-Animal-Out loops (zero data leakage).
- `K > 1` (`W1`, `W2`, ...) requires BIC improvement over `K = 1` (`single_waveform_continuum`) and never picks a strictly worse-BIC higher $K$, requires post-posterior `min_confident_cluster_size >= min_cluster_size`, silhouette, 80% subsample ARI, Ward agreement, multi-animal occupancy (`>= 2` animals), AND **worst-case `min(loao_aris) >= 0.70`** (for `>= 3` animals) so a single outlier/batch animal can never manufacture fake cell types.
- `SubjectInferenceEngine.aggregate_composition` strictly excludes quality sentinels (`waveform_invalid`, `waveform_ambiguous`) from biological denominators & BH-FDR tests (even if 100% of units are quality sentinels!).
- Exploratory `putative_rs_fs_exploratory` width proxies (`<= 0.40 ms` vs `>= 0.45 ms`) remain clearly separated secondary outputs.
