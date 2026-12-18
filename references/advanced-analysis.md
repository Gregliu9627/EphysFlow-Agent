# Advanced analyses after human review

Use a matching EphysFlow and EphysFlow-Agent checkout. Finish every review decision and freeze the bundle first. These optional presets preserve the lock, thresholds and unit scope. They use curated SUA, with no MUA fallback. Keep primary A, extended A+B and legacy locks in separate output directories. A and A+B from the same recordings overlap. Report automatic tiers, refractory warnings, available sorter labels, biological replicate counts and trial exclusions alongside the figures.

## Choose the analysis by question

| Tier | Question | Minimum evidence and outputs |
| --- | --- | --- |
| p0 | Do units have distinct waveforms, firing patterns or response shapes? | Profiles from any channel count. Compare waveform templates, interval distributions, stability between halves, odd and even responses, and joint unit profiles. |
| p1 | How does simultaneous activity change, covary and predict a label? | Time-aligned events. PCA, single-factor demixing, corrected correlograms, residual ensembles, blocked prediction, time generalization and Poisson encoding have separate eligibility checks. |
| p2 | Are regional activities related? How does the field vary along the probe? | Simultaneous mapped regions for prediction. Geometry enables contact plots. A physically verified axis and native LFP enable relative CSD. |

Choose `--tier all` (default) to run every supported module. A 16-contact array can support p0 and p1. Count eligible units and repeated trials separately from contacts. One animal with many units still contributes one biological replicate. These outputs describe a sample. Use the standard animal-level recipes for prespecified contrasts.

## Run and verify

From the Agent directory, set D to a reviewed derivatives directory. Use fresh output paths for different comparisons. Keep the destination outside the metadata, recordings and recipes subtrees of derivatives. These windows are examples whose appropriateness depends on the experiment.

```bash
D=/path/to/project/derivatives
P="$PWD/playbooks/advanced_analysis.py"
OUT=/path/to/project/custom_analysis/advanced
python "$P" --derivatives "$D" --output-dir "$OUT" --tier all \
  --event-name VISUAL --compare-event OMITTED --csd-axis y_um
python scripts/validate_custom_analysis.py "$OUT" --bundle "$D" --script "$P" --require-script
python scripts/publication_gallery.py --bundle "$D" --output "$OUT.html" "$OUT"
```

For a low-channel BRUSH protocol with 2 s responses, substitute the analysis command below. Use the same two checks above. Without an event name, only event-independent modules are available.

```bash
python "$P" --derivatives "$D" --output-dir "$OUT" \
  --event-name BRUSH --baseline-start-sec -20 --baseline-stop-sec -1 --post-sec 2 --bin-sec .25
```

The core CLI uses `ephys advanced PROJECT` and the same analysis flags. It records a built-in command in the manifest. Validate a built-in run with `python scripts/validate_custom_analysis.py "$OUT" --bundle "$D" --require-script`. For the Agent playbook always supply its script as shown above.

## Read the outputs

Start with `session_coverage.csv`, `analysis_status.csv` and `cluster_selection.csv`. A missing panel can mean a module was disabled or evidence was insufficient. Check each reason. Rows with zero reviewed units stay in coverage. Join tables by `session_index` to the recording, by `profile_id` to `profile_roster`, and by session and `stimulus_id` to `trial_coverage`. The stimulus ID is the locked event ID. Every table is also available as Parquet. Figure JSON files contain captions and source filenames. Editable SVG, PDF and PNG files live under `figures/`.

Default windows are [−0.2, 0) s for baseline and [0, 0.2) s for response, split into 25 ms bins. Set 4–128 equal post-onset bins. The overlap audit includes other event names. Each baseline and response must be observed in full for each included unit. Population analyses use their within-recording intersection. CSD has separate LFP masks and denominators. Keep event names and windows fixed across review scopes.

### P0 · Unit profiles

* The waveform fit uses upsampled trough-to-peak duration, negative half-width and peak-to-trough ratio. W labels are anonymous, ordered by duration. Trough-aligned template PCA is descriptive. Label numbers have meaning only within their region and fit. Morphology alone cannot establish cell identity. See [CellExplorer](https://pmc.ncbi.nlm.nih.gov/articles/PMC8602784/) for background on extracellular features.
* Inspect CV2, local variation, intervals, 1 s Fano factor, pauses, conditional autocorrelograms and the descriptive 2–40 Hz spectral peak. Mask gaps break intervals. Activity uses the active acquisition interval. Each segment requires at least 75% valid exposure. A failed full-interval gate also suppresses Fano, pause, interval histograms, spectral peaks and autocorrelograms. The activity fit uses log(1 + rate), CV2 and fraction of ISIs ≤15 ms in each recording half. The default minimum is 50 spikes per half. Optional `--activity-phase` restricts activity to one contiguous named epoch per recording.
* Responses use the reference event only. Each trial is baseline subtracted, then averaged by original odd and even presentation number. Four consecutive signed window means are normalized to unit length. Require four usable trials per split by default and a nonzero shape in each. An even-trial curve participates in reproducibility screening and cannot serve as an independent significance test. Peaks and half-peak latencies are descriptive.
* Region-specific GMM fits exclude treatment labels and animal IDs from the feature matrix. Compare K = 1–4 using BIC, minimum size, posterior confidence, silhouette, subsampling and Ward agreement. Animal occupancy and leave-one-animal-out agreement are checked where supported. Activity and response splits require at least 20 eligible units from two animals, the same K in both halves, at least 80% jointly confident, at least five per compared cluster and adjusted Rand index ≥0.70. The thresholds are preset heuristics. K = 1 means no supported split. Preserve continuous measurements and ambiguous rows.
* `joint_profiles` cross-tabulates independent assignments. `animal_group_profiles` includes unassigned units in the fractions, first averaging within recording, then weighting recordings equally within each animal and group. `--umap` uses the optional `ephysflow[embedding]` dependency and at least 20 complete joint profiles per region. PCA or UMAP coordinates never define assignments. Without a reference event the projection omits the response feature. The manifest lists the feature set. The joint table calls the even-trial outcome `even_change_hz` because the stability screen also uses those trials.

### P1 · Within-recording estimates

* PCA uses time-bin means with equal condition weights. Distances use RMS rate differences. Single-factor demixing fits the time component and the condition component including its interaction with time. Each nonzero component retains one axis. Centered condition means have rank at most C × T − 1. Regularization adds within-condition trial-mean noise covariance and a ridge of 1% of the mean Gram trace per possible dimension. At least three shared trials per condition are required. These projections describe the fitted sample. See [Kobak et al.](https://elifesciences.org/articles/10989) for the general dPCA method. Do not align axes across recordings by their component number.
* Corrected CCGs subtract different-trial count products within each condition in 5 ms bins, up to ±25 ms. Positive lag means the second unit follows the first. Full pair export is limited to 256 units and 30 million fine-bin cells. Flag same-contact pairs. Residual correlations subtract condition means. Ensemble screening compares residual eigenvalues with the 95th percentile of 99 independently shuffled within-condition maxima. Component loadings and expression are exploratory.
* Decoding uses ridge models, fold-local scaling and three contiguous held-out blocks with adjacent trials purged. Require 18 usable trials, and for classification at least five observations per class and three in every training fold. Report pooled out-of-fold balanced accuracy or R², counts by class, confusion matrix where applicable, and shifted-label controls. Use up to 199 admissible circular shifts, excluding 0 and ±1. The descriptive `shift_p` is (1 + count at or above observed) / (1 + admissible draws). Restricted shifts with nonstationary trials do not imply a valid population significance test. Inspect `prediction_shifts.csv` and the 95th percentile. With at least ten shifts, `shift_q95` uses the observed score at zero-based position ceil(0.95 × (n − 1)) in sorted order. Unit-count curves summarize up to 32 seeded random subsets per size with 10–90% bands, enumerating small singleton sets. Temporal generalization uses at most 16 equal windows, rebinned from spike times. Poisson encoding compares held-out count deviance against a training-mean model. Report results per recording. These models do not test generalization to new animals.
* The default target is the event name. To use behavior, supply `--targets labels.csv` with exactly `recording_id,event_id,target` and a unique row for each labeled event. Add `--continuous` for numeric regression. Missing labels exclude trials from prediction only. Unknown and duplicate identifiers fail. The file is bound by SHA-256. Avoid labels derived from the same response or information from future trials. Inspect class imbalance, drift and temporal confounds before interpretation.

### P2 · Regions and depth

Region pairs require simultaneous recording. Lag correlations use condition residuals. Reduced-rank predictions use two or more units per region, at least 18 trials, training-only condition means and held-out prediction shifts within condition. Average the errors across every nonzero cyclic shift in each test condition. Singleton classes are excluded from both `shift_r2` and `matched_r2`. Inspect `n_shiftable` and compare these matched scores. Full held-out scores use all eligible trials. Predictive direction alone provides no evidence of directed synapses or causation.

Enable `--csd-axis x_um` or `y_um` only after checking the physical axis. Use native, non-differenced LFP. The source stream must declare `hardware_native` in `lfp_input_reference` for independent LFP or `wb_input_reference` for wideband-derived LFP. Unknown references, online CAR or CMR, bipolar inputs and offline rereferencing disable CSD. Each triplet must be equally spaced along one column, shank and mapped region, with three or more clean events. `laminar_csd` includes the raw negative second spatial derivative, trial baseline and change in µV/mm². The plate shows the change in mV/mm² in the first eligible column. Positive curvature estimates under the negative-second-derivative convention indicate relative sources and negative values indicate relative sinks. Inspect all columns in the table. This proxy omits conductivity scaling and anatomical registration. Do not assign cortical layers from probe coordinates alone. See [an example of laminar CSD analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC4686797/).

For Neuropixels, `pair_ccg` and `pair_synchrony` retain every exported pair with an `overlap_alert` field. The synchrony plate omits flagged pairs from pair summaries. Population and ensemble fits use the entire locked roster. Report each affected recording and check legacy locks with `python -m scripts.neuropixels_audit --derivatives <derivatives>`. Rerun the advanced analysis in a dedicated directory for older tables lacking overlap flags.
