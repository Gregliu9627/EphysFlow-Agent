# Publication figures from reviewed units

Use matching EphysFlow and Agent checkouts. Finish human waveform review and lock the bundle before analysis. Run the relevant analyses and their exit checks, then collect figures. Keep primary A and extended A+B results in separate directories and separate galleries. Both selections can contain the same animals and units.

See [advanced analysis presets](advanced-analysis.md) for firing patterns, held-out trial curves, simultaneous population models, regional prediction and relative CSD. They use the same gallery and exit audit.

## Choose a question

| Question | Entry point | Evidence displayed |
| --- | --- | --- |
| When did a unit fire on each trial? | `publication_figures.py --preset examples` | Peak-channel template with 10th–90th percentiles when available, trial rasters, paired / total trial counts, unsmoothed PSTH |
| How does a population respond across conditions? | `publication_figures.py --preset population` or core `evoked-psth` for one event | Shared heatmap order, per-animal curves and equal-weight group means, unit cumulative distributions, animal means |
| Does activity change over presentations? | `repeated_stim_adaptation.py` or core `repeated-stim` | Unit × trial heatmap, animal trajectories, coverage and empirical distribution of slopes |
| Does firing rate change between phases? | `phase_sliding_dynamics.py` or core `phase-pharmacology` | Identity line, paired rate changes, individual animals. Agent adds the sequence of sliding windows |
| Which frequencies contribute? | `region_coupling_phase_evoked.py` or core `lfp-spectral` | Absolute and relative power, with spike–field PPC distributions and animal estimates when available in the Agent |
| Do waveform measurements form distinct groups? | Core `phenotype-compare` | Continuous features and widths, uncertainty in assignment and animal fractions among assigned units |

## Example with two event names

Use actual event names from the locked sheet. This example compares VISUAL and OMITTED. Omit `--compare-event` for one event. The default preset `all` draws both the examples and the population.

```bash
D=PROJECT/derivatives
OUT=PROJECT/custom_analysis
P="$SKILL_DIR/playbooks/publication_figures.py"
python "$P" --derivatives "$D" --output-dir "$OUT/events" \
  --event-name VISUAL --compare-event OMITTED \
  --pre-sec 0.25 --post-sec 0.35 --bin-sec 0.025 \
  --baseline-start-sec -0.2 --baseline-stop-sec 0 \
  --response-start-sec 0 --response-stop-sec 0.2
python "$SKILL_DIR/scripts/validate_custom_analysis.py" "$OUT/events" \
  --bundle "$D" --script "$P" --require-script
python "$SKILL_DIR/scripts/publication_gallery.py" --bundle "$D" \
  --output "$OUT/figures.html" "$OUT/events"
```

Append additional validated analysis directories to the gallery command, in reading order. For example, append `"$OUT/adaptation" "$D/recipes/phenotype-compare"` when both analyses have passed their respective checks. The gallery checks the lock, current manifest inputs and the files it links. Run the separate exit validator for every contributing analysis. The gallery embeds PNG previews for offline reading and supports printing. Keep the neighboring folders for vector and CSV downloads.

## What to check before sharing

- Pick windows that match the protocol. The default example uses 25 ms bins and the first 200 ms after onset minus the previous 200 ms. Overlapping events across names are excluded. Print both event counts. Sparse omissions can make a visually striking difference hard to interpret.
- Choose up to two examples by repeating `--example-unit FULL_LOCKED_KEY`. Otherwise SNR ranks the eligible units, taking distinct animals first with ties resolved by key. Missing SNR ranks last. Selection uses no response score. The full roster in `example_selection.csv` links to raster and waveform samples by `example_id`. Inspect `event_trials.csv` for exposures and rejected trials. A white row can contain zero spikes. Grey marks unavailable time.
- Population rows are sorted by the first condition’s paired rate change within each recording. Sorting uses the plotted trials. Treat this order as descriptive. Both conditions must share the same unit roster. Heatmaps saturate at the rounded-up 99th percentile of absolute values, with a floor of 1 Hz. The source tables keep every value. Use `publication_*_rows.csv` to look up a row by recording and unit key.
- Each animal contributes equally to its group mean after averaging within recording and then across recordings. Unit distributions describe heterogeneity. Use animal-level statistics for biological replicates. Sliding windows are ordered bins and can overlap. The two-phase scatter uses the first two ordered phases. Record the exact window and step in the manuscript.
- Report ambiguous waveform assignments separately. The waveform clusters do not establish cellular identity. PPC is a signed estimator. Preserve negative values and distinguish frequency bands from continuous spectra.
- Each plate is 183 mm wide. `figures/publication_*.pdf` embeds TrueType text. SVG keeps editable labels, with dense heatmap cells rasterized at 600 dpi. PNG previews are 350 dpi. The adjacent analysis-level `publication_*.json` holds the caption and source CSV list. Inspect the final layout at print size, especially long labels and legends. Match the target journal’s submission instructions.

## Design references

- Stimulus-aligned rasters, rate traces and unit response distributions follow the visual conventions in [Siegle et al., Nature, Figs. 1 and 3](https://www.nature.com/articles/s41586-020-03171-x).
- Matched heatmaps use the common ordering principle illustrated in [Allen et al., Science, Figs. 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6711472/#F2).
- The mouse change-detection application is described in [Cell, 2026](https://pubmed.ncbi.nlm.nih.gov/42419303/). For the presentation of example units, paired conditions and animal estimates, see the [open preprint, Figs. 1, 2 and 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC12632887/). Figure numbering refers to that version.

All panels are generated from the current study. These references inform visual presentation. Their statistical results and graphics are not imported.
