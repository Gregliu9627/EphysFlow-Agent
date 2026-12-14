# EphysFlow-Agent

**Version 2.0.3** · MIT License · Companion AI Research Skill for [`EphysFlow`](https://github.com/Gregliu9627/EphysFlow)

**EphysFlow-Agent** is a general-purpose **AI Research Agent Skill** for reproducible in-vivo extracellular electrophysiology across all major acquisition formats (Plexon `.plx`/`.pl2`, SpikeGLX `*.ap.bin`/`*.lf.bin`, Open Ephys, NWB `.nwb`, Intan `.rhd`/`.rhs`, Blackrock `.ns1`–`.ns6`, Neuralynx `.ncs`, SpikeGadgets `.rec`, EDF/BDF, and raw `.npy`/`.bin`/`.dat`) and probe geometries (single electrodes, microwire arrays, tetrodes, and high-density 64–384 channel silicon probes).

Point your AI coding assistant (**Claude Code**, **Codex CLI**, **Cursor**, or **Antigravity**) at a raw recordings directory and describe your experimental design. Powered by the locked scientific core [`EphysFlow`](https://github.com/Gregliu9627/EphysFlow) (`ephysflow>=2.0.2`), the agent guides explicit hardware topology confirmation, streaming QC and mains/drift diagnostics, continuous-timeline tapered spike sorting, **mandatory human SUA waveform curation** (`cohort_unit_review.html`), SHA-256 bundle freezing (`bundle_lock.json`), and bespoke downstream modeling audited by an independent statistical exit validator.

---

## Non-Bypassable Scientific Guardrails

- **Zero Algorithm Fork (Runtime + Static AST Audit)**: All filtering, closed-loop bad-channel demotion, domain-specific masking, explicit CAR/CMR referencing, spike sorting, and waveform review run deterministically inside the locked `ephysflow` core. Custom downstream scripts must consume `load_canonical_bundle()` and `ephysflow.downstream` primitives (including on-demand `bundle.compute_event_pre_onset_phases(band_hz=...)` and `bundle.compute_spike_field_ppc(bands=...)` over locked `lfp_trace_1khz.npz`), never re-reading raw recordings. The exit validator supports `--script <custom.py>` AST auditing to catch forbidden raw-signal imports or loads.
- **Hardware-First Topology & Referencing**: Never guesses `electrode_type`, tetrode/shank grouping, or spatial referencing from channel counts or names; never silently falls back to `auto`.
- **Mandatory Human SUA Curation Stop-Gate**: Both agent protocol rules and core SHA-256 provenance locks stop execution at `cohort_unit_review.html` / `unit_review.html` until a human researcher inspects waveforms (`0 µV` baseline, µV scale, `0–25 ms` ISI histogram) and exports a hash-bound `curation_overrides.csv`.
- **Independent Exit Validation & Pseudoreplication Caution**: Every built-in `ephys analyze` recipe, reference playbook, and AI-authored bespoke script (written atomically with `CustomAnalysisWriter`) must pass [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) before results are reported. Animal-level (`animal_id`) inference is the primary standard, while opt-in sub-animal exploratory analyses (unit/channel/recording) are retained with explicit `PSEUDOREPLICATION_CAUTION` metadata and warnings.

---

## Quick Installation

```bash
# 1. Install the locked scientific core EphysFlow and dependencies from PyPI
pip install -r requirements.txt
# Or install latest EphysFlow core from GitHub main:
# pip install "git+https://github.com/Gregliu9627/EphysFlow.git"
# Or for local dual-repository development from source:
# pip install -e ../EphysFlow
ephys doctor

# 2. Install or symlink EphysFlow-Agent into your AI client's Skills directory
git clone https://github.com/Gregliu9627/EphysFlow-Agent.git
ln -s /path/to/EphysFlow-Agent ~/.agents/skills/ephysflow-agent
# Claude Code : ln -s /path/to/EphysFlow-Agent ~/.claude/skills/ephysflow-agent
# Codex CLI   : ln -s /path/to/EphysFlow-Agent ~/.codex/skills/ephysflow-agent
# Cursor      : ln -s /path/to/EphysFlow-Agent ~/.cursor/skills/ephysflow-agent
```

---

## Running Built-In Advanced Playbooks & Exit Validator from CLI

```bash
export SKILL_DIR=/path/to/EphysFlow-Agent

# 1) Repeated-stimulus sensitization / adaptation kinetics
#    (per-trial & per-minute slopes + stratified first-vs-last paired contrasts + omnibus)
python "$SKILL_DIR/playbooks/repeated_stim_adaptation.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/adaptation \
  --event-name stim --pre-sec 5 --post-sec 5 \
  --baseline-start-sec -5 --baseline-stop-sec 0 \
  --response-start-sec 0 --response-stop-sec 5

# 2) Multi-scale phase / pharmacology sliding-window dynamics
#    (exact non-overlapping epoch summaries + t50 / steady_state_delta / plateau_iqr + optional Vehicle DiD)
python "$SKILL_DIR/playbooks/phase_sliding_dynamics.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/phase_dynamics \
  --window-s 30 --step-s 30

# 3) Region-aware LFP spectral/1/f + unbiased coupling (debiased wPLI / PPC / orth-AEC)
#    + custom-band strictly causal pre-onset phase-evoked analysis + Spike-Field PPC
python "$SKILL_DIR/playbooks/region_coupling_phase_evoked.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/region_lfp \
  --phase-band-lo 6 --phase-band-hi 10

# 4) Mandatory exit statistical, provenance & Zero-Fork AST validation (run before reporting any custom analysis)
python "$SKILL_DIR/scripts/validate_custom_analysis.py" \
  PROJECT/custom_analysis/adaptation \
  --bundle PROJECT/derivatives \
  --script PROJECT/custom_analysis/my_script.py
```

---

## Repository Structure

- [`SKILL.md`](SKILL.md) — Concise orchestration protocol (Zero-Fork rules + 4 non-bypassable scientific gates)
- [`agents/openai.yaml`](agents/openai.yaml) — Agent platform discovery metadata
- [`references/`](references) — 6 modular domain reference guides (hardware & referencing, QC/mains/drift, downstream primitives & `CustomAnalysisWriter` API, SUA curation & LOAO-ARI taxonomy, LFP spatial re-referencing / unbiased connectivity / causal phase / Spike-Field PPC, animal-level statistics & figures)
- [`playbooks/`](playbooks) — 3 regression-tested advanced downstream modeling templates
- [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) — Independent statistical recomputation, SHA-256 provenance, and Zero-Fork AST exit validator
- [`tests/`](tests) — End-to-end playbook tests, 5-recipe validator interoperability tests, and adversarial regression suites
