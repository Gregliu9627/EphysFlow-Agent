# Hardware Topology, 6-Sheet Workbook, Config Hierarchy & Explicit Referencing Guide

## 1. Mandatory Hardware-First Gate (`electrode_type`)
Never infer electrode topology from channel counts or names. Always ask the user first:

> Before configuring spike sorting or re-referencing, please confirm the electrode topology for this dataset: `single` (independent single electrode), `microwire` (microwire array / bundle of independent wires), `tetrode` (4-contact tetrode groups), `silicon_probe` (multi-contact silicon probe with physical spatial geometry), or `other`.

## 2. Compatible Branches (Never Silently Pick `auto`)

| `electrode_type` | Allowed `sorting_mode` | Default Referencing | Geometry Requirement |
|---|---|---|---|
| `single` | `per_channel` | `none` (`as_recorded` only; 1 contact has no CAR/CMR population) | None |
| `microwire` | `per_channel` (primary), `grouped` (only with real geometry) | `none`, or pre-split `hardware_group` CAR/CMR via explicit `reference_groups` | `grouped` requires real `Geometry` sheet |
| `tetrode` | `tetrode` (primary), `per_channel` (declared sensitivity) | `none` (primary; 4 contacts is a small population); TT-local CAR/CMR is explicit sensitivity | MS5 optional (canonical 20 µm non-physical layout); **Kilosort4 requires real `Geometry`** |
| `silicon_probe` | `grouped` | `none`, `sorting_group`/`region` CAR/CMR, or `local_geometry` `(inner, outer]` annulus | Mandatory real `Geometry` sheet |
| `other` | `per_channel`, `tetrode`, `grouped` | Explicit topology + scope | Follows chosen mode/scope |

For tetrodes, preserve the actual wire order in each `tetrode_groups` entry. The contact coverage panel uses this order because identical local coordinates can occur on separate tetrodes. For wideband-derived LFP, spike–field PPC prefers another contact on the same tetrode within the selected pairing tier. When that tier has no local contact, stream order resolves the choice. Check the paired channel in the exported PPC table. Independent LFP streams keep their own channel mapping.

## 3. Six-Sheet `experiment_sheet.xlsx` Schema & `config.yaml` Hierarchy
- `ephys init` scaffolds `experiment_sheet.xlsx` (formatting ID and time columns as Text `@`, accepting optional `--events-csv`/`--epochs-csv`/`--regions-csv`/`--geometry-csv`, and auto-extracting SpikeGLX `.meta` `~snsGeomMap` into `Geometry` when present):
1. **`Recordings`**: `recording_id`, `file_path`, `file_format`, `sampling_rate_hz`, `duration_s`, `n_channels`, `group`, `animal_id`, `wb_input_reference`, `lfp_input_reference`, `wbc_stream_id`, `lfp_stream_id`, optional `lfp_file_path`/`lfp_sampling_rate_hz`/`gain_to_uV`/`dtype`.
2. **`Hardware`**: `experimental_design` (`independent` | `paired`; paired supports `>= 2` crossover conditions), `recording_is_animal`, `electrode_type`, `sorting_mode`, `sorter_name`, `spike_reference`, `spike_reference_scope`, `tetrode_groups`, `sorting_groups`, `reference_groups`, `sorting_reference_map`, `spike_reference_local_radius_um`, `lfp_rereference_mode`, `enable_channel_mua` (default `true`), `allow_rereference_nonnative_input`, `allow_cross_region_reference`.
3. **`Events`** (optional): `recording_id`, `event_id`, `event_name`, `event_time_s` (accepts numeric seconds, `'5m'`, or Text `'05:00'`).
4. **`Epochs`** (optional): `recording_id`, `epoch_id`, `phase`, `start_time`, `stop_time` (supports `'END'`).
5. **`Regions`** (optional): `recording_id` (blank for global default), `stream_id` (`WBC` | `LFP` | blank), `channel_id`, `region` (validated for duplicates and unknown `recording_id`s).
6. **`Geometry`** (optional): `channel_id`, `x_um`, `y_um` (optional `shank_id`; validated for finite coordinates and duplicate channels).

**Configuration precedence**: bundled `default.yaml` → `<project>/project.yaml`'s `config_path` → CLI `--config <override.yaml>` → explicit `Hardware` sheet keys (`lfp_rereference_mode`, `enable_channel_mua`) → explicit CLI flags (`--bin-sec`, `--primary-test`, `--min-n`, `--recording-id`, `--phy-dir`).

## 4. Referencing & High-Density (384-Ch) Invariants
- **CAR ≠ CMR**: `car` subtracts leave-one-out channel mean; `cmr` subtracts `NaN`-safe vectorized linear-time (`np.partition`) leave-one-out channel median in physical $\mu\text{V}$ (scaled to physical µV prior to `spre.center` when offsets/gains exist). Kilosort4's internal `do_CAR` is ALWAYS disabled.
- **Acquisition status gate**: Offline CAR/CMR fails closed unless `wb_input_reference` explicitly proves `hardware_native` (or `allow_rereference_nonnative_input=true` is recorded).
- **Reference before split**: Reference groups (`reference_groups`) are constructed, mask-unioned, and applied BEFORE splitting into `sorting_groups` or `tetrode_groups`.
- **Cross-region & local-geometry safety**: Multi-region recordings refuse cross-region CAR/CMR unless `allow_cross_region_reference=true` (unmapped contacts cannot pull mapped brain regions either). `local_geometry` uses ONLY the exact `(inner_um, outer_um]` annulus filtered by `region_by_channel` (when `allow_cross_region_reference=false`) with NaN-safe 3D reductions and zero hidden radius expansion.
- **Multi-format I/O**: Supports `.plx`/`.pl2`, SpikeGLX `*.ap.bin`/`*.lf.bin`/`*.nidq.bin`/`*.obx.bin` (auto-pairing `ap+lf` in `ephys init`, explicit multi-probe token matching failing closed on ambiguous folders), Open Ephys folders (per-stream frame/rate matching + linear `<= 100 ppm` sync clock calibration), `.nwb`, Intan `.rhd`/`.rhs` (files or folders), Blackrock `.ns1`–`.ns6`, Neuralynx `.ncs` (single file or folder collapsed into one recording row), SpikeGadgets `.rec`, `.edf`/`.bdf`, Maxwell `.h5`/`.hdf5`, and `.npy`/`.bin`/`.dat`/`.raw`.
