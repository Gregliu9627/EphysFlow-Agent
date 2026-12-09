# Hardware Topology, Sorting Modes & Explicit Referencing Guide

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

## 3. Referencing & High-Density (384-Ch) Invariants
- **CAR ≠ CMR**: `car` subtracts leave-one-out channel mean; `cmr` subtracts vectorized linear-time (`np.partition`) leave-one-out channel median in physical $\mu\text{V}$ (384-ch 1 s CMR runs in ~0.23 s). Kilosort4's internal `do_CAR` is ALWAYS disabled.
- **Acquisition status gate**: Offline CAR/CMR fails closed unless `wb_input_reference` explicitly proves `hardware_native` (or `allow_rereference_nonnative_input=true` is recorded).
- **Reference before split**: Reference groups (`reference_groups`) are constructed, mask-unioned, and applied BEFORE splitting into `sorting_groups` or `tetrode_groups`.
- **Cross-region & local-geometry safety**: Multi-region recordings refuse cross-region CAR/CMR unless `allow_cross_region_reference=true`. `local_geometry` uses ONLY the exact `(inner_um, outer_um]` annulus with zero hidden radius expansion (`spike_reference_local_radius_um`, `spike_reference_insufficient_neighbor_policy`, `allow_irregular_tetrode_groups`, `allow_overlapping_reference_groups` are all preserved in `experiment_sheet.xlsx`).
- **Multi-format I/O**: Supports `.plx`/`.pl2`, SpikeGLX `*.ap.bin`/`*.lf.bin` (auto-paired by `ephys init`), Open Ephys (including constant-step decimated LFP streams), `.nwb`, Intan `.rhd`/`.rhs`, Blackrock `.ns1`–`.ns6`, Neuralynx `.ncs`, SpikeGadgets `.rec`, `.edf`/`.bdf`, and `.npy`/`.bin`/`.dat`.
