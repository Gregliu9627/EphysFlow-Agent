"""Modular exit-contract validator package for EphysFlow-Agent."""

from .constants import (
    _FORBIDDEN_ENTITY_COLS,
    _GRID_ENTITY_COLS,
    _GRID_WINDOW_COLS,
    _INFERENTIAL_COLS,
    _KNOWN_ARTIFACT_PREFIXES,
    _KNOWN_ARTIFACT_SUFFIXES,
    _PIPELINE_METRIC_COLS,
    _RATE_COLS,
    _circular_mean_phase_rad_safe,
    _discover_tables,
    _extract_declared_band_filter,
    _extract_declared_channel_filter,
    _is_manual_companion_file,
    _is_sub_animal_table,
    _issue,
    _load_opt_table,
    _tables_values_equal,
    _warning,
)
from .directory_audit import main, validate_custom_analysis_dir
from .inference_oracle import (
    _recompute_expected_inferential_table,
    _resolve_declared_group_order,
    _verify_independent_math_invariants,
)
from .regions import _build_bundle_region_lookup, resolve_locked_lfp_region, split_lfp_constituents
from .zero_fork_ast import (
    _ALLOWED_SCIPY_SIGNAL_FUNCS,
    _FORBIDDEN_RAW_FILE_PAT,
    _FORBIDDEN_ZERO_FORK_IMPORTS,
    validate_script_zero_fork,
)

__all__ = [
    "validate_custom_analysis_dir",
    "validate_script_zero_fork",
    "main",
    "resolve_locked_lfp_region",
    "split_lfp_constituents",
    "_build_bundle_region_lookup",
    "_recompute_expected_inferential_table",
    "_resolve_declared_group_order",
    "_verify_independent_math_invariants",
]
