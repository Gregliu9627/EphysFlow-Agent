#!/usr/bin/env python3
"""Mandatory Exit-Contract Validator for AI-Authored & Personalized Downstream Ephys Analyses.

Modularized facade re-exporting all validator primitives from `scripts/validator/` so both
CLI execution (`python scripts/validate_custom_analysis.py ...`) and Python imports
(`from scripts.validate_custom_analysis import validate_custom_analysis_dir, validate_script_zero_fork`)
remain 100% backward-compatible.
"""

from __future__ import annotations

import os

_THREADS = os.environ.get("EPHYSFLOW_NATIVE_THREADS", "8")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

try:
    from .validator import (
        _ALLOWED_SCIPY_SIGNAL_FUNCS,
        _FORBIDDEN_ENTITY_COLS,
        _FORBIDDEN_RAW_FILE_PAT,
        _FORBIDDEN_ZERO_FORK_IMPORTS,
        _GRID_ENTITY_COLS,
        _GRID_WINDOW_COLS,
        _INFERENTIAL_COLS,
        _KNOWN_ARTIFACT_PREFIXES,
        _KNOWN_ARTIFACT_SUFFIXES,
        _PIPELINE_METRIC_COLS,
        _RATE_COLS,
        _build_bundle_region_lookup,
        _circular_mean_phase_rad_safe,
        _discover_tables,
        _extract_declared_band_filter,
        _extract_declared_channel_filter,
        _is_manual_companion_file,
        _is_sub_animal_table,
        _issue,
        _load_opt_table,
        _recompute_expected_inferential_table,
        _resolve_declared_group_order,
        _tables_values_equal,
        _verify_independent_math_invariants,
        _warning,
        main,
        resolve_locked_lfp_region,
        split_lfp_constituents,
        validate_custom_analysis_dir,
        validate_script_zero_fork,
    )
except ImportError:
    from validator import (  # type: ignore[no-redef]
        _ALLOWED_SCIPY_SIGNAL_FUNCS,
        _FORBIDDEN_ENTITY_COLS,
        _FORBIDDEN_RAW_FILE_PAT,
        _FORBIDDEN_ZERO_FORK_IMPORTS,
        _GRID_ENTITY_COLS,
        _GRID_WINDOW_COLS,
        _INFERENTIAL_COLS,
        _KNOWN_ARTIFACT_PREFIXES,
        _KNOWN_ARTIFACT_SUFFIXES,
        _PIPELINE_METRIC_COLS,
        _RATE_COLS,
        _build_bundle_region_lookup,
        _circular_mean_phase_rad_safe,
        _discover_tables,
        _extract_declared_band_filter,
        _extract_declared_channel_filter,
        _is_manual_companion_file,
        _is_sub_animal_table,
        _issue,
        _load_opt_table,
        _recompute_expected_inferential_table,
        _resolve_declared_group_order,
        _tables_values_equal,
        _verify_independent_math_invariants,
        _warning,
        main,
        resolve_locked_lfp_region,
        split_lfp_constituents,
        validate_custom_analysis_dir,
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

if __name__ == "__main__":
    raise SystemExit(main())
