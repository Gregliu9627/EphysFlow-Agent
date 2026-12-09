"""Pytest fixtures and path setup for EphysFlow-Agent tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys

SKILL_ROOT = Path(__file__).resolve().parents[1]
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

EPHYSFLOW_SRC = SKILL_ROOT.parent / "EphysFlow" / "src"
if EPHYSFLOW_SRC.is_dir():
    src_str = str(EPHYSFLOW_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [p for p in prev_pp.split(os.pathsep) if p]
    if src_str not in pp_parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_str, *pp_parts])
