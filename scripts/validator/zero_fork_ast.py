"""Hardened Static AST Zero-Fork Auditor for custom downstream ephys scripts."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re

from .constants import _issue

_FORBIDDEN_ZERO_FORK_IMPORTS: frozenset[str] = frozenset(
    {
        "spikeinterface",
        "neo",
        "h5py",
        "probeinterface",
        "pynwb",
        "pyedflib",
        "mne",
        "mountainsort5",
        "kilosort",
        "ephysflow.io",
        "ephysflow.sorting",
        "ephysflow.qc",
        "ephysflow.lfp",
        "ephysflow.reference",
        "ephysflow.drift_audit",
        "scipy.signal",
    }
)
_ALLOWED_SCIPY_SIGNAL_FUNCS: frozenset[str] = frozenset(
    {
        "find_peaks",
        "peak_prominences",
        "peak_widths",
        "correlate",
        "correlation_lags",
        "savgol_filter",
        "windows",
    }
)
_ALLOWED_EPHYSFLOW_LFP_FUNCS: frozenset[str] = frozenset(
    {
        "pairwise_phase_consistency",
        "resolve_aperiodic_fit_labels",
        "wrap_deg",
    }
)
_FORBIDDEN_RAW_FILE_PAT = re.compile(
    r"(?:^|[/\\])[^/\\]+\.(?:npy|bin|dat|raw|plx|pl2|nwb|rhd|rhs|edf|bdf|rec|ncs|ns[1-6])$"
    r"|\.(?:npy|bin|dat|raw|plx|pl2|nwb|rhd|rhs|edf|bdf|rec|ncs|ns[1-6])\b"
    r"|sorted_spikes_raw\.parquet",
    re.IGNORECASE,
)
_RAW_PATH_COLUMNS: frozenset[str] = frozenset({"file_path", "wbc_file_path", "lfp_file_path"})


def _is_forbidden_module_name(mod_name: str) -> bool:
    name = str(mod_name or "").strip()
    if name == "scipy.signal.windows" or name.startswith("scipy.signal.windows."):
        return False
    for bad in _FORBIDDEN_ZERO_FORK_IMPORTS:
        if name == bad or name.startswith(bad + "."):
            return True
    return False


def _expr_has_forbidden_raw_path(expr: ast.AST, raw_path_vars: set[str]) -> str | None:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if _FORBIDDEN_RAW_FILE_PAT.search(sub.value.strip()):
                return repr(sub.value)
        elif isinstance(sub, ast.JoinedStr):
            lit_parts = "".join(
                str(v.value) for v in sub.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if _FORBIDDEN_RAW_FILE_PAT.search(lit_parts):
                return repr(lit_parts)
        elif isinstance(sub, ast.Name) and str(sub.id) in raw_path_vars:
            return f"variable {sub.id!r}"
    return None


def _expr_contains_safe_npz_hint(expr: ast.AST, raw_path_vars: set[str] | None = None) -> bool:
    rv = raw_path_vars or set()
    if _expr_has_forbidden_raw_path(expr, rv) is not None:
        return False
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "lfp_trace_1khz" in sub.value:
            return True
        if isinstance(sub, ast.Attribute) and str(sub.attr or "") in {"lfp_trace_path", "lfp_traces"}:
            return True
    return False


def _resolve_local_sibling_modules(script_dir: Path, mod_name: str, level: int = 0) -> list[Path]:
    """Resolve local helper `.py` / `__init__.py` files relative to `script_dir`, including parent/package `__init__.py`."""
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)

    base_dir = script_dir
    if level >= 1:
        cur = script_dir
        _add(cur / "__init__.py")
        for _ in range(level - 1):
            cur = cur.parent
            _add(cur / "__init__.py")
        base_dir = cur
    clean = str(mod_name or "").strip()
    if not clean:
        return out
    parts = [p for p in clean.split(".") if p]
    if not parts:
        return out

    search_roots: list[Path] = [base_dir]
    if level == 0:
        anc = script_dir
        while True:
            if anc.name == parts[0] and anc.parent not in search_roots:
                search_roots.append(anc.parent)
            if anc != script_dir and not (anc / "__init__.py").is_file():
                break
            if anc.parent == anc:
                break
            anc = anc.parent

    for r_dir in search_roots:
        for k in range(1, len(parts)):
            _add(r_dir.joinpath(*parts[:k], "__init__.py"))
        cand_py = r_dir.joinpath(*parts).with_suffix(".py")
        if cand_py.is_file():
            _add(cand_py)
        else:
            _add(r_dir.joinpath(*parts, "__init__.py"))
    return out


def _resolve_local_sibling_module(script_dir: Path, mod_name: str, level: int = 0) -> Path | None:
    """Resolve a local helper `.py` file relative to `script_dir` (supporting relative `level >= 1` and subpackages)."""
    mods = _resolve_local_sibling_modules(script_dir, mod_name, level=level)
    return mods[-1] if mods else None


def _extract_call_target_arg(call_node: ast.Call, kw_names: tuple[str, ...]) -> ast.AST | None:
    if call_node.args:
        return call_node.args[0]
    for kw in call_node.keywords:
        if kw.arg in kw_names:
            return kw.value
    return None


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted attribute chain e.g. `['sp', 'signal', 'butter']` if node is a pure Name/Attribute chain."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(str(cur.attr or ""))
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(str(cur.id or ""))
        parts.reverse()
        return parts
    return None


def validate_script_zero_fork(
    script_path: str | Path,
    *,
    _visited: set[Path] | None = None,
) -> list[dict[str, str]]:
    """Static AST audit enforcing Zero-Fork: downstream scripts (and local sibling helper modules)
    must consume locked `CanonicalEphysBundle`, never importing raw signal/sorting libraries or
    reading raw recording files / uncurated spikes."""
    sp = Path(script_path).expanduser().resolve()
    visited = _visited if _visited is not None else set()
    if sp in visited:
        return []
    visited.add(sp)
    if not sp.is_file():
        return [_issue("ZERO_FORK_VIOLATION", sp, f"Declared analysis script does not exist: {sp}")]
    try:
        tree = ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))
    except SyntaxError as exc:
        return [_issue("ZERO_FORK_VIOLATION", sp, f"Analysis script has Python syntax error: {exc}")]

    # Track aliases for numpy, importlib, builtins, scipy, and ephysflow plus direct symbol imports
    numpy_aliases: set[str] = {"np", "numpy"}
    numpy_direct_loaders: dict[str, str] = {}
    importlib_aliases: set[str] = {"importlib"}
    builtins_aliases: set[str] = {"builtins"}
    import_module_direct_aliases: set[str] = set()
    importlib_loader_aliases: set[str] = set()
    getattr_aliases: set[str] = {"getattr"}
    scipy_aliases: set[str] = {"scipy"}
    ephysflow_aliases: set[str] = {"ephysflow"}
    raw_path_vars: set[str] = set()
    sibling_helpers: list[Path] = []
    seen_helpers: set[Path] = set()

    def _add_helpers(cands: list[Path]) -> None:
        for cand in cands:
            if cand not in visited and cand not in seen_helpers:
                seen_helpers.add(cand)
                sibling_helpers.append(cand)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aname = str(alias.name or "")
                bind = str(alias.asname or aname)
                if aname == "numpy" or aname.startswith("numpy."):
                    numpy_aliases.add(bind)
                    if not alias.asname:
                        numpy_aliases.add(aname.split(".", 1)[0])
                elif aname == "importlib" or aname.startswith("importlib."):
                    importlib_aliases.add(bind)
                    if not alias.asname:
                        importlib_aliases.add(aname.split(".", 1)[0])
                elif aname == "builtins":
                    builtins_aliases.add(bind)
                elif aname == "scipy":
                    scipy_aliases.add(bind)
                elif aname == "ephysflow":
                    ephysflow_aliases.add(bind)
                else:
                    _add_helpers(_resolve_local_sibling_modules(sp.parent, aname, level=0))
        elif isinstance(node, ast.ImportFrom):
            mod_nm = str(node.module or "")
            lvl = int(node.level or 0)
            if (mod_nm == "numpy" or mod_nm.startswith("numpy.")) and lvl == 0:
                for alias in node.names:
                    sym = str(alias.name or "")
                    bind = str(alias.asname or sym)
                    if sym in {"load", "fromfile", "memmap"}:
                        numpy_direct_loaders[bind] = sym
                    elif sym in {"lib", "npyio", "_npyio_impl", "io", "core", "_core", "rec"} or (
                        mod_nm.startswith("numpy.") and sym not in {"", "*"}
                    ):
                        numpy_aliases.add(bind)
            elif (mod_nm == "importlib" or mod_nm.startswith("importlib.")) and lvl == 0:
                for alias in node.names:
                    sym_il = str(alias.name or "")
                    bind_il = str(alias.asname or sym_il)
                    if sym_il == "import_module":
                        import_module_direct_aliases.add(bind_il)
                    elif sym_il in {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader"}:
                        importlib_loader_aliases.add(bind_il)
                    elif sym_il in {"util", "machinery"}:
                        importlib_aliases.add(bind_il)
            elif mod_nm == "builtins" and lvl == 0:
                for alias in node.names:
                    sym_blt = str(alias.name or "")
                    if sym_blt == "__import__":
                        import_module_direct_aliases.add(str(alias.asname or "__import__"))
                    elif sym_blt == "getattr":
                        getattr_aliases.add(str(alias.asname or "getattr"))
            else:
                if mod_nm or lvl >= 1:
                    _add_helpers(_resolve_local_sibling_modules(sp.parent, mod_nm, level=lvl))
                for alias in node.names:
                    sym = str(alias.name or "")
                    if sym and sym != "*":
                        sub_mod = f"{mod_nm}.{sym}" if mod_nm else sym
                        _add_helpers(_resolve_local_sibling_modules(sp.parent, sub_mod, level=lvl))

    # Propagate local variable alias rebindings (e.g., `f = importlib.import_module`, `g = np.fromfile`, `h = __import__`)
    assign_pairs: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assign_pairs.append((str(tgt.id), node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assign_pairs.append((str(node.target.id), node.value))
    for _ in range(5):
        changed = False
        for t_nm, val_node in assign_pairs:
            if isinstance(val_node, ast.Name):
                src_nm = str(val_node.id)
                if src_nm in numpy_aliases and t_nm not in numpy_aliases:
                    numpy_aliases.add(t_nm)
                    changed = True
                if src_nm in numpy_direct_loaders and t_nm not in numpy_direct_loaders:
                    numpy_direct_loaders[t_nm] = numpy_direct_loaders[src_nm]
                    changed = True
                if src_nm in importlib_aliases and t_nm not in importlib_aliases:
                    importlib_aliases.add(t_nm)
                    changed = True
                if src_nm in builtins_aliases and t_nm not in builtins_aliases:
                    builtins_aliases.add(t_nm)
                    changed = True
                if (src_nm in import_module_direct_aliases or src_nm == "__import__") and t_nm not in import_module_direct_aliases:
                    import_module_direct_aliases.add(t_nm)
                    changed = True
                if src_nm in importlib_loader_aliases and t_nm not in importlib_loader_aliases:
                    importlib_loader_aliases.add(t_nm)
                    changed = True
                if src_nm in getattr_aliases and t_nm not in getattr_aliases:
                    getattr_aliases.add(t_nm)
                    changed = True
                if src_nm in scipy_aliases and t_nm not in scipy_aliases:
                    scipy_aliases.add(t_nm)
                    changed = True
                if src_nm in ephysflow_aliases and t_nm not in ephysflow_aliases:
                    ephysflow_aliases.add(t_nm)
                    changed = True
            elif isinstance(val_node, ast.Attribute):
                ch = _attr_chain(val_node)
                if ch and len(ch) >= 2:
                    attr_last = ch[-1]
                    root_c = ch[0]
                    base_c = ".".join(ch[:-1])
                    if (
                        (attr_last == "import_module" and (root_c in importlib_aliases or base_c in importlib_aliases))
                        or (attr_last == "__import__" and (root_c in builtins_aliases or base_c in builtins_aliases))
                    ) and t_nm not in import_module_direct_aliases:
                        import_module_direct_aliases.add(t_nm)
                        changed = True
                    elif attr_last in {"load", "fromfile", "memmap"} and (
                        root_c in numpy_aliases or base_c in numpy_aliases
                    ) and t_nm not in numpy_direct_loaders:
                        numpy_direct_loaders[t_nm] = attr_last
                        changed = True
                    elif attr_last in {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader"} and (
                        root_c in importlib_aliases or base_c in importlib_aliases
                    ) and t_nm not in importlib_loader_aliases:
                        importlib_loader_aliases.add(t_nm)
                        changed = True
                    elif attr_last == "getattr" and (
                        root_c in builtins_aliases or base_c in builtins_aliases
                    ) and t_nm not in getattr_aliases:
                        getattr_aliases.add(t_nm)
                        changed = True
                    elif attr_last in {"util", "machinery"} and (
                        root_c in importlib_aliases or base_c in importlib_aliases
                    ) and t_nm not in importlib_aliases:
                        importlib_aliases.add(t_nm)
                        changed = True
                    elif attr_last in {"lib", "npyio", "_npyio_impl", "io", "core", "_core", "rec"} and (
                        root_c in numpy_aliases or base_c in numpy_aliases
                    ) and t_nm not in numpy_aliases:
                        numpy_aliases.add(t_nm)
                        changed = True
            if t_nm not in raw_path_vars and _expr_has_forbidden_raw_path(val_node, raw_path_vars) is not None:
                raw_path_vars.add(t_nm)
                changed = True
        if not changed:
            break

    # Track parent nodes so `<sa>.signal` inside `<sa>.signal.find_peaks` isn't double-flagged as bare `.signal`
    parent_by_id: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_by_id[id(child)] = parent

    _FORBIDDEN_EPHYSFLOW_SUBMODS = {"io", "sorting", "qc", "reference", "drift_audit"}

    found: list[dict[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = str(alias.name or "")
                if _is_forbidden_module_name(name):
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: forbidden upstream/raw-signal import {name!r} in downstream script.",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            if mod == "scipy.signal":
                bad_syms = [
                    str(a.name or "")
                    for a in node.names
                    if str(a.name or "") not in _ALLOWED_SCIPY_SIGNAL_FUNCS
                ]
                if bad_syms:
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: forbidden raw-DSP import from 'scipy.signal': {bad_syms} "
                            f"(only utility functions {sorted(_ALLOWED_SCIPY_SIGNAL_FUNCS)} are permitted).",
                        )
                    )
            elif mod == "scipy.signal.windows" or mod.startswith("scipy.signal.windows."):
                pass
            elif mod == "ephysflow.lfp":
                bad_lfp_syms = [
                    str(a.name or "")
                    for a in node.names
                    if str(a.name or "") not in _ALLOWED_EPHYSFLOW_LFP_FUNCS
                ]
                if bad_lfp_syms:
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: forbidden raw-LFP DSP import from 'ephysflow.lfp': {bad_lfp_syms} "
                            f"(use CanonicalEphysBundle accessors; only pure helpers {sorted(_ALLOWED_EPHYSFLOW_LFP_FUNCS)} are permitted).",
                        )
                    )
            elif _is_forbidden_module_name(mod):
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: forbidden upstream/raw-signal import from {mod!r} in downstream script.",
                    )
                )
            elif mod == "scipy":
                for alias in node.names:
                    if str(alias.name or "") == "signal":
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden 'from scipy import signal' raw DSP import in downstream script.",
                            )
                        )
            elif mod == "ephysflow":
                for alias in node.names:
                    if str(alias.name or "") in {"io", "sorting", "qc", "lfp", "reference", "drift_audit"}:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden upstream module 'ephysflow.{alias.name}' imported in downstream script.",
                            )
                        )
            elif mod == "numpy" or mod.startswith("numpy."):
                for alias in node.names:
                    sym_np = str(alias.name or "")
                    if sym_np in {"fromfile", "memmap", "*"}:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden raw binary loader or wildcard 'from {mod} import {sym_np}' in downstream script.",
                            )
                        )
            elif mod == "importlib" or mod.startswith("importlib."):
                for alias in node.names:
                    sym_il = str(alias.name or "")
                    if sym_il in {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader", "*"}:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden dynamic module loader or wildcard 'from {mod} import {sym_il}' in downstream script.",
                            )
                        )
            elif mod == "builtins":
                for alias in node.names:
                    if str(alias.name or "") == "*":
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: wildcard 'from builtins import *' is disallowed in downstream script.",
                            )
                        )
        elif isinstance(node, ast.Subscript):
            # Detect direct raw path lookups like recordings["file_path"] / row["wbc_file_path"] / row["lfp_file_path"]
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value.strip() in _RAW_PATH_COLUMNS:
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: downstream script accesses raw recording path column {sl.value!r}.",
                    )
                )
        elif isinstance(node, ast.Attribute):
            if str(node.attr or "") in _RAW_PATH_COLUMNS:
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: downstream script accesses raw recording path attribute '.{node.attr}'.",
                    )
                )
            chain = _attr_chain(node)
            parent_node = parent_by_id.get(id(node))
            is_inner_attr = isinstance(parent_node, ast.Attribute) and parent_node.value is node
            if chain and len(chain) >= 2:
                root_nm = chain[0]
                if root_nm in scipy_aliases and chain[1] == "signal":
                    if len(chain) == 2 and not is_inner_attr:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: direct reference to '{root_nm}.signal' raw DSP module is disallowed "
                                f"(import only whitelisted helpers {sorted(_ALLOWED_SCIPY_SIGNAL_FUNCS)}).",
                            )
                        )
                    elif len(chain) == 3 and chain[2] not in _ALLOWED_SCIPY_SIGNAL_FUNCS:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden raw-DSP access '{'.'.join(chain)}' "
                                f"(only utility functions {sorted(_ALLOWED_SCIPY_SIGNAL_FUNCS)} are permitted).",
                            )
                        )
                elif root_nm in numpy_aliases and chain[-1] in {"fromfile", "memmap"}:
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: reference to raw binary loader '{'.'.join(chain)}' "
                            "is unconditionally forbidden in Zero-Fork downstream scripts.",
                        )
                    )
                elif (
                    (root_nm in importlib_aliases and chain[-1] in {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader"})
                    or chain[-1] == "exec_module"
                ):
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: dynamic module loader access '{'.'.join(chain)}' is disallowed in audited downstream scripts.",
                        )
                    )
                elif root_nm in ephysflow_aliases:
                    if chain[1] in _FORBIDDEN_EPHYSFLOW_SUBMODS and len(chain) == 2:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden upstream module access '{root_nm}.{chain[1]}' in downstream script.",
                            )
                        )
                    elif chain[1] == "lfp":
                        if len(chain) == 2 and not is_inner_attr:
                            found.append(
                                _issue(
                                    "ZERO_FORK_VIOLATION",
                                    sp,
                                    f"Line {node.lineno}: direct reference to '{root_nm}.lfp' raw-LFP module is disallowed "
                                    f"(only pure helpers {sorted(_ALLOWED_EPHYSFLOW_LFP_FUNCS)} are permitted).",
                                )
                            )
                        elif len(chain) == 3 and chain[2] not in _ALLOWED_EPHYSFLOW_LFP_FUNCS:
                            found.append(
                                _issue(
                                    "ZERO_FORK_VIOLATION",
                                    sp,
                                    f"Line {node.lineno}: forbidden raw-LFP access '{'.'.join(chain)}' "
                                    f"(use CanonicalEphysBundle accessors; only pure helpers {sorted(_ALLOWED_EPHYSFLOW_LFP_FUNCS)} are permitted).",
                                )
                            )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            for operand in (node.left, node.right):
                if (
                    isinstance(operand, ast.Constant)
                    and isinstance(operand.value, str)
                    and _FORBIDDEN_RAW_FILE_PAT.search(operand.value.strip())
                ):
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: downstream script constructs forbidden raw/uncurated path via '/' join ({operand.value!r}).",
                        )
                    )
        elif isinstance(node, ast.Call):
            fn_name = ""
            base_name = ""
            func_chain = _attr_chain(node.func)
            root_func = func_chain[0] if (func_chain and len(func_chain) >= 2) else ""
            full_base = ".".join(func_chain[:-1]) if (func_chain and len(func_chain) >= 2) else ""
            if isinstance(node.func, ast.Attribute):
                fn_name = str(node.func.attr)
                if isinstance(node.func.value, ast.Name):
                    base_name = str(node.func.value.id)
                elif full_base:
                    base_name = full_base
            elif isinstance(node.func, ast.Name):
                fn_name = str(node.func.id)

            # Detect row.get("file_path") / getattr(row, "wbc_file_path") and getattr evasion on tracked modules
            if fn_name in {"get", "getattr"}:
                for arg in node.args[:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip() in _RAW_PATH_COLUMNS:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: downstream script accesses raw recording path column {arg.value!r} via {fn_name}().",
                            )
                        )
            is_imp_base = (not base_name) or (base_name in importlib_aliases) or (root_func in importlib_aliases)
            is_blt_base = (not base_name) or (base_name in builtins_aliases) or (root_func in builtins_aliases)
            is_getattr_call = (
                (not base_name and fn_name in getattr_aliases)
                or (fn_name == "getattr" and is_blt_base)
            )
            if is_getattr_call and len(node.args) >= 1:
                g_target = node.args[0]
                g_chain = _attr_chain(g_target)
                g_root = g_chain[0] if g_chain else (str(g_target.id) if isinstance(g_target, ast.Name) else "")
                g_full = ".".join(g_chain) if g_chain else g_root
                tracked_mod_root = (
                    g_root in scipy_aliases
                    or g_root in numpy_aliases
                    or g_root in importlib_aliases
                    or g_root in builtins_aliases
                    or g_root in ephysflow_aliases
                    or g_full in numpy_aliases
                    or g_full in importlib_aliases
                )
                if tracked_mod_root:
                    _FORBIDDEN_GETATTR_ATTRS = {
                        "signal", "fromfile", "memmap", "load", "import_module", "__import__",
                        "util", "machinery", "spec_from_file_location", "SourceFileLoader",
                        "SourcelessFileLoader", "exec_module", "getattr",
                        "lib", "npyio", "_npyio_impl", "core", "_core", "rec",
                        "io", "sorting", "qc", "lfp", "reference", "drift_audit",
                    }
                    attr_arg = node.args[1] if len(node.args) >= 2 else None
                    if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: dynamic getattr({g_full}, <non-literal>) on audited module is disallowed.",
                            )
                        )
                    elif attr_arg.value.strip() in _FORBIDDEN_GETATTR_ATTRS:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden getattr({g_full}, {attr_arg.value!r}) access in downstream script.",
                            )
                        )
            if (
                (not base_name and fn_name in importlib_loader_aliases)
                or fn_name in {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader", "exec_module"}
            ):
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: dynamic module loader call '{fn_name}(...)' is disallowed in audited downstream scripts.",
                    )
                )

            # Dynamic import evasion: importlib.import_module("spikeinterface") / relative import_module(".signal", "scipy") / builtins.__import__("neo")
            is_dyn_import = (
                (fn_name == "import_module" and is_imp_base)
                or (not base_name and fn_name in import_module_direct_aliases)
                or (fn_name == "__import__" and is_blt_base)
            )
            if is_dyn_import:
                arg0 = _extract_call_target_arg(node, ("name",))
                pkg_arg: ast.AST | None = None
                if fn_name != "__import__":
                    if len(node.args) >= 2:
                        pkg_arg = node.args[1]
                    else:
                        for kw in node.keywords:
                            if kw.arg == "package":
                                pkg_arg = kw.value
                                break
                if arg0 is not None:
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        raw_mod_str = arg0.value.strip()
                        mod_target = raw_mod_str
                        rel_err = False
                        if raw_mod_str.startswith("."):
                            dot_lvl = len(raw_mod_str) - len(raw_mod_str.lstrip("."))
                            _add_helpers(_resolve_local_sibling_modules(sp.parent, raw_mod_str.lstrip("."), level=dot_lvl))
                            if (
                                pkg_arg is not None
                                and isinstance(pkg_arg, ast.Constant)
                                and isinstance(pkg_arg.value, str)
                                and pkg_arg.value.strip()
                            ):
                                try:
                                    mod_target = importlib.util.resolve_name(raw_mod_str, pkg_arg.value.strip())
                                except Exception:
                                    rel_err = True
                            else:
                                rel_err = True
                        if rel_err:
                            found.append(
                                _issue(
                                    "ZERO_FORK_VIOLATION",
                                    sp,
                                    f"Line {node.lineno}: relative dynamic import {arg0.value!r} without statically resolvable literal package is disallowed.",
                                )
                            )
                        elif (
                            _is_forbidden_module_name(mod_target)
                            or mod_target in {"numpy", "scipy", "ephysflow"}
                            or mod_target.startswith(("numpy.", "scipy.", "ephysflow."))
                        ):
                            found.append(
                                _issue(
                                    "ZERO_FORK_VIOLATION",
                                    sp,
                                    f"Line {node.lineno}: dynamic import of forbidden/audited module {mod_target!r} (raw arg {arg0.value!r}).",
                                )
                            )
                        else:
                            _add_helpers(_resolve_local_sibling_modules(sp.parent, mod_target, level=0))
                    else:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: dynamic non-literal {fn_name}(...) call is disallowed in audited downstream scripts.",
                            )
                        )
                else:
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: dynamic {fn_name}(...) call with uninspectable arguments is disallowed in audited downstream scripts.",
                        )
                    )

            if fn_name == "open_stream_recording":
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: direct call to upstream raw reader 'open_stream_recording' in downstream script.",
                    )
                )

            # Detect np.fromfile / np.memmap UNCONDITIONALLY (never exempted by safe npz hints!)
            # and np.load / numpy.lib.npyio.load / direct `from numpy import load` (positional OR keyword file/filename/fname).
            direct_np_kind = numpy_direct_loaders.get(fn_name) if not base_name else None
            is_np_base = (base_name in numpy_aliases) or (root_func in numpy_aliases) or (full_base in numpy_aliases)
            is_uncond_raw_bin = (
                (fn_name in {"fromfile", "memmap"} and (not base_name or is_np_base))
                or direct_np_kind in {"fromfile", "memmap"}
            )
            is_np_load = (
                (fn_name == "load" and is_np_base)
                or direct_np_kind == "load"
            )
            if is_uncond_raw_bin:
                found.append(
                    _issue(
                        "ZERO_FORK_VIOLATION",
                        sp,
                        f"Line {node.lineno}: raw binary loader '{base_name + '.' if base_name else ''}{fn_name}(...)' "
                        "is unconditionally forbidden in Zero-Fork downstream scripts (use CanonicalEphysBundle accessors).",
                    )
                )
            elif is_np_load:
                arg0 = _extract_call_target_arg(node, ("file", "filename", "fname"))
                if arg0 is None:
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: direct {base_name + '.' if base_name else ''}{fn_name}(...) with uninspectable path "
                            "is forbidden in Zero-Fork downstream scripts (use CanonicalEphysBundle accessors instead).",
                        )
                    )
                elif _expr_has_forbidden_raw_path(arg0, raw_path_vars) is not None:
                    bad_ref = _expr_has_forbidden_raw_path(arg0, raw_path_vars)
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: downstream script directly reads forbidden raw/uncurated file via {bad_ref}.",
                        )
                    )
                elif not _expr_contains_safe_npz_hint(arg0, raw_path_vars):
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: direct {base_name + '.' if base_name else ''}{fn_name}(...) on dynamic path "
                            "is forbidden in Zero-Fork downstream scripts (use CanonicalEphysBundle accessors instead).",
                        )
                    )
            elif fn_name in {"load", "open", "read_parquet", "read_csv", "read_table", "read_bytes", "read_text"}:
                check_exprs = list(node.args) + [kw.value for kw in node.keywords]
                if isinstance(node.func, ast.Attribute):
                    check_exprs.append(node.func.value)
                for arg in check_exprs:
                    bad_ref = _expr_has_forbidden_raw_path(arg, raw_path_vars)
                    if bad_ref is not None:
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: downstream script directly reads forbidden raw/uncurated path via {fn_name}() ({bad_ref}).",
                            )
                        )
                        break
    for sib_p in sibling_helpers:
        found.extend(validate_script_zero_fork(sib_p, _visited=visited))
    return found
