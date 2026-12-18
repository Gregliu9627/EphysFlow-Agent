"""Assemble publication plates from already validated runs sharing a single locked bundle."""

from __future__ import annotations

import argparse
from base64 import b64encode
from html import escape
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from ephysflow.downstream import load_canonical_bundle
from ephysflow.downstream.advanced.inputs import review_scope
from ephysflow.provenance import full_sha256, read_run_manifest, stale_manifest_inputs


TITLES = {
    "examples": "Single units and trial rasters",
    "population": "Population response to events",
    "adaptation": "Responses across presentations",
    "phases": "Paired phase changes",
    "spectral": "Field potentials and frequency bands",
    "phenotype": "Waveform features and composition",
    "profiles": "Unit profiles and firing patterns",
    "activity": "Firing patterns and within-recording stability",
    "response_types": "Split-trial response profiles",
    "joint": "Joint profiles and assignment diagnostics",
    "dynamics": "Population trajectories and dimensionality",
    "synchrony": "Correlograms and shared activity",
    "prediction": "Decoding and encoding",
    "depth": "Probe coordinates and relative CSD",
    "regional": "Cross-region prediction",
}

STYLE = """
*{box-sizing:border-box}body{max-width:1000px;margin:0 auto;padding:32px 4%;font:16px/1.55 system-ui,sans-serif;color:#1c2737}
a{color:#005d91;text-underline-offset:3px}nav,footer{display:flex;flex-wrap:wrap;gap:6px 16px}
h1,h2{line-height:1.2;font-weight:650;letter-spacing:-.02em}h2{font-size:1.3em}
p,footer{color:#495665}section{margin:40px 0 52px;padding-top:12px;border-top:1px solid #bfc8cd}
img{display:block;width:100%;height:auto}small,footer{font-size:.85em;overflow-wrap:anywhere}
@media print{@page{size:A4;margin:13mm}body{padding:0;font-size:10pt}header,footer,nav{display:none}
section{break-before:page;border:0;margin:0}section:first-of-type{break-before:auto}img{max-height:210mm;object-fit:contain}}
"""


def _plates(folder, lock):
    folder = Path(folder).expanduser().resolve()
    lock = Path(lock).expanduser().resolve()
    path = folder / "run_manifest.json"
    manifest = read_run_manifest(path)
    if not isinstance(manifest, dict) or stale_manifest_inputs(path):
        raise ValueError(f"Missing or stale analysis manifest in {folder}")
    extra = manifest.get("extra")
    hashes = extra.get("output_fingerprints") if isinstance(extra, dict) else None
    command = manifest.get("command")
    if (
        not isinstance(hashes, dict)
        or not isinstance(command, str)
        or not command.strip()
    ):
        raise ValueError(f"Invalid publication manifest in {folder}")
    digest = manifest["input_fingerprints"].get(str(lock), {}).get("sha256")
    if digest != full_sha256(lock):
        raise ValueError(f"Cannot mix locks in a gallery: {folder}")

    def checked(rel):
        target = (folder / rel).resolve()
        if (
            not target.is_relative_to(folder)
            or rel not in hashes
            or not target.is_file()
            or full_sha256(target) != hashes[rel]
        ):
            raise ValueError(f"Unverified figure asset: {rel}")
        return target

    count = 0
    pages = {}
    for key, title in TITLES.items():
        pages[key] = title
        prefix = "publication_" + key + "_"
        numbers = sorted(
            int(name[len(prefix) : -5])
            for name in hashes
            if name.startswith(prefix)
            and name.endswith(".json")
            and name[len(prefix) : -5].isdigit()
        )
        for page in numbers:
            pages[f"{key}_{page}"] = f"{title} ({page})"
    for key, title in pages.items():
        stem = "publication_" + key
        meta = stem + ".json"
        if meta not in hashes:
            continue
        info = json.loads(checked(meta).read_text(encoding="utf-8"))
        assets = [checked(f"figures/{stem}.{ext}") for ext in ("png", "svg", "pdf")]
        if (
            not isinstance(info, dict)
            or info.get("preset") != key
            or not isinstance(info.get("caption"), str)
            or not info["caption"].strip()
            or not isinstance(info.get("source_tables"), list)
            or not info["source_tables"]
            or not all(isinstance(n, str) and n.strip() for n in info["source_tables"])
        ):
            raise ValueError(f"Incomplete figure metadata: {meta}")
        sources = [checked(name) for name in info["source_tables"]]
        count += 1
        yield title, info["caption"], assets, sources, command
    if not count:
        raise ValueError(
            f"No publication figures in {folder}. Re-run the relevant analysis first."
        )


def render(derivatives, output, directories):
    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    dest = Path(output).expanduser().resolve()
    if dest.suffix.lower() != ".html":
        raise ValueError("Expected an HTML output path")
    scope = {"primary": "Primary (A)", "extended": "Extended (A+B)"}.get(
        review_scope(bundle), "Reviewed cohort"
    )
    cards = []
    nav = []

    def link(path, text):
        url = quote(Path(os.path.relpath(path, dest.parent)).as_posix(), safe="/")
        return f'<a href="{url}" download>{escape(text)}</a>'

    for folder in directories:
        for title, caption, assets, sources, command in _plates(
            Path(folder).resolve(), bundle.lock_path
        ):
            i = len(cards) + 1
            nav.append(f'<a href="#fig{i}">{i} · {escape(title)}</a>')
            img = b64encode(assets[0].read_bytes()).decode("ascii")
            files = " ".join(link(p, p.suffix[1:].upper()) for p in assets)
            data = " ".join(link(p, p.name) for p in sources)
            cards.append(f"""<section id="fig{i}"><small>{escape(command)}</small>
<h2>{i} &nbsp; {escape(title)}</h2><img loading="lazy" alt="{escape(title)}" src="data:image/png;base64,{img}">
<p>{escape(caption)}</p><footer>{files}</footer><footer>{data}</footer></section>""")
    if not cards:
        raise ValueError("Select at least one analysis.")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{scope} · EphysFlow</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style>
<header><small>EPHYSFLOW &nbsp; / &nbsp; {scope} &nbsp; / &nbsp; {escape(bundle.lock_sha256[:12])}</small>
<h1>Electrophysiology figures</h1><p>Descriptive views from a single review scope.
Multiple units from the same animal share a biological replicate.
Previews are embedded. Keep the analysis directories for downloads.</p>
<nav>{"".join(nav)}</nav></header>{"".join(cards)}</html>"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=dest.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(page)
            f.close()
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "directories",
        nargs="+",
        help="Validated analysis directories, in reading order",
    )
    args = parser.parse_args()
    print(render(args.bundle, args.output, args.directories))
