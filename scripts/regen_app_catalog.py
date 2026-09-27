"""Auto-generate the METIS app catalog (data/metis_apps.yaml) from metis.py.

Extracted from:
  - _ALL_PAGES: each page's path / title / category (section name + icon)
  - home() docstring: the purpose extracted from each app's
    `__app_name:__ description` entry

Richer fields (use_cases, methods, limitations, related) are written as
placeholders. Filling them in by hand steadily improves the quality of the
app catalog for LLM consumption.

Run: python scripts/regen_app_catalog.py
"""
from __future__ import annotations
import ast
import os
import re
import sys
import textwrap
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required: pip install pyyaml")


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
METIS_PY = PROJECT / "metis.py"
OUT = PROJECT / "data" / "metis_apps.yaml"


# ── 1. Extract the page list from _ALL_PAGES (via AST, for reliability) ──
def parse_all_pages(metis_py_text: str) -> list[dict]:
    """Parse `_ALL_PAGES = {...}` with AST and return its entries.

    Each entry: {section, section_clean, title, path, icon}
    """
    tree = ast.parse(metis_py_text)
    entries: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_ALL_PAGES":
                    if not isinstance(node.value, ast.Dict):
                        continue
                    for k_node, v_node in zip(node.value.keys, node.value.values):
                        section = k_node.value if isinstance(k_node, ast.Constant) else None
                        if not section or not isinstance(v_node, ast.List):
                            continue
                        # Separate the icon from the section name (trailing emoji)
                        m = re.match(r"^(.+?)\s*([\U0001F000-\U0001FFFF⌀-⟿])?$", section)
                        section_clean = m.group(1).strip() if m else section
                        section_icon = m.group(2) or ""
                        for item in v_node.elts:
                            if not isinstance(item, ast.Call):
                                continue
                            if not (isinstance(item.func, ast.Attribute)
                                    and item.func.attr == "Page"):
                                continue
                            if not item.args:
                                continue
                            arg0 = item.args[0]
                            # st.Page("pages/foo.py", ...) or st.Page(home, ...)
                            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                                path = arg0.value
                            else:
                                # Function reference (e.g. home()) -> skip
                                continue
                            title = None
                            for kw in item.keywords:
                                if kw.arg == "title" and isinstance(kw.value, ast.Constant):
                                    title = kw.value.value
                            entries.append({
                                "section": section,
                                "section_clean": section_clean,
                                "section_icon": section_icon,
                                "title": title or path,
                                "path": path,
                            })
    return entries


# ── 2. Extract descriptions from the home() docstring ────────────────────
def parse_home_descriptions(metis_py_text: str) -> dict[str, str]:
    """Extract entries line-by-line from the first triple-quoted
    st.markdown(...) block inside `home()`, in the form
    `- __app_name:__\n    description` or `- __app_name__` (no description).

    Returns: {app_name (lowercased): description (str, "" if none)}
    """
    m = re.search(r'def home\(\):.*?st\.markdown\(\s*"""(.*?)"""', metis_py_text, re.DOTALL)
    if not m:
        return {}
    md = textwrap.dedent(m.group(1))

    descs: dict[str, str] = {}
    lines = md.split("\n")
    i = 0
    # Also allow app names containing "_" (e.g. Venn_Upset Plot)
    header_pat = re.compile(r"-\s+__\s*(.+?)\s*(?::__|__)\s*$")
    while i < len(lines):
        stripped = lines[i].strip()
        h = header_pat.match(stripped)
        if h:
            name = h.group(1).strip().rstrip(":").lower()
            i += 1
            # Collect the description up to the next header / section /
            # divider / blank line
            desc_parts: list[str] = []
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt:
                    break
                if header_pat.match(nxt):
                    break
                if nxt.startswith(("####", "---")):
                    break
                desc_parts.append(nxt)
                i += 1
            descs[name] = " ".join(desc_parts).strip()
        else:
            i += 1
    return descs


# ── 3. Match titles to descriptions ───────────────────────────────────────
def match_description(title: str, descs: dict[str, str]) -> str:
    """Match a title (e.g. 'DESeq2 etc') against the home() descriptions
    (lowercased keys)."""
    t = title.lower().strip()
    if t in descs:
        return descs[t]
    # Partial match
    for k, v in descs.items():
        if k.startswith(t) or t.startswith(k):
            return v
    # Allow slash/underscore differences in the title (e.g. 'Box_Violin' vs
    # 'Box/Violin')
    t_norm = t.replace("/", "_").replace("_", "/")
    for k, v in descs.items():
        if k.replace("/", "_").replace("_", "/") == t_norm:
            return v
    return ""


# ── 4. Category mapping (section name -> short tags) ──────────────────────
def section_to_tags(section_clean: str) -> list[str]:
    """Generate a list of search tags from a section name."""
    s = section_clean.lower()
    tags = [section_clean]
    if "scrna" in s.replace("-", ""):
        tags.append("scRNA-seq")
    if "rna velocity" in s:
        tags.append("RNA velocity")
    if "wgcna" in s:
        tags.append("WGCNA")
    if "scenic" in s:
        tags.append("SCENIC")
    if "peak" in s:
        tags.append("ChIP-seq/ATAC-seq")
    if "bam" in s:
        tags.append("BAM/BED")
    if "pathway" in s:
        tags.append("pathway")
    if "ngs" in s:
        tags.append("NGS")
    return list(dict.fromkeys(tags))


# ── 5. main ────────────────────────────────────────────────────────────────
def main() -> int:
    if not METIS_PY.exists():
        sys.exit(f"metis.py not found: {METIS_PY}")

    text = METIS_PY.read_text(encoding="utf-8")
    pages = parse_all_pages(text)
    descs = parse_home_descriptions(text)

    catalog: list[dict] = []
    matched, unmatched = 0, 0
    for p in pages:
        purpose = match_description(p["title"], descs)
        if purpose:
            matched += 1
        else:
            unmatched += 1
        entry = {
            "name": p["title"],
            "path": p["path"],
            "category": p["section_clean"],
            "tags": section_to_tags(p["section_clean"]),
            "purpose": purpose or "(TODO: description)",
            # Richer fields are placeholders (fill in by hand)
            "use_cases": [],     # what questions lead a user to this app
            "methods": [],       # statistical methods / libraries used internally
            "inputs": "",        # expected input (count matrix, h5ad, BAM, etc.)
            "outputs": "",       # output (table, plot, file)
            "limitations": [],   # conditions under which this app is not appropriate
            "related": [],       # list of names of upstream/downstream/alternative apps
        }
        catalog.append(entry)

    # Summary + metadata
    output = {
        "_meta": {
            "generated_from": "metis.py",
            "generator": "scripts/regen_app_catalog.py",
            "n_apps": len(catalog),
            "n_with_description": matched,
            "n_missing_description": unmatched,
            "note": (
                "purpose is auto-extracted from the metis.py home() "
                "docstring. use_cases / methods / inputs / outputs / "
                "limitations / related are placeholders meant to be filled "
                "in by hand over time. "
                "Regenerate with: python scripts/regen_app_catalog.py "
                "(note: existing manual edits are NOT preserved across a "
                "regeneration, except for purpose)"
            ),
        },
        "apps": catalog,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            output, f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
            width=120,
        )
    print(f"Wrote {OUT}")
    print(f"  total apps: {len(catalog)}")
    print(f"  matched description: {matched}")
    print(f"  unmatched: {unmatched}")
    if unmatched:
        print("  — unmatched titles:")
        for p in pages:
            if not match_description(p["title"], descs):
                print(f"    · {p['title']!r}  ({p['path']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
