"""Database update / diff core for mSigDB, Enrichr, OmniPath.

Core functions called from the UI:
- mSigDB:   list_msigdb_diff(), update_msigdb()
- Enrichr:  list_enrichr_diff(), update_enrichr() (Mouse is auto-converted via orthologs)
- OmniPath: list_omnipath_diff(), update_omnipath()
"""
from __future__ import annotations
import json
import os
import re
import sys
import time
import datetime
import urllib.request
from typing import List, Dict, Tuple, Iterator, Optional

import pandas as pd
import requests

# Absolute import of ortholog_utils (works for both Streamlit and CLI)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import ortholog_utils as orth  # noqa: E402

# Path definitions
ROOT = os.path.dirname(os.path.dirname(_HERE))
MSIGDB_DIR = os.path.join(ROOT, "db", "mSigDB")
MSIGDB_MOUSE_DIR = os.path.join(ROOT, "db", "mSigDB_mouse")
ENRICHR_DIR = os.path.join(ROOT, "db", "enrichr_gmt")
ENRICHR_MOUSE_DIR = os.path.join(ROOT, "db", "enrichr_gmt_mouse")
# pkl cache (used by GSEApy for fast loading; regenerated in sync with each GMT update)
ENRICHR_PKL_DIR = os.path.join(ROOT, "db", "enrichr_database")
ENRICHR_PKL_MOUSE_DIR = os.path.join(ROOT, "db", "enrichr_database_mouse")
OMNIPATH_DIR = os.path.join(ROOT, "db", "OmniPath_cache")
OMNIPATH_META = os.path.join(OMNIPATH_DIR, "_metadata.json")

for d in (MSIGDB_DIR, MSIGDB_MOUSE_DIR, ENRICHR_DIR, ENRICHR_MOUSE_DIR,
          ENRICHR_PKL_DIR, ENRICHR_PKL_MOUSE_DIR, OMNIPATH_DIR):
    os.makedirs(d, exist_ok=True)


def _gmt_to_pkl(gmt_path: str, pkl_path: str) -> int:
    """Convert a GMT into a {term: gene_list} dict and pickle it. Returns the term count.
    For `gene,score` format, only the gene name is extracted (for GSEApy/binary use)."""
    import pickle
    out = {}
    with open(gmt_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[0].strip():
                continue
            term = parts[0]
            genes = []
            for tok in parts[2:]:
                tok = tok.strip()
                if not tok:
                    continue
                gene = tok.partition(",")[0].strip() if "," in tok else tok
                if gene:
                    genes.append(gene)
            if genes:
                out[term] = genes
    if out:
        with open(pkl_path, "wb") as f:
            pickle.dump(out, f)
    return len(out)


# =================================================================
# mSigDB
# =================================================================

# Main categories (Hs and Mm use different category names)
# (Hs_category, Mm_category | None when not available)
MSIGDB_CATEGORIES: list = [
    ("h.all",              "mh.all"),
    ("c2.cp",              "m2.cp"),    # Full CP set (combined KEGG+Reactome+WP+BIOCARTA+PID)
    ("c2.cp.kegg_medicus", None),       # KEGG has no mouse version
    ("c2.cp.kegg_legacy",  None),
    ("c2.cp.reactome",     "m2.cp.reactome"),
    ("c2.cp.wikipathways", "m2.cp.wikipathways"),
    ("c2.cp.biocarta",     "m2.cp.biocarta"),
    ("c2.cp.pid",          None),       # PID is human only
    ("c5.go.bp",           "m5.go.bp"),
    ("c5.go.cc",           "m5.go.cc"),
    ("c5.go.mf",           "m5.go.mf"),
    ("c8.all",             "m8.all"),
]


def _msigdb_local_versions() -> Dict[str, Dict[str, str]]:
    """Return the local mSigDB category -> {Hs: version, Mm: version, MmOrth: version} mapping.

    MmOrth is the version auto-converted from Hs -> Mm via orthologs (suffix `_orth`)
    """
    # Official release: <cat>.v<ver>.{Hs|Mm}.symbols.gmt
    pat_official = re.compile(r"^(?P<cat>[a-z0-9._]+)\.v(?P<ver>\d{4}\.\d+)\.(?P<sp>Hs|Mm)\.symbols\.gmt$")
    # Ortholog-converted release: <cat>.v<ver>_orth.symbols.gmt (inside MSIGDB_MOUSE_DIR)
    pat_orth = re.compile(r"^(?P<cat>[a-z0-9._]+)\.v(?P<ver>\d{4}\.\d+)_orth\.symbols\.gmt$")
    out: Dict[str, Dict[str, str]] = {}
    for d, dir_kind in ((MSIGDB_DIR, "Hs_dir"), (MSIGDB_MOUSE_DIR, "Mm_dir")):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            m = pat_official.match(f)
            if m:
                cat, sp, ver = m["cat"], m["sp"], m["ver"]
                out.setdefault(cat, {})
                if out[cat].get(sp) is None or ver > out[cat][sp]:
                    out[cat][sp] = ver
                continue
            m = pat_orth.match(f)
            if m and dir_kind == "Mm_dir":
                cat, ver = m["cat"], m["ver"]
                out.setdefault(cat, {})
                if out[cat].get("MmOrth") is None or ver > out[cat]["MmOrth"]:
                    out[cat]["MmOrth"] = ver
    return out


def _msigdb_latest_version(species: str = "Hs") -> Optional[str]:
    """Return the latest version available from gseapy.Msigdb."""
    import gseapy
    m = gseapy.Msigdb()
    df = m.list_dbver()
    matches = df[df["Name"].str.endswith(f".{species}")]
    if matches.empty:
        return None
    # Last row (descending chronological order)
    return matches.iloc[-1]["Name"]


def list_msigdb_diff() -> pd.DataFrame:
    """Return a table of local vs. remote mSigDB differences."""
    local = _msigdb_local_versions()
    latest_hs = _msigdb_latest_version("Hs")
    latest_mm = _msigdb_latest_version("Mm")
    latest_hs_short = (latest_hs or "?").replace(".Hs", "")
    latest_mm_short = (latest_mm or "?").replace(".Mm", "")

    rows = []
    for hs_cat, mm_cat in MSIGDB_CATEGORIES:
        local_hs = local.get(hs_cat, {}).get("Hs", "—")
        if mm_cat is not None:
            # Official Mouse release exists
            local_mm = local.get(mm_cat, {}).get("Mm", "—")
            mm_label = mm_cat
            outdated_mm = local_mm == "—" or (latest_mm and local_mm < latest_mm_short)
            mm_kind = "official"
        else:
            # No official release -> converted from Hs via orthologs
            local_mm = local.get(hs_cat, {}).get("MmOrth", "—")
            mm_label = f"{hs_cat} (orth)"
            outdated_mm = local_mm == "—" or (latest_hs and local_mm < latest_hs_short)
            mm_kind = "orth"
        outdated_hs = local_hs == "—" or (latest_hs and local_hs < latest_hs_short)
        rows.append({
            "Hs cat":     hs_cat,
            "Mm source":  mm_label,
            "Local Hs":   local_hs,
            "Local Mm":   local_mm,
            "Latest Hs":  latest_hs_short,
            "Latest Mm":  latest_mm_short if mm_cat else f"{latest_hs_short} (orth)",
            "Status":     "Update available" if (outdated_hs or outdated_mm) else "Up to date",
            "_outdated_hs": outdated_hs,
            "_outdated_mm": outdated_mm,
            "_hs_cat": hs_cat,
            "_mm_cat": mm_cat,
            "_mm_kind": mm_kind,
        })
    return pd.DataFrame(rows)


def cleanup_msigdb_old_versions(dry_run: bool = False) -> List[Tuple[str, str]]:
    """Clean up mSigDB files down to the latest version when multiple versions
    remain for the same category.

    Returns: list of (action, filename) — action is "kept" / "removed"
    """
    pat_official = re.compile(r"^(?P<cat>[a-z0-9._]+)\.v(?P<ver>\d{4}\.\d+)\.(?P<sp>Hs|Mm)\.symbols\.gmt$")
    pat_orth = re.compile(r"^(?P<cat>[a-z0-9._]+)\.v(?P<ver>\d{4}\.\d+)_orth\.symbols\.gmt$")

    actions: List[Tuple[str, str]] = []
    for d in (MSIGDB_DIR, MSIGDB_MOUSE_DIR):
        if not os.path.isdir(d):
            continue
        # group: (cat, kind) -> list of (ver, filename)
        groups: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        for f in os.listdir(d):
            m = pat_official.match(f)
            if m:
                key = (m["cat"], m["sp"])
                groups.setdefault(key, []).append((m["ver"], f))
                continue
            m = pat_orth.match(f)
            if m:
                key = (m["cat"], "Orth")
                groups.setdefault(key, []).append((m["ver"], f))
        for key, files in groups.items():
            if len(files) <= 1:
                continue
            files.sort(key=lambda x: x[0])  # ascending
            keep = files[-1]
            actions.append(("kept", os.path.join(d, keep[1])))
            for ver, fname in files[:-1]:
                full = os.path.join(d, fname)
                if not dry_run:
                    try:
                        os.remove(full)
                    except OSError:
                        pass
                actions.append(("removed", full))
    return actions


def _remove_old_msigdb_versions(directory: str, cat: str, keep_filename: str,
                                 suffix_pattern: str) -> int:
    """Remove older versions of the same category (all except keep_filename).

    suffix_pattern: ".Hs.symbols.gmt" / ".Mm.symbols.gmt" / "_orth.symbols.gmt"
    """
    if not os.path.isdir(directory):
        return 0
    pat = re.compile(
        r"^" + re.escape(cat) + r"\.v\d{4}\.\d+" + re.escape(suffix_pattern) + r"$"
    )
    keep_basename = os.path.basename(keep_filename)
    n = 0
    for f in os.listdir(directory):
        if pat.match(f) and f != keep_basename:
            try:
                os.remove(os.path.join(directory, f))
                n += 1
            except OSError:
                pass
    return n


def update_msigdb(progress_cb=None) -> Iterator[Tuple[str, str]]:
    """Update outdated mSigDB categories.

    Yields: (category, status_message)
    """
    import gseapy
    m = gseapy.Msigdb()
    diff = list_msigdb_diff()
    latest_hs = _msigdb_latest_version("Hs")
    latest_mm = _msigdb_latest_version("Mm")

    for _, row in diff.iterrows():
        hs_cat = row["_hs_cat"]
        mm_cat = row["_mm_cat"]
        mm_kind = row["_mm_kind"]
        if not row["_outdated_hs"] and not row["_outdated_mm"]:
            continue

        # 1. Fetch Hs (always needed - also used for ortholog conversion)
        hs_path = None
        try:
            gs_hs = m.get_gmt(category=hs_cat, dbver=latest_hs) if latest_hs else None
            if not gs_hs:
                yield hs_cat, f"Hs: empty (skip)"
                continue
            hs_path = os.path.join(MSIGDB_DIR,
                                   f"{hs_cat}.v{latest_hs.replace('.Hs','')}.Hs.symbols.gmt")
            # Write GMT (mSigDB canonical format: term, desc(URL), genes...)
            ver_short = latest_hs.replace(".Hs", "")
            hs_path = os.path.join(MSIGDB_DIR, f"{hs_cat}.v{ver_short}.Hs.symbols.gmt")
            with open(hs_path, "w") as f:
                for term, genes in gs_hs.items():
                    f.write(f"{term}\t{term}\t" + "\t".join(genes) + "\n")
            removed = _remove_old_msigdb_versions(MSIGDB_DIR, hs_cat, hs_path,
                                                  ".Hs.symbols.gmt")
            rm_msg = f" ({removed} old version(s) removed)" if removed else ""
            yield hs_cat, f"Hs v{ver_short}: {len(gs_hs)} terms → {os.path.basename(hs_path)}{rm_msg}"
            if progress_cb:
                progress_cb()
        except Exception as e:
            yield hs_cat, f"Hs: ERROR {e}"
            continue

        # 2. Fetch Mm — official release or ortholog conversion
        if mm_kind == "official" and mm_cat and latest_mm:
            try:
                gs_mm = m.get_gmt(category=mm_cat, dbver=latest_mm)
                if not gs_mm:
                    yield mm_cat, "Mm: empty (skip)"
                    continue
                ver_mm = latest_mm.replace(".Mm", "")
                out_path = os.path.join(MSIGDB_MOUSE_DIR,
                                        f"{mm_cat}.v{ver_mm}.Mm.symbols.gmt")
                with open(out_path, "w") as f:
                    for term, genes in gs_mm.items():
                        f.write(f"{term}\t{term}\t" + "\t".join(genes) + "\n")
                removed = _remove_old_msigdb_versions(MSIGDB_MOUSE_DIR, mm_cat, out_path,
                                                      ".Mm.symbols.gmt")
                rm_msg = f" ({removed} old version(s) removed)" if removed else ""
                yield mm_cat, f"Mm v{ver_mm}: {len(gs_mm)} terms → {os.path.basename(out_path)}{rm_msg}"
                if progress_cb:
                    progress_cb()
            except Exception as e:
                yield mm_cat or hs_cat, f"Mm: ERROR {e}"
        elif mm_kind == "orth" and hs_path:
            # Convert the Hs file via orthologs
            try:
                ver_short = latest_hs.replace(".Hs", "")
                out_path = os.path.join(MSIGDB_MOUSE_DIR,
                                        f"{hs_cat}.v{ver_short}_orth.symbols.gmt")
                stats = orth.convert_gmt_file(hs_path, out_path,
                                              direction="human2mouse",
                                              mode="1:1", min_size=2)
                removed = _remove_old_msigdb_versions(MSIGDB_MOUSE_DIR, hs_cat, out_path,
                                                      "_orth.symbols.gmt")
                rm_msg = f" ({removed} old version(s) removed)" if removed else ""
                yield hs_cat, (f"Mm (orth) v{ver_short}: {stats['converted']} terms "
                               f"(skip {stats['skipped_too_small']}) → "
                               f"{os.path.basename(out_path)}{rm_msg}")
                if progress_cb:
                    progress_cb()
            except Exception as e:
                yield hs_cat, f"Mm orth: ERROR {e}"


# =================================================================
# Enrichr (Human + Mouse auto-conversion)
# =================================================================

ENRICHR_API = "https://maayanlab.cloud/Enrichr/datasetStatistics"
ENRICHR_LIB_API = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={name}"


def _enrichr_remote_libraries() -> Dict[str, int]:
    """Fetch {libraryName: numTerms} from the API."""
    r = requests.get(ENRICHR_API, timeout=30)
    r.raise_for_status()
    return {x["libraryName"]: x.get("numTerms", 0) for x in r.json().get("statistics", [])}


def _local_term_count(path: str) -> int:
    """Return the count of valid terms (term + at least one gene).
    Lines that are only whitespace/tabs at the end are excluded."""
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, "rb") as f:
        for raw in f:
            # A term needs at least term name + \t + (description) + \t + 1 gene
            # Skip lines that are whitespace-only / tab-only
            line = raw.rstrip(b"\r\n")
            if not line.strip():
                continue
            # At least 3 tab-separated columns
            if line.count(b"\t") < 2:
                continue
            n += 1
    return n


def list_enrichr_diff() -> pd.DataFrame:
    """Return local (Hu+Mm) vs. remote differences for Enrichr."""
    remote = _enrichr_remote_libraries()
    rows = []
    for name in sorted(remote):
        remote_n = remote[name]
        hu_path = os.path.join(ENRICHR_DIR, f"{name}.gmt")
        mm_path = os.path.join(ENRICHR_MOUSE_DIR, f"{name}.gmt")
        local_hu = _local_term_count(hu_path)
        local_mm = _local_term_count(mm_path)
        outdated = (local_hu == 0) or (local_hu != remote_n) or (local_mm == 0)
        rows.append({
            "Library": name,
            "Local Hu (terms)": local_hu if local_hu > 0 else "—",
            "Local Mm (terms)": local_mm if local_mm > 0 else "—",
            "Remote (terms)": remote_n,
            "Status": "Update available" if outdated else "Up to date",
            "_outdated": outdated,
        })
    return pd.DataFrame(rows)


def _is_mouse_native_library(name: str) -> bool:
    """Determine whether a library name indicates a "mouse-only" library.
    Note: even libraries with "mouse" in the name are stored by Enrichr in
    UPPERCASE, so ortholog conversion still yields valid mouse symbols
    without issue -> this check has been retired (always returns False).
    """
    return False


def _is_weighted_gmt(text: str) -> bool:
    """Determine whether GMT content is in `gene,score` (weighted) format
    (checks the first few lines)."""
    sample_lines = [ln for ln in text.splitlines()[:5] if ln.count("\t") >= 2]
    for ln in sample_lines:
        tokens = ln.split("\t")[2:]  # gene tokens
        if not tokens:
            continue
        # Weighted format usually has "," in most gene tokens
        with_comma = sum(1 for t in tokens[:20] if "," in t)
        if with_comma >= max(2, len(tokens[:20]) // 2):
            return True
    return False


def _normalize_enrichr_gmt(text: str) -> str:
    """Replace whitespace in Enrichr GMT term names (column 1) with `_`.

    This avoids collisions with the whitespace-split parsers used by
    decoupler/gseapy. Also drops trailing whitespace-only / tab-only lines.
    """
    out_lines = []
    for line in text.split("\n"):
        if not line:
            continue
        # Only normalize column 1 after splitting on tab
        parts = line.rstrip("\r").split("\t")
        if len(parts) < 2:
            continue  # skip empty-content lines
        # Replace whitespace (including runs) in the term name with _
        parts[0] = "_".join(parts[0].split())
        # Skip if column 1 is entirely whitespace
        if not parts[0]:
            continue
        out_lines.append("\t".join(parts))
    return "\n".join(out_lines) + "\n"


def update_enrichr(progress_cb=None) -> Iterator[Tuple[str, str]]:
    """Fetch outdated Enrichr libraries for Human + auto-convert to Mouse.

    Enrichr only has Human data, but some library names actually contain
    mouse-derived data (e.g. Mouse_Gene_Atlas), so in that case the content
    is not converted — it is copied as-is from Hu to Mm.

    Whitespace in term names is normalized to `_` (to avoid being
    misinterpreted by decoupler/gseapy's whitespace-split parsing).
    """
    diff = list_enrichr_diff()
    for _, row in diff.iterrows():
        if not row["_outdated"]:
            continue
        name = row["Library"]
        try:
            r = requests.get(ENRICHR_LIB_API.format(name=name), timeout=120)
            if r.status_code != 200:
                yield name, f"HTTP {r.status_code}"
                continue
            text = r.text
            if not text or len(text) < 10:
                yield name, "empty response"
                continue
            # Normalize whitespace in term names to _
            text = _normalize_enrichr_gmt(text)
            hu_path = os.path.join(ENRICHR_DIR, f"{name}.gmt")
            with open(hu_path, "w") as f:
                f.write(text)
            n_hu_terms = sum(1 for ln in text.splitlines() if ln.count("\t") >= 2)
            # Regenerate the Hu pkl in sync (for GSEApy)
            hu_pkl = os.path.join(ENRICHR_PKL_DIR, f"{name}.pkl")
            _gmt_to_pkl(hu_path, hu_pkl)

            # Mouse side
            mm_path = os.path.join(ENRICHR_MOUSE_DIR, f"{name}.gmt")
            mm_pkl = os.path.join(ENRICHR_PKL_MOUSE_DIR, f"{name}.pkl")
            if _is_mouse_native_library(name):
                # Mouse-only -> copy the same content as Hu without conversion
                with open(mm_path, "w") as f:
                    f.write(text)
                _gmt_to_pkl(mm_path, mm_pkl)
                yield name, f"Hu={n_hu_terms} terms / Mm={n_hu_terms} (mouse-native, copy) +pkl"
            else:
                # Both Binary and Weighted are converted via orthologs the same way
                # convert_gmt_file auto-parses the "gene,score" format and carries the score
                # (assuming 1:1 orthologs share the same biological role -> same weight)
                is_w = _is_weighted_gmt(text)
                stats = orth.convert_gmt_file(hu_path, mm_path,
                                              direction="human2mouse", mode="1:1",
                                              min_size=2)
                _gmt_to_pkl(mm_path, mm_pkl)
                kind = " (weighted)" if is_w else ""
                yield name, (f"Hu={n_hu_terms} terms / Mm={stats['converted']}{kind} "
                             f"(skip {stats['skipped_too_small']}) +pkl")
            if progress_cb:
                progress_cb()
        except Exception as e:
            yield name, f"ERROR {e}"


# =================================================================
# OmniPath
# =================================================================

OMNIPATH_ARCHIVE_URL = "http://archive.omnipathdb.org/"
OMNIPATH_DATASETS = ["omnipath", "collectri", "dorothea", "pathwayextra",
                     "kinaseextra", "ligrecextra", "tf_target"]
# PROGENy is handled separately, keeping several top-N variants
PROGENY_TOPS = [100, 300, 500, 1000]


def _omnipath_archive_latest() -> Optional[str]:
    """Extract the latest interactions snapshot date from the archive listing."""
    try:
        r = requests.get(OMNIPATH_ARCHIVE_URL, timeout=30)
        if r.status_code != 200:
            return None
        # Treat the right-hand date in interactions__YYYYMMDD-YYYYMMDD.tsv.xz as the latest
        dates = re.findall(r"interactions__\d{8}-(\d{8})\.tsv\.xz", r.text)
        if not dates:
            return None
        return max(dates)  # ascending YYYYMMDD string sort = chronological
    except Exception:
        return None


def _omnipath_local_meta() -> dict:
    if not os.path.isfile(OMNIPATH_META):
        return {}
    try:
        with open(OMNIPATH_META) as f:
            return json.load(f)
    except Exception:
        return {}


def list_omnipath_diff() -> pd.DataFrame:
    """Return the OmniPath local vs. latest-archive difference
    (shown separately for Human + Mouse).
    Mouse is auto-converted from Human via MGI 1:1."""
    meta = _omnipath_local_meta()
    latest = _omnipath_archive_latest()
    rows = []
    # Regular datasets + PROGENy (per top-N)
    all_ds = OMNIPATH_DATASETS + ["annotations", "complexes"]
    all_ds += [f"progeny_top{n}" for n in PROGENY_TOPS]
    for ds in all_ds:
        # Human
        local_h = meta.get(f"{ds}__human", {}).get("date", "—")
        rows_h = meta.get(f"{ds}__human", {}).get("rows", "—")
        outdated_h = (local_h == "—") or (latest and local_h < latest)
        rows.append({
            "Dataset": ds,
            "Organism": "human",
            "Local snapshot": local_h,
            "Rows": rows_h,
            "Latest archive": latest or "?",
            "Status": "Update available" if outdated_h else "Up to date",
            "_outdated": outdated_h,
            "_ds": ds,
            "_org": "human",
        })
        # Mouse (annotations / complexes are shared, so mouse is omitted)
        if ds in ("annotations", "complexes"):
            continue
        local_m = meta.get(f"{ds}__mouse", {}).get("date", "—")
        rows_m = meta.get(f"{ds}__mouse", {}).get("rows", "—")
        outdated_m = (local_m == "—") or (latest and local_m < latest) or outdated_h
        rows.append({
            "Dataset": ds,
            "Organism": "mouse (orth)",
            "Local snapshot": local_m,
            "Rows": rows_m,
            "Latest archive": latest or "?",
            "Status": "Update available" if outdated_m else "Up to date",
            "_outdated": outdated_m,
            "_ds": ds,
            "_org": "mouse",
        })
    return pd.DataFrame(rows)


def _omnipath_to_mouse(df_human: pd.DataFrame) -> pd.DataFrame:
    """Convert Human OmniPath interactions to Mouse symbols (MGI 1:1).
    Uses source_genesymbol/target_genesymbol; UniProt ID columns are dropped.
    Duplicate (source, target) pairs after conversion are removed
    (decoupler does not tolerate duplicates)."""
    mapping = orth.load_mgi_ortholog_map(direction="human2mouse", mode="1:1")
    if "source_genesymbol" not in df_human.columns:
        df = df_human.copy()
        df["source"] = df["source"].map(mapping)
        df["target"] = df["target"].map(mapping)
    else:
        df = df_human.copy()
        df["source"] = df["source_genesymbol"].map(mapping)
        df["target"] = df["target_genesymbol"].map(mapping)
        df = df.drop(columns=["source_genesymbol", "target_genesymbol"])
    df = df.dropna(subset=["source", "target"])
    # Remove duplicate (source, target) pairs
    # If is_stimulation/is_inhibition exist, OR-combine them before dedup
    if "is_stimulation" in df.columns and "is_inhibition" in df.columns:
        df["is_stimulation"] = df["is_stimulation"].astype(bool)
        df["is_inhibition"] = df["is_inhibition"].astype(bool)
        df = (df.groupby(["source", "target"], as_index=False)
                .agg({c: ('max' if df[c].dtype == bool else 'first')
                      for c in df.columns if c not in ["source", "target"]}))
    else:
        df = df.drop_duplicates(subset=["source", "target"], keep="first").reset_index(drop=True)
    return df


def update_omnipath(progress_cb=None) -> Iterator[Tuple[str, str]]:
    """Fetch outdated OmniPath datasets + auto-convert to Mouse.
    Human is fetched with genesymbols=True -> Mouse is derived via MGI 1:1 ortholog conversion."""
    import omnipath as op
    diff = list_omnipath_diff()
    today = datetime.date.today().strftime("%Y%m%d")
    meta = _omnipath_local_meta()

    _interactions_map = {
        "omnipath":     op.interactions.OmniPath,
        "collectri":    op.interactions.CollecTRI,
        "dorothea":     op.interactions.Dorothea,
        "pathwayextra": op.interactions.PathwayExtra,
        "kinaseextra":  op.interactions.KinaseExtra,
        "ligrecextra":  op.interactions.LigRecExtra,
        "tf_target":    op.interactions.TFtarget,
    }
    # DoRothEA is fetched with all levels A-D + the level column + curation_effort
    _interactions_kwargs = {
        "dorothea": {
            "dorothea_levels": ['A', 'B', 'C', 'D'],
            "fields": ['dorothea_level', 'curation_effort'],
        }
    }

    # Fetch all Human data first (cached for Mouse use)
    human_dfs: dict = {}

    for _, row in diff.iterrows():
        if not row["_outdated"]:
            continue
        ds = row["_ds"]
        org = row["_org"]
        try:
            if org == "human":
                if ds in _interactions_map:
                    extra_kwargs = _interactions_kwargs.get(ds, {})
                    df = _interactions_map[ds].get(organism="human", genesymbols=True, **extra_kwargs)
                elif ds == "annotations":
                    df = op.requests.Annotations.get(force_full_download=True)
                elif ds == "complexes":
                    df = op.requests.Complexes.get()
                    # Some names contain whitespace (e.g. "DCX DET1-COP1") — normalize
                    # at the use site (kept as-is in the parquet for round-trip
                    # compatibility with tools like LIANA/CellChat that display `name`)
                elif ds.startswith("progeny_top"):
                    # PROGENy goes through decoupler (which internally hits omnipathdb)
                    import decoupler as dc
                    top_n = int(ds.replace("progeny_top", ""))
                    df = dc.get_progeny(organism="human", top=top_n)
                else:
                    yield f"{ds}__human", "unsupported dataset"
                    continue
                out_path = os.path.join(OMNIPATH_DIR, f"{ds}__human__{today}.parquet")
                df.to_parquet(out_path, index=False)
                meta[f"{ds}__human"] = {"date": today, "rows": int(len(df)),
                                       "file": os.path.basename(out_path)}
                human_dfs[ds] = df  # keep for Mouse conversion
                yield f"{ds}__human", f"{len(df):,} rows → {os.path.basename(out_path)}"
            else:  # org == "mouse" (interactions family + progeny)
                # Convert from Human data via orthologs (load if not already cached)
                if ds in human_dfs:
                    df_h = human_dfs[ds]
                else:
                    h_path = meta.get(f"{ds}__human", {}).get("file")
                    if h_path:
                        df_h = pd.read_parquet(os.path.join(OMNIPATH_DIR, h_path))
                    elif ds.startswith("progeny_top"):
                        import decoupler as dc
                        top_n = int(ds.replace("progeny_top", ""))
                        df_h = dc.get_progeny(organism="human", top=top_n)
                    else:
                        extra_kwargs = _interactions_kwargs.get(ds, {})
                        df_h = _interactions_map[ds].get(organism="human", genesymbols=True, **extra_kwargs)

                if ds.startswith("progeny_top"):
                    # PROGENy: source = pathway name (no conversion needed), only target via orthologs
                    mapping = orth.load_mgi_ortholog_map("human2mouse", "1:1")
                    df_m = df_h.copy()
                    df_m["target"] = df_m["target"].map(mapping)
                    df_m = df_m.dropna(subset=["target"])
                    # Duplicates: when multiple human genes map to the same mouse gene, keep the one with the largest |weight|
                    df_m["abs_w"] = df_m["weight"].abs()
                    df_m = (df_m.sort_values("abs_w", ascending=False)
                                .drop_duplicates(["source", "target"], keep="first")
                                .drop(columns="abs_w").reset_index(drop=True))
                else:
                    df_m = _omnipath_to_mouse(df_h)
                out_path = os.path.join(OMNIPATH_DIR, f"{ds}__mouse__{today}.parquet")
                df_m.to_parquet(out_path, index=False)
                meta[f"{ds}__mouse"] = {"date": today, "rows": int(len(df_m)),
                                       "file": os.path.basename(out_path),
                                       "converted_from": "human", "method": "MGI 1:1"}
                yield f"{ds}__mouse", f"{len(df_m):,} rows (orth from human) → {os.path.basename(out_path)}"
            if progress_cb:
                progress_cb()
        except Exception as e:
            yield f"{ds}__{org}", f"ERROR {e}"

    with open(OMNIPATH_META, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


# =================================================================
# Overall summary
# =================================================================

def overall_summary() -> dict:
    """Summarize the outdated counts across all 3 sources."""
    s = {}
    try:
        msd = list_msigdb_diff()
        s["msigdb"] = int((msd["Status"] == "Update available").sum())
    except Exception as e:
        s["msigdb"] = f"ERR {e}"
    try:
        ed = list_enrichr_diff()
        s["enrichr"] = int((ed["Status"] == "Update available").sum())
    except Exception as e:
        s["enrichr"] = f"ERR {e}"
    try:
        od = list_omnipath_diff()
        s["omnipath"] = int((od["Status"] == "Update available").sum())
    except Exception as e:
        s["omnipath"] = f"ERR {e}"
    return s


if __name__ == "__main__":
    print("=== Overall ===")
    print(overall_summary())
    print("\n=== mSigDB ===")
    print(list_msigdb_diff().to_string())
    print("\n=== OmniPath ===")
    print(list_omnipath_diff().to_string())
