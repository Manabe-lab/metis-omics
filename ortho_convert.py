"""Shared mouse<->human ortholog symbol conversion.

Symbol-level conversion with a selectable method (ortholog table).
Used by:
- pages/mouse-human-updated.py  (Mouse-Human Gene Conversion Tool)
- pages/geneformer_analysis.py  (use human Geneformer on mouse data via orthologs)

All paths are resolved relative to this file so the module works from any
installation directory.

Conversion logic is faithfully carried over from the existing apps:
- MGI 1:1: MGI (Jackson Lab) curated ortholog table (HOM_MouseHumanSequence.rpt,
  quarterly updated). Many-to-many is resolved by same-name priority, which
  natively yields the functional immunology mappings (Ccl2->CCL2 etc.) without a
  hand-curated "corrected" table. Delegated to db/lib/ortholog_utils.py.
- in-house: mouse2human.dic / human2mouse.dic (one-to-all; kept only when
  the ortholog is unambiguous, i.e. the set has exactly one element).
- NichenetR (v1/v2, original/corrected): NCBI Entrez-based phylogenetic
  ortholog mapping. Ambiguous mouse genes are resolved by same-name priority
  (symbol == symbol_mouse.upper()).
- Consensus (original/corrected): HomoloGene + Ensembl Compara consensus,
  one-to-one table with mouse_symbol / human_symbol columns.
"""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from typing import Dict, List, Optional

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "data")
NICHENET_DIR = os.path.join(_THIS_DIR, "db", "nichenetr.db")

# Ordered list of method labels (MGI 1:1 first = recommended default)
CONVERSION_METHODS: List[str] = [
    "MGI 1:1",
    "in-house",
    "NichenetR v1 (original)",
    "NichenetR v1 (corrected)",
    "NichenetR v2 (original)",
    "NichenetR v2 (corrected)",
    "Consensus (original)",
    "Consensus (corrected)",
]

# method label -> (nichenetr file path, separator)
_NICHENET_FILES = {
    "NichenetR v1 (original)": (os.path.join(NICHENET_DIR, "geneinfo_human.tsv"), "\t"),
    "NichenetR v1 (corrected)": (os.path.join(NICHENET_DIR, "nichenetr_geneinfo_human_corrected.csv"), ","),
    "NichenetR v2 (original)": (os.path.join(NICHENET_DIR, "geneinfo_2022.tsv"), "\t"),
    "NichenetR v2 (corrected)": (os.path.join(NICHENET_DIR, "nichenetr_geneinfo_2022_corrected.csv"), ","),
}

# method label -> consensus one-to-one csv path
_CONSENSUS_FILES = {
    "Consensus (original)": os.path.join(DATA_DIR, "consensus_orthologs_one_to_one.csv"),
    "Consensus (corrected)": os.path.join(DATA_DIR, "consensus_orthologs_one_to_one_corrected.csv"),
}

_INHOUSE_M2H = os.path.join(DATA_DIR, "mouse2human.dic")
_INHOUSE_H2M = os.path.join(DATA_DIR, "human2mouse.dic")
_MGI_FILE = os.path.join(DATA_DIR, "HOM_MouseHumanSequence.rpt")
_LIB_DIR = os.path.join(_THIS_DIR, "db", "lib")


def _load_mgi(direction: str) -> Dict[str, str]:
    """Load MGI 1:1 ortholog map via the shared db/lib/ortholog_utils.py."""
    import sys
    if _LIB_DIR not in sys.path:
        sys.path.insert(0, _LIB_DIR)
    import ortholog_utils
    return ortholog_utils.load_mgi_ortholog_map(direction=direction, mode="1:1")


def _method_file_exists(method: str) -> bool:
    if method == "MGI 1:1":
        return os.path.exists(_MGI_FILE)
    if method == "in-house":
        return os.path.exists(_INHOUSE_M2H) and os.path.exists(_INHOUSE_H2M)
    if method in _NICHENET_FILES:
        return os.path.exists(_NICHENET_FILES[method][0])
    if method in _CONSENSUS_FILES:
        return os.path.exists(_CONSENSUS_FILES[method])
    return False


def available_methods() -> List[str]:
    """Return the conversion methods whose backing files actually exist."""
    return [m for m in CONVERSION_METHODS if _method_file_exists(m)]


def _inhouse_map(path: str) -> Dict[str, str]:
    """Load an in-house one-to-all pickle and keep unambiguous mappings only."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, (set, frozenset, list, tuple)):
            if len(v) == 1:
                out[k] = next(iter(v))
            # ambiguous (>1 ortholog) -> drop for a deterministic 1:1 mapping
        elif v:
            out[k] = v
    return out


def _nichenet_df(method: str) -> pd.DataFrame:
    path, sep = _NICHENET_FILES[method]
    return pd.read_csv(path, sep=sep)


def _nichenet_processed(geneinfo: pd.DataFrame) -> pd.DataFrame:
    """Resolve ambiguous mouse genes by same-name priority (nichenetr logic)."""
    counts = geneinfo.dropna().groupby("symbol_mouse").size().reset_index(name="count")
    unambiguous = counts.query("count < 2")["symbol_mouse"].tolist()
    ambiguous = counts.query("count >= 2")["symbol_mouse"].tolist()
    ambiguous_solved = geneinfo[
        (geneinfo["symbol_mouse"].isin(ambiguous))
        & (geneinfo["symbol"] == geneinfo["symbol_mouse"].str.upper())
    ]
    return pd.concat(
        [geneinfo[geneinfo["symbol_mouse"].isin(unambiguous)], ambiguous_solved]
    ).dropna()


@lru_cache(maxsize=16)
def load_mouse2human_map(method: str) -> Dict[str, str]:
    """Return dict[mouse_symbol -> human_symbol] for the given method."""
    if method == "MGI 1:1":
        return _load_mgi("mouse2human")
    if method == "in-house":
        return _inhouse_map(_INHOUSE_M2H)
    if method in _NICHENET_FILES:
        proc = _nichenet_processed(_nichenet_df(method))
        return dict(zip(proc["symbol_mouse"], proc["symbol"]))
    if method in _CONSENSUS_FILES:
        df = pd.read_csv(_CONSENSUS_FILES[method])
        return dict(zip(df["mouse_symbol"], df["human_symbol"]))
    raise ValueError(f"unknown conversion method: {method}")


@lru_cache(maxsize=16)
def load_human2mouse_map(method: str) -> Dict[str, str]:
    """Return dict[human_symbol -> mouse_symbol] for the given method."""
    if method == "MGI 1:1":
        return _load_mgi("human2mouse")
    if method == "in-house":
        return _inhouse_map(_INHOUSE_H2M)
    if method in _NICHENET_FILES:
        proc = _nichenet_processed(_nichenet_df(method))
        return dict(zip(proc["symbol"], proc["symbol_mouse"]))
    if method in _CONSENSUS_FILES:
        df = pd.read_csv(_CONSENSUS_FILES[method])
        return dict(zip(df["human_symbol"], df["mouse_symbol"]))
    raise ValueError(f"unknown conversion method: {method}")


def convert_mouse_to_human_symbols(
    symbols, method: str = "Consensus (corrected)"
) -> List[Optional[str]]:
    """Convert mouse gene symbols to human symbols (None where unmapped)."""
    m = load_mouse2human_map(method)
    return [m.get(s, None) for s in symbols]


def convert_human_to_mouse_symbols(
    symbols, method: str = "Consensus (corrected)"
) -> List[Optional[str]]:
    """Convert human gene symbols to mouse symbols (None where unmapped)."""
    m = load_human2mouse_map(method)
    return [m.get(s, None) for s in symbols]


if __name__ == "__main__":
    print("Available methods:", available_methods())
    tests = ["Ccl2", "Ccl3", "Cxcl1", "Actb", "Il6", "Trp53", "Nnt"]
    for method in available_methods():
        m = load_mouse2human_map(method)
        conv = convert_mouse_to_human_symbols(tests, method)
        print(f"\n[{method}] size={len(m)}")
        for g, c in zip(tests, conv):
            print(f"  {g:8s} -> {c}")
