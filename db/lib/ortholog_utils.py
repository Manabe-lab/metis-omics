"""MGI ortholog mapping utilities.

Data source: MGI HOM_MouseHumanSequence.rpt
- Official authority (Mouse Genome Informatics)
- Updated quarterly

Main functions:
- load_mgi_ortholog_map(direction, mode): get the mapping dict
- convert_gene_set(genes, direction, mode): convert a gene list
- convert_gmt_file(in_path, out_path, direction, mode): convert a GMT file
"""
from __future__ import annotations
import os
from functools import lru_cache
from typing import Dict, Set, Iterable, List, Union

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "data")
MGI_FILE = os.path.join(DATA_DIR, "HOM_MouseHumanSequence.rpt")


def _build_groups(orthologs: pd.DataFrame, src_col: str, tgt_col: str) -> Dict[str, Set[str]]:
    groups: Dict[str, Set[str]] = {}
    for src, tgt in zip(orthologs[src_col], orthologs[tgt_col]):
        groups.setdefault(src, set()).add(tgt)
    return groups


@lru_cache(maxsize=8)
def load_mgi_ortholog_map(direction: str = "human2mouse",
                          mode: str = "1:1") -> Dict[str, Union[str, Set[str]]]:
    """Return the MGI ortholog mapping.

    Args:
        direction: "human2mouse" or "mouse2human"
        mode: "1:1" (same-name priority + unambiguous reverse) or "1:all" (all orthologs)

    Returns:
        dict[src_symbol, tgt_symbol] (1:1) or dict[src_symbol, set(tgt_symbols)] (1:all)
    """
    if not os.path.isfile(MGI_FILE):
        raise FileNotFoundError(f"MGI ortholog file not found: {MGI_FILE}")
    df = pd.read_csv(MGI_FILE, sep="\t")
    human_rows = df[df["Common Organism Name"] == "human"][["DB Class Key", "Symbol"]] \
        .rename(columns={"Symbol": "human"})
    mouse_rows = df[df["Common Organism Name"] == "mouse, laboratory"][["DB Class Key", "Symbol"]] \
        .rename(columns={"Symbol": "mouse"})
    orth = human_rows.merge(mouse_rows, on="DB Class Key")

    if direction == "human2mouse":
        src_col, tgt_col = "human", "mouse"
    elif direction == "mouse2human":
        src_col, tgt_col = "mouse", "human"
    else:
        raise ValueError(f"unknown direction: {direction}")

    groups = _build_groups(orth, src_col, tgt_col)

    if mode == "1:all":
        return groups

    # mode == "1:1" with same-name priority + unambiguous reverse
    result: Dict[str, str] = {}
    for src, targets in groups.items():
        if len(targets) == 1:
            result[src] = next(iter(targets))
            continue
        same_name = [t for t in targets if t.upper() == src.upper()]
        if same_name:
            result[src] = same_name[0]
            continue
        for t in targets:
            reverse_srcs = [s for s, ts in groups.items() if t in ts]
            if len(reverse_srcs) == 1:
                result[src] = t
                break
    return result


def convert_gene_set(genes: Iterable[str],
                     direction: str = "human2mouse",
                     mode: str = "1:1") -> List[str]:
    """Convert a gene set via orthologs.

    1:1 -> one match per src (dropped if none)
    1:all -> union of multiple candidates per src
    """
    mapping = load_mgi_ortholog_map(direction=direction, mode=mode)
    out: Set[str] = set()
    for g in genes:
        v = mapping.get(g)
        if v is None:
            continue
        if isinstance(v, (set, frozenset, list, tuple)):
            out.update(v)
        else:
            out.add(v)
    # Deduplicate while preserving original order
    seen, ordered = set(), []
    for g in genes:
        v = mapping.get(g)
        if v is None:
            continue
        items = v if isinstance(v, (set, frozenset, list, tuple)) else (v,)
        for item in items:
            if item in out and item not in seen:
                seen.add(item)
                ordered.append(item)
    return ordered


def convert_gmt_file(in_path: str, out_path: str,
                     direction: str = "human2mouse",
                     mode: str = "1:1",
                     min_size: int = 2) -> dict:
    """Convert an entire GMT file via orthologs.

    Enrichr's weighted format (`gene,score`) is looked up using only the gene
    part; the score is re-attached after conversion (only for 1:1; 1:all
    drops the score since it is no longer well-defined).

    Args:
        in_path: input GMT
        out_path: output GMT
        min_size: gene sets with fewer converted genes than this are discarded

    Returns:
        {"converted": N, "skipped_too_small": M, "total_in": K}
    """
    mapping = load_mgi_ortholog_map(direction=direction, mode=mode)
    is_one_to_many = mode == "1:all"

    n_in, n_out, n_skip = 0, 0, 0
    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            n_in += 1
            term, desc, *tokens = parts
            converted: Set[str] = set()
            for tok in tokens:
                # Enrichr weighted format: "GENE,score"
                if "," in tok:
                    gene_name, _, score = tok.partition(",")
                else:
                    gene_name, score = tok, ""
                gene_name = gene_name.strip()
                if not gene_name:
                    continue
                v = mapping.get(gene_name)
                if v is None:
                    continue
                if is_one_to_many:
                    # Score cannot be assigned when 1 src maps to many tgt -> drop
                    converted.update(v)
                else:
                    if score:
                        converted.add(f"{v},{score}")
                    else:
                        converted.add(v)
            if len(converted) < min_size:
                n_skip += 1
                continue
            fout.write("\t".join([term, desc, *sorted(converted)]) + "\n")
            n_out += 1
    return {"total_in": n_in, "converted": n_out, "skipped_too_small": n_skip}


if __name__ == "__main__":
    # Sanity test
    h2m = load_mgi_ortholog_map("human2mouse", "1:1")
    print(f"human2mouse 1:1: {len(h2m)} entries")
    # Common gene tests
    for g in ["TP53", "BRCA1", "MYC", "EGFR", "CDKN2A"]:
        print(f"  {g} -> {h2m.get(g)}")
    h2m_all = load_mgi_ortholog_map("human2mouse", "1:all")
    print(f"\nhuman2mouse 1:all: {len(h2m_all)} entries")
