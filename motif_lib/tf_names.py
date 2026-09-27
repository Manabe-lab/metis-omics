"""
tf_names.py — normalization of motif names → gene symbols

Harmonizes the TF naming conventions used by each database
(HOCOMOCO / JASPAR / CisBP / HOMER known / ChIP-Atlas / TOBIAS BINDetect)
into species-appropriate gene symbols.
"""

import os
import json
import re

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(_STREAMLIT_DIR, "db")


def normalize_symbol(symbol, species="mouse"):
    """Normalize a gene symbol to the species convention.

    mouse: capitalize first letter, lowercase the rest (JUNB → Junb)
    human: all uppercase (Junb → JUNB)
    """
    s = str(symbol).strip()
    if not s:
        return s
    if species == "human":
        return s.upper()
    return s[0].upper() + s[1:].lower()


def split_multi_tf(name):
    """Split dimer notation (JUN::FOS, AhR:Arnt, etc.) into individual symbols.

    Excludes the "1bp" part of spacing-variant notation like "Pit1+1bp".
    """
    parts = re.split(r"::|:(?!\d)|\+", name)
    return [p.strip() for p in parts
            if p.strip() and not re.match(r"^\d+(\.\d+)?bp$", p.strip())]


# =============================================================================
#  Per-database annotation loaders
# =============================================================================

def load_hocomoco_annotation(species="mouse"):
    """HOCOMOCO v14 annotation jsonl → {motif name: {gene_symbol, family}}"""
    if species == "mouse":
        path = os.path.join(DB_DIR, "hocomoco14", "H14CORE-MOUSE_annotation.jsonl")
        sp_key = "MOUSE"
    else:
        path = os.path.join(DB_DIR, "hocomoco14", "H14CORE_annotation.jsonl")
        sp_key = "HUMAN"
    mapping = {}
    if not os.path.isfile(path):
        return mapping
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = d.get("name", "")
            ml = d.get("masterlist_info") or {}
            sp = (ml.get("species") or {}).get(sp_key) or {}
            gene = sp.get("gene_symbol") or ml.get("tf") or d.get("tf", "")
            mapping[name] = {
                "gene_symbol": gene,
                "family": ml.get("tfclass_family", ""),
            }
    return mapping


def load_cisbp_annotation(species="mouse"):
    """CisBP 3.1 TF_Information.txt → {Motif_ID: {tfs, families, sources, direct}}

    One motif can be linked to multiple TFs (direct D + inferred I).
    """
    sp_dir = "Mus_musculus" if species == "mouse" else "Homo_sapiens"
    path = os.path.join(DB_DIR, "cisbp3.1", sp_dir, "TF_Information.txt")
    mapping = {}
    if not os.path.isfile(path):
        return mapping
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < len(header):
                continue
            mid = fields[idx["Motif_ID"]]
            if mid == "." or not mid:
                continue
            d = mapping.setdefault(mid, {"tfs": [], "families": set(),
                                         "sources": set(), "direct": False})
            tf = fields[idx["TF_Name"]]
            status = fields[idx["TF_Status"]]
            if tf and tf not in d["tfs"]:
                # put direct (D) TFs first
                if status == "D":
                    d["tfs"].insert(0, tf)
                else:
                    d["tfs"].append(tf)
            if status == "D":
                d["direct"] = True
            d["families"].add(fields[idx["Family_Name"]])
            d["sources"].add(fields[idx["MSource_Identifier"]])
    return mapping


def clean_homer_known_name(motif_name):
    """Extract the TF part from a HOMER known motif name.

    Examples: "AP-1(bZIP)/ThioMac-PU.1-ChIP-Seq(GSE21512)/Homer" → "AP-1"
              "CTCF(Zf)/CD4+-CTCF-ChIP-Seq(Barski_et_al.)/Homer" → "CTCF"
    """
    base = motif_name.split("/")[0]
    m = re.match(r"^([^(]+)", base)
    return (m.group(1) if m else base).strip()


def clean_hocomoco_name(motif_name):
    """HOCOMOCO motif name → TF abbreviation  e.g. AHR.H14CORE.0.P.B → AHR"""
    return motif_name.split(".")[0]


def clean_bindetect_name(motif_name, species="mouse"):
    """TOBIAS BINDetect motif name → list of symbols.

    Handles both JASPAR-style "Runx1_MA0002.3" and HOCOMOCO-style
    "AHR.H14CORE.0.P.B" names.
    """
    name = re.sub(r"_MA\d+\.\d+$", "", motif_name)
    if ".H14CORE." in name or ".H13CORE." in name:
        name = clean_hocomoco_name(name)
    return [normalize_symbol(p, species) for p in split_multi_tf(name)]
