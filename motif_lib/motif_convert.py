"""
motif_convert.py — motif format conversion (HOMER / CisBP / MEME)

No statistics are computed here. PWM reading/writing and format
conversion only.
"""

import os
import re
import glob


# =============================================================================
#  Parsers
# =============================================================================

def parse_homer_motif_file(path):
    """Parse a HOMER-format .motif file.

    HOMER format:
        >CONSENSUS<TAB>NAME<TAB>logOddsThreshold[<TAB>...]
        A C G T probabilities (one row per position)

    Returns:
        list of dict(name, consensus, matrix)  matrix: list of [pA,pC,pG,pT]
    """
    motifs = []
    cur = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith(">"):
                if cur and cur["matrix"]:
                    motifs.append(cur)
                fields = line[1:].split("\t")
                consensus = fields[0] if fields else ""
                name = fields[1] if len(fields) > 1 else consensus
                cur = {"name": name, "consensus": consensus, "matrix": []}
            else:
                if cur is None:
                    continue
                vals = line.split()
                if len(vals) >= 4:
                    try:
                        row = [float(v) for v in vals[:4]]
                    except ValueError:
                        continue
                    cur["matrix"].append(row)
    if cur and cur["matrix"]:
        motifs.append(cur)
    return motifs


def parse_cisbp_pwm_file(path):
    """Parse a CisBP PWM file (TSV with Pos A C G T columns).

    Returns:
        list of [pA,pC,pG,pT]; [] if the PWM is empty
    """
    matrix = []
    with open(path) as f:
        header = f.readline()
        if not header.strip():
            return []
        for line in f:
            vals = line.split()
            if len(vals) >= 5:
                try:
                    matrix.append([float(v) for v in vals[1:5]])
                except ValueError:
                    continue
    return matrix


def collect_homer_denovo_motifs(homer_results_dir):
    """Collect de novo motifs from HOMER's homerResults/ output directory.

    Only motif1.motif, motif2.motif ... (similar/RV variants excluded).

    Returns:
        list of dict(name, consensus, matrix, rank, file)
    """
    out = []
    pat = re.compile(r"^motif(\d+)\.motif$")
    for fp in sorted(glob.glob(os.path.join(homer_results_dir, "motif*.motif"))):
        m = pat.match(os.path.basename(fp))
        if not m:
            continue
        rank = int(m.group(1))
        for mot in parse_homer_motif_file(fp):
            mot["rank"] = rank
            mot["file"] = fp
            # de novo names look like "1-ATGCATGC,BestGuess:..." → use a stable query ID
            mot["query_id"] = f"denovo_motif{rank}"
            out.append(mot)
            break  # one motif per file (first entry only)
    out.sort(key=lambda x: x["rank"])
    return out


# =============================================================================
#  MEME format writer
# =============================================================================

MEME_HEADER = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

"""


def _clean_row(row):
    """Clean a probability row: clip negatives + renormalize"""
    row = [max(0.0, v) for v in row]
    s = sum(row)
    if s <= 0:
        return [0.25, 0.25, 0.25, 0.25]
    return [v / s for v in row]


def write_meme(motifs, out_path, nsites=20):
    """Write a list of motifs in MEME minimal format.

    Args:
        motifs: list of dict(query_id or name, matrix, [alt])
    """
    with open(out_path, "w") as f:
        f.write(MEME_HEADER)
        for mot in motifs:
            mid = mot.get("query_id") or mot["name"]
            alt = mot.get("alt", "")
            w = len(mot["matrix"])
            if w == 0:
                continue
            f.write(f"MOTIF {mid} {alt}".rstrip() + "\n")
            f.write(f"letter-probability matrix: alength= 4 w= {w} "
                    f"nsites= {nsites} E= 0\n")
            for row in mot["matrix"]:
                r = _clean_row(row)
                f.write(" {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*r))
            f.write("\n")
    return out_path


def parse_meme_motif_names(meme_path):
    """Return a dict of MOTIF id → alt name from a MEME file."""
    names = {}
    with open(meme_path) as f:
        for line in f:
            if line.startswith("MOTIF"):
                parts = line.split()
                if len(parts) >= 2:
                    names[parts[1]] = parts[2] if len(parts) > 2 else ""
    return names
