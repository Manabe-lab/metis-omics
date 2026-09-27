"""
tomtom.py — de novo motif re-annotation (MEME Suite Tomtom)

Matches HOMER/STREME de novo motifs against JASPAR 2026 / HOCOMOCO v14 /
CisBP 3.1 and returns a q-value-ranked list of candidate TFs.
"""

import os
import subprocess

import pandas as pd

from motif_lib.motif_convert import (collect_homer_denovo_motifs, write_meme,
                                     parse_meme_motif_names)
from motif_lib.tf_names import (load_hocomoco_annotation, load_cisbp_annotation,
                                clean_hocomoco_name, normalize_symbol,
                                split_multi_tf)

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(_STREAMLIT_DIR, "db")
MEME_DB_DIR = os.path.join(DB_DIR, "meme_motifs")
_HOME = os.path.expanduser("~")
TOMTOM = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "tomtom")


def available_target_dbs(species="mouse"):
    """Species-appropriate Tomtom target DBs {label: path}"""
    dbs = {
        "JASPAR 2026 CORE vertebrates":
            os.path.join(MEME_DB_DIR, "jaspar2026_vertebrates.meme"),
        f"HOCOMOCO v14 ({species})":
            os.path.join(MEME_DB_DIR, f"hocomoco14_{species}.meme"),
        f"CisBP 3.1 ({species}, incl. Codebook 2026)":
            os.path.join(MEME_DB_DIR, f"cisbp31_{species}.meme"),
    }
    return {k: v for k, v in dbs.items() if os.path.isfile(v)}


def prepare_query_meme(source, out_dir):
    """Convert query motifs to MEME format.

    Args:
        source: a homerResults/ directory, a HOMER .motif file,
                or a MEME-format file (.meme / streme.txt)
    Returns:
        (meme_path, motifs_info: list of dict)
    """
    os.makedirs(out_dir, exist_ok=True)
    meme_path = os.path.join(out_dir, "query_motifs.meme")

    if os.path.isdir(source):
        motifs = collect_homer_denovo_motifs(source)
        if not motifs:
            raise FileNotFoundError(
                f"No de novo motifs (motif*.motif) found in {source}")
        for m in motifs:
            m["alt"] = m["name"].replace(" ", "_")[:80]
        write_meme(motifs, meme_path)
        return meme_path, motifs

    with open(source) as f:
        head = f.read(2048)
    if "MEME version" in head:
        # Already MEME format (including STREME output)
        names = parse_meme_motif_names(source)
        motifs = [{"query_id": k, "name": v or k} for k, v in names.items()]
        return source, motifs

    # HOMER-format .motif file
    from motif_lib.motif_convert import parse_homer_motif_file
    motifs = parse_homer_motif_file(source)
    if not motifs:
        raise ValueError(f"No motifs parsed from {source}")
    for i, m in enumerate(motifs, 1):
        m["query_id"] = f"motif{i}_{m['consensus']}"
        m["alt"] = m["name"].replace(" ", "_")[:80]
    write_meme(motifs, meme_path)
    return meme_path, motifs


def run_tomtom(query_meme, target_dbs, out_dir, thresh=0.5, logger=None):
    """Run Tomtom against each target DB and return a combined DataFrame.

    Args:
        target_dbs: {label: meme_path}
        thresh: q-value threshold (tomtom -thresh)
    Returns:
        DataFrame: query_id, db, target_id, target_name, p, E, q, overlap,
                   orientation
    """
    frames = []
    for label, db_path in target_dbs.items():
        oc = os.path.join(out_dir, "tomtom_" +
                          label.split()[0].lower().replace("/", "_"))
        cmd = [TOMTOM, "-oc", oc, "-thresh", str(thresh), "-no-ssc",
               query_meme, db_path]
        if logger:
            logger.info("Running: " + " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)
        tsv = os.path.join(oc, "tomtom.tsv")
        if res.returncode != 0:
            # If tomtom.tsv exists, treat the run as successful (non-fatal
            # errors such as a missing HTML conversion helper) and continue
            if os.path.isfile(tsv):
                if logger:
                    logger.warning(f"tomtom exited non-zero for {label} "
                                   f"but tomtom.tsv exists — continuing: "
                                   f"{res.stderr[-300:]}")
            else:
                raise RuntimeError(f"tomtom failed for {label}: "
                                   f"{res.stderr[-1000:]}")
        if not os.path.isfile(tsv):
            continue
        df = pd.read_csv(tsv, sep="\t", comment="#")
        if df.empty:
            continue
        df = df.rename(columns={
            "Query_ID": "query_id", "Target_ID": "target_id",
            "p-value": "p", "E-value": "E", "q-value": "q",
            "Overlap": "overlap", "Orientation": "orientation"})
        df["db"] = label
        frames.append(df[["query_id", "db", "target_id", "p", "E", "q",
                          "overlap", "orientation"]])
    if not frames:
        return pd.DataFrame(columns=["query_id", "db", "target_id",
                                     "target_name", "tf_symbols", "p", "E",
                                     "q", "overlap", "orientation"])
    out = pd.concat(frames, ignore_index=True)
    return out


def annotate_targets(df, target_dbs, species="mouse"):
    """Annotate target_id with TF name, gene symbols, family, and source."""
    if df.empty:
        return df
    # id → alt name (from the MEME files)
    alt_names = {}
    for label, path in target_dbs.items():
        alt_names.update(parse_meme_motif_names(path))

    hoco = load_hocomoco_annotation(species)
    cisbp = load_cisbp_annotation(species)

    names, symbols, families, sources = [], [], [], []
    for tid, db in zip(df["target_id"], df["db"]):
        alt = alt_names.get(tid, "")
        family = ""
        source = ""
        if tid in cisbp:
            info = cisbp[tid]
            tfs = info["tfs"]
            name = ",".join(tfs[:3]) + (f"+{len(tfs)-3}" if len(tfs) > 3 else "")
            syms = [normalize_symbol(t, species) for t in tfs]
            family = ";".join(sorted(f for f in info["families"] if f))
            source = ";".join(sorted(info["sources"]))
        elif ".H14CORE." in tid:
            name = tid
            ann = hoco.get(tid, {})
            gene = ann.get("gene_symbol") or clean_hocomoco_name(tid)
            syms = [normalize_symbol(gene, species)]
            family = ann.get("family", "") or ""
            source = "HOCOMOCO v14"
        else:  # JASPAR
            name = alt or tid
            syms = [normalize_symbol(p, species)
                    for p in split_multi_tf(alt)] if alt else []
            source = "JASPAR 2026"
        names.append(name)
        symbols.append(";".join(dict.fromkeys(syms)))
        families.append(family)
        sources.append(source)
    df = df.copy()
    df["target_name"] = names
    df["tf_symbols"] = symbols
    df["family"] = families
    df["source"] = sources
    return df


def reannotate(source, out_dir, species="mouse", thresh=0.5,
               dbs=None, logger=None):
    """One-shot de novo motif re-annotation.

    Returns:
        (results_df, query_motifs_info)
    """
    target_dbs = available_target_dbs(species)
    if dbs:
        target_dbs = {k: v for k, v in target_dbs.items() if k in dbs}
    if not target_dbs:
        raise RuntimeError("No Tomtom target databases found "
                           "(run motif_lib.build_meme_dbs)")
    query_meme, motifs = prepare_query_meme(source, out_dir)
    df = run_tomtom(query_meme, target_dbs, out_dir, thresh=thresh,
                    logger=logger)
    df = annotate_targets(df, target_dbs, species)
    if not df.empty:
        df = df.sort_values(["query_id", "q", "p"]).reset_index(drop=True)
        out_tsv = os.path.join(out_dir, "tomtom_reannotation.tsv")
        df.to_csv(out_tsv, sep="\t", index=False)
    return df, motifs
