"""
integrate.py — TF Evidence Integrator

Normalizes the results of each analysis to TF (gene symbol) level and
merges them into a single table:
    - HOMER known motif enrichment (knownResults.txt)
    - Tomtom de novo re-annotation (output of tomtom.reannotate)
    - ChIP-Atlas overlap enrichment (output of chipatlas.enrich)
    - TOBIAS BINDetect (bindetect_results.txt)
    - RNA expression table (any TSV/CSV)

No arbitrary composite score is computed. The statistics of each line of
evidence are shown side by side; only the evidence count (number of
significant lines of evidence) is added as an auxiliary column.
"""

import re

import numpy as np
import pandas as pd

from motif_lib.tf_names import (normalize_symbol, split_multi_tf,
                                clean_homer_known_name, clean_bindetect_name)

HOMER_Q_SIG = 0.05
TOMTOM_Q_SIG = 0.05
CHIPATLAS_Q_SIG = 0.05
TOBIAS_P_SIG = 0.05


# =============================================================================
#  Per-evidence parsers → DataFrame(tf, ...)
# =============================================================================

def parse_homer_known(known_results_txt, species="mouse"):
    """knownResults.txt → best row per TF (log_p, q)"""
    df = pd.read_csv(known_results_txt, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    name_col = df.columns[0]          # "Motif Name"
    logp_col = "Log P-value"
    q_col = next((c for c in df.columns if c.lower().startswith("q-value")),
                 None)
    rows = []
    for _, r in df.iterrows():
        base = clean_homer_known_name(str(r[name_col]))
        for sym in split_multi_tf(base):
            rows.append((normalize_symbol(sym, species),
                         float(r[logp_col]),
                         float(r[q_col]) if q_col else np.nan,
                         str(r[name_col])))
    out = pd.DataFrame(rows, columns=["tf", "homer_log_p", "homer_q",
                                      "homer_motif"])
    if out.empty:
        return out
    return (out.sort_values("homer_log_p")
               .groupby("tf", as_index=False).first())


def parse_tomtom(tomtom_df, species="mouse"):
    """tomtom.reannotate output → best match per TF (q, query motif)"""
    if tomtom_df is None or len(tomtom_df) == 0:
        return pd.DataFrame(columns=["tf", "tomtom_q", "tomtom_query",
                                     "tomtom_target"])
    if isinstance(tomtom_df, str):
        tomtom_df = pd.read_csv(tomtom_df, sep="\t")
    rows = []
    for _, r in tomtom_df.iterrows():
        syms = str(r.get("tf_symbols", "") or "")
        for sym in syms.split(";"):
            if sym:
                rows.append((normalize_symbol(sym, species), float(r["q"]),
                             str(r["query_id"]), str(r["target_id"])))
    out = pd.DataFrame(rows, columns=["tf", "tomtom_q", "tomtom_query",
                                      "tomtom_target"])
    if out.empty:
        return out
    return (out.sort_values("tomtom_q")
               .groupby("tf", as_index=False).first())


def parse_chipatlas(tf_df, species="mouse"):
    """TF summary table from chipatlas.enrich → normalized TF symbols"""
    if tf_df is None or len(tf_df) == 0:
        return pd.DataFrame(columns=["tf", "chipatlas_q", "chipatlas_fe",
                                     "chipatlas_n_sig", "chipatlas_cells"])
    if isinstance(tf_df, str):
        tf_df = pd.read_csv(tf_df, sep="\t")
    if "is_tf" in tf_df.columns:
        tf_df = tf_df[tf_df["is_tf"]]
    out = pd.DataFrame({
        "tf": [normalize_symbol(t, species) for t in tf_df["tf"]],
        "chipatlas_q": tf_df["best_q"].astype(float),
        "chipatlas_fe": tf_df["best_fold_enrichment"].astype(float),
        "chipatlas_n_sig": tf_df["n_srx_sig"].astype(int),
        "chipatlas_cells": tf_df["top_cell_types"].fillna(""),
    })
    return (out.sort_values("chipatlas_q")
               .groupby("tf", as_index=False).first())


def parse_bindetect(bindetect_txt, species="mouse"):
    """TOBIAS bindetect_results.txt → best row per TF (change, p)"""
    df = pd.read_csv(bindetect_txt, sep="\t")
    change_col = next((c for c in df.columns if c.endswith("_change")), None)
    p_col = next((c for c in df.columns if c.endswith("_pvalue")), None)
    if change_col is None or p_col is None:
        return pd.DataFrame(columns=["tf", "tobias_change", "tobias_p",
                                     "tobias_motif"])
    name_col = "name" if "name" in df.columns else df.columns[0]
    rows = []
    for _, r in df.iterrows():
        for sym in clean_bindetect_name(str(r[name_col]), species):
            rows.append((sym, float(r[change_col]), float(r[p_col]),
                         str(r[name_col])))
    out = pd.DataFrame(rows, columns=["tf", "tobias_change", "tobias_p",
                                      "tobias_motif"])
    if out.empty:
        return out
    return (out.sort_values("tobias_p")
               .groupby("tf", as_index=False).first())


def parse_rna(rna_table, gene_col=None, value_cols=None, species="mouse"):
    """RNA expression/DE table → per TF. If gene_col is omitted, the first
    column is used.

    value_cols: numeric columns to keep (default: auto-detect
    log2FC / padj / baseMean style columns)
    """
    if isinstance(rna_table, str):
        sep = "," if rna_table.endswith(".csv") else "\t"
        df = pd.read_csv(rna_table, sep=sep)
    else:
        df = rna_table.copy()
    if gene_col is None:
        gene_col = df.columns[0]
    if value_cols is None:
        pats = [r"log2.*fold|log2fc|logfc", r"padj|adj.*p|fdr|q.?value",
                r"basemean|mean|tpm|cpm|expr"]
        value_cols = []
        for pat in pats:
            for c in df.columns:
                if c != gene_col and re.search(pat, c, re.I) \
                        and c not in value_cols:
                    value_cols.append(c)
                    break
    out = pd.DataFrame({"tf": [normalize_symbol(g, species)
                               for g in df[gene_col].astype(str)]})
    for c in value_cols:
        out["rna_" + c] = pd.to_numeric(df[c], errors="coerce").values
    return out.groupby("tf", as_index=False).first()


# =============================================================================
#  Integration
# =============================================================================

def integrate(homer=None, tomtom=None, chipatlas=None, tobias=None, rna=None):
    """Outer-join the evidence DataFrames and add the evidence count.

    Each argument is the output of one of the parse_* functions above
    (a DataFrame with a tf column).
    Returns: merged DataFrame (sorted by n_evidence desc → each q asc)
    """
    frames = [df for df in (homer, tomtom, chipatlas, tobias)
              if df is not None and len(df) > 0]
    if not frames:
        return pd.DataFrame()
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="tf", how="outer")
    # RNA does not add rows; it only annotates TFs that have other evidence
    if rna is not None and len(rna) > 0:
        merged = merged.merge(rna, on="tf", how="left")

    def _sig(col, thresh, less=True):
        if col not in merged.columns:
            return pd.Series(False, index=merged.index)
        v = pd.to_numeric(merged[col], errors="coerce")
        return (v < thresh) if less else (v > thresh)

    ev = pd.DataFrame({
        "motif (HOMER known)": _sig("homer_q", HOMER_Q_SIG),
        "motif (de novo/Tomtom)": _sig("tomtom_q", TOMTOM_Q_SIG),
        "occupancy (ChIP-Atlas)": _sig("chipatlas_q", CHIPATLAS_Q_SIG),
        "footprint (TOBIAS)": _sig("tobias_p", TOBIAS_P_SIG),
    })
    merged["n_evidence"] = ev.sum(axis=1).astype(int)
    for col in ev.columns:
        merged["ev_" + col.split(" ")[0] + "_" +
               re.sub(r"[^\w]", "", col.split("(")[1])] = ev[col]

    sort_cols = ["n_evidence"]
    ascending = [False]
    for c in ("chipatlas_q", "homer_q", "tomtom_q", "tobias_p"):
        if c in merged.columns:
            sort_cols.append(c)
            ascending.append(True)
    merged = merged.sort_values(sort_cols, ascending=ascending,
                                na_position="last").reset_index(drop=True)
    return merged
