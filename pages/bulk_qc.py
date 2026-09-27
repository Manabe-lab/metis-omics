"""
Bulk RNA-seq QC — aggregate and visualize STAR / featureCounts / fastp QC reports

Parses the following files produced by the Fastq2RNA pipeline (`Fastq2RNA.py`)
and builds a sample x metric QC table:
  - STAR `Log.final.out`        : mapping rate, mismatch rate, …
  - featureCounts `*.summary`   : per-reason read counts for Assigned / Unassigned_*
  - fastp `*.json` (optional)   : before/after total reads, Q20/Q30, adapter trimming

Combines metrics from multiple samples into a single table, visualizes them
with heatmaps / bar plots, and flags samples with threshold-based warnings.
Manual covariates (RIN, mito%, etc.) can be merged in, and the result exported
as a TSV that can be fed directly into the "Add additional covariates" field
of `DE_count.py`.

The UI has a 6-tab layout (STAR / featureCounts / fastp / Gene category /
Outlier / Summary & Export). Includes gene-category QC (ribo/mito/rRNA/Hb/
top-N %) and PCA-Mahalanobis multivariate outlier detection.
"""

import os
import re
import io
import json
import time
import zipfile
import tempfile
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from helper_func import (mk_temp_dir, clear_old_directories, clear_old_files,
                          guess_species_from_genes)


st.set_page_config(page_title="Bulk RNA-seq QC", page_icon="🧫", layout="wide")
st.title("Bulk RNA-seq QC")
st.caption("Aggregate STAR / featureCounts / fastp QC reports and generate a "
           "QC table usable as covariates on the \"DESeq2 etc\" differential "
           "expression page")

st.markdown("""
**What this page does** — evaluate sample quality across the board from
fastq2rna results, from spotting samples that should be excluded from the
analysis to building covariates for statistical correction.

- **STAR / featureCounts / fastp tabs**: compare each tool's QC metrics (mapping rate, read assignment, Q30, etc.) across all samples via heatmaps and bar plots (with threshold-based warnings)
- **Gene category tab**: compute ribosomal / mitochondrial / rRNA / hemoglobin gene fractions and top-N gene concentration from the count matrix (detect high mito% = cell death, high Hb% = blood contamination, etc.)
- **Outlier tab**: multivariate outlier detection via PCA + Mahalanobis distance (catches samples that look normal on any single metric but stand out overall)
- **Summary & Export tab**: merge in manual covariates such as RIN and export a TSV that can be fed directly into "Add additional covariates" on the "DESeq2 etc" differential expression page
  (for correction in human samples or multi-batch experiments with large quality variation. For homogeneous standard experiments, QC review and outlier exclusion alone are usually sufficient — see the Summary & Export tab help for details)
""")


# =============================================================================
#  Parsers
# =============================================================================

# Keys retained as QC from STAR's Log.final.out (key → output column name).
# For "%" fields, the parser strips the "%" and converts to float.
# Reference: STAR manual §6.4 "Log.final.out".
_STAR_KEYMAP = {
    "Number of input reads":                          "input_reads",
    "Uniquely mapped reads number":                   "uniq_mapped",
    "Uniquely mapped reads %":                        "uniq_mapped_pct",
    "Number of reads mapped to multiple loci":        "multi_mapped",
    "% of reads mapped to multiple loci":             "multi_mapped_pct",
    "Number of reads mapped to too many loci":        "many_loci",
    "% of reads mapped to too many loci":             "many_loci_pct",
    "Number of reads unmapped: too many mismatches":  "unmap_mm",
    "% of reads unmapped: too many mismatches":       "unmap_mm_pct",
    "Number of reads unmapped: too short":            "unmap_short",
    "% of reads unmapped: too short":                 "unmap_short_pct",
    "Number of reads unmapped: other":                "unmap_other",
    "% of reads unmapped: other":                     "unmap_other_pct",
    "Mismatch rate per base, %":                      "mismatch_rate_pct",
    "Deletion rate per base":                         "deletion_rate_pct",
    "Insertion rate per base":                        "insertion_rate_pct",
    "Average input read length":                      "avg_input_read_len",
    "Average mapped length":                          "avg_mapped_len",
    "% of chimeric reads":                            "chimeric_pct",
}


def _to_num(s):
    """Convert a STAR value string to float (NaN-safe).
    Handles '`-nan%`', '0.00%', '12,345', etc.
    """
    if s is None:
        return np.nan
    s = s.strip()
    if s == "" or s.lower().startswith("-nan") or s.lower() == "nan":
        return np.nan
    s = s.rstrip('%').replace(',', '').strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_star_log(text, sample_name):
    """Parse a single STAR `Log.final.out` file into a dict.
    text is the file content (string); sample_name is decided by the caller.
    """
    rec = {"sample": sample_name}
    for line in text.splitlines():
        # STAR format: `   key | value`  (leading whitespace + `|` separator)
        if "|" not in line:
            continue
        key, val = line.split("|", 1)
        key = key.strip()
        if key in _STAR_KEYMAP:
            rec[_STAR_KEYMAP[key]] = _to_num(val)

    # Derived metric: unmapped_pct = mm + short + other (STAR doesn't report an aggregate)
    unm_parts = [rec.get("unmap_mm_pct"), rec.get("unmap_short_pct"),
                 rec.get("unmap_other_pct")]
    if any(pd.notna(v) for v in unm_parts):
        rec["unmapped_pct"] = float(np.nansum(unm_parts))
    else:
        rec["unmapped_pct"] = np.nan

    # mapping_pct = unique + multi (matches STAR's own definition of "mapped".
    # too-many-loci is part of "multi" in STAR's model but counted separately in Log.final.out)
    map_parts = [rec.get("uniq_mapped_pct"), rec.get("multi_mapped_pct")]
    if any(pd.notna(v) for v in map_parts):
        rec["mapping_pct"] = float(np.nansum(map_parts))
    else:
        rec["mapping_pct"] = np.nan

    return rec


def parse_fc_summary(text, single_sample_name=None):
    """Parse a featureCounts `.summary` file.

    format:
        Status  <bam1>  <bam2>  ...
        Assigned  123  456
        Unassigned_NoFeatures  ...
        Unassigned_MultiMapping  ...
        ...

    Since the pipeline runs featureCounts once for all samples together, a
    single file often contains multiple columns (Fastq2RNA.py L623-631).
    Column names have suffixes like `_Aligned.sortedByCoord.out.bam` stripped
    off to derive the sample name.

    For the 1-sample-1-file case (per-sample summary), single_sample_name can
    override the column name, but normally the sample name is derived
    automatically from the column name.

    Returns:
        list[dict]: one dict per sample (sample, fc_* keys)
    """
    df = pd.read_csv(io.StringIO(text), sep="\t", index_col=0)
    # column name = BAM path → basename, strip suffix
    new_cols = []
    for c in df.columns:
        b = os.path.basename(str(c))
        # strip common suffixes
        for suf in (".sortedByCoord.out.bam", "_Aligned.sortedByCoord.out.bam",
                    "Aligned.sortedByCoord.out.bam", ".bam", ".sam"):
            if b.endswith(suf):
                b = b[: -len(suf)]
                break
        # strip STAR's `_`-delimited suffix (e.g. `sample_Aligned`)
        b = re.sub(r"_?Aligned$", "", b)
        new_cols.append(b)
    df.columns = new_cols
    if single_sample_name is not None and df.shape[1] == 1:
        df.columns = [single_sample_name]

    records = []
    for sname in df.columns:
        col = df[sname]
        total = col.sum()
        assigned = float(col.get("Assigned", np.nan))
        rec = {
            "sample":                  sname,
            "fc_assigned":             assigned,
            "fc_total":                float(total),
            "fc_assigned_pct":         (100.0 * assigned / total) if total else np.nan,
            "fc_unassigned_multimap":  float(col.get("Unassigned_MultiMapping", 0)),
            "fc_unassigned_nofeature": float(col.get("Unassigned_NoFeatures", 0)),
            "fc_unassigned_ambig":     float(col.get("Unassigned_Ambiguity", 0)),
            "fc_unassigned_unmapped":  float(col.get("Unassigned_Unmapped", 0)),
            "fc_unassigned_dup":       float(col.get("Unassigned_Duplicate", 0)),
            "fc_unassigned_mapqual":   float(col.get("Unassigned_MappingQuality", 0)),
        }
        records.append(rec)
    return records


def parse_fastp_json(obj, sample_name):
    """Convert a single fastp JSON into a dict. obj is the already-loaded
    (json.load'd) dict. Canonical keys: `summary.before_filtering`,
    `summary.after_filtering`, `adapter_cutting`, `filtering_result`.
    """
    rec = {"sample": sample_name}
    summary = obj.get("summary", {})
    bf = summary.get("before_filtering", {})
    af = summary.get("after_filtering", {})
    rec["fp_total_reads_before"] = float(bf.get("total_reads", np.nan))
    rec["fp_total_reads_after"]  = float(af.get("total_reads", np.nan))
    rec["fp_q20_before_pct"]     = float(bf.get("q20_rate", np.nan))
    rec["fp_q30_before_pct"]     = float(bf.get("q30_rate", np.nan))
    rec["fp_q20_after_pct"]      = float(af.get("q20_rate", np.nan))
    rec["fp_q30_after_pct"]      = float(af.get("q30_rate", np.nan))
    if rec["fp_total_reads_before"] and not np.isnan(rec["fp_total_reads_before"]):
        rec["fp_passed_pct"] = (100.0 * rec["fp_total_reads_after"]
                                / rec["fp_total_reads_before"])
    else:
        rec["fp_passed_pct"] = np.nan
    ac = obj.get("adapter_cutting", {}) or {}
    rec["fp_adapter_trimmed_reads"] = float(ac.get("adapter_trimmed_reads", 0))
    fr = obj.get("filtering_result", {}) or {}
    rec["fp_passed_filter_reads"]   = float(fr.get("passed_filter_reads", np.nan))
    rec["fp_low_quality_reads"]     = float(fr.get("low_quality_reads", 0))
    rec["fp_too_many_N_reads"]      = float(fr.get("too_many_N_reads", 0))
    rec["fp_too_short_reads"]       = float(fr.get("too_short_reads", 0))
    return rec


# =============================================================================
#  Sample name helpers
# =============================================================================

def _star_sample_name(filename, full_path=None):
    """Infer the sample name from a STAR Log.final.out filename.
    Priority order:
      1. Parent directory name (pipeline output format `{sample}/Log.final.out`)
      2. Filename prefix (`{sample}.Log.final.out` or `{sample}_Log.final.out`)
    """
    if full_path:
        parent = os.path.basename(os.path.dirname(full_path))
        if parent and parent.lower() not in ("star", "analysis", "."):
            return parent
    base = os.path.basename(filename)
    # `{sample}.Log.final.out` or `{sample}_Log.final.out`
    m = re.match(r"(.+?)[._]Log\.final\.out$", base)
    if m:
        return m.group(1)
    return base.replace(".Log.final.out", "").replace("Log.final.out", "")


def _fastp_sample_name(filename, full_path=None):
    """Infer the sample name from a fastp json filename.
    The pipeline outputs `fastp_reports/{sample}.json` (Fastq2RNA L310, L329).
    """
    base = os.path.basename(filename)
    return re.sub(r"\.fastp$|\.json$", "", base)


# =============================================================================
#  Zip/folder ingestion
# =============================================================================

def _extract_zip(zfile, dst):
    """Extract an uploaded zip into dst. Returns the list of extracted file paths."""
    z = zipfile.ZipFile(zfile)
    z.extractall(dst)
    extracted = []
    for root, _dirs, files in os.walk(dst):
        for f in files:
            extracted.append(os.path.join(root, f))
    return extracted


def _read_text(path):
    with open(path) as fh:
        return fh.read()


# =============================================================================
#  Visualization helpers
# =============================================================================

def _apply_pub_axes(fig):
    """Publication-style plotly axis styling (same convention as pca.py)."""
    common = dict(showline=True, linecolor='black', linewidth=1,
                  ticks='outside', zeroline=False, showgrid=False, mirror=False)
    fig.update_xaxes(**common)
    fig.update_yaxes(**common)
    fig.update_layout(plot_bgcolor='white')
    return fig


def mapping_stack_bar(df_star):
    """Stacked bar of unique / multi / many_loci / unmapped (per sample)."""
    cats = {
        "Unique":     "uniq_mapped_pct",
        "Multi":      "multi_mapped_pct",
        "Many_loci":  "many_loci_pct",
        "Unmap_mm":   "unmap_mm_pct",
        "Unmap_short": "unmap_short_pct",
        "Unmap_other": "unmap_other_pct",
    }
    plot_df = df_star.set_index("sample")[list(cats.values())].copy()
    plot_df.columns = list(cats.keys())
    fig = go.Figure()
    palette = px.colors.qualitative.Set2
    for i, c in enumerate(plot_df.columns):
        fig.add_trace(go.Bar(
            x=plot_df.index, y=plot_df[c], name=c,
            marker_color=palette[i % len(palette)]))
    fig.update_layout(barmode='stack',
                      yaxis_title="% of reads",
                      xaxis_title="Sample",
                      title="STAR mapping rate breakdown",
                      legend_title_text="Category",
                      height=420)
    return _apply_pub_axes(fig)


def fc_stack_bar(df_fc):
    """Stacked bar of featureCounts assigned vs unassigned reasons (% of total)."""
    cats = {
        "Assigned":          "fc_assigned",
        "Unassigned_NoFeat": "fc_unassigned_nofeature",
        "Unassigned_MultiM": "fc_unassigned_multimap",
        "Unassigned_Ambig":  "fc_unassigned_ambig",
        "Unassigned_Unmap":  "fc_unassigned_unmapped",
        "Unassigned_Dup":    "fc_unassigned_dup",
        "Unassigned_MapQ":   "fc_unassigned_mapqual",
    }
    plot_df = df_fc.set_index("sample")[list(cats.values())].copy()
    plot_df.columns = list(cats.keys())
    # % of total
    plot_df = plot_df.div(plot_df.sum(axis=1).replace(0, np.nan), axis=0) * 100
    fig = go.Figure()
    palette = px.colors.qualitative.Set3
    for i, c in enumerate(plot_df.columns):
        fig.add_trace(go.Bar(
            x=plot_df.index, y=plot_df[c], name=c,
            marker_color=palette[i % len(palette)]))
    fig.update_layout(barmode='stack',
                      yaxis_title="% of total reads",
                      xaxis_title="Sample",
                      title="featureCounts read assignment",
                      legend_title_text="Category",
                      height=420)
    return _apply_pub_axes(fig)


def metrics_heatmap(df_qc, cols=None):
    """Metric x sample heatmap (per-metric z-score).
    Since metrics differ widely in scale, this uses a row z-score
    (scipy.stats.zscore with nan_policy='omit').
    """
    from scipy.stats import zscore
    use_df = df_qc.set_index("sample")
    if cols is not None:
        use_df = use_df[[c for c in cols if c in use_df.columns]]
    # numeric columns only
    use_df = use_df.select_dtypes(include=[np.number]).copy()
    if use_df.shape[1] == 0 or use_df.shape[0] == 0:
        return None
    # transpose so the z-score is computed per metric (row), then transpose back
    z = use_df.T.apply(lambda r: pd.Series(
        zscore(r.values, nan_policy='omit'), index=r.index), axis=1)
    z = z.replace([np.inf, -np.inf], np.nan)
    fig = px.imshow(z, color_continuous_scale="RdBu_r",
                    aspect="auto", origin='lower',
                    labels=dict(x="sample", y="metric", color="z-score"))
    fig.update_layout(title="QC metrics heatmap (per-metric z-score)",
                      height=max(360, 22 * z.shape[0]))
    return fig


# =============================================================================
#  Warning logic
# =============================================================================

# thresholds are (key, label, comparator, cutoff)
DEFAULT_WARNINGS = [
    ("mapping_pct",      "STAR mapping rate < {cut}%",      "<", 70.0),
    ("uniq_mapped_pct",  "Uniquely mapped < {cut}%",        "<", 60.0),
    ("input_reads",      "Input reads < {cut:,.0f}",        "<", 5_000_000),
    ("fc_assigned_pct",  "featureCounts assigned < {cut}%", "<", 50.0),
    ("mismatch_rate_pct", "Mismatch rate > {cut}%",         ">", 2.0),
    ("fp_q30_after_pct", "fastp Q30 (after) < {cut}%",      "<", 80.0),
]


def evaluate_warnings(df_qc, rules):
    """rules is a list of (key, label, op, cut) tuples.
    Returns: list[(sample, message, severity)] severity = 'warn'|'fail'
    """
    out = []
    for key, label, op, cut in rules:
        if key not in df_qc.columns:
            continue
        for _, row in df_qc.iterrows():
            v = row[key]
            if pd.isna(v):
                continue
            ok = (v < cut) if op == "<" else (v > cut)
            if ok:
                # format the cut value into the label
                try:
                    msg = label.format(cut=cut)
                except Exception:
                    msg = label
                out.append((row["sample"], msg, f"actual={v:.2f}"))
    return out


# =============================================================================
#  Session-state
# =============================================================================

# Streamlit reruns the script on tab switch, so parse results are kept in
# session_state.
for k in ("star_records", "fc_records", "fastp_records", "extra_cov_df"):
    if k not in st.session_state:
        st.session_state[k] = None


# =============================================================================
#  Sidebar (warning thresholds, sample-name cleanup)
# =============================================================================

with st.sidebar:
    st.markdown("### Warning thresholds")
    th_map = float(st.number_input("Mapping rate min (%)", value=70.0,
                                   min_value=0.0, max_value=100.0, step=1.0))
    th_uniq = float(st.number_input("Uniquely mapped min (%)", value=60.0,
                                    min_value=0.0, max_value=100.0, step=1.0))
    th_reads = float(st.number_input("Input reads min (millions)", value=5.0,
                                     min_value=0.0, step=0.5))
    th_assigned = float(st.number_input("FC assigned min (%)", value=50.0,
                                        min_value=0.0, max_value=100.0, step=1.0))
    th_mismatch = float(st.number_input("Mismatch rate max (%)", value=2.0,
                                        min_value=0.0, step=0.1))
    th_q30 = float(st.number_input("fastp Q30 after min (%)", value=80.0,
                                   min_value=0.0, max_value=100.0, step=1.0))

    st.markdown("---")
    st.markdown("### Sample name cleanup")
    strip_suffix = st.text_input(
        "Strip suffix (regex)",
        value=r"_S\d+_L\d+$|_R1$|_R2$",
        help="Removes any matching part from the sample name (leave blank to "
             "do nothing). E.g. strips Illumina suffixes like `_S1_L001`.")

    st.markdown("---")
    st.caption(
        "The exported QC table TSV is in a format that can be fed into "
        "'Add additional covariates' on the \"DESeq2 etc\" differential "
        "expression page (rows = samples, columns = metrics).")


_CUSTOM_RULES = [
    ("mapping_pct",      "STAR mapping rate < {cut}%",      "<", th_map),
    ("uniq_mapped_pct",  "Uniquely mapped < {cut}%",        "<", th_uniq),
    ("input_reads",      "Input reads < {cut:,.0f}",        "<", th_reads * 1e6),
    ("fc_assigned_pct",  "featureCounts assigned < {cut}%", "<", th_assigned),
    ("mismatch_rate_pct", "Mismatch rate > {cut}%",         ">", th_mismatch),
    ("fp_q30_after_pct", "fastp Q30 (after) < {cut}%",      "<", th_q30),
]


def _clean_name(name):
    if strip_suffix.strip():
        try:
            return re.sub(strip_suffix, "", name)
        except re.error:
            return name
    return name


def _scan_server(root_path, max_depth, file_kind):
    """Recursively scan under root and return file paths matching kind.
    file_kind: 'STAR' (Log.final.out) / 'FC' (.summary) / 'fastp' (.json)
    """
    if not os.path.isdir(root_path):
        return None
    _root_depth = root_path.count(os.sep)
    paths = []
    for root, dirs, files in os.walk(root_path):
        if (root.count(os.sep) - _root_depth) >= int(max_depth):
            dirs[:] = []
        for f in files:
            fp = os.path.join(root, f)
            if file_kind == 'STAR' and f.endswith("Log.final.out"):
                paths.append(fp)
            elif file_kind == 'FC' and f.endswith(".summary"):
                paths.append(fp)
            elif file_kind == 'fastp' and f.endswith(".json"):
                try:
                    with open(fp) as fh:
                        head = fh.read(2048)
                    if '"summary"' in head and '"before_filtering"' in head:
                        paths.append(fp)
                except Exception:
                    pass
    return paths


# =============================================================================
#  Tabs
# =============================================================================
# Each tab has its own file-input UI (Upload / Server scan).
# A centralized Upload tab was removed based on user feedback.

tab_star, tab_fc, tab_fp, tab_gene, tab_outlier, tab_summary = st.tabs([
    "🌟 STAR", "🧮 featureCounts", "✂️ fastp",
    "🧬 Gene category", "🚨 Outlier", "📊 Summary & Export"])


# -----------------------------------------------------------------------------
# Tab: STAR — Log.final.out loader + visualization
# -----------------------------------------------------------------------------
with tab_star:
    st.markdown("##### Load STAR Log.final.out")
    _star_mode = st.radio("Input", ["Upload", "Server scan"],
                          horizontal=True, key="bqc_star_input_mode")
    if _star_mode == "Upload":
        _star_files = st.file_uploader(
            "STAR Log.final.out (multiple selection allowed)",
            type=None, accept_multiple_files=True, key="bqc_star_up",
            help="Filename format `{sample}.Log.final.out` or `{sample}_Log.final.out`.")
        if _star_files and st.button("Parse STAR files", key="bqc_star_parse_up",
                                      type="primary"):
            _recs = []
            for f in _star_files:
                try:
                    sname = _clean_name(_star_sample_name(f.name))
                    _recs.append(parse_star_log(
                        f.getvalue().decode("utf-8", errors="ignore"), sname))
                except Exception as e:
                    st.warning(f"STAR parse failed ({f.name}): {e}")
            st.session_state.star_records = _recs
            st.success(f"Parsed {len(_recs)} STAR files.")
    else:  # Server scan
        _star_path = st.text_input(
            "Server folder (recursive scan)",
            value="", key="bqc_star_path",
            help="Recursively scans under this folder for `*Log.final.out` files.")
        _star_depth = st.number_input(
            "Max recursion depth", min_value=1, max_value=10, value=6, step=1,
            key="bqc_star_depth")
        if st.button("Scan & parse STAR", key="bqc_star_scan", type="primary"):
            _paths = _scan_server(_star_path, _star_depth, 'STAR')
            if _paths is None:
                st.error(f"Directory not found: {_star_path}")
            elif not _paths:
                st.warning("No `*Log.final.out` files found.")
            else:
                st.caption(f"Found {len(_paths)} STAR file(s).")
                with st.expander(f"📄 File list ({len(_paths)})"):
                    st.code("\n".join(_paths[:50]
                                      + (["..."] if len(_paths) > 50 else [])))
                _recs = []
                with st.spinner("Parsing ..."):
                    for p in _paths:
                        try:
                            sname = _clean_name(_star_sample_name(
                                os.path.basename(p), full_path=p))
                            _recs.append(parse_star_log(_read_text(p), sname))
                        except Exception as e:
                            st.warning(f"STAR parse failed ({p}): {e}")
                st.session_state.star_records = _recs
                st.success(f"Parsed {len(_recs)} STAR files.")

    st.markdown("---")
    recs = st.session_state.star_records
    if not recs:
        st.info("Please load STAR Log.final.out file(s).")
    else:
        df_star = pd.DataFrame(recs)
        st.markdown(f"##### {len(df_star)} samples parsed")
        st.dataframe(df_star, use_container_width=True)

        st.plotly_chart(mapping_stack_bar(df_star), use_container_width=True)

        # secondary plot: mismatch / indel
        df_long = df_star.set_index("sample")[
            [c for c in ["mismatch_rate_pct", "deletion_rate_pct",
                         "insertion_rate_pct"] if c in df_star.columns]
        ].reset_index().melt(id_vars="sample",
                             var_name="metric", value_name="rate_pct")
        fig2 = px.bar(df_long, x="sample", y="rate_pct", color="metric",
                      barmode="group", title="Mismatch / Indel rate per base (%)",
                      height=380)
        st.plotly_chart(_apply_pub_axes(fig2), use_container_width=True)


# -----------------------------------------------------------------------------
# Tab: featureCounts — .summary loader + visualization
# -----------------------------------------------------------------------------
with tab_fc:
    st.markdown("##### Load featureCounts `.summary`")
    _fc_mode = st.radio("Input", ["Upload", "Server scan"],
                        horizontal=True, key="bqc_fc_input_mode")
    if _fc_mode == "Upload":
        _fc_files = st.file_uploader(
            "featureCounts .summary (multiple selection allowed)",
            type=["summary", "txt"], accept_multiple_files=True,
            key="bqc_fc_up",
            help="`counts.txt.summary` format (columns = sample BAM paths). "
                 "Supports a single file containing multiple sample columns.")
        if _fc_files and st.button("Parse FC files", key="bqc_fc_parse_up",
                                    type="primary"):
            _recs = []
            for f in _fc_files:
                try:
                    rs = parse_fc_summary(
                        f.getvalue().decode("utf-8", errors="ignore"))
                    for r in rs:
                        r["sample"] = _clean_name(r["sample"])
                        _recs.append(r)
                except Exception as e:
                    st.warning(f"FC parse failed ({f.name}): {e}")
            st.session_state.fc_records = _recs
            st.success(f"Parsed {len(_recs)} FC sample(s).")
    else:  # Server scan
        _fc_path = st.text_input(
            "Server folder (recursive scan)",
            value="", key="bqc_fc_path",
            help="Recursively scans under this folder for `*.summary` files.")
        _fc_depth = st.number_input(
            "Max recursion depth", min_value=1, max_value=10, value=6, step=1,
            key="bqc_fc_depth")
        if st.button("Scan & parse FC", key="bqc_fc_scan", type="primary"):
            _paths = _scan_server(_fc_path, _fc_depth, 'FC')
            if _paths is None:
                st.error(f"Directory not found: {_fc_path}")
            elif not _paths:
                st.warning("No `*.summary` files found.")
            else:
                st.caption(f"Found {len(_paths)} FC file(s).")
                with st.expander(f"📄 File list ({len(_paths)})"):
                    st.code("\n".join(_paths[:50]
                                      + (["..."] if len(_paths) > 50 else [])))
                _recs = []
                with st.spinner("Parsing ..."):
                    for p in _paths:
                        try:
                            rs = parse_fc_summary(_read_text(p))
                            for r in rs:
                                r["sample"] = _clean_name(r["sample"])
                                _recs.append(r)
                        except Exception as e:
                            st.warning(f"FC parse failed ({p}): {e}")
                st.session_state.fc_records = _recs
                st.success(f"Parsed {len(_recs)} FC sample(s).")

    st.markdown("---")
    recs = st.session_state.fc_records
    if not recs:
        st.info("Please load featureCounts `.summary` file(s).")
    else:
        df_fc = pd.DataFrame(recs)
        st.markdown(f"##### {len(df_fc)} samples parsed")
        st.dataframe(df_fc, use_container_width=True)

        st.plotly_chart(fc_stack_bar(df_fc), use_container_width=True)

        fig = px.bar(df_fc, x="sample", y="fc_assigned_pct",
                     title="featureCounts assigned %",
                     height=360, color_discrete_sequence=["#4C72B0"])
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(_apply_pub_axes(fig), use_container_width=True)


# -----------------------------------------------------------------------------
# Tab: fastp — JSON loader + visualization
# -----------------------------------------------------------------------------
with tab_fp:
    st.markdown("##### Load fastp JSON (optional)")
    _fp_mode = st.radio("Input", ["Upload", "Server scan"],
                        horizontal=True, key="bqc_fp_input_mode")
    if _fp_mode == "Upload":
        _fp_files = st.file_uploader(
            "fastp JSON (multiple selection allowed)",
            type=["json"], accept_multiple_files=True, key="bqc_fp_up")
        if _fp_files and st.button("Parse fastp files", key="bqc_fp_parse_up",
                                    type="primary"):
            _recs = []
            for f in _fp_files:
                try:
                    obj = json.loads(f.getvalue().decode("utf-8",
                                                        errors="ignore"))
                    sname = _clean_name(_fastp_sample_name(f.name))
                    _recs.append(parse_fastp_json(obj, sname))
                except Exception as e:
                    st.warning(f"fastp parse failed ({f.name}): {e}")
            st.session_state.fastp_records = _recs
            st.success(f"Parsed {len(_recs)} fastp file(s).")
    else:  # Server scan
        _fp_path = st.text_input(
            "Server folder (recursive scan)",
            value="", key="bqc_fp_path",
            help="Recursively scans under this folder for fastp-format "
                 "`*.json` files. A JSON is treated as fastp output only if "
                 "it contains `summary.before_filtering`.")
        _fp_depth = st.number_input(
            "Max recursion depth", min_value=1, max_value=10, value=6, step=1,
            key="bqc_fp_depth")
        if st.button("Scan & parse fastp", key="bqc_fp_scan", type="primary"):
            _paths = _scan_server(_fp_path, _fp_depth, 'fastp')
            if _paths is None:
                st.error(f"Directory not found: {_fp_path}")
            elif not _paths:
                st.warning("No fastp-format `*.json` files found.")
            else:
                st.caption(f"Found {len(_paths)} fastp file(s).")
                with st.expander(f"📄 File list ({len(_paths)})"):
                    st.code("\n".join(_paths[:50]
                                      + (["..."] if len(_paths) > 50 else [])))
                _recs = []
                with st.spinner("Parsing ..."):
                    for p in _paths:
                        try:
                            with open(p) as fh:
                                obj = json.load(fh)
                            sname = _clean_name(_fastp_sample_name(
                                os.path.basename(p), full_path=p))
                            _recs.append(parse_fastp_json(obj, sname))
                        except Exception as e:
                            st.warning(f"fastp parse failed ({p}): {e}")
                st.session_state.fastp_records = _recs
                st.success(f"Parsed {len(_recs)} fastp file(s).")

    st.markdown("---")
    recs = st.session_state.fastp_records
    if not recs:
        st.info("Please load fastp JSON file(s) (optional).")
    else:
        df_fp = pd.DataFrame(recs)
        st.markdown(f"##### {len(df_fp)} samples parsed")
        st.dataframe(df_fp, use_container_width=True)

        # Total reads before vs after
        rd_long = df_fp.melt(
            id_vars="sample",
            value_vars=["fp_total_reads_before", "fp_total_reads_after"],
            var_name="stage", value_name="reads")
        rd_long["stage"] = rd_long["stage"].map({
            "fp_total_reads_before": "before",
            "fp_total_reads_after":  "after"})
        fig = px.bar(rd_long, x="sample", y="reads", color="stage",
                     barmode="group", title="fastp: reads before vs after",
                     height=380)
        st.plotly_chart(_apply_pub_axes(fig), use_container_width=True)

        # Q20/Q30
        q_long = df_fp.melt(
            id_vars="sample",
            value_vars=[c for c in ["fp_q20_after_pct", "fp_q30_after_pct"]
                        if c in df_fp.columns],
            var_name="metric", value_name="rate_pct")
        if not q_long.empty:
            fig2 = px.bar(q_long, x="sample", y="rate_pct", color="metric",
                          barmode="group", title="fastp Q20/Q30 (after filter)",
                          height=360)
            fig2.update_yaxes(range=[0, 100])
            st.plotly_chart(_apply_pub_axes(fig2), use_container_width=True)


# -----------------------------------------------------------------------------
# Tab: Gene category QC
# -----------------------------------------------------------------------------
# Load a count matrix (gene x sample) and compute per-sample % of reads
# attributable to ribosomal protein / mitochondrial / rRNA / top-N expressed
# genes. A standard bulk RNA-seq QC metric (applying scanpy/Seurat-style
# single-cell QC to bulk data).
with tab_gene:
    st.markdown("#### Gene category QC")
    st.caption("Using a count matrix as input, compute the **fraction of "
               "reads** per sample attributable to ribosomal protein / "
               "mitochondrial / rRNA / top-N expressed genes. A quality "
               "metric for bulk RNA-seq library prep (detects rRNA "
               "contamination, mito % over-representation, etc.).")

    # --- input: count matrix ---
    _gc_mode = st.radio("Count matrix input", ["Upload", "Server file"],
                        horizontal=True, key="bqc_gc_mode")
    _cts_df = None
    if _gc_mode == "Upload":
        _cts_file = st.file_uploader(
            "Count matrix (gene x sample, TSV/CSV)",
            type=["tsv", "txt", "csv"], key="bqc_gc_up",
            help="Column 1 = gene name, remaining columns = samples. "
                 "E.g. counts_salmon.tsv")
        if _cts_file is not None:
            try:
                _sep = "," if _cts_file.name.endswith(".csv") else "\t"
                _cts_df = pd.read_csv(_cts_file, sep=_sep, index_col=0)
            except Exception as _e:
                st.error(f"Parse failed: {_e}")
    else:
        _gc_path = st.text_input(
            "Server file path", value="",
            key="bqc_gc_server_path",
            help="e.g. /data/ngs_results/sample1/salmon_out/counts_salmon.tsv")
        if _gc_path and os.path.isfile(_gc_path):
            try:
                _sep = "," if _gc_path.endswith(".csv") else "\t"
                _cts_df = pd.read_csv(_gc_path, sep=_sep, index_col=0)
            except Exception as _e:
                st.error(f"Parse failed: {_e}")
        elif _gc_path:
            st.warning(f"File not found: {_gc_path}")

    if _cts_df is not None:
        # numeric columns only
        _cts_df = _cts_df.select_dtypes(include='number')
        st.success(f"Loaded: {_cts_df.shape[0]} genes × {_cts_df.shape[1]} samples")
        st.dataframe(_cts_df.head(3), use_container_width=True)

        # --- Species auto-detect ---
        _det_sp, _det_id, _det_reason = guess_species_from_genes(
            _cts_df.index.tolist())
        _sp_idx = 1 if _det_sp == 'human' else 0
        species = st.radio(
            "Species", ['mouse', 'human'], index=_sp_idx,
            horizontal=True, key="bqc_gc_species",
            help=f"🔍 auto-detected: {_det_sp or 'unknown'} ({_det_reason}). "
                 "Can be overridden manually.")

        # --- Gene category regex (scanpy / Seurat convention) ---
        if species == 'mouse':
            _rp_re   = re.compile(r'^Rp[sl]\d', re.IGNORECASE) if False else re.compile(r'^Rp[sl]\d')
            _mt_re   = re.compile(r'^mt-', re.IGNORECASE) if False else re.compile(r'^mt-')
            _rrna_re = re.compile(r'^Rn\d')  # Rn18s, Rn28s, Rn5s, etc.
            _hb_re   = re.compile(r'^Hb[ab]')
        else:  # human
            _rp_re   = re.compile(r'^RP[SL]\d')
            _mt_re   = re.compile(r'^MT-')
            _rrna_re = re.compile(r'^RNA\d+S')  # RNA18S, RNA28S, etc.
            _hb_re   = re.compile(r'^HB[AB]')

        _gene_idx = _cts_df.index.astype(str)
        _ribo_genes = _gene_idx[_gene_idx.str.match(_rp_re)]
        _mito_genes = _gene_idx[_gene_idx.str.match(_mt_re)]
        _rrna_genes = _gene_idx[_gene_idx.str.match(_rrna_re)]
        _hb_genes   = _gene_idx[_gene_idx.str.match(_hb_re)]

        _gc_n = st.number_input(
            "Top-N expressed genes (saturation indicator)",
            min_value=5, max_value=100, value=10, step=5, key="bqc_gc_topn",
            help="What % of total reads the top N expressed genes account "
                 "for combined. >50% suggests low library complexity.")

        # show gene count per category
        st.markdown("##### Genes detected:")
        st.write(
            f"- Ribosomal protein (`{_rp_re.pattern}`): **{len(_ribo_genes)}** genes "
            f"(e.g. {', '.join(_ribo_genes[:5].tolist())})")
        st.write(
            f"- Mitochondrial (`{_mt_re.pattern}`): **{len(_mito_genes)}** genes "
            f"(e.g. {', '.join(_mito_genes[:5].tolist())})")
        st.write(
            f"- rRNA (`{_rrna_re.pattern}`): **{len(_rrna_genes)}** genes "
            f"(e.g. {', '.join(_rrna_genes[:5].tolist())})" if len(_rrna_genes) > 0
            else f"- rRNA (`{_rrna_re.pattern}`): **0** genes — normal for polyA-selected / Ribo-Zero libraries")
        st.write(
            f"- Hemoglobin (`{_hb_re.pattern}`): **{len(_hb_genes)}** genes "
            f"(e.g. {', '.join(_hb_genes[:5].tolist())})")

        if st.button("Calculate gene category %", key="bqc_gc_calc",
                     type="primary"):
            _total = _cts_df.sum(axis=0)  # per-sample total

            def _pct(genes):
                if len(genes) == 0:
                    return pd.Series(0.0, index=_cts_df.columns)
                _sub = _cts_df.loc[genes].sum(axis=0)
                return (_sub / _total * 100).fillna(0)

            _ribo_pct = _pct(_ribo_genes)
            _mito_pct = _pct(_mito_genes)
            _rrna_pct = _pct(_rrna_genes)
            _hb_pct   = _pct(_hb_genes)

            # top-N expressed (per sample)
            _topn_pct = []
            for s in _cts_df.columns:
                _col = _cts_df[s].sort_values(ascending=False)
                _topn_sum = _col.iloc[:int(_gc_n)].sum()
                _topn_pct.append(_topn_sum / _col.sum() * 100 if _col.sum() > 0 else 0)
            _topn_pct = pd.Series(_topn_pct, index=_cts_df.columns)

            _gc_df = pd.DataFrame({
                'sample':       _cts_df.columns,
                'total_counts': _total.values.astype(int),
                'ribo_pct':     np.round(_ribo_pct.values, 2),
                'mito_pct':     np.round(_mito_pct.values, 2),
                'rrna_pct':     np.round(_rrna_pct.values, 2),
                'hb_pct':       np.round(_hb_pct.values, 2),
                f'top{int(_gc_n)}_pct': np.round(_topn_pct.values, 2),
            })

            # per-sample warnings (thresholds: scanpy/Seurat convention + bulk RNA-seq rules of thumb)
            _warnings = []
            for _, r in _gc_df.iterrows():
                _w = []
                if r['rrna_pct'] > 20: _w.append("rRNA>20%")
                if r['mito_pct'] > 30: _w.append("mito>30%")
                if r['ribo_pct'] > 40: _w.append("ribo>40%")
                if r['ribo_pct'] < 2:  _w.append("ribo<2%")
                if r[f'top{int(_gc_n)}_pct'] > 50: _w.append(f"top{int(_gc_n)}>50%")
                _warnings.append(", ".join(_w) if _w else "")
            _gc_df['warnings'] = _warnings

            st.session_state.bqc_gc_df = _gc_df

        # display results (persisted in session_state if present)
        if 'bqc_gc_df' in st.session_state and st.session_state.bqc_gc_df is not None:
            _gc_df = st.session_state.bqc_gc_df
            st.markdown("##### Per-sample gene category %:")
            st.dataframe(_gc_df, use_container_width=True)

            # warning summary
            _n_warn = int((_gc_df['warnings'] != '').sum())
            if _n_warn > 0:
                st.warning(f"⚠️ **{_n_warn} sample(s) with QC warnings.** "
                           "Threshold: rRNA>20%, mito>30%, ribo>40% or <2%, "
                           "top-N>50%.")
            else:
                st.success("✓ All samples within typical QC range.")

            # bar plots — per category
            st.markdown("##### Per-sample bar plots:")
            for _cat, _label, _color in [
                ('ribo_pct', 'Ribosomal protein %', 'steelblue'),
                ('mito_pct', 'Mitochondrial %', 'firebrick'),
                ('rrna_pct', 'rRNA %', 'darkorange'),
                (f'top{int(_gc_n)}_pct', f'Top {int(_gc_n)} expressed %', 'mediumseagreen'),
            ]:
                _fig = go.Figure()
                _fig.add_trace(go.Bar(
                    x=_gc_df['sample'], y=_gc_df[_cat],
                    marker_color=_color, name=_label))
                _fig.update_layout(
                    title=_label, height=350,
                    xaxis_tickangle=-45, showlegend=False,
                    plot_bgcolor='white')
                st.plotly_chart(_fig, use_container_width=True)

            # download
            st.download_button(
                "Download gene category QC table (TSV)",
                data=_gc_df.to_csv(index=False, sep='\t').encode('utf-8'),
                file_name="bulk_qc_gene_category.tsv",
                mime="text/tab-separated-values",
                key="bqc_gc_download",
                help="Can be reused as 'Extra covariates' on the \"DESeq2 etc\" "
                     "differential expression page")


# -----------------------------------------------------------------------------
# Tab: 🚨 Outlier — Multivariate outlier detection (Mahalanobis distance)
# -----------------------------------------------------------------------------
#
# Computes the Mahalanobis distance in PCA space and flags outlier samples
# using a chi-squared distribution threshold. When group differences are
# large (e.g. treatment vs. control), an all-mixed Mahalanobis distance can
# mistake the condition structure itself for an outlier, so when groups are
# supplied, **group-residual** (sample - group_mean) is used by default.
#
# References:
#   - Mahalanobis 1936 PNAS India 25:49-55 (original Mahalanobis distance)
#   - Rousseeuw & Van Driessen 1999 Technometrics 41(3):212-223 (FastMCD)
#   - Law et al 2014 Genome Biol 15:R29 (log2(CPM+0.5) normalization for QC)
# -----------------------------------------------------------------------------
with tab_outlier:
    st.markdown("#### Multivariate outlier detection (Mahalanobis distance)")
    st.caption("Computes each sample's Mahalanobis distance in the space of "
               "the top K PCs and flags outliers using a chi-squared "
               "distribution threshold. When groups are supplied to correct "
               "for condition differences, **group-residual** "
               "(sample - group mean) is used by default (ON). "
               "Refs: Mahalanobis 1936; Rousseeuw & Van Driessen 1999 (FastMCD); "
               "Law et al 2014 (log-CPM).")

    # --- input: count matrix ---
    _od_input_mode = st.radio(
        "Count matrix input", ["Upload", "Server file", "Reuse Gene category tab"],
        horizontal=True, key="bqc_od_input_mode",
        help="**Reuse**: reuse the matrix loaded on the 🧬 Gene category tab")
    _od_cts = None
    if _od_input_mode == "Reuse Gene category tab":
        # Intended to reuse the matrix loaded on the gene category tab.
        # If gene category has already been run once in the same session,
        # bqc_gc_df exists, but its underlying matrix isn't stored, so
        # rather than force a re-upload, just show a notice and let the
        # user re-specify the path/file below.
        st.info("To reuse the count matrix loaded on the Gene category tab, "
                "please specify the same file here again (the matrix itself "
                "is not stored in session state).")
        _od_input_mode = "Server file"  # fall through to server file
    if _od_input_mode == "Upload":
        _od_file = st.file_uploader(
            "Count matrix (gene x sample, TSV/CSV)",
            type=["tsv", "txt", "csv"], key="bqc_od_up",
            help="Raw counts are recommended (CPM normalization is done internally)")
        if _od_file is not None:
            try:
                _sep = "," if _od_file.name.endswith(".csv") else "\t"
                _od_cts = pd.read_csv(_od_file, sep=_sep, index_col=0)
            except Exception as _e:
                st.error(f"Parse failed: {_e}")
    elif _od_input_mode == "Server file":
        _od_path = st.text_input(
            "Server file path", value="", key="bqc_od_server_path",
            help="e.g. /data/ngs_results/sample1/salmon_out/counts_salmon.tsv")
        if _od_path and os.path.isfile(_od_path):
            try:
                _sep = "," if _od_path.endswith(".csv") else "\t"
                _od_cts = pd.read_csv(_od_path, sep=_sep, index_col=0)
            except Exception as _e:
                st.error(f"Parse failed: {_e}")
        elif _od_path:
            st.warning(f"File not found: {_od_path}")

    if _od_cts is not None:
        _od_cts = _od_cts.select_dtypes(include='number')
        st.success(f"Loaded: {_od_cts.shape[0]} genes × {_od_cts.shape[1]} samples")
        st.write("Samples:", list(_od_cts.columns))

        # --- Group input (recommended) ---
        st.markdown("##### Group labels (optional, recommended for condition correction)")
        _od_group_str = st.text_input(
            "Group labels (comma-separated, in sample order)",
            value="", key="bqc_od_group",
            help="e.g. ctrl,ctrl,ctrl,ctrl,treatA,treatA,treatA,treatA,treatB,treatB,treatB,treatB,...  "
                 "(leave blank to compute with all samples mixed)")
        _od_groups = None
        if _od_group_str.strip():
            _od_groups = [g.strip() for g in _od_group_str.split(",")]
            if len(_od_groups) != _od_cts.shape[1]:
                st.error(f"Number of groups ({len(_od_groups)}) != number of "
                         f"samples ({_od_cts.shape[1]}). Please fix this.")
                _od_groups = None
            else:
                _od_grp_sizes = pd.Series(_od_groups).value_counts()
                st.caption("Group sizes: " +
                           ", ".join([f"{g}={n}" for g, n in _od_grp_sizes.items()]))

        # --- Parameters ---
        _od_p1, _od_p2, _od_p3 = st.columns(3)
        with _od_p1:
            _od_topvar = st.number_input(
                "Top N variable genes (for PCA)",
                min_value=200, max_value=20000, value=2000, step=200,
                key="bqc_od_topvar",
                help="Uses the top-N highest-variance log-CPM genes as PCA "
                     "input. Too large includes noisy genes; too small can "
                     "erase condition differences.")
        with _od_p2:
            _od_K = st.number_input(
                "Number of PCs (K)",
                min_value=2, max_value=10, value=3, step=1, key="bqc_od_K",
                help="Number of PCs used for the Mahalanobis calculation. "
                     "Default 3. Increase K to include higher-order PCs.")
        with _od_p3:
            _od_alpha = st.number_input(
                "Cutoff alpha (chi^2)",
                min_value=0.001, max_value=0.10, value=0.025, step=0.005,
                format="%.3f", key="bqc_od_alpha",
                help="Cutoff is the (1-alpha) quantile of chi^2(K). "
                     "alpha=0.025 is standard; use 0.01 for a stricter cutoff.")

        _od_use_resid = False
        if _od_groups is not None:
            _od_use_resid = st.checkbox(
                "Group-residual mode (correct via sample - group mean before Mahalanobis)",
                value=True, key="bqc_od_resid",
                help="ON (recommended): removes condition differences before "
                     "judging outliers, preventing false positives when "
                     "distributions shift substantially between conditions. "
                     "OFF: computed with all samples mixed (the condition "
                     "structure itself can appear as an outlier).")
        else:
            st.caption("⚠️ No group specified. Computing in all-mixed mode. "
                       "If condition differences are large, specifying groups "
                       "and using residual mode is recommended.")

        _od_robust = st.checkbox(
            "Robust estimation (MCD) — not recommended for small n",
            value=False, key="bqc_od_robust",
            help="Minimum Covariance Determinant (Rousseeuw & Van Driessen 1999). "
                 "ON: robust estimation less sensitive to outliers, but "
                 "requires **n >= ~4xK** (Hubert et al 2008). At the typical "
                 "bulk RNA-seq n=4-12 this tends to be too aggressive and "
                 "over-flags samples. Group-residual mode also breaks down "
                 "if any group's n is smaller than the number of PCs. "
                 "OFF (default): standard mean/covariance estimate, sufficient "
                 "when expecting ≤1-2 outliers.")
        if _od_robust and _od_cts.shape[1] < 4 * int(_od_K):
            st.warning(f"⚠️ n={_od_cts.shape[1]} is small for MCD relative to "
                       f"K={int(_od_K)} (rule of thumb: n >= {4*int(_od_K)}). "
                       "Watch out for over-flagging.")

        if st.button("Detect outliers", key="bqc_od_btn", type="primary"):
            with st.spinner("Computing PCA + Mahalanobis..."):
                try:
                    # 1) Normalize: log2(CPM + 0.5) — Law et al 2014 voom
                    _lib = _od_cts.sum(axis=0)
                    if (_lib == 0).any():
                        st.error("Some sample(s) have library size = 0. "
                                 "Please check the matrix.")
                        st.stop()
                    _cpm = _od_cts.div(_lib, axis=1) * 1e6
                    _logcpm = np.log2(_cpm + 0.5)

                    # 2) Top-variance genes
                    _gvar = _logcpm.var(axis=1)
                    _top = _gvar.nlargest(int(_od_topvar)).index
                    _mat = _logcpm.loc[_top].T  # samples × genes

                    # 3) Group-residual (removes condition differences)
                    _mode_label = "all-mixed"
                    if _od_use_resid and _od_groups is not None:
                        _gs = pd.Series(_od_groups, index=_mat.index)
                        for _g in _gs.unique():
                            _msk = _gs == _g
                            _mat.loc[_msk] = (_mat.loc[_msk]
                                              - _mat.loc[_msk].mean(axis=0))
                        _mode_label = "group-residual"

                    # 4) PCA (sklearn)
                    from sklearn.decomposition import PCA
                    _n_comp = min(int(_od_K), _mat.shape[0] - 1)
                    _pca_ = PCA(n_components=_n_comp)
                    _scores = _pca_.fit_transform(_mat.values)
                    _scores_df = pd.DataFrame(
                        _scores, index=_od_cts.columns,
                        columns=[f"PC{i+1}" for i in range(_n_comp)])

                    # 5) Mahalanobis (MCD or standard)
                    _md_sq = None
                    _method = None
                    if _od_robust:
                        try:
                            from sklearn.covariance import MinCovDet
                            _mcd = MinCovDet(random_state=0).fit(_scores)
                            _md_sq = _mcd.mahalanobis(_scores)
                            _method = "MCD (robust)"
                        except Exception as _e:
                            st.warning(f"MCD failed ({_e}). Falling back to standard estimation")
                    if _md_sq is None:
                        _mu = _scores.mean(axis=0)
                        try:
                            _inv = np.linalg.inv(np.cov(_scores, rowvar=False))
                        except np.linalg.LinAlgError:
                            _inv = np.linalg.pinv(np.cov(_scores, rowvar=False))
                        _md_sq = np.array([(s - _mu) @ _inv @ (s - _mu).T
                                           for s in _scores])
                        _method = "Standard (non-robust)"

                    from scipy.stats import chi2
                    _cut = chi2.ppf(1 - float(_od_alpha), df=int(_n_comp))
                    _pv = 1 - chi2.cdf(_md_sq, df=int(_n_comp))

                    _od_tbl = pd.DataFrame({
                        'sample':  _od_cts.columns,
                        'group':   _od_groups if _od_groups else ['-'] * _od_cts.shape[1],
                        'MD^2':    np.round(_md_sq, 3),
                        'p-value': np.round(_pv, 4),
                        'outlier': _md_sq > _cut,
                    }).sort_values('MD^2', ascending=False)

                    # persist
                    st.session_state.bqc_od_table   = _od_tbl
                    st.session_state.bqc_od_method  = _method
                    st.session_state.bqc_od_K       = _n_comp
                    st.session_state.bqc_od_cut     = _cut
                    st.session_state.bqc_od_alpha_v = float(_od_alpha)
                    st.session_state.bqc_od_mode    = _mode_label
                    st.session_state.bqc_od_scores  = _scores_df
                    st.session_state.bqc_od_var     = _pca_.explained_variance_ratio_
                except Exception as _e:
                    st.error(f"Calculation failed: {_e}")

        # --- Display (persist across reruns) ---
        if ('bqc_od_table' in st.session_state
                and st.session_state.bqc_od_table is not None):
            _od_tbl = st.session_state.bqc_od_table
            _method = st.session_state.bqc_od_method
            _K = st.session_state.bqc_od_K
            _cut = st.session_state.bqc_od_cut
            _alpha_v = st.session_state.bqc_od_alpha_v
            _mode_label = st.session_state.bqc_od_mode

            st.caption(f"Method: **{_method}** | PCs: {_K} | "
                       f"chi²({_K}, 1-{_alpha_v}) cutoff: {_cut:.3f} | "
                       f"Mode: **{_mode_label}**")

            _n_out = int(_od_tbl['outlier'].sum())
            if _n_out > 0:
                _names = _od_tbl.loc[_od_tbl['outlier'], 'sample'].tolist()
                st.warning(f"⚠️ **{_n_out} outlier sample(s) detected**: "
                           f"{', '.join(map(str, _names))}")
            else:
                st.success("✓ No outliers detected at the chosen cutoff.")

            st.dataframe(_od_tbl, use_container_width=True)

            # PCA plot (PC1-PC2) with outlier highlight
            _scores_df = st.session_state.bqc_od_scores
            _var = st.session_state.bqc_od_var
            _ol_set = set(_od_tbl.loc[_od_tbl['outlier'], 'sample'])
            _ok_msk = ~_scores_df.index.isin(_ol_set)
            _ng_msk = _scores_df.index.isin(_ol_set)

            _figo = go.Figure()
            # color by group if groups were specified
            if (_od_tbl['group'] != '-').any():
                _g_map = dict(zip(_od_tbl['sample'], _od_tbl['group']))
                _colors_set = list(plt.cm.tab10.colors)
                _u_groups = sorted(set(_g_map.values()))
                _color_map = {g: f'rgb{tuple(int(c*255) for c in _colors_set[i % 10])}'
                              for i, g in enumerate(_u_groups)}
                for _g in _u_groups:
                    _smp = [s for s in _scores_df.index if _g_map[s] == _g]
                    _smp_ok = [s for s in _smp if s not in _ol_set]
                    if _smp_ok:
                        _figo.add_trace(go.Scatter(
                            x=_scores_df.loc[_smp_ok, 'PC1'],
                            y=_scores_df.loc[_smp_ok, 'PC2'],
                            mode='markers+text', name=_g,
                            marker=dict(size=12, color=_color_map[_g]),
                            text=_smp_ok, textposition='top center'))
            else:
                _figo.add_trace(go.Scatter(
                    x=_scores_df.loc[_ok_msk, 'PC1'],
                    y=_scores_df.loc[_ok_msk, 'PC2'],
                    mode='markers+text', name='OK',
                    marker=dict(size=12, color='steelblue'),
                    text=_scores_df.index[_ok_msk], textposition='top center'))
            if _ng_msk.any():
                _figo.add_trace(go.Scatter(
                    x=_scores_df.loc[_ng_msk, 'PC1'],
                    y=_scores_df.loc[_ng_msk, 'PC2'],
                    mode='markers+text', name='Outlier',
                    marker=dict(size=18, color='red', symbol='star',
                                line=dict(color='black', width=1.5)),
                    text=_scores_df.index[_ng_msk], textposition='top center',
                    textfont=dict(color='red', size=14)))
            _figo.update_layout(
                title=f'PCA outlier detection ({_mode_label})',
                xaxis_title=f'PC1 ({_var[0]*100:.1f}%)',
                yaxis_title=f'PC2 ({_var[1]*100:.1f}%)',
                width=750, height=550, plot_bgcolor='white',
                xaxis=dict(zeroline=True, zerolinecolor='lightgray'),
                yaxis=dict(zeroline=True, zerolinecolor='lightgray'))
            st.plotly_chart(_figo, use_container_width=True)

            # Download
            st.download_button(
                "Download outlier table (TSV)",
                data=_od_tbl.to_csv(index=False, sep='\t').encode('utf-8'),
                file_name="bulk_qc_outlier.tsv",
                mime="text/tab-separated-values",
                key="bqc_od_dl")


# -----------------------------------------------------------------------------
# Tab: Summary & Export
# -----------------------------------------------------------------------------
with tab_summary:
    # ---- Manual covariate upload ----
    # (Ported over from the old Upload tab. Loads manual covariates such as
    # RIN, mito%, and batch from CSV/TSV/Excel and left-joins them into the
    # merged QC table.)
    with st.expander("📎 Manual covariates (optional): RIN, batch, extraction date, etc."):
        st.caption("Upload RIN, mito%, extraction batch, etc. as CSV/TSV/Excel. "
                   "Column 1 is used as the sample name; the remaining columns "
                   "are merged into the QC table.")
        _cov_file = st.file_uploader(
            "Covariate file (sample x cov)",
            type=["csv", "tsv", "txt", "xlsx"], key="bqc_cov_up")
        if _cov_file is not None:
            try:
                if _cov_file.name.endswith(".xlsx"):
                    _cov_df = pd.read_excel(_cov_file, index_col=0)
                elif _cov_file.name.endswith(".csv"):
                    _cov_df = pd.read_csv(_cov_file, index_col=0)
                else:
                    _cov_df = pd.read_csv(_cov_file, sep="\t", index_col=0)
                _cov_df.index = _cov_df.index.astype(str).map(_clean_name)
                _cov_df.index.name = "sample"
                st.session_state.extra_cov_df = _cov_df
                st.success(f"Loaded {_cov_df.shape[0]} samples × "
                           f"{_cov_df.shape[1]} covariates.")
                st.dataframe(_cov_df.head(), use_container_width=True)
            except Exception as _e:
                st.error(f"Failed to load covariate file: {_e}")

    # ---- merge ----
    def _to_df(recs):
        return pd.DataFrame(recs) if recs else None

    df_star = _to_df(st.session_state.star_records)
    df_fc   = _to_df(st.session_state.fc_records)
    df_fp   = _to_df(st.session_state.fastp_records)
    df_cov  = st.session_state.extra_cov_df

    parts = []
    for d in (df_star, df_fc, df_fp):
        if d is not None and not d.empty:
            parts.append(d.set_index("sample"))
    if df_cov is not None and not df_cov.empty:
        parts.append(df_cov)

    if not parts:
        st.info("Please load at least one type of QC file from the "
                "STAR / featureCounts / fastp tabs.")
    else:
        # outer-join to take the union of samples; missing values become NaN
        merged = parts[0].join(parts[1:], how="outer")
        merged.index.name = "sample"
        # fix sample order for display (alphabetical)
        merged = merged.sort_index()

        # ---- unmatched sample diagnostic ----
        sample_sets = {
            "STAR": set(df_star["sample"]) if df_star is not None else set(),
            "FC":   set(df_fc["sample"])   if df_fc   is not None else set(),
            "fastp": set(df_fp["sample"])  if df_fp   is not None else set(),
            "covariate": set(df_cov.index) if df_cov is not None else set(),
        }
        present = {k: v for k, v in sample_sets.items() if v}
        if len(present) >= 2:
            common = set.intersection(*present.values())
            all_samples = set.union(*present.values())
            missing = all_samples - common
            if missing:
                with st.expander(f"⚠️ {len(missing)} sample(s) are missing "
                                 f"data from at least one source"):
                    diag = pd.DataFrame(
                        {src: [s in v for s in sorted(all_samples)]
                         for src, v in present.items()},
                        index=sorted(all_samples))
                    st.dataframe(diag, use_container_width=True)
                    st.caption("True = the sample is present in that source. "
                               "Adjusting the sidebar 'Strip suffix (regex)' "
                               "setting can improve the match rate between "
                               "sample names.")

        st.markdown("#### Merged QC table")
        st.dataframe(merged, use_container_width=True)

        # ---- warnings ----
        st.markdown("#### Warnings")
        df_merged_reset = merged.reset_index()
        warns = evaluate_warnings(df_merged_reset, _CUSTOM_RULES)
        if not warns:
            st.success("All thresholds passed.")
        else:
            wdf = pd.DataFrame(warns, columns=["sample", "rule", "actual"])
            st.dataframe(wdf, use_container_width=True)
            for _, row in wdf.iterrows():
                st.warning(f"**{row['sample']}** — {row['rule']} "
                           f"({row['actual']})")

        # ---- heatmap ----
        st.markdown("#### QC metric heatmap (per-metric z-score)")
        select_cols = st.multiselect(
            "Metrics to show in the heatmap",
            options=[c for c in merged.columns
                     if pd.api.types.is_numeric_dtype(merged[c])],
            default=[c for c in [
                "input_reads", "uniq_mapped_pct", "multi_mapped_pct",
                "unmapped_pct", "mapping_pct", "mismatch_rate_pct",
                "fc_assigned_pct", "fp_q30_after_pct", "fp_passed_pct"
            ] if c in merged.columns],
            key="bqc_heatmap_cols")
        if select_cols:
            hm = metrics_heatmap(df_merged_reset, cols=select_cols)
            if hm is not None:
                st.plotly_chart(hm, use_container_width=True)

        # ---- Export ----
        st.markdown("#### Export")
        st.caption(
            "The exported TSV has rows = samples, columns = QC metrics. "
            "Passing the column names to 'Add additional covariates' on the "
            "\"DESeq2 etc\" differential expression page lets you use them "
            "directly as covariates "
            "(specify `fc_assigned_pct`, `fp_q30_after_pct`, `EC_z`, etc. as continuous).")

        with st.expander("❓ When should I use QC covariates? (not needed for a standard DESeq2 analysis)"):
            st.markdown("""
**Bottom line**: for homogeneous standard experiments (e.g. comparing
conditions in the same batch of equivalent-quality mouse samples),
**adding QC covariates is unnecessary**. For this page, QC review and
outlier exclusion alone are sufficient.

**When adding covariates helps**:

1. **Absorbing variance when quality varies between conditions but isn't
   confounded with them** —
   When RIN, mapping rate, rRNA contamination, etc. vary between samples,
   putting them in the design (`~ RIN + condition`) lets the model absorb
   technical variance, increasing power to detect the condition effect.
   This is standard practice for human samples (postmortem tissue, clinical
   samples, cohort studies) — large-scale projects like GTEx and psychENCODE
   routinely use RIN and batch as covariates. DESeq2 officially supports
   continuous covariates as well.

2. **A simple "observable" substitute for RUV / SVA** —
   Instead of estimating latent factors (RUVSeq: Risso et al. *Nat Biotechnol*
   2014 / svaseq: Leek *NAR* 2014), directly include measured technical
   factors. The advantage is that what was corrected for is explicit.

**When NOT to use this**:

- **Small sample sizes** (e.g. 3 vs 3): covariates cost degrees of freedom
  and can actually reduce power
- **QC metrics correlated with condition** (e.g. only the treatment group has
  low RIN): including them can absorb genuine biological signal, which is
  dangerous. Always visually check for correlation with condition using this
  page's heatmap. If such a correlation exists, treat it as an experimental
  design issue rather than something to fix with covariate correction.
""")

        tsv_bytes = merged.to_csv(sep="\t", index=True).encode("utf-8")
        st.download_button(
            "📋 Download QC table (TSV)",
            data=tsv_bytes,
            file_name=f"bulk_qc_table_{time.strftime('%Y%m%d_%H%M%S')}.tsv",
            mime="text/tab-separated-values",
            key="bqc_download_tsv")

        # csv (fallback for English-language environments)
        csv_bytes = merged.to_csv(sep=",", index=True).encode("utf-8")
        st.download_button(
            "📋 Download QC table (CSV)",
            data=csv_bytes,
            file_name=f"bulk_qc_table_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key="bqc_download_csv")
