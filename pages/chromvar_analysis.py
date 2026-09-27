"""chromVAR — TF motif accessibility deviation analysis.

Given an ATAC-seq (or ChIP) peak × sample count matrix and a peak BED file,
computes TF activity (deviation z-scores) for JASPAR motifs.
"""
from __future__ import annotations

import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

st.set_page_config(page_title="chromVAR", page_icon="🧬", layout="wide")
st.title("🧬 chromVAR — TF motif accessibility deviation")
st.caption(
    "Estimate per-JASPAR-motif (TF) deviation z-scores from an ATAC-seq peak × sample count matrix. "
    "A per-sample TF activity assessment that complements TOBIAS footprinting."
)

with st.expander("ℹ️ What is chromVAR / what does it tell you", expanded=False):
    st.markdown("""
**chromVAR** (Schep et al., *Nature Methods* 2017) computes, for each TF motif, a "sample-to-sample
accessibility deviation" z-score from a **peak × sample count matrix**, a **peak BED**, and a
**TF motif PWM library** (e.g. JASPAR) — for ATAC-seq (and ChIP-seq) data.

### What you get
- ✅ **Which TFs show variable activity across samples** (variability test)
- ✅ **A per-sample TF activity profile** (deviation z-score)
- ✅ Sample clustering (based on the TF deviation matrix)
- ✅ Differential TF activity between groups (condition A vs. B)

### vs. TOBIAS
- chromVAR: takes a peak × sample count matrix as input, works for **both bulk and scATAC**, based on motif occupancy
- TOBIAS: takes BAM as input, uses the **footprint signal directly**, based on the Tn5 cut profile
- The two are complementary: TOBIAS is more precise for specific binding events, chromVAR is stronger for an overview of global TF activity

### Input format
- Peak count matrix (`.tsv` / `.csv`): rows are peaks, columns are samples
- Peak BED (`.bed`): chr/start/end in the same order and count as the peaks in the matrix above
""")


# ─── Input ─────────────────────────────────────────────────────
st.markdown("### 1. Input files")

col1, col2 = st.columns(2)
with col1:
    counts_file = st.file_uploader(
        "Peak × sample count matrix (TSV/CSV)",
        type=["tsv", "csv", "txt"],
        help="Rows = peaks (1st column = peak ID), columns = samples, values = read counts (integers)",
    )
with col2:
    peaks_file = st.file_uploader(
        "Peak BED (chr/start/end)",
        type=["bed", "txt", "tsv"],
        help="Must have the same order and number of peaks as the count matrix",
    )

if counts_file is None or peaks_file is None:
    st.info("Please upload both the peak count matrix and the peak BED file.")
    st.stop()


@st.cache_data
def _parse_counts(fname: str, raw: bytes) -> pd.DataFrame:
    bio = io.BytesIO(raw)
    try:
        df = pd.read_csv(bio, sep="\t", index_col=0)
        if df.shape[1] == 0:
            raise ValueError
    except Exception:
        bio.seek(0)
        df = pd.read_csv(bio, index_col=0)
    return df.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)


@st.cache_data
def _parse_bed(fname: str, raw: bytes) -> pd.DataFrame:
    """Read a BED file — robust to track/browser headers, comments, and mixed delimiters."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    data_lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("track") or s.startswith("browser"):
            continue
        if "\t" in s:
            parts = s.split("\t")
        elif "," in s:
            parts = s.split(",")
        else:
            parts = s.split()
        if len(parts) < 3:
            continue
        try:
            int(parts[1]); int(parts[2])
        except (ValueError, IndexError):
            continue
        data_lines.append(parts[:3])
    if not data_lines:
        raise ValueError("No valid BED data lines found (chr, start, end)")
    df = pd.DataFrame(data_lines, columns=["chr", "start", "end"])
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    if not df["chr"].astype(str).str.startswith("chr").any():
        df["chr"] = "chr" + df["chr"].astype(str)
    return df


try:
    counts_df = _parse_counts(counts_file.name, counts_file.getvalue())
    peaks_df = _parse_bed(peaks_file.name, peaks_file.getvalue())
except Exception as e:
    st.error(f"Failed to load: {e}")
    st.stop()

if len(counts_df) != len(peaks_df):
    st.error(f"Row count mismatch between counts ({len(counts_df)} peaks) and BED ({len(peaks_df)} peaks)")
    st.stop()


def _guess_species(df: pd.DataFrame) -> tuple[str, str, str]:
    """Guess human vs. mouse from the BED's chr names / coordinates. Returns (genome, taxid_label, rationale)."""
    chrs = set(df["chr"].astype(str).str.lower().unique())
    nums = set()
    for c in chrs:
        m = re.match(r"chr(\d+)$", c)
        if m:
            nums.add(int(m.group(1)))
    max_pos = int(df["end"].max())
    if any(n >= 20 for n in nums):
        return ("hg38", "9606 (Homo sapiens)", f"chr20+ detected → human (max chr{max(nums)})")
    if 19 in nums and not any(n >= 20 for n in nums):
        return ("mm10", "10090 (Mus musculus)", "only chr1-19 present → mouse")
    if max_pos > 200_000_000:
        return ("hg38", "9606 (Homo sapiens)", f"max end={max_pos:,} bp > 200 Mb → human")
    return ("mm10", "10090 (Mus musculus)", "could not determine — defaulting to mm10")


guessed_genome, guessed_taxid, guess_reason = _guess_species(peaks_df)

st.success(f"✅ {len(counts_df):,} peaks × {counts_df.shape[1]} samples — estimated species: **{guessed_genome}** ({guess_reason})")
with st.expander("preview", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**counts (top 5):**")
        st.dataframe(counts_df.head())
    with c2:
        st.markdown("**peaks (top 5):**")
        st.dataframe(peaks_df.head())


# ─── Parameters ────────────────────────────────────────────────
st.markdown("### 2. Parameters")
col1, col2, col3 = st.columns(3)
_g_opts = ["hg38", "mm10"]
_t_opts = ["9606 (Homo sapiens)", "10090 (Mus musculus)", "all vertebrates"]
with col1:
    genome = st.selectbox(
        "Genome",
        _g_opts,
        index=_g_opts.index(guessed_genome) if guessed_genome in _g_opts else 0,
        help="Auto-estimated from the BED (chr20+ → human, up to chr19 → mouse). Can be overridden manually.",
    )
with col2:
    jaspar_collection = st.selectbox(
        "JASPAR2024 collection",
        ["CORE", "UNVALIDATED"],
        index=0,
        help="CORE: validated TF motifs (recommended); UNVALIDATED is experimental",
    )
with col3:
    species_tax = st.selectbox(
        "Species (NCBI taxid)",
        _t_opts,
        index=_t_opts.index(guessed_taxid) if guessed_taxid in _t_opts else 0,
        help="TF motif filter for JASPAR (auto-estimated to match the genome)",
    )

col4, col5 = st.columns(2)
with col4:
    min_peak_counts = st.number_input(
        "Filter peaks: min count per peak",
        value=10, min_value=0, step=5,
        help="Exclude low-count peaks (filterPeaks)",
    )
with col5:
    n_top_var = st.number_input(
        "Top N variable motifs (visualize)",
        value=20, min_value=5, max_value=200, step=5,
    )


# ─── Run ─────────────────────────────────────────────────────
if not st.button("🚀 Run chromVAR", width='stretch'):
    st.stop()

GENOME_BSG = {
    "hg38": "BSgenome.Hsapiens.UCSC.hg38",
    "mm10": "BSgenome.Mmusculus.UCSC.mm10",
}
taxid_map = {
    "9606 (Homo sapiens)": "9606",
    "10090 (Mus musculus)": "10090",
    "all vertebrates": "",
}
taxid = taxid_map[species_tax]

with st.spinner("Running chromVAR (motif match + deviations)..."):
    try:
        # write tmp files
        tmp_dir = "/tmp"
        tmp_cnt = f"{tmp_dir}/_cv_counts_{os.getpid()}.tsv"
        tmp_bed = f"{tmp_dir}/_cv_peaks_{os.getpid()}.bed"
        counts_df.to_csv(tmp_cnt, sep="\t")
        peaks_df.to_csv(tmp_bed, sep="\t", header=False, index=False)

        ro.r.assign("counts_file", tmp_cnt)
        ro.r.assign("peaks_file", tmp_bed)
        ro.r.assign("bsg_pkg", GENOME_BSG[genome])
        ro.r.assign("jaspar_collection", jaspar_collection)
        ro.r.assign("taxid_str", taxid)
        ro.r.assign("min_peak_counts", int(min_peak_counts))

        ro.r(f'''
        suppressMessages({{
            library(chromVAR); library(motifmatchr); library(JASPAR2024)
            library(TFBSTools); library(GenomicRanges)
            library(SummarizedExperiment); library({GENOME_BSG[genome]})
        }})

        # peak count matrix
        cnt <- as.matrix(read.table(counts_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE))
        bed <- read.table(peaks_file, sep="\t", header=FALSE, col.names=c("chr","start","end"))

        # GRanges
        peaks <- GRanges(seqnames=bed$chr, ranges=IRanges(start=bed$start+1, end=bed$end))

        # SummarizedExperiment
        sample_info <- DataFrame(sample=colnames(cnt), row.names=colnames(cnt))
        rse <- SummarizedExperiment(
            assays = list(counts = cnt),
            rowRanges = peaks,
            colData = sample_info
        )

        # Add GC bias info (needed by chromVAR when computing motif accessibility)
        bsg <- get(bsg_pkg)
        rse <- addGCBias(rse, genome = bsg)

        # Filter low-count peaks
        rse <- filterPeaks(rse, min_fragments_per_peak = min_peak_counts, non_overlapping = FALSE)
        cat("After filterPeaks:", nrow(rse), "peaks remain\\n")

        # Get JASPAR2024 motifs
        jdb <- JASPAR2024()
        sqlite_path <- jdb@db
        opts <- list()
        opts[["collection"]] <- jaspar_collection
        if (nchar(taxid_str) > 0) {{
            opts[["tax_group"]] <- NULL
            opts[["species"]] <- as.numeric(taxid_str)
        }} else {{
            opts[["tax_group"]] <- "vertebrates"
        }}
        # TFBSTools::getMatrixSet
        motifs <- getMatrixSet(sqlite_path, opts)
        cat("Loaded", length(motifs), "motifs\\n")

        # Match motifs to peaks
        motif_ix <- matchMotifs(motifs, rse, genome = bsg)

        # Compute deviations
        dev <- computeDeviations(object = rse, annotations = motif_ix)
        var_tbl <- computeVariability(dev)
        dev_mat <- deviations(dev)  # motif x sample
        z_mat   <- deviationScores(dev)  # motif x sample (z-scores)

        # Annotate row names with TF name (motif name)
        rownames(z_mat)   <- paste(rownames(z_mat),   sapply(motifs[rownames(z_mat)],   name), sep=" | ")
        rownames(dev_mat) <- paste(rownames(dev_mat), sapply(motifs[rownames(dev_mat)], name), sep=" | ")
        ''')

        # Pull data into Python
        with localconverter(ro.default_converter + pandas2ri.converter):
            z_df = ro.conversion.rpy2py(ro.r("as.data.frame(z_mat)"))
            var_df = ro.conversion.rpy2py(ro.r("as.data.frame(var_tbl)"))
    except Exception as e:
        st.error(f"chromVAR run failed: {type(e).__name__}: {e}")
        import traceback
        with st.expander("Details"):
            st.code(traceback.format_exc())
        st.stop()


# ─── Display ──────────────────────────────────────────────────
st.markdown("### 3. Results")

st.markdown(f"#### Motif variability (top {n_top_var})")
top_var = var_df.sort_values("variability", ascending=False).head(int(n_top_var))
st.dataframe(top_var, width='stretch')

# Bar plot of top variable motifs
fig1, ax1 = plt.subplots(figsize=(10, max(4, 0.3 * len(top_var))))
top_plot = top_var.iloc[::-1]
ax1.barh(top_plot.index, top_plot["variability"], color="#5a9bd5")
ax1.set_xlabel("Variability (chromVAR)")
ax1.set_title(f"Top {n_top_var} variable TF motifs")
plt.tight_layout()
st.pyplot(fig1)

# Heatmap of deviation z-scores (top variable motifs)
st.markdown(f"#### Deviation z-score heatmap (top {n_top_var} variable motifs)")
top_motifs = top_var.index.tolist()
heat_df = z_df.loc[top_motifs]
fig2, ax2 = plt.subplots(figsize=(max(8, 0.5 * heat_df.shape[1]),
                                   max(6, 0.35 * heat_df.shape[0])))
sns.heatmap(heat_df, cmap="RdBu_r", center=0,
            cbar_kws={"label": "deviation z-score"}, ax=ax2)
ax2.set_title("Per-sample TF motif deviation z-score")
plt.tight_layout()
st.pyplot(fig2)

# Full table
with st.expander("Full variability table"):
    st.dataframe(var_df.sort_values("variability", ascending=False),
                 width='stretch', height=400)


# ─── Download ─────────────────────────────────────────────────
st.markdown("### 4. Download")

z_bytes = z_df.to_csv(sep="\t").encode("utf-8")
var_bytes = var_df.to_csv(sep="\t").encode("utf-8")

png1, png2 = io.BytesIO(), io.BytesIO()
fig1.savefig(png1, format="png", dpi=150, bbox_inches="tight")
fig2.savefig(png2, format="png", dpi=150, bbox_inches="tight")

params = "\n".join([
    f"genome: {genome}",
    f"JASPAR collection: {jaspar_collection}",
    f"species filter: {species_tax}",
    f"min peak counts: {min_peak_counts}",
    f"n peaks input: {len(counts_df)}",
    f"n samples: {counts_df.shape[1]}",
    f"n motifs analyzed: {len(var_df)}",
])

@st.cache_data
def _zip_all(z: bytes, v: bytes, p1: bytes, p2: bytes, params: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z_:
        z_.writestr("deviation_zscores.tsv", z)
        z_.writestr("motif_variability.tsv", v)
        z_.writestr("top_variability_barplot.png", p1)
        z_.writestr("top_zscore_heatmap.png", p2)
        z_.writestr("parameters.txt", params)
    return buf.getvalue()

col_dl1, col_dl2, col_dl3 = st.columns(3)
with col_dl1:
    st.download_button("📋 Z-scores TSV", z_bytes,
                        f"chromvar_zscore_{genome}.tsv", "text/tab-separated-values",
                        width='stretch')
with col_dl2:
    st.download_button("📋 Variability TSV", var_bytes,
                        f"chromvar_variability_{genome}.tsv", "text/tab-separated-values",
                        width='stretch')
with col_dl3:
    st.download_button("📦 All ZIP",
                        _zip_all(z_bytes, var_bytes, png1.getvalue(), png2.getvalue(), params),
                        f"chromvar_{genome}.zip", "application/zip",
                        width='stretch')
