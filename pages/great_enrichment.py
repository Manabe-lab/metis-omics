"""GREAT (Genomic Regions Enrichment of Annotations Tool) enrichment analysis.

Runs GO / MSigDB enrichment on a peak BED file via rGREAT.
Fully local implementation using local TxDb / msigdbr instead of the
online GREAT web service (works offline).
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

# matplotlib (for PDF output)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# rpy2
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

st.set_page_config(page_title="GREAT Enrichment", page_icon="🧬", layout="wide")
st.title("🧬 GREAT — Genomic Regions Enrichment Analysis")
st.caption(
    "Run GO / MSigDB enrichment on a peak BED file via **rGREAT**."
    " Cis-regulatory enrichment analysis for ChIP-seq / ATAC-seq peaks."
    " Fully local implementation (TxDb + msigdbr, no external API)."
)

with st.expander("ℹ️ What GREAT is / what it tells you", expanded=False):
    st.markdown("""
**GREAT** (McLean et al. *Nat Biotechnol* 2010) detects "cis-regulatory" enrichment of
**peak regions**, based on the functional annotation (GO / pathway) of nearby genes.

- Conventional gene-list enrichment (GSEApy / decoupleR) starts from a **gene list**
- GREAT starts from **genomic regions (BED)**: each peak is first assigned to nearby genes
  (cis-regulatory domains), and enrichment is then computed
- Ideal for ChIP-seq TF binding peaks / ATAC-seq open chromatin regions

**Statistics**: both a binomial test (region-based) and a hypergeometric test (gene-based)
are computed. fold_enrichment is a ratio of region lengths; fold_enrichment_hyper is a ratio
of gene counts.

**regulatory domain modes**:
- `basalPlusExt` (default): each gene gets a basal domain (5 kb upstream + 1 kb downstream
  of the TSS), extended (max 1 Mb) as long as it does not overlap the neighboring gene
- `twoClosest`: each region is assigned to the two closest genes (no overlap restriction)
- `oneClosest`: each region is assigned to the single closest gene
""")
    st.image(
        "/app/static/great_region_gene_explainer.png",
        caption="How to read the Region–Gene association graphs (image source: kazumaxneo blog 2021-05-15 — https://kazumaxneo.hatenablog.com/entry/2021/05/15/235500)",
        width='stretch',
    )


# ─── Input ─────────────────────────────────────────────────────
st.markdown("### 1. Input files")
bed_file = st.file_uploader(
    "Peak BED file (chr, start, end + optional cols)",
    type=["bed", "txt", "tsv"],
    help="Peak caller output BED from MACS3/HOMER/SEACR/GoPeaks etc. Only the first 3 columns (chr, start, end) are used."
)

with st.expander("ℹ️ Background BED (optional) — defining the null regions", expanded=False):
    st.markdown("""
**Background = the regions over which the peak null distribution is scattered**:

- **Not specified (default)**: the whole genome is assumed as the null → peaks are randomly scattered genome-wide
- **Specified**: peaks are assumed to be randomly scattered **within the specified regions**

**Why it matters** — `fold_enrichment` (binomial) uses "the fraction of the **background regions**
covered by the regulatory domains of genes in the gene set" as the expected rate, so a different
background changes the result:

| Analysis | Recommended background |
|---|---|
| **ATAC-seq** | the **union of accessible peaks** across all samples — measures "enrichment within open chromatin". Using the whole genome as null tends to produce spurious enrichment of GO terms biased toward open chromatin |
| **ChIP-seq (single factor)** | union of input/IgG peaks, or mappable regions. For promoter analyses, an all-promoters BED also works |
| **Comparative analysis (TF A peaks vs TF B peaks)** | union of TF A + TF B peaks as background → "A-specific enrichment within the joint peak universe" |
| **Discovery / genome-wide exploration** | leaving it unspecified (whole genome) is fine |

⚠️ The background must **contain the input peaks** (input ⊂ background).
""")

bg_file = st.file_uploader(
    "Background BED (optional)",
    type=["bed", "txt", "tsv"],
    help="E.g. union of all ATAC peaks, IgG control peaks, mappable regions. If empty, the whole genome is used as null.",
    key="bg_bed_uploader",
)

if bed_file is None:
    st.info("Please upload a BED file.")
    st.stop()

# preview + parse
def _parse_bed_loose(file_obj) -> pd.DataFrame:
    """BED reader — robust to track/browser headers and mixed separators"""
    file_obj.seek(0)
    raw = file_obj.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    lines = raw.splitlines()
    # Skip # / track / browser / empty lines and keep only data lines
    data_lines = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("track") or s.startswith("browser"):
            continue
        # Auto-detect separator (tab > comma > whitespace)
        if "\t" in s:
            parts = s.split("\t")
        elif "," in s:
            parts = s.split(",")
        else:
            parts = s.split()
        if len(parts) < 3:
            continue
        # Verify start/end are numeric
        try:
            int(parts[1]); int(parts[2])
        except (ValueError, IndexError):
            continue
        data_lines.append(parts[:3])  # chr, start, end only
    if not data_lines:
        raise ValueError("No valid BED data lines found (chr, start, end)")
    return pd.DataFrame(data_lines, columns=["chr", "start", "end"])

try:
    bed_df = _parse_bed_loose(bed_file)
except Exception as e:
    st.error(f"Failed to read BED: {e}")
    st.stop()

if bed_df.shape[1] < 3:
    st.error(f"BED needs at least 3 columns (chr, start, end); detected {bed_df.shape[1]} columns")
    st.stop()

bed_df = bed_df.iloc[:, :3].copy()
bed_df.columns = ["chr", "start", "end"]
# coerce numeric
bed_df["start"] = pd.to_numeric(bed_df["start"], errors="coerce")
bed_df["end"] = pd.to_numeric(bed_df["end"], errors="coerce")
bed_df = bed_df.dropna().reset_index(drop=True)
bed_df["start"] = bed_df["start"].astype(int)
bed_df["end"] = bed_df["end"].astype(int)

# Auto-add chr prefix (normalize to UCSC style)
if not bed_df["chr"].astype(str).str.startswith("chr").any():
    bed_df["chr"] = "chr" + bed_df["chr"].astype(str)


def _guess_species(df: pd.DataFrame) -> tuple[str, str]:
    """Guess human / mouse from BED chr names / coordinates. Returns (species, reasoning message)"""
    chrs = set(df["chr"].astype(str).str.lower().unique())
    # extract numeric parts only
    nums = set()
    for c in chrs:
        m = re.match(r"chr(\d+)$", c)
        if m:
            nums.add(int(m.group(1)))
    max_pos = int(df["end"].max())
    # strong human signal: any of chr20-22 present
    if any(n >= 20 for n in nums):
        return ("hg38", f"chr20–22 detected → human (max chr{max(nums)})")
    # mouse: chr19 present + chr20 absent
    if 19 in nums and not any(n >= 20 for n in nums):
        return ("mm10", "only chr1–19 (no chr20+) → likely mouse")
    # inconclusive from chromosome names → fall back to max position
    # mouse chr1 = 195 Mb, human chr1 = 248 Mb
    if max_pos > 200_000_000:
        return ("hg38", f"max end={max_pos:,} bp > 200 Mb → human")
    return ("mm10", f"undetermined (max chr{max(nums) if nums else '?'}, max pos {max_pos:,} bp) — default mm10")


guessed_genome, guess_reason = _guess_species(bed_df)

# background BED (optional)
bg_df: pd.DataFrame | None = None
if bg_file is not None:
    try:
        bg_df = _parse_bed_loose(bg_file)
        bg_df = bg_df.iloc[:, :3].copy()
        bg_df.columns = ["chr", "start", "end"]
        bg_df["start"] = pd.to_numeric(bg_df["start"], errors="coerce")
        bg_df["end"]   = pd.to_numeric(bg_df["end"], errors="coerce")
        bg_df = bg_df.dropna().reset_index(drop=True)
        bg_df["start"] = bg_df["start"].astype(int)
        bg_df["end"]   = bg_df["end"].astype(int)
        if not bg_df["chr"].astype(str).str.startswith("chr").any():
            bg_df["chr"] = "chr" + bg_df["chr"].astype(str)
    except Exception as e:
        st.error(f"Failed to read background BED: {e}")
        st.stop()
    st.success(f"✅ Background: {len(bg_df):,} regions loaded")

st.success(f"✅ {len(bed_df):,} regions loaded — guessed species: **{guessed_genome}** ({guess_reason})")
with st.expander("preview (top 10)", expanded=False):
    st.dataframe(bed_df.head(10), width='stretch')


# ─── Parameters ────────────────────────────────────────────────
st.markdown("### 2. Parameters")
col1, col2 = st.columns(2)

_genome_opts = ["hg38", "hg19", "mm10", "mm39"]
with col1:
    genome = st.selectbox(
        "Genome assembly",
        _genome_opts,
        index=_genome_opts.index(guessed_genome) if guessed_genome in _genome_opts else 0,
        help=(
            "Auto-detected from BED chr names (human = chr20+ present / mouse = up to chr19)."
            " Annotation source: TxDb.* UCSC knownGene."
            " hg38=GENCODE v36 (2020) / hg19=GENCODE v19 (2013) / "
            " mm10=GENCODE VM23 (2019) / mm39=GENCODE VM34+ (newer)."
            " Note: for mouse, mm39 has the more up-to-date gene models."
        ),
    )

with col2:
    domain_mode = st.selectbox(
        "Regulatory domain mode",
        ["basalPlusExt", "twoClosest", "oneClosest"],
        index=0,
        help="basalPlusExt: GREAT default (basal domain from TSS, extended up to the neighboring gene). twoClosest: two closest genes. oneClosest: single closest gene.",
    )

col4, col5, col6 = st.columns(3)
with col4:
    basal_up = st.number_input("Basal upstream (bp)", value=5000, step=1000,
                                help="default 5000 (basalPlusExt only)")
with col5:
    basal_down = st.number_input("Basal downstream (bp)", value=1000, step=500,
                                  help="default 1000 (basalPlusExt only)")
with col6:
    extension = st.number_input("Max extension (bp)", value=1_000_000, step=100_000,
                                 help="default 1,000,000 = 1 Mb (basalPlusExt only)")

col7, col8 = st.columns(2)
with col7:
    min_set_size = st.number_input("Min gene set size", value=5, min_value=1, max_value=100)
with col8:
    fdr_threshold = st.number_input("FDR threshold (display)", value=0.05,
                                     min_value=0.001, max_value=1.0, format="%.3f")

n_top = st.slider("Top N terms (table + plot)", min_value=5, max_value=100, value=20, step=5)


# ─── Gene set selection (same scheme as GSEApy.py) ─────────────
st.markdown("### 3. Gene set selection")
species_dir_suffix = "_mouse" if genome.startswith("mm") else ""
species_label = "mouse" if species_dir_suffix else "human"

gene_set_mode = st.radio(
    "Gene set source",
    ["GO (rGREAT built-in)", "mSigDB", "Enrichr", "Homemade", "Your own GMT file"],
    index=1,
    horizontal=True,
    help=(
        "GO: rGREAT fetches GO terms from org.*.eg.db."
        " mSigDB / Enrichr / Homemade: select a local metis GMT."
        " Your own GMT: upload your own GMT (symbol or Entrez ID)."
    ),
)

go_sub_choice = None
gmt_dict: dict[str, list[str]] | None = None
gmt_files_picked: list[str] = []

def _read_gmt_file(filepath: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with open(filepath) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[parts[0]] = [g for g in parts[2:] if g]
    return out


if gene_set_mode == "GO (rGREAT built-in)":
    go_sub_choice = st.selectbox("GO category", ["GO:BP", "GO:MF", "GO:CC"], index=0)
elif gene_set_mode in ("mSigDB", "Enrichr", "Homemade"):
    dir_map = {
        "mSigDB":   f"db/mSigDB{species_dir_suffix}",
        "Enrichr":  f"db/enrichr_database{species_dir_suffix}",
        "Homemade": f"db/custum_gmt{species_dir_suffix}",
    }
    dir_path = dir_map[gene_set_mode]
    if not os.path.isdir(dir_path):
        st.error(f"DB directory not found: `{dir_path}` (cwd={os.getcwd()})")
        st.stop()
    files_avail = sorted(
        f for f in os.listdir(dir_path)
        if os.path.isfile(os.path.join(dir_path, f)) and (
            f.endswith(".gmt") or (gene_set_mode == "Enrichr" and f.endswith(".pkl"))
        )
    )
    if not files_avail:
        st.error(f"No GMT found in `{dir_path}`.")
        st.stop()
    # mSigDB: default to the latest Hallmark
    key_index = len(files_avail) - 1 if gene_set_mode == "mSigDB" else 0
    gmt_files_picked = st.multiselect(
        f"{gene_set_mode} GMT ({species_label})",
        files_avail,
        default=[files_avail[key_index]],
        help=f"Select multiple to merge. Directory: `{dir_path}`",
    )
    if not gmt_files_picked:
        st.info("Please select at least one GMT.")
        st.stop()
    if gene_set_mode == "Enrichr":
        # .pkl (Enrichr) is a pickled dict, directly a gene set dict
        import pickle
        gmt_dict = {}
        for fn in gmt_files_picked:
            with open(os.path.join(dir_path, fn), "rb") as fh:
                d = pickle.load(fh)
            if isinstance(d, dict):
                gmt_dict.update(d)
    else:
        gmt_dict = {}
        for fn in gmt_files_picked:
            gmt_dict.update(_read_gmt_file(os.path.join(dir_path, fn)))
    st.caption(f"Loaded {len(gmt_dict):,} gene sets from {len(gmt_files_picked)} file(s)")
elif gene_set_mode == "Your own GMT file":
    uploaded_gmt = st.file_uploader("Upload a GMT file", type=["gmt", "txt"])
    if uploaded_gmt is None:
        st.info("Please upload a GMT.")
        st.stop()
    gmt_dict = {}
    for line in uploaded_gmt.getvalue().decode("utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            gmt_dict[parts[0]] = [g for g in parts[2:] if g]
    gmt_files_picked = [uploaded_gmt.name]
    st.caption(f"Loaded {len(gmt_dict):,} gene sets from uploaded GMT")


# ─── Run ──────────────────────────────────────────────────────
if not st.button("🚀 Run GREAT enrichment", width='stretch'):
    st.stop()


# genome → TxDb / orgDb mapping
GENOME_TXDB = {
    "hg38": "TxDb.Hsapiens.UCSC.hg38.knownGene",
    "hg19": "TxDb.Hsapiens.UCSC.hg19.knownGene",
    "mm10": "TxDb.Mmusculus.UCSC.mm10.knownGene",
    "mm39": "TxDb.Mmusculus.UCSC.mm39.knownGene",
}
GENOME_SPECIES = {
    "hg38": "Homo sapiens", "hg19": "Homo sapiens",
    "mm10": "Mus musculus", "mm39": "Mus musculus",
}
GENOME_ORGDB = {
    "hg38": "org.Hs.eg.db", "hg19": "org.Hs.eg.db",
    "mm10": "org.Mm.eg.db", "mm39": "org.Mm.eg.db",
}

# Diagnostics: what the streamlit process's R session sees
with st.expander("🔧 R session diagnostics (check when rGREAT misbehaves)", expanded=False):
    diag = ro.r('''
    list(
        r_home    = R.home(),
        r_version = R.version.string,
        libpaths  = .libPaths(),
        rGREAT_find = tryCatch(find.package("rGREAT"), error=function(e) paste("ERR:", e$message)),
        rGREAT_installed = "rGREAT" %in% rownames(installed.packages()),
        loaded_GenomicRanges_ver = tryCatch(as.character(packageVersion("GenomicRanges")), error=function(e) "(not loaded)")
    )
    ''')
    st.json({
        "R_HOME": str(diag.rx2("r_home")[0]),
        "R version": str(diag.rx2("r_version")[0]),
        "libPaths": list(diag.rx2("libpaths")),
        "rGREAT find.package": str(diag.rx2("rGREAT_find")[0]),
        "rGREAT in installed.packages()": bool(diag.rx2("rGREAT_installed")[0]),
        "GenomicRanges version": str(diag.rx2("loaded_GenomicRanges_ver")[0]),
    })

# Run rGREAT (cached: same inputs are not recomputed → download button clicks do not retrigger)
import json as _json


@st.cache_data(show_spinner=False)
def _run_great_cached(
    bed_chr_tuple: tuple, bed_start_tuple: tuple, bed_end_tuple: tuple,
    bg_chr_tuple: tuple, bg_start_tuple: tuple, bg_end_tuple: tuple,
    genome: str, gene_set_mode: str, go_sub_choice: str | None,
    gmt_json: str, gmt_label: str,
    domain_mode: str, basal_up: int, basal_down: int, extension: int,
    min_set_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, bytes, dict]:
    """Run rGREAT and return the result data.
    Returns: (enrich_df, rga_df, rga_png_bytes, info_dict)
    info_dict: {n_gene_sets, n_genes_input, n_genes_mapped, ...}
    """
    txdb_pkg  = GENOME_TXDB[genome]
    orgdb_pkg = GENOME_ORGDB[genome]
    rga_png_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    info: dict = {}

    ro.globalenv["bed_chr"]   = ro.StrVector(list(bed_chr_tuple))
    ro.globalenv["bed_start"] = ro.IntVector(list(bed_start_tuple))
    ro.globalenv["bed_end"]   = ro.IntVector(list(bed_end_tuple))
    has_bg = bool(bg_chr_tuple)
    if has_bg:
        ro.globalenv["bg_chr"]   = ro.StrVector(list(bg_chr_tuple))
        ro.globalenv["bg_start"] = ro.IntVector(list(bg_start_tuple))
        ro.globalenv["bg_end"]   = ro.IntVector(list(bg_end_tuple))
        info["background_used"] = True
        info["background_n_regions"] = len(bg_chr_tuple)
    else:
        info["background_used"] = False
    ro.globalenv["txdb_pkg"]    = txdb_pkg
    ro.globalenv["domain_mode"] = domain_mode
    ro.globalenv["basal_up"]    = int(basal_up)
    ro.globalenv["basal_down"]  = int(basal_down)
    ro.globalenv["extension"]   = int(extension)
    ro.globalenv["min_set_size"] = int(min_set_size)
    ro.globalenv["rga_png_path"] = rga_png_path

    # Assemble the gene_sets argument
    if gene_set_mode == "GO (rGREAT built-in)":
        ro.globalenv["gs_arg"] = ro.StrVector([go_sub_choice or "GO:BP"])
        gs_arg_r = "gene_sets = gs_arg"
        info["mode"] = "GO"
        info["go"] = go_sub_choice
    else:
        gmt_dict = _json.loads(gmt_json)
        info["mode"] = gene_set_mode
        info["gmt_label"] = gmt_label
        info["n_gene_sets_input"] = len(gmt_dict)
        # Detect Entrez IDs (by fraction of numeric genes)
        all_genes_sample = []
        for vs in list(gmt_dict.values())[:50]:
            all_genes_sample.extend(vs[:20])
        is_entrez = (len(all_genes_sample) > 0 and
                     sum(1 for g in all_genes_sample if g.isdigit()) >= 0.9 * len(all_genes_sample))
        info["gmt_id_type_input"] = "Entrez" if is_entrez else "Symbol"

        if not is_entrez:
            # Symbol → Entrez conversion (org.*.eg.db / AnnotationDbi::select)
            # AnnotationDbi::select returns 1:many mappings as a long-format data.frame
            all_syms = sorted({g for vs in gmt_dict.values() for g in vs if g})
            ro.globalenv["syms"] = ro.StrVector(all_syms)
            ro.r(f'''
            suppressMessages({{
                library({orgdb_pkg}); library(AnnotationDbi)
            }})
            # select: if 1 symbol has multiple Entrez IDs → returns multiple rows (long format)
            mp_df <- AnnotationDbi::select(get("{orgdb_pkg}"),
                                            keys=syms, keytype="SYMBOL",
                                            columns="ENTREZID")
            mp_df <- mp_df[!is.na(mp_df$ENTREZID) & mp_df$ENTREZID != "NA", ]
            mp_df$ENTREZID <- as.character(mp_df$ENTREZID)
            colnames(mp_df) <- c("symbol", "entrez")
            ''')
            with localconverter(ro.default_converter + pandas2ri.converter):
                mp_df = ro.conversion.rpy2py(ro.r("mp_df"))
            # Keep 1 symbol → multiple Entrez as a list
            from collections import defaultdict
            sym2entrez_list: dict[str, list[str]] = defaultdict(list)
            for _, row in mp_df.iterrows():
                sym2entrez_list[str(row["symbol"])].append(str(row["entrez"]))
            # mapping statistics
            n_mapped_sym = len(sym2entrez_list)
            n_1to1 = sum(1 for v in sym2entrez_list.values() if len(v) == 1)
            n_1tomany = sum(1 for v in sym2entrez_list.values() if len(v) > 1)
            info["n_unique_symbols_input"] = len(all_syms)
            info["n_mapped_symbols"] = n_mapped_sym
            info["mapping_unmapped_symbols"] = len(all_syms) - n_mapped_sym
            info["mapping_1to1"] = n_1to1
            info["mapping_1tomany_symbols"] = n_1tomany
            info["mapping_total_entrez_records"] = sum(len(v) for v in sym2entrez_list.values())
            # Expand each gene set to Entrez (if 1 symbol maps to multiple Entrez, add them all)
            gmt_dict = {
                name: sorted({eid for sym in genes for eid in sym2entrez_list.get(sym, [])})
                for name, genes in gmt_dict.items()
            }
        # Drop empty / small gene sets
        gmt_dict = {k: list(set(v)) for k, v in gmt_dict.items() if len(set(v)) >= int(min_set_size)}
        info["n_gene_sets_used"] = len(gmt_dict)
        if not gmt_dict:
            raise ValueError("No valid gene sets (lower min_set_size or change the GMT)")
        # Pass to R as a named list
        gs_named = ro.ListVector({name: ro.StrVector(list(map(str, genes)))
                                  for name, genes in gmt_dict.items()})
        ro.globalenv["gs_list"] = gs_named
        gs_arg_r = "gene_sets = gs_list"

    bg_arg_r = ", background = bg_gr" if has_bg else ""
    ro.r(f'''
    suppressMessages({{
        library(rGREAT); library(GenomicRanges); library({txdb_pkg})
    }})
    gr <- GRanges(seqnames=bed_chr, ranges=IRanges(start=bed_start, end=bed_end))
    {"bg_gr <- GRanges(seqnames=bg_chr, ranges=IRanges(start=bg_start, end=bg_end))" if has_bg else ""}
    res <- great(
        gr, {gs_arg_r},
        tss_source = txdb_pkg, mode = domain_mode,
        basal_upstream = basal_up, basal_downstream = basal_down,
        extension = extension, min_gene_set_size = min_set_size{bg_arg_r},
        verbose = FALSE
    )
    tbl <- getEnrichmentTable(res)
    rga_raw <- getRegionGeneAssociations(res)
    rga_df <- data.frame(
        seqnames = as.character(seqnames(rga_raw)),
        start    = start(rga_raw),
        end      = end(rga_raw),
        width    = width(rga_raw),
        strand   = as.character(strand(rga_raw)),
        n_genes  = lengths(rga_raw$annotated_genes),
        annotated_genes = vapply(rga_raw$annotated_genes,
                                 function(x) paste(x, collapse=";"), character(1)),
        dist_to_TSS     = vapply(rga_raw$dist_to_TSS,
                                 function(x) paste(x, collapse=";"), character(1)),
        stringsAsFactors = FALSE
    )
    rownames(rga_df) <- as.character(seq_len(nrow(rga_df)))
    png(rga_png_path, width=1200, height=400, res=120)
    plotRegionGeneAssociations(res)
    dev.off()
    ''')

    with localconverter(ro.default_converter + pandas2ri.converter):
        enrich_df = ro.conversion.rpy2py(ro.r("tbl"))
        rga_df = ro.conversion.rpy2py(ro.r("rga_df"))
    if "p_adjust" in enrich_df.columns:
        enrich_df = enrich_df.sort_values("p_adjust").reset_index(drop=True)

    png_bytes = b""
    if os.path.isfile(rga_png_path) and os.path.getsize(rga_png_path) > 0:
        with open(rga_png_path, "rb") as f:
            png_bytes = f.read()
    return enrich_df, rga_df, png_bytes, info


# Serialize gmt_dict to a JSON string for the cache key
_gmt_json = _json.dumps(gmt_dict, sort_keys=True) if gmt_dict else ""
_gmt_label = ";".join(gmt_files_picked) if gmt_files_picked else ""
_gene_set_choice_repr = go_sub_choice if gene_set_mode == "GO (rGREAT built-in)" else f"{gene_set_mode}({_gmt_label})"

_bg_tuple = (
    tuple(bg_df["chr"].tolist()),
    tuple(int(x) for x in bg_df["start"].tolist()),
    tuple(int(x) for x in bg_df["end"].tolist()),
) if bg_df is not None else ((), (), ())

with st.spinner(f"Running GREAT ({genome}, {_gene_set_choice_repr}, {domain_mode}{', bg='+str(len(bg_df)) if bg_df is not None else ''})..."):
    try:
        enrich_df, rga_df, _rga_png_bytes, _great_info = _run_great_cached(
            tuple(bed_df["chr"].tolist()),
            tuple(int(x) for x in bed_df["start"].tolist()),
            tuple(int(x) for x in bed_df["end"].tolist()),
            _bg_tuple[0], _bg_tuple[1], _bg_tuple[2],
            genome, gene_set_mode, go_sub_choice or "",
            _gmt_json, _gmt_label,
            domain_mode, int(basal_up), int(basal_down), int(extension), int(min_set_size),
        )
    except Exception as e:
        st.error(f"GREAT execution error: {type(e).__name__}: {e}")
        st.stop()

# Show a summary of the gene set source / symbol→Entrez conversion
with st.expander("Gene set source details", expanded=False):
    st.json(_great_info)

if enrich_df is None or len(enrich_df) == 0:
    st.warning("No significant enrichment results. Try relaxing the thresholds or a different gene set.")
    st.stop()

# sort by p_adjust (binomial)
if "p_adjust" in enrich_df.columns:
    enrich_df = enrich_df.sort_values("p_adjust")

# Filtered view based on fold + p
sig_df = enrich_df[enrich_df.get("p_adjust", 1.0) <= fdr_threshold].copy()


# ─── Display ──────────────────────────────────────────────────
st.markdown(f"### 4. Results — {len(enrich_df):,} terms tested, {len(sig_df):,} significant (FDR ≤ {fdr_threshold})")

top_df = enrich_df.head(n_top).copy()

# Bar plot of -log10(p_adjust)
if "p_adjust" in top_df.columns and "description" in top_df.columns:
    import numpy as np
    plot_df = top_df.copy()
    plot_df["neg_log10_padj"] = -np.log10(plot_df["p_adjust"].clip(lower=1e-300))
    plot_df = plot_df.iloc[::-1]  # reversed so the most significant term is on top
    fig, ax = plt.subplots(figsize=(10, max(4, 0.3 * len(plot_df))))
    bars = ax.barh(plot_df["description"], plot_df["neg_log10_padj"], color="#4a90d9")
    ax.set_xlabel("-log10(adjusted p-value)")
    ax.set_title(f"Top {n_top} enriched terms — {_gene_set_choice_repr} ({genome}, {domain_mode})")
    ax.axvline(x=-np.log10(fdr_threshold), color="red", linestyle="--", alpha=0.5,
               label=f"FDR = {fdr_threshold}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)

# Region–Gene association graphs (rGREAT's standard 3 panels)
st.markdown("#### Region–Gene association graphs")
st.caption(
    "Summary of how GREAT assigned peaks to nearby genes."
    " Left: distribution of associated genes per region; middle: distribution of distances"
    " between regions and the nearest TSS; right: absolute-value distribution of those"
    " distances (depends on the regulatory domain mode)."
)
if _rga_png_bytes:
    st.image(_rga_png_bytes, width='stretch')

# Typical rga_df columns: seqnames, start, end, width, strand, annotated_genes, dist_to_TSS
# annotated_genes / dist_to_TSS may be list-columns, so expand them

def _explode_rga(df: pd.DataFrame) -> pd.DataFrame:
    """Convert rga_df to long format: 1 row = 1 (region, gene) pair.
    annotated_genes / dist_to_TSS were flattened to ;-separated strings on the R side."""
    out = df.copy()
    if "annotated_genes" not in out.columns:
        return out.reset_index(drop=True)
    # ";"-separated → list → explode
    out["annotated_genes"] = out["annotated_genes"].astype(str).str.split(";")
    if "dist_to_TSS" in out.columns:
        out["dist_to_TSS"] = out["dist_to_TSS"].astype(str).str.split(";")
        out = out.explode(["annotated_genes", "dist_to_TSS"])
        # dist_to_TSS to numeric
        out["dist_to_TSS"] = pd.to_numeric(out["dist_to_TSS"], errors="coerce")
    else:
        out = out.explode("annotated_genes")
    out = out.rename(columns={"annotated_genes": "gene"})
    out["gene"] = out["gene"].astype(str).str.strip()
    out = out[out["gene"] != ""]
    return out.reset_index(drop=True)

rga_long = _explode_rga(rga_df)
rga_long_cols = [c for c in ["seqnames", "start", "end", "strand", "gene", "dist_to_TSS"] if c in rga_long.columns]
rga_long = rga_long[rga_long_cols]

# Gene → Regions (1 row = 1 gene, with all regions associated with that gene)
if "gene" in rga_long.columns:
    def _fmt_region(row):
        return f"{row['seqnames']}:{int(row['start'])}-{int(row['end'])}"
    rga_long["_region_str"] = rga_long.apply(_fmt_region, axis=1)
    gene_to_regions = (
        rga_long.dropna(subset=["gene"])
        .groupby("gene")
        .agg(n_regions=("_region_str", "count"),
             regions=("_region_str", lambda s: ";".join(s.astype(str))),
             dists=("dist_to_TSS", lambda s: ";".join(str(int(x)) for x in s if pd.notna(x))))
        .reset_index()
        .sort_values("n_regions", ascending=False)
    )
    rga_long = rga_long.drop(columns=["_region_str"])
    gene_list = sorted(rga_long["gene"].dropna().astype(str).unique().tolist())
else:
    gene_to_regions = pd.DataFrame()
    gene_list = []

with st.expander(f"Region → Gene mapping ({len(rga_long):,} rows)", expanded=False):
    st.dataframe(rga_long, width='stretch', height=300)

with st.expander(f"Gene → Regions mapping ({len(gene_to_regions):,} genes)", expanded=False):
    st.dataframe(gene_to_regions, width='stretch', height=300)

with st.expander(f"Associated gene list ({len(gene_list):,} unique genes)", expanded=False):
    st.text("\n".join(gene_list[:200]) + ("\n..." if len(gene_list) > 200 else ""))

dl_col1, dl_col2, dl_col3 = st.columns(3)
with dl_col1:
    st.download_button(
        "📋 Region → Gene TSV",
        data=rga_long.to_csv(sep="\t", index=False).encode("utf-8"),
        file_name=f"great_region_to_gene_{genome}.tsv",
        mime="text/tab-separated-values",
        width='stretch',
    )
with dl_col2:
    st.download_button(
        "📋 Gene → Regions TSV",
        data=gene_to_regions.to_csv(sep="\t", index=False).encode("utf-8"),
        file_name=f"great_gene_to_regions_{genome}.tsv",
        mime="text/tab-separated-values",
        width='stretch',
    )
with dl_col3:
    st.download_button(
        "📋 Associated gene list",
        data="\n".join(gene_list).encode("utf-8"),
        file_name=f"great_gene_list_{genome}.txt",
        mime="text/plain",
        width='stretch',
    )

# Table
display_cols = [
    c for c in ["id", "description", "fold_enrichment", "p_value", "p_adjust",
                "observed_region_hits", "gene_set_size", "mean_tss_dist",
                "fold_enrichment_hyper", "p_value_hyper", "p_adjust_hyper"]
    if c in enrich_df.columns
]
st.markdown("#### Enrichment table")
st.dataframe(enrich_df[display_cols], width='stretch', height=400)


# ─── Download ─────────────────────────────────────────────────
st.markdown("### 5. Download")

@st.cache_data
def _make_zip(df_csv: bytes, fig_png: bytes, params_txt: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("great_enrichment.tsv", df_csv)
        if fig_png:
            z.writestr("top_terms_barplot.png", fig_png)
        z.writestr("parameters.txt", params_txt)
    return buf.getvalue()

csv_bytes = enrich_df.to_csv(sep="\t", index=False).encode("utf-8")

# Convert fig to PNG bytes (guard against the bar plot not being created)
png_bytes = b""
if "fig" in dir() and fig is not None:
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight")
    png_bytes = png_buf.getvalue()

params = "\n".join([
    f"genome: {genome}",
    f"gene set: {_gene_set_choice_repr}",
    f"regulatory domain mode: {domain_mode}",
    f"basal upstream: {basal_up}",
    f"basal downstream: {basal_down}",
    f"max extension: {extension}",
    f"min gene set size: {min_set_size}",
    f"FDR threshold (display): {fdr_threshold}",
    f"n regions: {len(bed_df)}",
    f"n terms tested: {len(enrich_df)}",
    f"n significant (FDR<={fdr_threshold}): {len(sig_df)}",
])

zip_bytes = _make_zip(csv_bytes, png_bytes, params)

col_dl1, col_dl2 = st.columns(2)
with col_dl1:
    st.download_button(
        "📋 Enrichment table (TSV)",
        data=csv_bytes,
        file_name=f"great_{genome}_{re.sub(r'[^a-zA-Z0-9]+', '_', _gene_set_choice_repr)}.tsv",
        mime="text/tab-separated-values",
        width='stretch',
    )
with col_dl2:
    st.download_button(
        "📦 All (TSV + plot + parameters) ZIP",
        data=zip_bytes,
        file_name=f"great_{genome}.zip",
        mime="application/zip",
        width='stretch',
    )
