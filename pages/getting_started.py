"""Getting Started — a guide for first-time users.

Explains, with screenshots, one complete run with the demo data
(data/demo/airway_counts.tsv): DESeq2 etc → Volcano plot → GSEApy. Nothing is computed here.

Screenshots are in static/getting_started/*.png. To retake them:
    python scripts/getting_started_screens.py --url http://localhost:8501
"""
from __future__ import annotations

import os

import streamlit as st

st.set_page_config(page_title="Getting Started", page_icon="🔰", layout="wide")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_IMG_DIR = os.path.join(_ROOT, "static", "getting_started")
_DEMO = os.path.join(_ROOT, "data", "demo", "airway_counts.tsv")


def fig(name, caption):
    path = os.path.join(_IMG_DIR, name)
    if os.path.exists(path):
        with st.container(border=True):
            st.image(path, caption=caption, use_container_width=True)


def link(path):
    try:
        st.page_link(path, icon=":material/chevron_right:")
    except Exception:
        st.caption(f"`{path}`")


st.title("🔰 Getting Started")
st.caption("A short guide for first-time users: how the screen is laid out, what input files look like, "
    "and one complete run with demo data, from a count table to DEGs, a volcano plot and GSEA.")

tab_screen, tab_input, tab_walk, tab_save, tab_help = st.tabs([
    "1. The screen",
    "2. Input files",
    "3. A first analysis",
    "4. Saving results",
    "5. Getting help",
])

# ============================================================
# 1. The screen
# ============================================================
with tab_screen:
    st.markdown("""
METIS is a collection of small apps, each doing one job (normalization, DEG detection, plotting and so on).
You carry an analysis forward by feeding the output of one app into the next.

- **Sidebar (left)**: the list of apps. Click a section name to open or close it. Frequently used apps are in bold.
- **🔍 Search apps**: type part of an app name to get a link to it. The fastest way when you know the name.
- **🤖 Ask AI Assistant**: describe what you want to do, and it suggests which app to use and how.
- **Home**: four entry cards and the list of all apps with descriptions. The list can be filtered by keyword.
- **Inside an app**: inputs and main actions are in the centre; detailed options appear at the bottom of the sidebar ("Options").
  Hover over the **?** next to an item for help.
""")
    fig("01_home.png", "Home. Sidebar on the left, entry cards at the top, the list of all apps below.")
    st.info("If you do not know which app to use, open one of the three Workflow Guides (bulk RNA-seq / scRNA-seq / ChIP & ATAC) "
        "from the cards on Home. They have a flow chart and a lookup table by question.")

# ============================================================
# 2. Input files
# ============================================================
with tab_input:
    st.markdown("""
#### Count table for bulk RNA-seq

Most apps start from a **count table**.

| | |
|---|---|
| Format | TSV / CSV / Excel. Homer output can be read as is |
| First column | Gene names (gene symbols or Ensembl IDs) |
| Other columns | Values per sample, one column per sample |
| Values for DEG detection | **Raw counts (integers)**. Do not feed normalized values such as TPM or rlog to DESeq2 / edgeR / limma-voom |

Naming samples as **group name + separator + number** (e.g. `control_1`, `control_2`, `treated_1`) saves work:
DESeq2 etc and other apps fill in the group names by removing the trailing number. You can correct them in the table on screen.

Starting from FASTQ? **FASTQ → RNA-seq count table** produces the count table.
If gene names are Ensembl IDs, **Ensembl ID to Gene Symbol** converts them (GSEA gene sets are written in symbols).
""")
    c1, c2, c3 = st.columns(3)
    with c1:
        link("pages/fastq2rna.py")
    with c2:
        link("pages/Ensembl2Symbol.py")
    with c3:
        link("pages/4_Manipulate Data Table.py")

    st.markdown("#### Demo data")
    st.markdown("""
This is the count table used in "3. A first analysis": RNA-seq of four human airway smooth muscle cell lines,
untreated (`untrt`) or treated with dexamethasone (`dex`) (Himes et al., *PLoS One* 2014, GEO: GSE52778).
Counts come from the Bioconductor package `airway`, prepared as follows.

- Gene names converted from Ensembl IDs to gene symbols (genes without a symbol removed)
- Genes with zero counts in every sample removed
- For duplicated symbols, the row with the largest total count kept
- Columns named `untrt_<n>` / `dex_<n>` (8 samples, 22,573 genes). The same number is the same cell line
  (1 = N61311, 2 = N052611, 3 = N080611, 4 = N061011)
""")
    if os.path.exists(_DEMO):
        with open(_DEMO, "rb") as f:
            st.download_button(
                "Download the demo data (airway_counts.tsv, 0.7 MB)",
                f.read(), file_name="airway_counts.tsv", mime="text/tab-separated-values",
                on_click="ignore", key="gs_demo_dl")
    st.caption("This experiment is paired by cell line. The walkthrough below treats it as a plain two-group comparison to keep the "
        "steps short; in a real analysis, consider entering the cell line as a batch with \"Setting batch?\" in DESeq2 etc.")

# ============================================================
# 3. A first analysis
# ============================================================
with tab_walk:
    st.markdown("Using the demo data, run **DESeq2 etc → Volcano plot → GSEApy** in order. It takes about five minutes. "
        "All settings stay at their defaults (you only change the P-value column in Volcano plot and Species in GSEApy).")

    # ---- Step 1 ----
    st.markdown("### Step 1: Detect DEGs (DESeq2 etc)")
    link("pages/DE_count.py")
    st.markdown("""
1. Click **Upload** under **Choose a file** and select `airway_counts.tsv`. The head of the table and a plot of total counts per sample appear.
2. Further down is the **Set groups:** table. Check that `untrt` and `dex` have been filled in from the sample names, then click **Submit**.
   If a group name is wrong, edit the cell before submitting.
3. Click **Run Analysis**. With the demo data it finishes in about a minute.
4. When the result table appears, click **Download Results** to get a zip file.
""")
    c1, c2 = st.columns(2)
    with c1:
        fig("02_de_upload.png", "1. After loading the file.")
    with c2:
        fig("03_de_groups.png", "2. Checking the groups. Run Analysis is below Submit.")
    fig("04_de_result.png", "4. The result. The comparison is named dex_vs_untrt. Download Results is below the table.")
    st.markdown("""
**Reading the result**

- Columns are `<comparison>.log2FC` / `.pvalue` / `.adj.pvalue` / `.stat`.
- For a comparison named `dex_vs_untrt`, **genes with positive log2FC are higher in `dex`**.
  This is the direction for the default Output style `DESeq2`; with `Homer`, the sign means the opposite under the same name.
- With three or more groups, all pairs are compared by default. Use **Setting reference group?** to compare against a control only.
- **Analysis Method** at the top selects DESeq2 / edgeR / limma-voom. Method-specific options appear in the sidebar.
""")

    # ---- Step 2 ----
    st.markdown("### Step 2: Draw a volcano plot")
    link("pages/7_Volcano Plot.py")
    st.markdown("""
1. Open **Volcano plot** from the sidebar. If you continue in the same browser tab, the result of step 1 is carried over
   (**Upload new file?** is set to **No** and the result table is shown). To start from a file, choose **Yes** and select `DESeq2_res.tsv` from the zip.
2. In **Select adjusted P-value column**, choose `dex_vs_untrt.adj.pvalue`. The default is `dex_vs_untrt.pvalue` (unadjusted),
   so change it if you want colouring by adjusted P values.
3. Check that **Select FC column** is `dex_vs_untrt.log2FC`.
4. Click **Make plot**. The upper plot has points only; the lower one has gene labels. **Download plots** saves them.

Thresholds (P threshold, LFC threshold), which genes are labelled, and point colour and size can be changed under Options in the sidebar.
""")
    fig("05_volcano.png", "After clicking Make plot. Red is up, blue is down.")

    # ---- Step 3 ----
    st.markdown("### Step 3: Run GSEA (GSEApy)")
    c1, c2 = st.columns(2)
    with c1:
        link("pages/GSEApy.py")
    with c2:
        link("pages/database_manager.py")
    st.markdown("""
0. **Once only:** the MSigDB gene sets are not bundled with metis (see `DATA_LICENSES.md`). Open **Gene set DB Manager**
   and click **Update all (mSigDB)** on the MSigDB tab. It downloads the current collections into `db/mSigDB/` and takes about a minute.
1. Unzip the file downloaded in step 1.
2. Open **GSEApy** from the sidebar and select `DESeq2_res.tsv` with **Upload** under **Upload rnk file**.
   It is recognised as a DEG result table, and **Ranking metric** is set to `DESeq2 stat/limma t` (ranking by the test statistic).
3. Check **Species**. The demo data are human, so choose **human**.
4. **DB** defaults to `mSigDB` with the Hallmark gene sets (`h.all...`). Other gene sets can be chosen in **Select gene set**.
5. Click **Run prerank GSEA test**. Tables of up- and down-regulated gene sets, an enrichment plot and a dot plot appear.
""")
    c1, c2 = st.columns(2)
    with c1:
        fig("06_gsea_input.png", "2. After loading the result table.")
    with c2:
        fig("07_gsea_result.png", "5. GSEA result (Hallmark).")
    st.caption("The zip contains `DESeq2_res.tsv` and `DESeq2_res_LFC-shrunk.tsv`. The latter has log2FC replaced by shrunken estimates; "
        "P values and statistics are the same.")

    st.markdown("### Where next")
    st.markdown("That is the basic flow. Normalization and QC, time courses, WGCNA and other pathway analyses are covered in the "
        "**Bulk RNA-seq Workflow Guide**; scRNA-seq and ChIP / ATAC have their own guides.")
    c1, c2, c3 = st.columns(3)
    with c1:
        link("pages/bulk_rnaseq_guide.py")
    with c2:
        link("pages/scrnaseq_guide.py")
    with c3:
        link("pages/chip_atac_guide.py")

# ============================================================
# 4. Saving results
# ============================================================
with tab_save:
    st.markdown("""
#### Always download your results

- Inputs and results live **only in the open browser tab**. Reloading the page or closing the tab discards them.
- Temporary files on the server are not kept for long either. Save what you need with each app's download button.
- Moving to another app from the sidebar in the same tab can carry the last result over in some apps (Volcano plot in step 2 is an example).
- Long analyses (FASTQ processing, peak calling, some scRNA-seq analyses) run as background jobs and continue after the browser is closed.
  Those apps show a job list.

#### Reproducibility record

The zip from DESeq2 etc contains a folder `reproducibility/`.

| File | Content |
|---|---|
| `run_record.json` | All settings, group assignment, hashes of input and output files, versions of R and packages |
| `sessionInfo.txt` | R sessionInfo |
| `DE_count_analysis.ipynb` / `.R` | The values passed to R and the functions called. The result can be recomputed without metis |
| `counts_filtered.tsv` | The filtered counts sent to R |

We recommend **keeping the whole zip together with the extracted results**, for writing Methods and for repeating the analysis later.
""")

# ============================================================
# 5. Getting help
# ============================================================
with tab_help:
    st.markdown("""
| Problem | First thing to try |
|---|---|
| Not sure which app to use | Open a Workflow Guide from the cards on Home, or ask 🤖 Ask AI Assistant what you want to do |
| You know the app name but cannot find it | 🔍 Search apps in the sidebar, or the filter above the list on Home |
| A parameter is unclear | The **?** next to the item. If still unclear, ask 🤖 Ask AI Assistant with that app open |
| Loading a file gives an error | Check that the first column holds gene names, columns are samples, and there are no extra header rows or empty columns. **Manipulate Data Table** can tidy rows and columns |
| Very few or too many DEGs | First check with the PCA in **Count Data Normalization** or with **Bulk RNA-seq QC** whether the groups separate and whether any sample is an outlier |
| The sign of the result is the opposite of what you expected | Check Output style in DESeq2 etc and the comparison name (`A_vs_B`). Checking the sign of log2FC for a known gene is the surest way |
| The screen is stuck / the result disappeared | Reloading the page returns to the initial state (inputs and results are lost). Background jobs are not lost |
""")
    c1, c2, c3 = st.columns(3)
    with c1:
        link("pages/4_Manipulate Data Table.py")
    with c2:
        link("pages/normalization.py")
    with c3:
        link("pages/bulk_qc.py")
