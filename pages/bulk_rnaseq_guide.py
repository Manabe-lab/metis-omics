"""Bulk RNA-seq Workflow Guide.

Overview of which METIS bulk RNA-seq apps to use when, and typical workflows.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="bulk RNA-seq Guide", page_icon="🗺️", layout="wide")
st.title("🗺️ Bulk RNA-seq Workflow Guide")
st.caption(
    "An overview of which METIS bulk RNA-seq apps to use when, and typical workflows. "
    "Jump straight to the right app based on analysis stage, research question, or data format."
)

tab_pipeline, tab_byquestion, tab_scenarios, tab_full = st.tabs([
    "📊 Pipeline overview",
    "❓ Quick reference by question",
    "📋 Example scenarios",
    "🔍 Full app list",
])


# ============================================================
# Tab 1: Pipeline overview
# ============================================================
with tab_pipeline:
    st.markdown("### Overall analysis pipeline")

    _dot = r"""
    digraph G {
        rankdir=TB;
        node [shape=box, style="rounded,filled", fillcolor="#f5f5f5",
              fontname="sans-serif", fontsize=11, margin="0.15,0.08"];
        edge [fontname="sans-serif", fontsize=9, color="#777"];

        // ── Input ──
        raw      [label="FASTQ files\n(your own FASTQ / public GEO/SRA data)", fillcolor="#fff4e0"];
        homer    [label="Homer / DESeq2 results", fillcolor="#fff4e0"];
        countin  [label="Count matrix (TSV/CSV/Excel)", fillcolor="#fff4e0"];

        // ── Preprocessing to raw count matrix ──
        raw     -> countraw [label="FASTQ → RNA-seq count table\n(fastp → STAR+featureCounts/HOMER or Salmon)"];
        homer   -> countraw [label="Homer or DESeq2 to Data"];
        countin -> countraw [label="direct input"];

        countraw [label="Raw count matrix\n(integer counts)", fillcolor="#e8f4ff", style="rounded,filled,bold"];

        // ── Pipeline QC (after counting) ──
        countraw -> bulkqc [label="pipeline QC"];
        bulkqc [label="Bulk RNA-seq QC\n(aggregates STAR/featureCounts/fastp logs,\n gene-category QC, PCA-Mahalanobis outlier)", fillcolor="#e8f4ff"];

        // ── Gene name / Table manip / Batch correction ──
        countraw -> rawprep [label="optional preprocessing"];
        rawprep [label="Gene symbol cleanup / Manipulate Data Table /\nFilter & Transform / Combat-seq (batch)", fillcolor="#e8f4ff"];

        // === DEA path (raw counts fed directly to DESeq2 etc.) ===
        rawprep -> DE  [label="① 2+ group comparison — raw counts"];
        rawprep -> LRT [label="② time-course / ANOVA-like — raw counts"];
        DE   [label="💬 DEG detection\nDESeq2 etc\n(DESeq2 / edgeR / limma-voom)\n(size-factor normalization,\n shrinkage / GLM etc. done internally)", fillcolor="#fce4ec", style="rounded,filled,bold"];
        LRT  [label="🌀 Time-course / multi-factor\nDESeq2-LRT / impulseDE2 /\nMfuzz clustering", fillcolor="#f3e5f5"];

        // === QC / Visualization path (uses normalized data such as rlog / vst) ===
        rawprep -> Norm [label="③ for QC / visualization"];
        Norm [label="Count Data Normalization\n(DESeq2 rlog / vst,\n QC PCA / heatmap / boxplot)", fillcolor="#e8f4ff"];
        Norm -> Vis [label="rlog / vst transformed"];
        Vis [label="🌋 Visualization\nVolcano plot / Heatmap /\nBox/Violin / Venn/Upset /\nPCA / PCA statistics", fillcolor="#fff3e0"];

        // === WGCNA path (uses normalized data) ===
        Norm -> WGCNA [label="④ co-expression module"];
        WGCNA [label="🥅 WGCNA\nPyWGCNA / WGCNA plot /\nWGCNA UMAP / objects comparison", fillcolor="#e0f7fa"];

        // === DE result → Visualization ===
        DE -> Vis [label="visualize the DEG list"];
        LRT -> Vis;

        // === DE → Pathway analysis ===
        DE  -> rnk [label="Make ranking file (optional, for external GSEA)"];
        rnk [label="DEG list / ranking", fillcolor="#fff", shape=note];
        DE  -> Path [label="pass DEGs directly\n(METIS GSEApy / decoupleR)"];
        rnk -> Path;
        Path [label="🔀 Pathway analysis\nGSEApy / GSEA comparison /\ndecoupleR / aPEAR /\nPADOG / Spectra / StringDB /\nNetwork Topology Analysis", fillcolor="#e8f5e9"];

        Path -> PathOut;
        Vis  -> VisOut;
        PathOut [label="Pathway / TF activity / PPI", fillcolor="#fff", shape=note];
        VisOut  [label="Publication figures", fillcolor="#fff", shape=note];

        // === KS test (distribution comparison) ===
        rawprep -> KS [label="⑤ distribution comparison"];
        KS [label="Distribution comparison\n(KS / AD, 2-group distribution comparison)", fillcolor="#fce4ec"];
    }
    """
    st.graphviz_chart(_dot, use_container_width=True)
    st.caption(
        "**Important**: DESeq2 / edgeR / limma take **raw counts** as input and "
        "perform size-factor normalization etc. internally. Count Data Normalization (rlog/vst) is "
        "**for QC, visualization, and downstream analyses like WGCNA** — it is unnecessary (and in fact wrong) "
        "for DEG calculation."
    )


# ============================================================
# Tab 2: Quick reference by question
# ============================================================
with tab_byquestion:
    st.markdown("### Pick an app based on what you want to do")

    rows = [
        ("I want to build a count table from FASTQ files",
         "FASTQ → RNA-seq count table (fastp → STAR+featureCounts/HOMER or Salmon)",
         ["pages/fastq2rna.py"]),
        ("I want to reanalyze public data from GEO",
         "The GEO/SRA tab of FASTQ → RNA-seq count table (fetch FASTQ from an accession → same pipeline)",
         ["pages/fastq2rna.py"]),
        ("I want to aggregate pipeline QC logs / detect outliers",
         "Bulk RNA-seq QC (aggregates STAR/featureCounts/fastp logs, gene-category QC, PCA-Mahalanobis outlier detection, exports a covariate TSV for DE)",
         ["pages/bulk_qc.py"]),
        ("I want to normalize / QC a count matrix",
         "Count Data Normalization (DESeq2 rlog/vst, PCA, heatmap, boxplot)",
         ["pages/normalization.py"]),
        ("Convert counts to TPM",
         "Count to TPM",
         ["pages/count2tpm.py"]),
        ("Update gene symbols to the current nomenclature",
         "Update Gene Symbol",
         ["pages/2_Update Gene Symbol.py"]),
        ("Convert between Ensembl ID and gene symbol",
         "Gene Symbol to Ensembl ID / Ensembl ID to Gene Symbol",
         ["pages/3_Homer to Ensembl.py", "pages/Ensembl2Symbol.py"]),
        ("Convert mouse ↔ human orthologs",
         "Mouse Human Symbol Conversion / GMT Mouse Human Conversion",
         ["pages/mouse-human.py", "pages/gmt-mouse-human.py"]),
        ("Handle gene names from microarray data",
         "Microarray Gene Name Filter (handles duplicate entries)",
         ["pages/microarray_gene_filter.py"]),
        ("Remove or extract X/Y chromosome genes",
         "Filter X/Y Chromosome Genes",
         ["pages/filter_xy_genes.py"]),
        ("Remove batch effects",
         "Batch removal by Combat-seq",
         ["pages/combat-seq.py"]),
        ("Which genes change between groups?",
         "DESeq2 etc (choose DESeq2 / edgeR / limma-voom on one page) + DE method comparison to run all three together",
         ["pages/DE_count.py", "pages/DE_rpy2.py"]),
        ("Compare groups on non-count data (proportions, continuous values, log-TPM, qPCR, etc.)",
         "DE (proportion / non-count) (limma eBayes / Beta regression / GLM)",
         ["pages/DE_proportion.py"]),
        ("Run a permutation test that includes batch",
         "Permutation test (Freedman-Lane)",
         ["pages/permutation_test.py"]),
        ("Time-course / ANOVA-like analysis",
         "DESeq2-LRT / impulseDE2 / Mfuzz clustering",
         ["pages/Calc_DESeq2_LRT.py", "pages/impulsede2-streamlit-app.py", "pages/rnaseq-mfuzz-streamlit-app.py"]),
        ("Compare DE results across methods (DESeq2 vs edgeR vs limma)",
         "Compare DEA results (Venn / UpSet)",
         ["pages/CompareDE.py"]),
        ("I want to compare the full distributions of two groups",
         "Distribution comparison (KS / AD)",
         ["pages/KStest.py"]),
        ("Statistical analysis of ratio/proportion data",
         "Ratio/composition comparison (logit-t / Beta regression / Beta-binomial / Propeller, etc.)",
         ["pages/analyze_freq.py"]),
        ("Bulk RNA-seq → estimate cell-type proportions (deconvolution)",
         "Bulk deconvolution (MCPcounter / BisqueRNA / MuSiC / DWLS / BayesPrism / ImmuCellAI / BRETIGEA)",
         ["pages/bulk_deconvolution.py"]),
        ("Compare immune-cell deconvolution across several methods at once",
         "Immune deconvolution comparison (immunedeconv: quanTIseq / EPIC / MCPcounter / xCell / CIBERSORT / TIMER, etc.)",
         ["pages/immunedeconv_compare.py"]),
        ("Which pathways / GO terms are changing?",
         "GSEApy / decoupleR / aPEAR / PADOG (can take DEG results directly)",
         ["pages/GSEApy.py", "pages/decoupler_app.py", "pages/aPEAR.py", "pages/PADOG.py"]),
        ("I want to build a separate ranking file (e.g. for external GSEA)",
         "GSEA ranking file (.rnk)",
         ["pages/8_rnkgene.py"]),
        ("Compare GSEA results from several conditions in one figure",
         "GSEA comparison (bubble/heatmap)",
         ["pages/GSEA_compare.py"]),
        ("Turn pathway enrichment results into a network",
         "aPEAR Enrichment Network",
         ["pages/aPEAR.py"]),
        ("Protein-protein interaction",
         "PPI analysis (STRING-db)",
         ["pages/StringDB.py"]),
        ("Prioritize genes by network proximity",
         "Network Topology Analysis (NTA, Random Walk with Restart)",
         ["pages/network_topology_analysis.py"]),
        ("Manage gene set databases (mSigDB / Enrichr / OmniPath)",
         "Gene set DB Manager",
         ["pages/database_manager.py"]),
        ("Identify co-expression modules (WGCNA)",
         "WGCNA → WGCNA network plot / WGCNA hub UMAP / WGCNA objects comparison",
         ["pages/PyWGCNA.py", "pages/WGCNA_plot.py", "pages/WGCNAumap.py", "pages/PyWGCNA_comparison.py"]),
        ("Build a gmt file from clustering results",
         "Generate gmt from cluster info",
         ["pages/cluster2gmt.py"]),
        ("PCA (UMAP / tSNE / MDS)",
         "PCA",
         ["pages/pca.py"]),
        ("Statistical analysis of PCA components vs. covariates",
         "PCA statistics (OLS / LMM / Freedman-Lane / EMM)",
         ["pages/pca_statistics.py"]),
        ("Visualization (volcano / heatmap / box / venn)",
         "Volcano plot / Heatmap / Box_Violin plot / Venn_Upset Plot",
         ["pages/7_Volcano Plot.py", "pages/Heatmap.py", "pages/Boxplot.py", "pages/venn_upset.py"]),
        ("Row/column manipulation of data tables",
         "Manipulate Data Table / Merge Data Files / Filter and Transform Data / Spread Sheet",
         ["pages/4_Manipulate Data Table.py", "pages/merge_data.py", "pages/5_Filter Log Z-score.py", "pages/SpreadSheet.py"]),
        ("Reformat Homer / DESeq2 output",
         "Homer or DESeq2 to Data",
         ["pages/1_Homer to Data.py"]),
    ]

    for q, ans, paths in rows:
        with st.container(border=True):
            st.markdown(f"**Q: {q}**")
            st.markdown(f"→ {ans}")
            cols = st.columns(len(paths)) if len(paths) <= 4 else st.columns(4)
            for i, p in enumerate(paths):
                with cols[i % 4]:
                    try:
                        st.page_link(p, icon=":material/chevron_right:")
                    except Exception:
                        st.caption(f"`{p}`")


# ============================================================
# Tab 3: Example scenarios
# ============================================================
with tab_scenarios:
    st.markdown("### Standard flows for common research scenarios")

    scenarios = [
        {
            "title": "🩺 A. Two-group DEG → pathway → visualization (the standard route)",
            "desc": "The most basic bulk RNA-seq workflow, e.g. treated vs. control",
            "steps": [
                ("FASTQ processing", "FASTQ → RNA-seq count table → **raw count matrix**", ["pages/fastq2rna.py"]),
                ("QC (optional)", "Check **rlog/vst** + PCA / heatmap / boxplot with Count Data Normalization (use raw counts for DEG calculation)", ["pages/normalization.py"]),
                ("Gene symbol cleanup", "Update Gene Symbol / mouse↔human conversion (as needed)", ["pages/2_Update Gene Symbol.py", "pages/mouse-human.py"]),
                ("DEG (raw count input)", "Feed **raw counts directly** into DESeq2 etc (internally does size-factor normalization, shrinkage, optional SVA / RUV)", ["pages/DE_count.py"]),
                ("Visualization", "Volcano plot / Heatmap / Box-violin plot", ["pages/7_Volcano Plot.py", "pages/Heatmap.py", "pages/Boxplot.py"]),
                ("Pathway analysis", "GSEApy / decoupleR (direct DEG input) / network view with aPEAR", ["pages/GSEApy.py", "pages/decoupler_app.py", "pages/aPEAR.py"]),
                ("PPI / network", "PPI analysis (StringDB) / prioritize neighboring genes with NTA", ["pages/StringDB.py", "pages/network_topology_analysis.py"]),
            ],
        },
        {
            "title": "🌀 B. Time-course / multi-factor analysis (LRT)",
            "desc": "For time-course data or interactions across 3+ groups",
            "steps": [
                ("Count preparation + QC", "FASTQ → count → (optional) QC only via Count Data Normalization", ["pages/fastq2rna.py", "pages/normalization.py"]),
                ("LRT / interaction (raw counts)", "Feed **raw counts** directly into DESeq2-LRT", ["pages/Calc_DESeq2_LRT.py"]),
                ("Time-course specific", "impulseDE2 (impulse model)", ["pages/impulsede2-streamlit-app.py"]),
                ("Cluster gene patterns", "Mfuzz clustering (time-course clusters; input is usually standardized data such as z-scores)", ["pages/rnaseq-mfuzz-streamlit-app.py"]),
                ("Visualization", "Heatmap (using rlog/vst) / PCA statistics", ["pages/Heatmap.py", "pages/pca_statistics.py"]),
                ("Pathway", "Mfuzz cluster → gmt → GSEApy", ["pages/cluster2gmt.py", "pages/GSEApy.py"]),
            ],
        },
        {
            "title": "🥅 C. Co-expression module analysis (WGCNA)",
            "desc": "Extract co-expression modules from many samples and annotate function",
            "steps": [
                ("Normalization", "Generate **rlog / vst / log-CPM** with Count Data Normalization (WGCNA takes **normalized data** as input)", ["pages/normalization.py"]),
                ("WGCNA core", "Build modules with WGCNA", ["pages/PyWGCNA.py"]),
                ("Module visualization", "WGCNA network plot / WGCNA hub UMAP", ["pages/WGCNA_plot.py", "pages/WGCNAumap.py"]),
                ("Inter-module relationships", "WGCNA objects comparison", ["pages/PyWGCNA_comparison.py"]),
                ("Module enrichment", "Convert clusters to gmt → GSEApy / decoupleR", ["pages/cluster2gmt.py", "pages/GSEApy.py", "pages/decoupler_app.py"]),
            ],
        },
        {
            "title": "🔧 D. DE method comparison / permutation test",
            "desc": "Confirm robustness of results, run safe tests that include batch",
            "steps": [
                ("DEGs with multiple methods", "Switch between DESeq2 / edgeR / limma-voom with Analysis Method in DESeq2 etc and analyze the same data", ["pages/DE_count.py"]),
                ("Compare DE results", "Check agreement/differences with DE method comparison (runs the three methods together) / Compare DEA results", ["pages/DE_rpy2.py", "pages/CompareDE.py"]),
                ("Permutation test", "Freedman-Lane test including batch (no parametric assumptions)", ["pages/permutation_test.py"]),
                ("KS test", "For comparing entire distributions", ["pages/KStest.py"]),
            ],
        },
    ]

    for sc in scenarios:
        with st.container(border=True):
            st.markdown(f"### {sc['title']}")
            st.caption(sc["desc"])
            for i, (label, desc, paths) in enumerate(sc["steps"], 1):
                cols = st.columns([2, 5, 5])
                with cols[0]:
                    st.markdown(f"**{i}. {label}**")
                with cols[1]:
                    st.markdown(desc)
                with cols[2]:
                    for p in paths[:3]:
                        try:
                            st.page_link(p, icon=":material/chevron_right:")
                        except Exception:
                            st.caption(f"`{p}`")


# ============================================================
# Tab 4: Full app list
# ============================================================
with tab_full:
    st.markdown("### All bulk RNA-seq apps")

    bulk_categories = {
        "NGS Pipeline": [
            ("pages/fastq2rna.py", "FASTQ → RNA-seq count table (fastp → STAR+featureCounts/HOMER or Salmon, supports GEO/SRA)"),
            ("pages/bulk_qc.py", "Bulk RNA-seq QC (log aggregation / outlier detection)"),
        ],
        "Data Normalization / Manipulation": [
            ("pages/normalization.py", "Count Data Normalization"),
            ("pages/count2tpm.py", "Count to TPM"),
            ("pages/1_Homer to Data.py", "Homer or DESeq2 to Data"),
            ("pages/4_Manipulate Data Table.py", "Manipulate Data Table"),
            ("pages/merge_data.py", "Merge Data Files"),
            ("pages/5_Filter Log Z-score.py", "Filter and Transform Data"),
            ("pages/SpreadSheet.py", "Spread Sheet"),
            ("pages/combat-seq.py", "Batch removal by Combat-seq"),
            ("pages/filter_xy_genes.py", "Filter X/Y Chromosome Genes"),
        ],
        "Gene name conversion": [
            ("pages/2_Update Gene Symbol.py", "Update Gene Symbol"),
            ("pages/3_Homer to Ensembl.py", "Gene Symbol to Ensembl ID"),
            ("pages/Ensembl2Symbol.py", "Ensembl ID to Gene Symbol"),
            ("pages/mouse-human.py", "Mouse Human Symbol Conversion"),
            ("pages/gmt-mouse-human.py", "GMT Mouse Human Conversion"),
            ("pages/microarray_gene_filter.py", "Microarray Gene Name Filter"),
        ],
        "Differential expression": [
            ("pages/DE_count.py", "DESeq2 etc (DESeq2 / edgeR / limma-voom)"),
            ("pages/DE_rpy2.py", "DE method comparison (DESeq2/edgeR/limma)"),
            ("pages/CompareDE.py", "Compare DEA results (Venn / UpSet)"),
            ("pages/Calc_DESeq2_LRT.py", "DESeq2-LRT etc"),
            ("pages/DE_proportion.py", "DE (proportion / non-count)"),
            ("pages/permutation_test.py", "Permutation test"),
            ("pages/8_rnkgene.py", "GSEA ranking file (.rnk)"),
            ("pages/impulsede2-streamlit-app.py", "impulseDE2"),
            ("pages/rnaseq-mfuzz-streamlit-app.py", "Mfuzz clustering"),
            ("pages/analyze_freq.py", "Ratio/composition comparison"),
            ("pages/KStest.py", "Distribution comparison (KS / AD)"),
            ("pages/bulk_deconvolution.py", "Bulk deconvolution (cell-type proportion)"),
            ("pages/immunedeconv_compare.py", "Immune deconvolution comparison (immunedeconv)"),
        ],
        "Visualization": [
            ("pages/pca.py", "PCA"),
            ("pages/pca_statistics.py", "PCA statistics"),
            ("pages/7_Volcano Plot.py", "Volcano plot"),
            ("pages/Heatmap.py", "Heatmap"),
            ("pages/Boxplot.py", "Box_Violin plot"),
            ("pages/venn_upset.py", "Venn_Upset Plot"),
        ],
        "Pathway analysis": [
            ("pages/GSEApy.py", "GSEApy"),
            ("pages/GSEA_compare.py", "GSEA comparison (bubble/heatmap)"),
            ("pages/decoupler_app.py", "decoupleR"),
            ("pages/aPEAR.py", "aPEAR Enrichment Network"),
            ("pages/PADOG.py", "PADOG"),
            ("pages/StringDB.py", "PPI analysis"),
            ("pages/network_topology_analysis.py", "Network Topology Analysis (NTA)"),
            ("pages/database_manager.py", "Gene set DB Manager"),
        ],
        "WGCNA (co-expression)": [
            ("pages/PyWGCNA.py", "WGCNA"),
            ("pages/WGCNA_plot.py", "WGCNA network plot"),
            ("pages/WGCNAumap.py", "WGCNA hub UMAP"),
            ("pages/PyWGCNA_comparison.py", "WGCNA objects comparison"),
            ("pages/cluster2gmt.py", "Generate gmt from cluster info"),
        ],
    }

    flt = st.text_input("🔍 keyword filter", placeholder="e.g. DESeq2, GSEA, WGCNA, normalization")
    flt_lower = flt.lower().strip() if flt else ""

    for cat, items in bulk_categories.items():
        if flt_lower:
            items_f = [(p, t) for p, t in items if flt_lower in t.lower() or flt_lower in p.lower()]
            if not items_f:
                continue
            items_use = items_f
        else:
            items_use = items
        with st.expander(f"**{cat}** ({len(items_use)})", expanded=bool(flt_lower)):
            for p, t in items_use:
                try:
                    st.page_link(p, label=t, icon=":material/chevron_right:")
                except Exception:
                    st.caption(f"`{p}` — {t}")


st.markdown("---")
st.caption(
    "💡 For detailed usage or individual app parameters, ask the "
    "**🤖 Ask AI Assistant** in the sidebar for specifics."
)
