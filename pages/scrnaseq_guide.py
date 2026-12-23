"""scRNA-seq Workflow Guide.

A single guide page bringing together how to choose among METIS's many
scRNA-seq apps and typical workflows. Flowchart + quick reference by
question + example scenarios.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="scRNA-seq Guide", page_icon="🗺️", layout="wide")
st.title("🗺️ scRNA-seq Workflow Guide")
st.caption(
    "An overview of which METIS scRNA-seq apps to use when, and typical workflows. "
    "Jump straight to the right app based on analysis stage, research question, or data format."
)

# ── Tab layout ───────────────────────────────────────────
tab_pipeline, tab_byquestion, tab_scenarios, tab_full = st.tabs([
    "📊 Pipeline overview",
    "❓ Quick reference by question",
    "📋 Example scenarios",
    "🔍 Full app list",
])


# ============================================================
# Tab 1: Pipeline overview (graphviz flowchart)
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
        raw    [label="BCL run / FASTQ /\npublic GEO/SRA data", fillcolor="#fff4e0"];
        seurat [label="Seurat .rds / .qs",  fillcolor="#fff4e0"];

        // ── Preprocessing ──
        h5raw  [label="h5ad (raw counts)",  fillcolor="#e8f4ff"];
        h5qc   [label="h5ad (QC + edits)",  fillcolor="#e8f4ff"];
        dimred [label="PCA / UMAP / tSNE",  fillcolor="#e8f4ff"];
        integ  [label="Batch integration\n(Harmony / scVI / scANVI / BBKNN)", fillcolor="#e8f4ff"];
        clust  [label="Leiden / Louvain\nclusters", fillcolor="#e8f4ff"];
        anno   [label="Annotated h5ad\n(CellTypist)", fillcolor="#e8f4ff", style="rounded,filled,bold"];

        // ── DEA branch (3 paths) ──
        DE_head [label="💬 Expression analysis (DEA)",       fillcolor="#fce4ec", style="rounded,filled,bold"];
        Pbulk   [label="Pseudobulk\n(decoupleR get_pseudobulk)", fillcolor="#fce4ec"];
        DESeq2  [label="DESeq2 etc / edgeR / limma\n(SVA / RUV optional)", fillcolor="#fce4ec"];
        PbulkDEA [label="Pseudobulk DEA (RUV)\n[all-in-one, Trail 2 + RUVIII PBPS]", fillcolor="#fce4ec"];
        Memento [label="memento DE\n(cell-level, moments)", fillcolor="#fce4ec"];

        // ── Other branches ──
        Comp [label="📏 Compositional analysis\nMilo / Compare ratios / scCODA", fillcolor="#e0f7fa"];
        Path [label="🔀 Pathway / GRN\ndecoupleR / GSEApy / aPEAR\nSpectra / SCENIC\nCOMPASS / scFEA", fillcolor="#e8f5e9"];
        Traj [label="🚀 Trajectory / velocity\nPalantir / PyVIA\nscVelo / CellRank / Dynamo\nTFvelo / DeepVelo / UniTVelo", fillcolor="#f3e5f5"];
        Comm [label="🤝 Cell-cell communication\nLIANA / CellChat\n(+ comparison)", fillcolor="#fff3e0"];
        Pert [label="🧪 Perturbation\nCINEMA-OT / Geneformer\nDynamo perturbation", fillcolor="#ffebee"];

        // ── Outputs (selected) ──
        DEout   [label="DEG list", fillcolor="#fff", shape=note];
        CompOut [label="DA / proportion", fillcolor="#fff", shape=note];
        PathOut [label="Pathway / TF activity", fillcolor="#fff", shape=note];

        // ── Edges (preprocessing) ──
        raw    -> h5raw [label="FASTQ → scRNA\n(Cell Ranger count/multi,\n hashtag demultiplexing)"];
        seurat -> h5raw [label="Seurat → h5ad conversion"];
        h5raw  -> h5qc  [label="Edit metadata / Subset /\nCell cycle scoring"];
        h5qc   -> dimred [label="Dimension reduction"];
        dimred -> integ;
        integ  -> clust [label="Clustering"];
        clust  -> anno  [label="CellTypist annotation"];

        // ── Edges (branch) ──
        anno -> DE_head;
        anno -> Comp;
        anno -> Path;
        anno -> Traj;
        anno -> Comm;
        anno -> Pert;

        // DEA sub-flow: 3 paths
        DE_head -> Pbulk    [label="① standard flow"];
        Pbulk   -> DESeq2   [label="same tools as bulk"];
        DE_head -> PbulkDEA [label="② all-in-one"];
        DE_head -> Memento  [label="③ cell-level"];

        DESeq2   -> DEout;
        PbulkDEA -> DEout;
        Memento  -> DEout;

        Comp -> CompOut;
        Path -> PathOut;
        DEout -> Path [style=dashed, label="ranking / gene list"];
    }
    """
    st.graphviz_chart(_dot, use_container_width=True)
    st.caption(
        "The standard flow runs top to bottom. After you reach an annotated h5ad, analyses can branch out "
        "in parallel depending on your goal. The DEG list can also feed into pathway / GRN analysis (dashed line)."
    )


# ============================================================
# Tab 2: Quick reference by question
# ============================================================
with tab_byquestion:
    st.markdown("### Pick an app based on what you want to do")

    rows = [
        ("Which clusters (cell populations) increased/decreased between groups?",
         "Milo → Compare ratios (Propeller) → scCODA",
         ["pages/sc_milo.py", "pages/analyze_freq.py", "pages/sccoda_analysis.py"]),
        ("Which genes' expression changed between groups?",
         "Standard: Pseudobulk → DESeq2 etc (DESeq2 / edgeR / limma-voom, same as the bulk flow) / "
         "all-in-one: Pseudobulk DEA (RUV) / cell-level: memento DE",
         ["pages/pseudobulk.py", "pages/DE_count.py",
          "pages/pseudobulk_DEA.py", "pages/Memento.py"]),
        ("I want to know the marker genes for each cluster",
         "Marker gene analysis",
         ["pages/sc_markers.py"]),
        ("Which pathways / GO terms are active?",
         "decoupleR / GSEApy / aPEAR Enrichment Network",
         ["pages/decoupler_app.py", "pages/GSEApy.py", "pages/aPEAR.py"]),
        ("Extract interpretable gene programs (in a cell-type context)",
         "Spectra gene programs",
         ["pages/spectra.py"]),
        ("TF activity / transcriptional regulation (GRN)",
         "SCENIC network analysis / decoupleR (TF mode) / TFvelo / Differential regulon activity",
         ["pages/SCENIC_network2.py", "pages/decoupler_app.py",
          "pages/TFvelo.py", "pages/differential_regulon.py"]),
        ("Cell differentiation trajectory / lineage",
         "Palantir trajectory / PyVIA analysis",
         ["pages/palantir.py", "pages/pyvia_analysis.py"]),
        ("Make the loom (spliced / unspliced) for RNA velocity from BAM",
         "Velocyto (BAM → loom) → Data filtering to match the cells in the h5ad",
         ["pages/velocyto.py", "pages/velocity_filter.py"]),
        ("RNA velocity (transcriptional dynamics)",
         "scVelo analysis → CellRank analysis / Dynamo / DeepVelo / UniTVelo",
         ["pages/velocity_analysis.py", "pages/cellrank_analysis.py",
          "pages/dynamo_analysis.py", "pages/deepvelo_analysis.py"]),
        ("Cell-cell communication (ligand-receptor)",
         "LIANA LR analysis / CellChat (→ comparison)",
         ["pages/liana_steady.py", "pages/cellchat.py",
          "pages/liana_comparison.py", "pages/cellchat_comparison.py"]),
        ("Metabolic activity (metabolic flux)",
         "COMPASS metabolic analysis / scFEA metabolic analysis",
         ["pages/compass_analysis.py", "pages/scFEA_analysis.py"]),
        ("Perturbation effects (treatment / KO simulation)",
         "CINEMA-OT perturbation / Geneformer perturbation / Dynamo perturbation",
         ["pages/sc_cinemaot.py", "pages/geneformer_analysis.py",
          "pages/dynamo_perturbation_v2.py"]),
        ("Automatic cell-type annotation",
         "CellTypist annotation",
         ["pages/celltypist.py"]),
        ("Correct for batch effects",
         "Batch integration (Harmony/scVI/scANVI/BBKNN)",
         ["pages/sc_integration.py"]),
        ("Evaluate / correct for cell cycle effects",
         "Cell cycle scoring",
         ["pages/sc_cell_cycle.py"]),
        ("I want to reanalyze public scRNA data from GEO",
         "The GEO/SRA tab of FASTQ → scRNA (search an accession → LLM proposes an analysis plan → Cell Ranger → save to SCALA)",
         ["pages/fastq2scrna.py"]),
        ("I want to analyze BD Rhapsody FASTQ data",
         "Rhapsody2scRNA (official Sequence Analysis Pipeline v3.0, WTA + Sample Tags)",
         ["pages/rhapsody2scRNA.py"]),
        ("Subset / merge h5ad files",
         "Subset / Merge h5ad",
         ["pages/sc_subset_merge.py"]),
        ("Edit obs (metadata)",
         "Edit metadata",
         ["pages/edit_metadata.py"]),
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
            "title": "🩺 A. Comprehensive disease vs. healthy analysis",
            "desc": "Comparing conditions (disease / healthy) to see \"where, what, and why\"",
            "steps": [
                ("Preprocessing", "FASTQ → scRNA / Seurat → h5ad", ["pages/fastq2scrna.py", "pages/sc_convert.py"]),
                ("QC + correction", "Dimension reduction → Batch integration → Clustering", ["pages/dimension_reduction.py", "pages/sc_integration.py", "pages/sc_clustering.py"]),
                ("Annotation", "CellTypist + check Marker gene results", ["pages/celltypist.py", "pages/sc_markers.py"]),
                ("Compositional analysis", "Milo (cluster-free) → Compare ratios (cluster-level)", ["pages/sc_milo.py", "pages/analyze_freq.py"]),
                ("Build pseudobulk", "Aggregate to cell type x sample with decoupleR's get_pseudobulk", ["pages/pseudobulk.py"]),
                ("DEG", "Bulk-style DEA per cell type with DESeq2 etc (DESeq2 / edgeR / limma-voom; SVA/RUV optional), or Pseudobulk DEA (RUV) for an all-in-one option", ["pages/DE_count.py", "pages/pseudobulk_DEA.py"]),
                ("Pathway analysis", "Visualize with decoupleR / GSEApy / aPEAR", ["pages/decoupler_app.py", "pages/GSEApy.py", "pages/aPEAR.py"]),
                ("Communication", "CellChat comparison or LIANA comparison", ["pages/cellchat_comparison.py", "pages/liana_comparison.py"]),
            ],
        },
        {
            "title": "🌱 B. Analyzing differentiation / lineage",
            "desc": "Tracing the path from stem cells to differentiated cells",
            "steps": [
                ("Preprocessing", "Prepare a clustered and annotated h5ad", ["pages/sc_clustering.py", "pages/celltypist.py"]),
                ("Trajectory inference", "Palantir (any representation, e.g. PCA/scVI) or PyVIA", ["pages/palantir.py", "pages/pyvia_analysis.py"]),
                ("RNA velocity (complementary)", "(If there is no loom, make one with Velocyto →) confirm directionality with scVelo / Dynamo / CellRank", ["pages/velocity_analysis.py", "pages/dynamo_analysis.py", "pages/cellrank_analysis.py"]),
                ("Expression along pseudotime", "Pseudotime gene expression", ["pages/pseudotime_gene_expression.py"]),
                ("TF / regulators", "SCENIC network / TFvelo", ["pages/SCENIC_network2.py", "pages/TFvelo.py"]),
            ],
        },
        {
            "title": "💊 C. Evaluating treatment effects (perturbation)",
            "desc": "What happened, treated vs. control",
            "steps": [
                ("Compositional evaluation", "Detect local DA with Milo", ["pages/sc_milo.py"]),
                ("Perturbation effect (causal)", "CINEMA-OT (ICA + Optimal Transport)", ["pages/sc_cinemaot.py"]),
                ("DEG", "Pseudobulk → DESeq2 etc (standard) / Pseudobulk DEA (RUV) (all-in-one)", ["pages/pseudobulk.py", "pages/DE_count.py", "pages/pseudobulk_DEA.py"]),
                ("Pathway", "Mechanistic interpretation with decoupleR / Spectra", ["pages/decoupler_app.py", "pages/spectra.py"]),
                ("Communication", "CellChat comparison", ["pages/cellchat_comparison.py"]),
                ("In-silico KO validation", "Geneformer perturbation / Dynamo perturbation", ["pages/geneformer_analysis.py", "pages/dynamo_perturbation_v2.py"]),
            ],
        },
        {
            "title": "📊 D. Testing cell-type proportions (FACS / annotated h5ad)",
            "desc": "Is there a significant change in cluster proportions between groups?",
            "steps": [
                ("Prepare input", "Tally cluster proportions from the h5ad (Compare ratios accepts a count matrix directly)", ["pages/analyze_freq.py"]),
                ("Compare multiple methods", "Try Logit-t / Beta / Beta-binomial / Propeller / Dirichlet in Compare ratios", ["pages/analyze_freq.py"]),
                ("Rigorous Bayesian option", "scCODA (reference cell type + sparsity prior)", ["pages/sccoda_analysis.py"]),
                ("Cluster-free complement", "Milo (neighborhood-level DA)", ["pages/sc_milo.py"]),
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
# Tab 4: Full app list (with filter + jump)
# ============================================================
with tab_full:
    st.markdown("### All scRNA-seq apps")

    sc_categories = {
        "NGS Pipeline": [
            ("pages/fastq2scrna.py", "FASTQ → scRNA (Cell Ranger count/multi, supports GEO/SRA)"),
            ("pages/rhapsody2scRNA.py", "Rhapsody2scRNA (BD Rhapsody official pipeline)"),
        ],
        "Manipulation": [
            ("pages/sc_convert.py", "Seurat → h5ad conversion"),
            ("pages/dimension_reduction.py", "Dimension reduction"),
            ("pages/sc_clustering.py", "Clustering"),
            ("pages/sc_integration.py", "Batch integration"),
            ("pages/sc_subset_merge.py", "Subset / Merge h5ad"),
            ("pages/sc_cell_cycle.py", "Cell cycle scoring"),
            ("pages/edit_metadata.py", "Edit metadata"),
            ("pages/celltypist.py", "CellTypist annotation"),
            ("pages/singleR.py", "SingleR annotation"),
        ],
        "Cell Aggregation": [
            ("pages/pseudobulk.py", "Pseudobulk"),
            ("pages/SEAcells.py", "Metacells by SEACells"),
            ("pages/pseudoreplicates.py", "Random pseudo-replicates"),
        ],
        "Analysis (expression / composition / perturbation / trajectory)": [
            ("pages/sc_visualization.py", "Feature & Expression plots"),
            ("pages/sc_markers.py", "Marker gene analysis"),
            ("pages/marker_gene_identification.py", "Marker Gene Identification"),
            ("pages/pseudobulk_DEA.py", "Pseudobulk DEA (RUV)"),
            ("pages/Memento.py", "memento DE analysis"),
            ("pages/Memento2D.py", "memento 2D analysis"),
            ("pages/sccoda_analysis.py", "scCODA compositional analysis"),
            ("pages/sc_milo.py", "Milo differential abundance"),
            ("pages/sc_cinemaot.py", "CINEMA-OT perturbation"),
            ("pages/geneformer_analysis.py", "Geneformer perturbation"),
            ("pages/palantir.py", "Palantir trajectory"),
            ("pages/spectra.py", "Spectra gene programs"),
        ],
        "Pathway": [
            ("pages/compass_analysis.py", "COMPASS metabolic"),
            ("pages/compass_postprocess.py", "COMPASS postprocess"),
            ("pages/scFEA_analysis.py", "scFEA metabolic"),
            ("pages/scFEA_postprocess.py", "scFEA postprocess"),
        ],
        "SCENIC (GRN)": [
            ("pages/SCENICviewer.py", "SCENIC heatmap"),
            ("pages/prepare_scenic_data.py", "Prepare regulon data"),
            ("pages/SCENICcsi.py", "SCENIC CSI"),
            ("pages/SCENIC_network2.py", "SCENIC network analysis"),
            ("pages/SCENIC_multinetwork.py", "SCENIC multinetwork analysis"),
            ("pages/differential_regulon.py", "Differential regulon activity"),
        ],
        "RNA velocity": [
            ("pages/velocyto.py", "Velocyto (BAM → loom)"),
            ("pages/velocity_filter.py", "Data filtering"),
            ("pages/velocity_analysis.py", "scVelo analysis"),
            ("pages/velocity_visualization.py", "scVelo visualization"),
            ("pages/cellrank_analysis.py", "CellRank analysis"),
            ("pages/cellrank_visualization.py", "CellRank visualization"),
            ("pages/deepvelo_analysis.py", "DeepVelo analysis"),
            ("pages/pyvia_analysis.py", "PyVIA analysis"),
            ("pages/unitvelo_analysis.py", "UniTVelo analysis"),
            ("pages/nosplicevelo_analysis.py", "noSpliceVelo analysis"),
            ("pages/pseudotime_gene_expression.py", "Pseudotime gene expression"),
            ("pages/dynamo_analysis.py", "Dynamo analysis"),
            ("pages/dynamo_visualization.py", "Dynamo visualization"),
            ("pages/dynamo_perturbation_v2.py", "Dynamo perturbation"),
            ("pages/dynamo_lap_correct.py", "Dynamo LAP"),
            ("pages/TFvelo.py", "TFvelo analysis"),
            ("pages/tfvelo_to_dynamo.py", "TFvelo to Dynamo"),
            ("pages/veloviz.py", "VeloViz"),
            ("pages/regvelo_analysis.py", "RegVelo analysis"),
            ("pages/regvelo_perturbation.py", "RegVelo in silico perturbation"),
            ("pages/celloracle_perturbation.py", "CellOracle perturbation (GRN-based)"),
        ],
        "Cell communication": [
            ("pages/liana_steady.py", "LIANA LR analysis"),
            ("pages/liana_comparison.py", "LIANA comparison"),
            ("pages/cellchat.py", "CellChat"),
            ("pages/cellchat_comparison.py", "CellChat comparison"),
            ("pages/cellchat_permutation.py", "CellChat permutation test"),
            ("pages/cellchatR2py.py", "CellChat R qs → python"),
        ],
    }

    flt = st.text_input("🔍 keyword filter (search by app name)", placeholder="e.g. milo, scenic, velocity")
    flt_lower = flt.lower().strip() if flt else ""

    for cat, items in sc_categories.items():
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


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.caption(
    "💡 For detailed usage or individual app parameters, ask the "
    "**🤖 Ask AI Assistant** in the sidebar for specifics."
    " It answers using the app catalog (`data/metis_apps.yaml`) and per-app manuals (`data/app_docs/*.md`)."
)
