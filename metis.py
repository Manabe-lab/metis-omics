#!/usr/bin/env python3
"""
METIS - Molecular Exploration and Transcriptomic Investigation Suite

Copyright (C) 2024 METIS Development Team

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="METIS",
    page_icon="Metis_favicon.png",
    layout="wide"
)

# Close all sections while keeping Streamlit internal state in sync + section dividers
components.html("""
<script>
function closeAllSectionsProper() {
    const doc = window.parent.document;
    const headers = doc.querySelectorAll('[data-testid="stNavSectionHeader"]');

    let closedCount = 0;

    headers.forEach((header, idx) => {
        // Check if next element is visible
        const nextSibling = header.nextElementSibling;
        const isExpanded = nextSibling &&
                          (nextSibling.style.display !== 'none' &&
                           nextSibling.offsetHeight > 0);

        if (isExpanded) {
            console.log(`Closing section ${idx} via click`);
            // Properly call Streamlit handler
            header.click();
            closedCount++;
        }
    });

    console.log(`Closed ${closedCount} sections`);
    return closedCount;
}

// Add dividers between sections
function addSectionDividers() {
    const doc = window.parent.document;
    const headers = doc.querySelectorAll('[data-testid="stNavSectionHeader"]');
    const dividerSections = ['Data Normalization', 'scRNA-seq Manipulation', 'BAM / BED operation'];
    headers.forEach((header) => {
        const text = header.textContent.trim();
        if (dividerSections.some(s => text.startsWith(s))) {
            header.style.borderTop = '2px solid rgba(128, 128, 128, 0.4)';
            header.style.paddingTop = '0.6rem';
            header.style.marginTop = '0.5rem';
        }
    });
}

// Execute only on initial load
if (!sessionStorage.getItem('sections-properly-closed')) {
    window.addEventListener('load', () => {
        // Wait for Streamlit initialization
        setTimeout(() => {
            const closed = closeAllSectionsProper();
            if (closed > 0) {
                sessionStorage.setItem('sections-properly-closed', 'true');
            }
            addSectionDividers();
        }, 1000);

        // Re-execute just in case
        setTimeout(() => {
            closeAllSectionsProper();
            addSectionDividers();
        }, 2000);
    });
} else {
    // Dividers still need to be added even if already closed
    setTimeout(() => { addSectionDividers(); }, 1000);
}

</script>
""", height=0)


# Home page function
def home():
    # Display logo image
    import os
    logo_path = os.path.join(os.path.dirname(__file__), "Metis_logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=150)

    st.markdown(
    """
    #### ***M***olecular ***E***xploration and ***T***ranscriptomic ***I***nvestigation ***S***uite

    #### NGS Pipeline
    - __FASTQ to RNA-seq count table:__
    Pipeline for creating RNA-seq count tables from FASTQ files using STAR/RSEM/featureCounts
    - __FASTQ to ChIP/CUT&RUN/ATAC BAM:__
    Pipeline for creating BAM files from FASTQ files using Bowtie2 alignment
    - __FASTQ to scRNA (Cell Ranger):__
    Pipeline for scRNA-seq analysis from FASTQ files using Cell Ranger count/multi

    ---

    #### Data Normalization/Manipulation
    - __Count Data Normalization:__
    RNA-seq count data normalization, QC PCA, heatmap, box plot and other preprocessing
    - __Count to TPM:__
    Convert raw count data to TPM
    - __Homer or DEseq2 to Data:__
    Convert Homer output files to data-only files. Extract only rlog data from DESeq2
    - __Manipulate Data Table:__
    Delete/extract rows and columns from data table. Reorder columns, rename rows and columns
    - __Merge Data Files:__
    Merge data files
    - __Filter and Transform Data:__
    Data filtering. Data XY transposition
    - __Spread Sheet:__
    Spreadsheet editor
    - __Batch removal by Combat-seq:__
    Batch removal using Combat-seq
    - __Filter X/Y Chromosome Genes:__
    Filter genes on X/Y chromosomes (remove/extract/classify)

    #### Gene name conversion
    - __Update Gene Symbol:__
    Update gene symbols in Homer output or general data files (first column is Symbol)
    - __Gene Symbol to Ensembl ID:__
    Convert gene symbols to Ensembl IDs
    - __Ensembl ID to Gene Symbol:__
    Handle duplicate genes as well
    - __Mouse Human Symbol Conversion__
    - __GMT Mouse Human Conversion:__
    Convert gene symbols in gene set files (gmt files). Format validation also available
    - __Microarray Gene Name Filter:__
    Extract and filter gene information from microarray data. Supports duplicate gene aggregation

    #### Data Analysis
    - __DESeq2 etc:__
    DESeq2, limma-eBayes, Beta regression, GLM group comparisons
    - __DESeq2-LRT etc:__
    ANOVA-like, time series analysis etc. limma-eBayes for non-count data. Beta regression for 0-1 data
    - __edgeR__
    - __limma:__
    limma voom calculation
    - __DE method comparison:__
    Compare DEG calculation methods (DESeq2, edgeR, limma) results
    - __Permutation test:__
    Freedman-Lane test including batch effects
    - __Make ranking file for GSEA:__
    Create GSEA ranking files
    - __impulseDE2:__
    Time course analysis using impulseDE2
    - __Mfuzz clustering:__
    Time course data clustering using Mfuzz
    - __DEA result comparison:__
    Compare significantly different genes from DEA results
    - __Compare ratios:__
    Statistical analysis of ratio data using t-test and beta regression on logit transformed data
    - __KS Test Distribution Analysis:__
    Two-group distribution comparison using Kolmogorov-Smirnov and Anderson-Darling tests

    #### Data Visualization
    - __PCA:__
    PCA, UMAP, tSNE, MDS
    - __PCA statistics:__
    Statistical analysis of PCA scores and covariates. OLS, LMM, Freedman-Lane permutation test. EMM supported
    - __Volcano plot__
    - __Heatmap__
    - __Box/Violin plot__
    - __Venn/Upset Plot:__
    Venn diagram and UpSet plot

    #### Pathway Analysis
    - __decoupleR:__
    Signal pathway, TF activity, and GSEA using mSigDB. Publication quality enrichment plots
    - __GSEApy:__
    GSEA
    - __aPEAR Enrichment Network:__
    Network visualization of pathway enrichment results. Clustering and labeling based on gene overlap
    - __PADOG:__
    Pathway Analysis with Down-weighting of Overlapping Genes
    - __PPI analysis:__
    Protein-protein interaction analysis using STRING-db

    #### WGCNA
    - __WGCNA:__
    WGCNA analysis using WGCNApy or R WGCNA
    - __WGCNA network plot:__
    Network visualization of WGCNA modules
    - __WGCNA hub UMAP:__
    UMAP visualization of WGCNA module genes
    - __WGCNA objects comparison:__
    Display relationships between WGCNA modules
    - __Generate gmt from cluster info:__
    Create gmt files from cluster results or WGCNA module genes

    ---

    #### scRNA-seq Manipulation
    - __Seurat to h5ad conversion:__
    Convert Seurat objects to AnnData (h5ad)
    - __Dimension reduction:__
    Dimension reduction for scRNA-seq data (UMAP, t-SNE, Diffusion Map, PHATE, PaCMAP, TriMap, etc.)
    - __Clustering:__
    Leiden/Louvain clustering
    - __Batch integration:__
    Batch integration using Harmony, scVI, scANVI, BBKNN, etc.
    - __Subset / Merge h5ad:__
    Subset extraction and merging of multiple h5ad files
    - __Cell cycle scoring:__
    S-phase/G2M-phase scoring and cell cycle effect regression
    - __Edit metadata:__
    Edit and add metadata in h5ad files
    - __CellTypist annotation:__
    Automatic cell type annotation using machine learning. 60 pre-trained models supported

    #### scRNA-seq Cell Aggregation
    - __Pseudobulk:__
    Create pseudobulk data from anndata (h5ad)
    - __Metacells by SEACells:__
    Create metacells using SEACells
    - __Random pseudo-replicates:__
    Create pseudo-replicates by random cell splitting
    - __Pseudobulk DEA (RUV):__
    Pseudobulk from h5ad -> RUV correction -> Differential expression analysis with edgeR/DESeq2

    #### scRNA-seq Analysis
    - __Feature & Expression plots:__
    Gene expression and metadata visualization on UMAP/tSNE
    - __Marker gene analysis:__
    Marker gene analysis between clusters
    - __memento DE analysis:__
    Differential expression analysis using memento
    - __memento 2D analysis:__
    memento 2D analysis
    - __scCODA compositional analysis:__
    Differential analysis of cell type composition using scCODA hierarchical Bayesian model
    - __Milo differential abundance:__
    Neighborhood-level differential abundance analysis (pertpy)
    - __CINEMA-OT perturbation analysis:__
    Causal treatment effect estimation at single-cell level using ICA + Optimal Transport (pertpy)
    - __Geneformer perturbation:__
    In silico perturbation analysis using Transformer foundation model

    #### scRNA-seq Pathway
    - __COMPASS metabolic analysis:__
    Single-cell metabolic flux analysis using Flux Balance Analysis (FBA)
    - __COMPASS postprocess:__
    Differential analysis of COMPASS results (Wilcoxon test, Cohen's d, volcano plot, subsystem aggregation)
    - __scFEA metabolic analysis:__
    Fast metabolic flux estimation using Graph Neural Network
    - __scFEA postprocess:__
    Differential analysis of scFEA results. Supports both Flux/Balance modes

    #### SCENIC
    - __SCENIC heatmap:__
    Heatmap visualization of SCENIC gene regulatory networks
    - __Prepare regulon data for heatmap:__
    Preprocess SCENIC regulon data for heatmap
    - __SCENIC CSI:__
    Calculate connection specificity index (CSI) of SCENIC regulons
    - __SCENIC network analysis:__
    Network visualization centered on transcription factors or their targets
    - __SCENIC multinetwork analysis:__
    Network visualization centered on multiple transcription factors and targets
    - __SCENIC network analysis 2:__
    Community Detection, Feed-Forward Loop, AUCell differential analysis, Feedback Loop, TF family annotation

    #### RNA velocity
    - __Data filtering:__
    Filter and merge loom files generated by velocyto based on cells in h5ad file
    - __scVelo analysis:__
    RNA velocity analysis using scVelo
    - __scVelo visualization:__
    Visualization of scVelo results (velocity stream, grid, phase portraits, etc.)
    - __CellRank analysis:__
    Cell fate and lineage analysis using CellRank
    - __CellRank visualization:__
    Visualization of CellRank results (terminal states, fate probabilities, gene trends, etc.)
    - __DeepVelo analysis:__
    Deep learning-based RNA velocity estimation
    - __UniTVelo analysis:__
    Unified-time RNA velocity analysis
    - __noSpliceVelo analysis:__
    RNA velocity analysis without spliced/unspliced separation
    - __Pseudotime gene expression:__
    Visualization of gene expression trends along pseudotime and cluster density
    - __Dynamo analysis:__
    Advanced RNA velocity analysis and vector field reconstruction using Dynamo
    - __Dynamo visualization:__
    Visualization of Dynamo results (streamline, vector field, topography, etc.)
    - __Dynamo perturbation:__
    Gene perturbation simulation analysis
    - __Dynamo LAP:__
    Least Action Path analysis for optimal transition paths between cell states
    - __TFvelo analysis:__
    Transcription factor velocity analysis
    - __TFvelo to Dynamo:__
    Convert TFvelo results to Dynamo format
    - __VeloViz:__
    2D embedding considering RNA velocity information

    #### Cell communication
    - __LIANA LR analysis:__
    Ligand-receptor analysis using LIANA+
    - __LIANA comparison:__
    LIANA condition comparison
    - __CellChat:__
    CellChat analysis from h5ad files - faithful Python implementation of R version
    - __CellChat comparison:__
    Two-condition comparison from h5ad files containing both conditions
    - __CellChat permutation test:__
    Statistical testing of two-condition comparison using permutation test
    - __CellChat R qs to python:__
    Convert SCALA CellChat analysis result qs files for use in METIS

    ---

    #### BAM / BED operation
    - __Sort BAM file:__
    Sort BAM files
    - __Merge BAM files:__
    Merge BAM files with duplicate marking support
    - __BAM to bigWig/bedgraph:__
    Convert BAM to bigWig/bedGraph format
    - __Bed to fasta:__
    Can also handle MACS peak files

    #### Peak Calling
    - __SEACR peak caller__
    - __GoPeaks / Summit peak caller:__
    Peak caller for CUT&TAG/CUT&RUN (also supports ATAC-seq). Summit is a memory-efficient, fast alternative
    - __LanceOtron peak caller:__
    Deep learning peak caller (bigWig input)
    - __Macs3 peak caller__
    - __Homer peak caller__
    - __Omnipeak peak caller__
    - __Blacklist filter:__
    Filter peaks overlapping with blacklist regions
    - __Annotate/Filter peaks:__
    Annotation and annotation-based filtering of peak/bed files
    - __Bed length/score filter:__
    Filtering by peak length and score. Peak length distribution also displayed
    - __Bed peak merger:__
    Merge multiple peak files
    - __Peak comparison:__
    Compare peak files
    - __BAM QC Dashboard:__
    BAM quality control dashboard
    - __IDR Analysis:__
    Irreproducible Discovery Rate analysis
    - __TOBIAS Footprinting:__
    TOBIAS transcription factor footprinting analysis

    #### Downstream Analysis
    - __Peak counter for histogram/heatmap:__
    Homer annotatePeaks for histogram/heatmap data generation
    - __Heatmap for genome occupancy:__
    Genome occupancy heatmap visualization
    - __Peak counter for differential analysis:__
    Peak counting for differential analysis
    - __Differential binding (no replicate):__
    Two-condition differential binding without replicates. MACS3 bdgdiff, Homer getDifferentialPeaks, MAnorm, Union peak + log2FC
    - __Differential binding (with replicates):__
    Differential binding with replicates. csaw (sliding window + edgeR QL), MAnorm2
    - __Homer Motif Analysis:__
    Motif analysis using Homer findMotifsGenome.pl
    - __STREME Motif Analysis:__
    Motif analysis using MEME Suite STREME
    - __ChromHMM Chromatin State:__
    Estimate chromatin states from histone modification ChIP-seq (BinarizeBam -> LearnModel)

    """
    )

# Page definitions (kept as dict for search)
_ALL_PAGES = {
    "Home": [
        st.Page(home, title="Home", icon="\U0001f3db"),
    ],
    "NGS Pipeline \U0001f9ea": [
        st.Page("pages/fastq2rna.py", title="FASTQ to RNA-seq count table"),
        st.Page("pages/fastq2chip.py", title="FASTQ to ChIP/CUT&RUN/ATAC BAM"),
        st.Page("pages/fastq2scrna.py", title="FASTQ to scRNA (Cell Ranger)"),
    ],
    "Data Normalization/Manipulation \U0001f4dd": [
        st.Page("pages/normalization.py", title="Count Data Normalization"),
        st.Page("pages/count2tpm.py", title="Count to TPM"),
        st.Page("pages/1_Homer to Data.py", title="Homer or DESeq2 to Data"),
        st.Page("pages/4_Manipulate Data Table.py", title="Manipulate Data Table"),
        st.Page("pages/merge_data.py", title="Merge Data Files"),
        st.Page("pages/5_Filter Log Z-score.py", title="Filter and Transform Data"),
        st.Page("pages/SpreadSheet.py", title="Spread Sheet"),
        st.Page("pages/combat-seq.py", title="Batch removal by Combat-seq"),
        st.Page("pages/filter_xy_genes.py", title="Filter X/Y Chromosome Genes"),
    ],
    "Gene name conversion \U0001f501": [
        st.Page("pages/2_Update Gene Symbol.py", title="Update Gene Symbol"),
        st.Page("pages/3_Homer to Ensembl.py", title="Gene Symbol to Ensembl ID"),
        st.Page("pages/Ensembl2Symbol.py", title="Ensembl ID to Gene Symbol"),
        st.Page("pages/mouse-human.py", title="Mouse Human Symbol Conversion"),
        st.Page("pages/gmt-mouse-human.py", title="GMT Mouse Human Conversion"),
        st.Page("pages/microarray_gene_filter.py", title="Microarray Gene Name Filter"),
    ],
    "Data Analysis \U0001f9ee": [
        st.Page("pages/6_Calc_DESeq2.py", title="DESeq2 etc"),
        st.Page("pages/Calc_DESeq2_LRT.py", title="DESeq2-LRT etc"),
        st.Page("pages/edgeR.py", title="edgeR"),
        st.Page("pages/limma.py", title="limma"),
        st.Page("pages/DE_rpy2.py", title="DE method comparison"),
        st.Page("pages/permutation_test.py", title="Permutation test"),
        st.Page("pages/8_rnkgene.py", title="Make ranking file for GSEA"),
        st.Page("pages/impulsede2-streamlit-app.py", title="impulseDE2"),
        st.Page("pages/rnaseq-mfuzz-streamlit-app.py", title="Mfuzz clustering"),
        st.Page("pages/CompareDE.py", title="DEA result comparison"),
        st.Page("pages/analyze_freq.py", title="Compare ratios"),
        st.Page("pages/KStest.py", title="KS Test Distribution Analysis"),
    ],
    "Data Visualization \U0001f30b": [
        st.Page("pages/pca.py", title="PCA"),
        st.Page("pages/pca_statistics.py", title="PCA statistics"),
        st.Page("pages/7_Volcano Plot.py", title="Volcano plot"),
        st.Page("pages/Heatmap.py", title="Heatmap"),
        st.Page("pages/Boxplot.py", title="Box_Violin plot"),
        st.Page("pages/venn_upset.py", title="Venn_Upset Plot"),
    ],
    "Pathway Analysis \U0001f500": [
        st.Page("pages/decoupler.py", title="decoupleR"),
        st.Page("pages/GSEApy.py", title="GSEApy"),
        st.Page("pages/aPEAR.py", title="aPEAR Enrichment Network"),
        st.Page("pages/PADOG.py", title="PADOG"),
        st.Page("pages/StringDB.py", title="PPI analysis"),
    ],
    "WGCNA \U0001f945": [
        st.Page("pages/PyWGCNA.py", title="WGCNA"),
        st.Page("pages/WGCNA_plot.py", title="WGCNA network plot"),
        st.Page("pages/WGCNAumap.py", title="WGCNA hub UMAP"),
        st.Page("pages/PyWGCNA_comparison.py", title="WGCNA objects comparison"),
        st.Page("pages/cluster2gmt.py", title="Generate gmt from cluster info"),
    ],
    "scRNA-seq Manipulation \U0001f4cb": [
        st.Page("pages/sc_convert.py", title="Seurat to h5ad conversion"),
        st.Page("pages/dimension_reduction.py", title="Dimension reduction"),
        st.Page("pages/sc_clustering.py", title="Clustering"),
        st.Page("pages/sc_integration.py", title="Batch integration"),
        st.Page("pages/sc_subset_merge.py", title="Subset / Merge h5ad"),
        st.Page("pages/sc_cell_cycle.py", title="Cell cycle scoring"),
        st.Page("pages/edit_metadata.py", title="Edit metadata"),
        st.Page("pages/celltypist.py", title="CellTypist annotation"),
        st.Page("pages/singleR.py", title="SingleR annotation"),
    ],
    "scRNA-seq Cell Aggregation \U0001f9e9": [
        st.Page("pages/pseudobulk.py", title="Pseudobulk"),
        st.Page("pages/SEAcells.py", title="Metacells by SEACells"),
        st.Page("pages/pseudoreplicates.py", title="Random pseudo-replicates"),
        st.Page("pages/pseudobulk_DEA.py", title="Pseudobulk DEA (RUV)"),
    ],
    "scRNA-seq Analysis \U0001f3a1": [
        st.Page("pages/sc_visualization.py", title="Feature & Expression plots"),
        st.Page("pages/sc_markers.py", title="Marker gene analysis"),
        st.Page("pages/Memento.py", title="memento DE analysis"),
        st.Page("pages/Memento2D.py", title="memento 2D analysis"),
        st.Page("pages/sccoda_analysis.py", title="scCODA compositional analysis"),
        st.Page("pages/sc_milo.py", title="Milo differential abundance"),
        st.Page("pages/sc_cinemaot.py", title="CINEMA-OT perturbation analysis"),
        st.Page("pages/geneformer_analysis.py", title="Geneformer perturbation"),
    ],
    "scRNA-seq Pathway \U0001f9ec": [
        st.Page("pages/compass_analysis.py", title="COMPASS metabolic analysis"),
        st.Page("pages/compass_postprocess.py", title="COMPASS postprocess"),
        st.Page("pages/scFEA_analysis.py", title="scFEA metabolic analysis"),
        st.Page("pages/scFEA_postprocess.py", title="scFEA postprocess"),
    ],
    "SCENIC \U0001f3ad": [
        st.Page("pages/SCENICviewer.py", title="SCENIC heatmap"),
        st.Page("pages/prepare_scenic_data.py", title="Prepare regulon data for heatmap"),
        st.Page("pages/SCENICcsi.py", title="SCENIC CSI"),
        st.Page("pages/SCENIC_network.py", title="SCENIC network analysis"),
        st.Page("pages/SCENIC_multinetwork.py", title="SCENIC multinetwork analysis"),
        st.Page("pages/SCENIC_network2.py", title="SCENIC network analysis 2"),
    ],
    "RNA velocity \U0001f680": [
        st.Page("pages/velocity_filter.py", title="Data filtering"),
        st.Page("pages/velocity_analysis.py", title="scVelo analysis"),
        st.Page("pages/velocity_visualization.py", title="scVelo visualization"),
        st.Page("pages/cellrank_analysis.py", title="CellRank analysis"),
        st.Page("pages/cellrank_visualization.py", title="CellRank visualization"),
        st.Page("pages/deepvelo_analysis.py", title="DeepVelo analysis"),
        st.Page("pages/unitvelo_analysis.py", title="UniTVelo analysis"),
        st.Page("pages/nosplicevelo_analysis.py", title="noSpliceVelo analysis"),
        st.Page("pages/pseudotime_gene_expression.py", title="Pseudotime gene expression"),
        st.Page("pages/dynamo_analysis.py", title="Dynamo analysis"),
        st.Page("pages/dynamo_visualization.py", title="Dynamo visualization"),
        st.Page("pages/dynamo_perturbation_v2.py", title="Dynamo perturbation"),
        st.Page("pages/dynamo_lap_correct.py", title="Dynamo LAP"),
        st.Page("pages/TFvelo.py", title="TFvelo analysis"),
        st.Page("pages/tfvelo_to_dynamo.py", title="TFvelo to Dynamo"),
        st.Page("pages/veloviz.py", title="VeloViz"),
    ],
    "Cell communication \U0001f4ac": [
        st.Page("pages/liana_steady.py", title="LIANA LR analysis"),
        st.Page("pages/liana_comparison.py", title="LIANA comparison"),
        st.Page("pages/cellchat.py", title="CellChat"),
        st.Page("pages/cellchat_comparison.py", title="CellChat comparison"),
        st.Page("pages/cellchat_permutation.py", title="CellChat permutation test"),
        st.Page("pages/cellchatR2py.py", title="CellChat R qs to python"),
    ],
    "BAM / BED operation \U0001f527": [
        st.Page("pages/bam-sorter.py", title="Sort BAM file"),
        st.Page("pages/bam-merge.py", title="Merge BAM files"),
        st.Page("pages/bam2bedgraph.py", title="BAM to bigWig/bedgraph"),
        st.Page("pages/bed2fa.py", title="Bed to fasta"),
    ],
    "Peak Calling \U0001f9ec": [
        st.Page("pages/seacr-streamlit-app.py", title="SEACR peak caller"),
        st.Page("pages/gopeaks-peak-calling-app.py", title="GoPeaks / Summit"),
        st.Page("pages/lanceotron.py", title="LanceOtron peak caller"),
        st.Page("pages/macs3-peak-calling-app.py", title="Macs3 peak caller"),
        st.Page("pages/homer-peaks.py", title="Homer peak caller"),
        st.Page("pages/omnipeak.py", title="Omnipeak peak caller"),
        st.Page("pages/filter_blacklist.py", title="Blacklist filter"),
        st.Page("pages/bed-peak-filter.py", title="Annotate_Filter peaks"),
        st.Page("pages/peak-filter.py", title="Bed length/score filter"),
        st.Page("pages/peak_merge.py", title="Bed peak merger"),
        st.Page("pages/peak_compare.py", title="Peak comparison"),
        st.Page("pages/bam-qc-dashboard.py", title="BAM QC Dashboard"),
        st.Page("pages/idr-analysis.py", title="IDR Analysis"),
        st.Page("pages/tobias-footprinting.py", title="TOBIAS Footprinting"),
    ],
    "Downstream Analysis \U0001f4ca": [
        st.Page("pages/homer-quantification.py", title="Peak counter for histogram/heatmap"),
        st.Page("pages/genome_occupancy_heatmap.py", title="Heatmap for genome occupancy"),
        st.Page("pages/peak-counts.py", title="Peak counter for differential analysis"),
        st.Page("pages/diff_peaks.py", title="Differential binding (no replicate)"),
        st.Page("pages/diff_peaks_replicated.py", title="Differential binding (with replicates)"),
        st.Page("pages/homer-motif.py", title="Homer Motif Analysis"),
        st.Page("pages/streme.py", title="STREME Motif Analysis"),
        st.Page("pages/chromhmm.py", title="ChromHMM Chromatin State"),
    ],
}

# Navigation setup
pg = st.navigation(_ALL_PAGES)

# Search box at bottom of sidebar
with st.sidebar:
    st.markdown("---")
    _q = st.text_input("\U0001f50d Search apps", key="_app_search",
                        placeholder="e.g. DESeq2, GSEA, peak...")
    if _q:
        _q_lower = _q.lower()
        for _sec, _pages in _ALL_PAGES.items():
            for _p in _pages:
                if _q_lower in _p.title.lower():
                    st.page_link(_p, label=f"{_p.title}", icon="\u25b8")

# Run navigation
pg.run()
