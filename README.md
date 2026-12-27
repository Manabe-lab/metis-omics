<div align="center">
<img src="Metis_logo_github.png" alt="METIS Logo" width="200">
</div>

## **M**olecular **E**xploration and **T**ranscriptomic **I**nvestigation **S**uite

METIS is a comprehensive bioinformatics web application suite built with [Streamlit](https://streamlit.io/) for RNA-seq, single-cell RNA-seq, ChIP-seq/CUT&RUN/ATAC-seq analyses, and various data manipulation tasks. It provides an intuitive interface for researchers to perform complex genomic analyses without requiring extensive programming knowledge.

## Quick Start

### Installation

1. Clone this repository:
```bash
git clone https://github.com/Manabe-lab/metis-omics.git
cd metis-omics
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Run the main application:
```bash
streamlit run metis.py
```

### Reference data

Large or license-restricted gene set databases are **not bundled** with this repository:

- **MSigDB** — some collections carry additional license conditions.
- **Enrichr libraries (human and mouse)** — the collection includes resources with their own restrictions, such as KEGG.

Download both on the **Gene set DB Manager** page. It fetches the human libraries and builds the mouse versions by ortholog conversion. The first Enrichr download covers more than 200 libraries and takes a while.

Data that are bundled remain under the licenses of their original providers. See [DATA_LICENSES.md](DATA_LICENSES.md).

If a gene set directory is missing or empty, the relevant pages show a message that points to the Gene set DB Manager page.

Data locations are configurable via environment variables (each falls back to a sensible default under your home directory if unset):

**Data locations**

| Variable | Purpose | Default |
|----------|---------|---------|
| `METIS_DATA_DIR` | Root of the managed data-file browser / uploads area | `~/metis_data` |
| `METIS_CELLXGENE_DATA_DIR` | cellxgene datasets shown in the data-file browser | under `METIS_DATA_DIR` |
| `METIS_CELLXGENE_UPLOAD_DIR` | Upload drop-box for cellxgene datasets | under `METIS_DATA_DIR` |
| `METIS_SCALA_PF_DIR` / `SCALA_PF_DIR` | SCALA personal folders exposed to the server file browser | under `METIS_DATA_DIR` |
| `SCALA_DATA_DIR` | SCALA data root used as a pipeline destination | `~/scala_data/Personal_folders` |
| `NGS_DATA_DIR` | Root of raw/aligned NGS data (FASTQ, BAM, tag directories, etc.) | `~/ngs_data` |
| `NGS_WORK_ROOT` | Working directory root for the BD Rhapsody pipeline | under `NGS_DATA_DIR` |
| `SCRNA_WORK_DIR` | Default working directory for the Cell Ranger pipeline | `~/analysis` |

**Reference files**

| Variable | Purpose | Default |
|----------|---------|---------|
| `CELLRANGER_REF_DIR` | Cell Ranger genome reference bundles | `~/cellranger_refs` |
| `RHAPSODY_REF_DIR` | BD Rhapsody reference archives | under `CELLRANGER_REF_DIR` |
| `GENOME_FASTA_DIR` | Genome FASTA files, laid out as `<genome>/genome.fa` (STREME) | `~/genomes` |
| `HOMER_ANN_DIR` | Homer annotation files used for X/Y gene filtering etc. | `~/homer_annotations` |
| `GTF_RESOURCES_DIR` | Standalone GTF files used where a full Cell Ranger reference isn't needed | `~/gtf_resources` |

**External tools and services**

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` | Enables the home-page app assistant and LLM-assisted cluster naming |
| `CELLORACLE_PYTHON` | Python interpreter of the CellOracle environment |
| `COMMOT_PYTHON` | Python interpreter of the COMMOT environment (default `~/anaconda3/envs/commot_env/bin/python`) |
| `METIS_VELOCYTO_BIN` | Path to the `velocyto` executable |

Pages that shell out to a tool in a separate conda environment (pyVIA, UniTVelo,
noSpliceVelo, RegVelo, CellOracle) default to
`~/anaconda3/envs/<name>_env/bin/python` and let you override the path in the UI.

## Getting Started and Workflow Guides

New to metis? Open **Getting Started** at the top of the sidebar. It explains the screen and the
input file format, then walks through one complete analysis with bundled demo data
(count table → DESeq2 etc → Volcano plot → GSEApy), with screenshots.

Three guide pages sit next to it. Each walks through a
recommended end-to-end analysis and links directly to the app for every step, so they
are a good starting point if you are not sure which tool you need.

| Guide | Covers |
|-------|--------|
| Bulk RNA-seq Workflow Guide | Counts → QC → normalization → differential expression → enrichment |
| scRNA-seq Workflow Guide | Loading → QC → clustering → annotation → trajectory, velocity and cell communication |
| ChIP/CUT&RUN/ATAC Workflow Guide | FASTQ → alignment → peak calling → QC → motif and downstream analysis |

## Available Applications (152 tools in 20 categories)

### NGS Pipeline (5 apps)
| Tool | Description |
|------|-------------|
| FASTQ → RNA-seq count table | Automated pipeline from FASTQ to gene count matrix |
| FASTQ → ChIP/CUT&RUN/ATAC BAM | Alignment pipeline for epigenomic experiments |
| FASTQ → scRNA (Cell Ranger) | Single-cell RNA-seq preprocessing with Cell Ranger |
| Rhapsody FASTQ → scRNA (BD pipeline) | Analyze BD Rhapsody FASTQ with the official CWL pipeline (cwltool + docker) |
| Bulk RNA-seq QC (STAR/featureCounts/fastp, gene-category, outlier) | Aggregates STAR/featureCounts/fastp QC logs and runs gene-category QC + PCA-Mahalanobis outlier detection |

### File operation (3 apps)
| Tool | Description |
|------|-------------|
| Data file browser | Tree-based folder browser for uploading, downloading, renaming and organizing analysis data files |
| Download public data for SCALA and cellxgene | Download public datasets (e.g. GEO/ArrayExpress) for analysis in SCALA/cellxgene |
| Jupyter notebook viewer | View a .ipynb with its saved outputs (plots, tables, plotly) without running it; table of contents, light/dark theme, HTML/script export |

### Data Normalization / Manipulation (9 apps)
| Tool | Description |
|------|-------------|
| Count Data Normalization | RNA-seq count normalization with multiple methods |
| Count to TPM | Convert raw counts to TPM normalization |
| Homer or DESeq2 to Data | Extract clean data from Homer/DESeq2 results |
| Manipulate Data Table | Data table manipulation and restructuring |
| Merge Data Files | Combine multiple data files |
| Filter and Transform Data | Data filtering and mathematical transformations |
| Spread Sheet | Interactive data editing interface |
| Batch removal by Combat-seq | sva Combat-seq batch correction for count data |
| Filter X/Y Chromosome Genes | Remove sex chromosome genes from expression data |

### Gene Name Conversion (6 apps)
| Tool | Description |
|------|-------------|
| Update Gene Symbol | Update gene symbols to latest HGNC/MGI standards |
| Gene Symbol to Ensembl ID | Convert gene symbols to Ensembl IDs |
| Ensembl ID to Gene Symbol | Convert Ensembl IDs to gene symbols |
| Mouse Human Symbol Conversion | Cross-species ortholog mapping |
| GMT Mouse Human Conversion | Convert gene sets between mouse and human |
| Microarray Gene Name Filter | Filter and map microarray probe names to gene symbols |

### Data Analysis (13 apps)
| Tool | Description |
|------|-------------|
| DESeq2 etc | Unified DE analysis for RNA-seq counts: DESeq2, edgeR, and limma-voom (voom variants, TREAT) on one page |
| DE method comparison (DESeq2/edgeR/limma) | Run DESeq2, edgeR, and limma-voom on the same data and compare significant genes in a 3-way Venn diagram |
| Compare DEA results (Venn / UpSet) | Compare multiple separately computed DE result tables as gene sets |
| DESeq2-LRT etc | Time-course/multi-group analysis with the Likelihood Ratio Test; supports covariates and polynomial terms |
| impulseDE2 | Impulse model for time-course differential expression |
| Mfuzz clustering (time-course) | Soft clustering of time-course expression profiles with Mfuzz |
| DE (proportion / non-count) | DE analysis of non-count data (proportions, continuous values, AUC, methylation β, qPCR, etc.) |
| Ratio/composition comparison | Between-group comparison of proportions for scRNA-seq clusters, FACS gated subsets, etc. |
| Permutation test | Non-parametric permutation-based differential testing |
| Distribution comparison (KS / AD) | Two-group distribution comparison with Kolmogorov-Smirnov + Anderson-Darling tests |
| GSEA ranking file (.rnk) | Generate a GSEA ranking file (.rnk) from DE results |
| Bulk deconvolution (cell-type proportion) | Estimate cell-type proportions from bulk RNA-seq (MCPcounter, BisqueRNA, MuSiC, DWLS, BayesPrism, etc.) |
| Immune deconvolution comparison (immunedeconv) | Run and compare multiple immune deconvolution methods from immunedeconv in one batch |

### Data Visualization (6 apps)
| Tool | Description |
|------|-------------|
| PCA | PCA, UMAP, tSNE, MDS dimensionality reduction |
| PCA statistics | Statistical analysis of PCA components and covariates |
| Volcano plot | Interactive volcano plots for DE results |
| Heatmap | Hierarchical clustering heatmaps |
| Box_Violin plot | Box, violin, and strip plots with statistics |
| Venn_Upset Plot | Multi-set intersection analysis |

### Pathway Analysis (8 apps)
| Tool | Description |
|------|-------------|
| decoupleR | Pathway and TF activity inference |
| GSEApy | Gene Set Enrichment Analysis |
| GSEA comparison (bubble/heatmap) | Compare multiple GSEA/GSEApy results as a Term × condition bubble plot or heatmap |
| aPEAR Enrichment Network | Enrichment network visualization with clustering and labeling based on gene overlap |
| PADOG | Pathway Analysis with Down-weighting of Overlapping Genes |
| PPI analysis | STRING-db protein-protein interaction networks |
| Network Topology Analysis (NTA) | Neighborhood gene prioritization via Random Walk with Restart in WebGestaltR |
| Gene set DB Manager | Check and bulk-update local MSigDB/Enrichr/OmniPath gene set databases against remote sources |

### WGCNA (5 apps)
| Tool | Description |
|------|-------------|
| WGCNA | PyWGCNA/R-WGCNA co-expression network analysis |
| WGCNA network plot | Module network visualization |
| WGCNA hub UMAP | UMAP visualization of module genes |
| WGCNA objects comparison | Compare modules between conditions/studies |
| Generate gmt from cluster info | Convert clustering results to GMT gene sets |

### scRNA-seq Manipulation (9 apps)
| Tool | Description |
|------|-------------|
| Seurat → h5ad conversion | Convert between Seurat and AnnData formats |
| Dimension reduction | PCA, UMAP, tSNE for single-cell data |
| Clustering | Graph-based clustering (Leiden, Louvain) |
| Batch integration | Harmony, scVI, scANVI, BBKNN integration methods |
| Subset / Merge h5ad | Subset or merge AnnData objects |
| Cell cycle scoring | Cell cycle phase assignment |
| Edit metadata | Modify cell metadata and annotations |
| CellTypist annotation | Automated cell type annotation |
| SingleR annotation | Automatic cell type annotation by correlation with celldex reference profiles |

### scRNA-seq Cell Aggregation (3 apps)
| Tool | Description |
|------|-------------|
| Pseudobulk | Create pseudobulk data from single-cell AnnData |
| Metacells by SEACells | SEACells metacell construction |
| Random pseudo-replicates | Create pseudo-replicates by random cell splitting |

### scRNA-seq Analysis (13 apps)
| Tool | Description |
|------|-------------|
| Feature & Expression plots | UMAP, violin, dot plots for gene expression |
| Marker gene analysis | Find and visualize marker genes per cluster |
| Marker identification (NS-Forest/COSG/scGeneFit) | Identify cell-type marker genes with multiple methods and compare selected gene sets by overlap |
| Pseudobulk DEA (RUV) | Pseudobulk differential expression with RUV normalization |
| memento DE analysis | Memento single-cell differential expression |
| memento 2D analysis | Memento 2D trajectory analysis |
| scCODA compositional analysis | Compositional analysis of cell-type proportions |
| Milo differential abundance | Differential abundance testing with neighborhoods |
| CINEMA-OT perturbation analysis | Optimal transport-based perturbation analysis |
| Geneformer perturbation | Transformer-based in silico perturbation |
| CellOracle perturbation | Build cluster-specific GRNs and predict TF KO/overexpression effects as vector fields |
| Palantir trajectory | Diffusion-map based trajectory analysis: pseudotime, differentiation potential, fate probabilities |
| Spectra gene programs | Supervised gene-program discovery combining gene sets and cell type information |

### scRNA-seq Pathway (4 apps)
| Tool | Description |
|------|-------------|
| COMPASS metabolic analysis | Single-cell metabolic flux analysis |
| COMPASS postprocess | Visualize and analyze COMPASS results |
| scFEA metabolic analysis | scFEA flux estimation |
| scFEA postprocess | Visualize and analyze scFEA results |

### SCENIC (6 apps)
| Tool | Description |
|------|-------------|
| SCENIC heatmap | Visualize regulon activity patterns |
| Prepare regulon data for heatmap | Process raw SCENIC results |
| SCENIC CSI | Connection Specificity Index for regulons |
| SCENIC network analysis | Gene regulatory network visualization |
| SCENIC multinetwork analysis | Multi-TF regulatory network integration |
| Differential regulon activity | Wilcoxon test of SCENIC AUC between two conditions, with per-cell-type differential regulon extraction |

### RNA velocity (20 apps)
| Tool | Description |
|------|-------------|
| Velocyto (BAM → loom) | Generate spliced/unspliced loom files for RNA velocity from a Cell Ranger BAM, run as a background job |
| Data filtering | Pre-filtering for velocity analysis |
| scVelo analysis | RNA velocity estimation with scVelo |
| scVelo visualization | Velocity stream and embedding plots |
| CellRank analysis | Fate probability and lineage analysis |
| CellRank visualization | Visualize CellRank results |
| DeepVelo analysis | Deep learning-based velocity estimation |
| PyVIA analysis | Trajectory inference and pseudotime analysis with VIA |
| UniTVelo analysis | Unified time-informed velocity |
| noSpliceVelo analysis | Velocity without splicing information |
| RegVelo analysis | RNA velocity constrained by a prior GRN (input: scVelo-processed h5ad + GRN) |
| RegVelo perturbation | Run in silico TF knockouts with a trained RegVelo model and screen effects on cell fate |
| Pseudotime gene expression | Gene expression along pseudotime |
| Dynamo analysis | Differential geometry-based velocity analysis |
| Dynamo visualization | Visualize Dynamo results |
| Dynamo perturbation | In silico perturbation with vector fields |
| Dynamo LAP | Least Action Path analysis |
| TFvelo analysis | Transcription factor-informed velocity |
| TFvelo to Dynamo | Convert TFvelo results to Dynamo format |
| VeloViz | Velocity-informed 2D embedding |

### Cell communication (8 apps)
| Tool | Description |
|------|-------------|
| LIANA LR analysis | LIANA+ ligand-receptor interaction analysis |
| LIANA comparison | Compare LIANA results between conditions |
| CellChat | Python CellChat cell-cell communication analysis |
| CellChat spatial (Visium HD) | Spatial CellChat for Visium HD (port of the R CellChat 2.2.0 spatial analysis; distance-weighted, exact nearest neighbours) |
| COMMOT (spatial signaling direction) | Location and direction of signaling in spatial data (Visium HD), inferred with COMMOT (optimal transport) for a selected region and LR pairs |
| CellChat comparison | Compare CellChat results between conditions |
| CellChat permutation test | Statistical testing of CellChat comparisons |
| CellChat R qs to python | Convert R CellChat results to Python format |

### IGV (1 app)
| Tool | Description |
|------|-------------|
| Genome Browser (IGV) | Browse server-side BAM/bigWig/BED files in a self-hosted IGV Web App |

### BAM / BED Operation (4 apps)
| Tool | Description |
|------|-------------|
| Sort BAM file | SAMtools coordinate-based BAM sorting |
| Merge BAM files | SAMtools BAM file merging |
| BAM to bigWig/bedgraph | Convert BAM to bigWig or bedGraph format |
| Bed to fasta | Extract sequences from BED coordinates |

### Peak Calling (7 apps)
| Tool | Description |
|------|-------------|
| Peak Caller Suite | Integrated peak calling: run MACS3/SEACR/GoPeaks/Homer/Omnipeak together and compare results |
| SEACR peak caller | CUT&RUN sparse enrichment peak calling |
| GoPeaks / Summit | GoPeaks broad and narrow peak calling |
| LanceOtron peak caller | Deep learning-based peak calling |
| Macs3 peak caller | Model-based peak calling |
| Homer peak caller | Homer findPeaks peak calling |
| Omnipeak peak caller | Omnipeak consensus peak calling |

### Peak QC / Filtering (8 apps)
| Tool | Description |
|------|-------------|
| deepTools Heatmap/Profile | Visualize ChIP signal from BAM/bigWig and peak BED via computeMatrix → plotHeatmap/plotProfile |
| BAM QC Dashboard | BAM file quality metrics dashboard |
| IDR Analysis | Irreproducibility Discovery Rate analysis |
| Blacklist filter | Remove peaks in blacklist regions |
| Annotate_Filter peaks | Peak annotation and genomic feature filtering |
| Bed length/score filter | Filter peaks by length and score |
| Bed peak merger | Merge overlapping peak regions |
| Peak comparison | Compare peak sets between samples |

### Downstream Analysis (15 apps)
| Tool | Description |
|------|-------------|
| Peak counter for histogram/heatmap | Homer quantification for visualization |
| Heatmap for genome occupancy | Genome-wide signal heatmaps |
| Peak counter for differential analysis | Count reads in peaks for DE |
| Differential binding (no replicate) | Differential binding without replicates |
| Differential binding (with replicates) | Differential binding with biological replicates |
| Homer Motif Analysis | De novo and known motif analysis |
| STREME Motif Analysis | MEME Suite motif discovery |
| Motif Re-annotation (Tomtom) | Match de novo motifs from HOMER/STREME against JASPAR/HOCOMOCO/CisBP with Tomtom, ranked by q-value |
| ChIP-Atlas Enrichment (TF occupancy) | Overlap input peaks with public TF ChIP-seq experiments from ChIP-Atlas and rank bound TFs |
| Motif → TF Inference Pipeline | Run HOMER → Tomtom → ChIP-Atlas occupancy → (optional) TOBIAS/expression in one integrated pipeline |
| ChromHMM Chromatin State | Chromatin state segmentation |
| TOBIAS Footprinting | Transcription factor footprinting |
| chromVAR TF motif accessibility | Compute TF deviation z-scores for JASPAR motifs from an ATAC-seq peak × sample count matrix |
| Super-Enhancer (ROSE2) | Identify super-enhancers with ROSE2 from H3K27ac/BRD4 peaks and BAM files |
| GREAT (BED → enrichment) | cis-regulatory enrichment analysis for peak BED regions (rGREAT), fully local implementation |

## Required Packages

### Core Dependencies
- **streamlit** - Web application framework
- **PyYAML**, **streamlit-sortables**, **streamlit-tree-select** - Navigation config and UI widgets (drag-and-drop ordering, tree-select file/folder pickers)
- **pandas**, **numpy** - Data manipulation and numerical computing
- **matplotlib**, **seaborn**, **plotly** - Visualization
- **scipy**, **scikit-learn** - Scientific computing and machine learning

### Bioinformatics Libraries
- **scanpy**, **anndata** - Single-cell analysis
- **scvelo**, **dynamo-release**, **cellrank** - RNA velocity
- **pyscenic** - Gene regulatory network analysis
- **decoupler**, **GSEApy** - Pathway activity inference
- **PyWGCNA** - Weighted Gene Co-expression Network Analysis
- **liana** - Ligand-receptor analysis
- **cellchat** - Cell communication analysis
- **palantir**, **scvi-tools** - Diffusion-map trajectory analysis (Palantir) and deep generative batch integration (scVI/scANVI)

### R Integration
- **rpy2** - R interface for Python
- **R packages**: DESeq2, edgeR, limma, WGCNA, Combat-seq, impulseDE2, Mfuzz, PADOG

### File Processing
- **openpyxl** - Excel file handling
- **h5py** - HDF5 file format
- **pysam** - SAM/BAM file processing
- **pybedtools** - BED file manipulation

### Specialized Tools
- **pyscenic** - SCENIC gene regulatory networks
- **compass** - Metabolic flux analysis
- **celltypist** - Automated cell type annotation
- **geneformer** - Transformer-based perturbation
- **python-dotenv** - Loads `ANTHROPIC_API_KEY` and other settings from a local `.env` file
- **anthropic** - Powers the optional in-app AI assistant (app navigation help and parameter advice); requires `ANTHROPIC_API_KEY`

### External / non-pip dependencies

These are command-line tools the background workers invoke. Each must be reachable on
`PATH` unless noted otherwise.

- **MEME Suite** (`tomtom`, `streme`) - motif comparison and de-novo motif discovery, used by the Motif Re-annotation page, the Motif → TF Inference Pipeline and the STREME page.
- **IDR** (`idr`) - irreproducible discovery rate analysis for replicate peak sets.
- **samtools**, **bedtools**, **deepTools** (`bamCoverage`, `computeMatrix`, `plotHeatmap`) - BAM/BED manipulation, coverage tracks and signal heatmaps.
- **Homer** (`findPeaks`, `annotatePeaks.pl`, `makeTagDirectory`, …) - peak calling, annotation and motif analysis. Set `HOMER_ANN_DIR` if its annotation files live outside the Homer installation.
- **MACS3**, **GoPeaks**, **SEACR**, **Omnipeak**, **LanceOtron** - the peak callers offered by the Peak Calling pages.
- **ChromHMM** (Java jar) and a **JRE** - chromatin state segmentation.
- **STAR**, **Salmon**, **Cell Ranger** - alignment and quantification in the FASTQ pipelines. Point `CELLRANGER_REF_DIR` at your reference bundles.
- **Velocyto** - spliced/unspliced counting; override its location with `METIS_VELOCYTO_BIN`.
- **R** with the Bioconductor packages the DE and single-cell pages call through rpy2 (DESeq2, edgeR, limma, sva, RUVSeq, isva, propeller, DirichletReg, aPEAR, WebGestaltR, CellChat, nichenetr, …).

Several pages run a tool in its **own conda environment** rather than the main app
environment, because of dependency conflicts: pyVIA, UniTVelo, noSpliceVelo, RegVelo,
CellOracle, TFvelo and scFEA. Each page shows the interpreter path it will use and lets
you change it; the defaults follow `~/anaconda3/envs/<name>_env/bin/python`.

### Setup for the spatial cell communication pages

**CellChat spatial** and **COMMOT** both need the Rust module `cellchat_rs`. Build it in the
Python environment that runs metis (a [Rust toolchain](https://rustup.rs) is required):

```bash
pip install maturin
cd rust/cellchat_rs && maturin develop --release
```

Both pages also read CellChatDB from the R package CellChat. **COMMOT** additionally runs in its
own environment, `commot_env`. The GitHub version is required because the release on PyPI (0.0.3)
does not support sparse distance matrices:

```bash
conda create -n commot_env -c conda-forge python=3.10 pip
~/anaconda3/envs/commot_env/bin/python -m pip install "commot @ git+https://github.com/zcang/COMMOT.git@d117445bc07eaa19109c7609e97d9e35b26e99ca"
```

If the environment is elsewhere, set `COMMOT_PYTHON` to its interpreter.

## About the name and logo

In Greek mythology, Metis is the Titaness of wisdom and good counsel, and the mother of Athena. The owl in the logo is a symbol of wisdom.

## License

The source code is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

This license covers the code only. The data files under `db/` and `data/` remain under the terms of their original providers, some of which limit commercial use. See [DATA_LICENSES.md](DATA_LICENSES.md).

## Acknowledgments

METIS integrates many excellent bioinformatics tools and libraries. We thank all the developers and researchers who created these foundational tools that make METIS possible.
