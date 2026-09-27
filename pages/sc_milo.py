"""
Differential Abundance Analysis with Milo
pertpy-based neighborhood differential abundance testing
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import load_h5ad_hybrid

st.set_page_config(page_title="Milo DA Analysis", page_icon="📍", layout="wide")
st.title("Milo Differential Abundance Analysis")
st.caption("Perform neighborhood-level differential abundance analysis (pertpy).")

with st.expander("📖 What does Milo tell you? / How it differs from scCODA and Propeller", expanded=False):
    st.markdown("""
**Milo detects differences in abundance (cell numbers) between groups.** It does **not** look at
differential gene expression.

## What makes Milo different

- **Unit of testing**: **KNN neighborhoods** (~30 cells each), not clusters
- **Test**: a GLM (edgeR / pyDESeq2) on the sample x condition counts in each neighborhood
- **Multiple testing**: **SpatialFDR**, which accounts for the overlap between adjacent
  neighborhoods and is usually more accurate here than plain BH
- **Strength**: because it does not depend on cluster boundaries, it picks up
  **continuous shifts in abundance, rare populations and sub-cluster changes**

### Questions Milo suits
- "Which cell subsets changed in number between conditions?"
- "I want to see continuous change without carving the data into clusters"
- "I want to catch condition-dependent changes in a rare population"

### Questions Milo does not suit
- "Did gene X change between treated and control?" -> Pseudobulk DEA / memento DE
- "What are the marker genes?" -> Marker gene analysis / Spectra

---

## How it differs from scCODA and Propeller

All three ask whether population numbers or proportions changed, but **the unit of testing and
the statistics differ**:

| | **Milo** | **scCODA** | **Propeller** |
|---|---|---|---|
| Unit of testing | **KNN neighborhood** (no clusters needed) | cell type (cluster label) | cell type (cluster label) |
| Statistics | edgeR / pyDESeq2 GLM | **Bayesian hierarchical Dirichlet-multinomial** | transformed proportions (arcsin/logit) + **limma empirical Bayes** |
| Significance | SpatialFDR + logFC | **inclusion probability >= 0.95** (not a p-value) | moderated t/F + BH-FDR |
| Multiple testing | SpatialFDR (accounts for adjacent neighborhoods) | not needed (Bayesian) | BH, per cluster |
| Reference | not needed | **a reference cell type is required** | not needed |
| Compositional constraint | implicit (count form) | **modelled explicitly** (sum-to-one via DM) | independent per-cluster tests (constraint ignored) |
| Small samples | 3 or more samples recommended | very robust (Bayesian + sparsity prior) | very robust (variance shrinkage across cell types) |
| Rare populations | picked up at neighborhood level | DM can be unstable for rare types | handled via the logit transform |

---

## Which to use

| Question / situation | Recommended |
|---|---|
| Look for abundance changes without trusting the clustering | **Milo** (this app) |
| Rigorous compositional change relative to a reference cell type | **scCODA** (`sccoda_analysis.py`) |
| Test proportions per cluster, stable with few samples | **Propeller** (an option in `analyze_freq.py`) |
| Joint compositional model over all populations | Dirichlet regression (`analyze_freq.py`) |

## A combined workflow

```
1. Use Milo to find neighborhood-level changes without clustering
   -> map the neighborhoods of interest back to cell types via your annotation
2. Re-check at cluster level with Propeller (analyze_freq), which is stable thanks to
   variance shrinkage
   -> if you need a stricter compositional assessment
3. Re-evaluate with scCODA against a reference cell type
```

Going the other way is just as common: start cluster-based with Propeller or scCODA, then use
Milo to inspect sub-clusters when a cluster behaves oddly.

---

**References**: Dann et al. *Nature Biotechnology* 2022 (Milo) /
Büttner et al. *Nature Communications* 2021 (scCODA) /
Phipson et al. *Bioinformatics* 2022 (Propeller)
""")

# Check pertpy availability (cached to avoid slow reimport of JAX ecosystem)
@st.cache_resource
def _load_pertpy_milo():
    """Import pertpy and create Milo instance (cached across reruns)."""
    import pertpy as pt
    return pt, pt.tl.Milo()

try:
    pt, milo_tool = _load_pertpy_milo()
    PERTPY_AVAILABLE = True
except Exception as e:
    PERTPY_AVAILABLE = False
    _pertpy_err = f"{type(e).__name__}: {e}"

if not PERTPY_AVAILABLE:
    st.error(f"Failed to load pertpy: {_pertpy_err}")
    st.info("Please run `pip install pertpy`.")
    st.stop()

# Check solver availability
SOLVER_OPTIONS = ["pydeseq2"]
try:
    import rpy2
    SOLVER_OPTIONS.insert(0, "edger")
except ImportError:
    pass

# --- Session state ---
if 'milo_completed' not in st.session_state:
    st.session_state.milo_completed = False

# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="milo")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

st.divider()

# ========================================
# Parameters
# ========================================
st.subheader("Parameters")

col1, col2 = st.columns(2)

with col1:
    obs_cols = adata.obs.columns.tolist()

    condition_col = st.selectbox(
        "Condition column (comparison variable)",
        obs_cols,
        help="e.g., treatment, disease, genotype",
        key='milo_cond',
    )

    if condition_col:
        conditions = adata.obs[condition_col].unique().tolist()
        st.write(f"Number of conditions: {len(conditions)}: {conditions}")

    sample_col = st.selectbox(
        "Sample column (biological replicates)",
        obs_cols,
        help="Column containing sample IDs",
        key='milo_sample',
    )

    if sample_col:
        n_samples = adata.obs[sample_col].nunique()
        st.write(f"Number of samples: {n_samples}")

with col2:
    # KNN parameters
    has_neighbors = 'neighbors' in adata.uns
    if has_neighbors:
        st.success("Neighbor graph available")
    else:
        st.warning("Neighbor graph is required. It will be computed automatically.")

    n_neighbors = st.slider(
        "KNN neighbors",
        5, 100, 30,
        help="Used for neighborhood definition",
        key='milo_nn',
    )

    prop = st.slider(
        "Neighborhood sampling proportion",
        0.05, 0.5, 0.1, step=0.05,
        help="Proportion of neighborhoods to sample",
        key='milo_prop',
    )

    # Annotation for grouping
    cat_cols = [c for c in obs_cols
                if adata.obs[c].dtype.name == 'category'
                or adata.obs[c].nunique() < 100]
    annotation_col = st.selectbox(
        "Annotation column (clusters etc.)",
        cat_cols,
        help="Used for neighborhood annotation",
        key='milo_annot',
    )

# Advanced options
with st.expander("Advanced Options"):
    col_adv1, col_adv2 = st.columns(2)
    with col_adv1:
        solver = st.selectbox(
            "DA testing solver",
            SOLVER_OPTIONS,
            help="edger: R/edgeR (requires rpy2), pydeseq2: Python native",
            key='milo_solver',
        )
    with col_adv2:
        fdr_threshold = st.slider(
            "FDR threshold",
            0.01, 0.2, 0.1, step=0.01,
            help="SpatialFDR threshold for significance",
            key='milo_fdr',
        )

# ========================================
# Run Milo
# ========================================
st.divider()

if st.button("Run Milo Analysis", type="primary"):
    adata_work = adata.copy()

    with st.spinner("Running Milo analysis..."):
        # Ensure neighbors
        if not has_neighbors:
            st.text("Computing neighbor graph...")
            if 'X_pca' not in adata_work.obsm:
                sc.pp.pca(adata_work, n_comps=30)
            sc.pp.neighbors(adata_work, n_neighbors=n_neighbors)

        # Load into MuData
        st.text("Building MuData...")
        mdata = milo_tool.load(adata_work)

        # Make neighborhoods
        st.text("Building neighborhoods...")
        milo_tool.make_nhoods(mdata["rna"], prop=prop)

        # Count cells per neighborhood per sample
        st.text("Cell counting...")
        mdata = milo_tool.count_nhoods(mdata, sample_col=sample_col)

        # DA testing
        st.text(f"DA testing (solver={solver})...")
        milo_tool.da_nhoods(
            mdata,
            design=f"~ {condition_col}",
            solver=solver,
        )

        # Annotate neighborhoods
        if annotation_col:
            st.text("Annotation...")
            milo_tool.annotate_nhoods(mdata, anno_col=annotation_col)

        # Build nhood graph for visualization
        if 'X_umap' in mdata["rna"].obsm:
            st.text("Building nhood graph...")
            milo_tool.build_nhood_graph(mdata, basis='X_umap')

    st.session_state.milo_mdata = mdata
    st.session_state.milo_completed = True

    # Extract results from mdata["milo"].var
    result_df = mdata["milo"].var.copy()
    st.session_state.milo_result_df = result_df
    st.session_state.milo_source_name = source_name

    st.success("Milo analysis complete")

# ========================================
# Results
# ========================================
if st.session_state.milo_completed and 'milo_mdata' in st.session_state:
    mdata = st.session_state.milo_mdata
    result_df = st.session_state.get('milo_result_df')

    st.divider()
    st.subheader("Results")

    # Summary
    if result_df is not None and 'SpatialFDR' in result_df.columns:
        n_sig = (result_df['SpatialFDR'] < fdr_threshold).sum()
        n_up = ((result_df['SpatialFDR'] < fdr_threshold)
                & (result_df['logFC'] > 0)).sum()
        n_down = ((result_df['SpatialFDR'] < fdr_threshold)
                  & (result_df['logFC'] < 0)).sum()
        st.write(f"**Significant neighborhoods (SpatialFDR < {fdr_threshold}):** "
                 f"{n_sig} (Up: {n_up}, Down: {n_down})")

    # Plots
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.write("**DA Results (Beeswarm)**")
        try:
            fig1 = milo_tool.plot_da_beeswarm(
                mdata, alpha=fdr_threshold, return_fig=True,
            )
            st.pyplot(fig1)
            plt.close(fig1)
        except Exception as e:
            st.error(f"Beeswarm plot error: {e}")

    with col_p2:
        if 'X_umap' in mdata["rna"].obsm:
            st.write("**Nhood graph (DA on UMAP)**")
            try:
                fig2 = milo_tool.plot_nhood_graph(
                    mdata, alpha=fdr_threshold, min_size=1,
                    return_fig=True,
                )
                st.pyplot(fig2)
                plt.close(fig2)
            except Exception as e:
                st.error(f"Nhood graph plot error: {e}")

    # Results table
    st.subheader("DA Results Table")
    if result_df is not None:
        st.dataframe(result_df, use_container_width=True)

        tsv_data = result_df.to_csv(sep='\t')
        st.download_button(
            "DA results table (TSV)",
            tsv_data,
            "milo_da_results.tsv",
            "text/tab-separated-values",
        )
