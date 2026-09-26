"""
Clustering App
Leiden / Louvain clustering for scRNA-seq data (h5ad)
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import tempfile
import time
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import load_h5ad_hybrid, share_adata, server_h5ad_saver

st.set_page_config(page_title="Clustering", page_icon="🔬", layout="wide")
st.title("Clustering")
st.caption("Perform Leiden/Louvain clustering on scRNA-seq data.")

# --- Session state ---
if 'clust_adata' not in st.session_state:
    st.session_state.clust_adata = None
if 'clust_completed' not in st.session_state:
    st.session_state.clust_completed = False

# ========================================
# Step 1: Load file
# ========================================
adata, source_name = load_h5ad_hybrid(prefix="clust")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# Show existing info
col_info1, col_info2 = st.columns(2)
with col_info1:
    embedding_keys = [k for k in adata.obsm.keys() if k.startswith('X_')]
    if embedding_keys:
        st.write("**Embeddings:**", ", ".join(embedding_keys))
    else:
        st.warning("No embeddings found")

with col_info2:
    has_neighbors = 'neighbors' in adata.uns
    has_obsp_graph = len(adata.obsp) > 0
    has_pca = 'X_pca' in adata.obsm
    st.write(f"**PCA:** {'Available' if has_pca else 'Not found'}, "
             f"**Neighbor graph:** {'Available' if has_neighbors else 'Not found'}")
    if has_obsp_graph and not has_neighbors:
        st.caption("Graphs found in obsp, but scanpy-format metadata "
                   "(uns['neighbors']) is missing and will be recomputed. "
                   "This is expected for Seurat-converted data.")

st.divider()

# ========================================
# Step 2: Parameters
# ========================================
st.subheader("Parameters")

col1, col2 = st.columns(2)

with col1:
    algorithm = st.selectbox(
        "Clustering algorithm",
        ["leiden", "louvain"],
        help="Leiden is recommended (faster and more accurate)"
    )

    resolution = st.slider(
        "Resolution",
        min_value=0.1,
        max_value=3.0,
        value=0.5,
        step=0.1,
        help="Higher values produce more clusters"
    )

    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=99999,
        value=0,
    )

with col2:
    # Embedding selection
    pca_like_keys = [k for k in adata.obsm.keys()
                     if 'pca' in k.lower() or 'harmony' in k.lower()
                     or 'scvi' in k.lower() or 'scanorama' in k.lower()
                     or 'mnn' in k.lower()]
    pca_like_keys = sorted(set(pca_like_keys))

    recompute_pca = False
    if pca_like_keys:
        selected_rep = st.selectbox(
            "Embedding for neighbor graph",
            pca_like_keys,
            index=0,
            help="Post-integration embeddings (Harmony/scVI etc.) can also be selected",
        )
        n_dims_available = adata.obsm[selected_rep].shape[1]
        st.caption(f"{selected_rep}: {n_dims_available} dimensions")
        n_pcs = st.slider(
            "Number of dimensions to use",
            2, n_dims_available, min(30, n_dims_available),
        )
    else:
        st.warning("No PCA or similar embedding found. PCA will be computed automatically.")
        selected_rep = 'X_pca'
        recompute_pca = True
        n_pcs = st.slider("PCA dimensions", 10, 100, 50)

    # Neighbor options
    recompute_neighbors = not has_neighbors
    if has_neighbors:
        recompute_neighbors = st.checkbox("Recompute neighbor graph", value=True)

    n_neighbors = st.slider(
        "Number of neighbors",
        5, 100, 15,
        help="Number of neighbors for KNN graph"
    )

    # UMAP
    recompute_umap = 'X_umap' not in adata.obsm
    if 'X_umap' in adata.obsm:
        recompute_umap = st.checkbox("Recompute UMAP", value=False)

# Cluster key name
cluster_key = st.text_input(
    "Cluster column name",
    value=f"{algorithm}_r{resolution}",
    help="Column name to store in adata.obs"
)

# ========================================
# Step 3: Run clustering
# ========================================
st.divider()

if st.button("Run Clustering", type="primary"):
    adata_result = adata.copy()
    t_start = time.time()

    with st.spinner("Running clustering..."):
        # PCA (only if no embedding available)
        if recompute_pca:
            st.text("Computing PCA...")
            sc.pp.pca(adata_result, n_comps=n_pcs)

        # Neighbors
        if recompute_neighbors or not has_neighbors:
            st.text(f"Computing neighbor graph (use_rep={selected_rep})...")
            sc.pp.neighbors(
                adata_result, n_neighbors=n_neighbors,
                n_pcs=n_pcs, use_rep=selected_rep,
            )

        # Clustering
        st.text(f"{algorithm} clustering...")
        if algorithm == "leiden":
            sc.tl.leiden(
                adata_result,
                resolution=resolution,
                random_state=random_state,
                key_added=cluster_key,
            )
        else:
            sc.tl.louvain(
                adata_result,
                resolution=resolution,
                random_state=random_state,
                key_added=cluster_key,
            )

        # UMAP
        if recompute_umap or 'X_umap' not in adata_result.obsm:
            st.text("Computing UMAP...")
            sc.tl.umap(adata_result, random_state=random_state)

    elapsed = time.time() - t_start
    st.session_state.clust_adata = adata_result
    st.session_state.clust_completed = True
    st.session_state.clust_source_name = source_name
    share_adata(adata_result, source_name, "Clustering")
    st.success(f"Clustering complete ({elapsed:.1f}s)")

# ========================================
# Step 4: Results
# ========================================
if st.session_state.clust_completed and st.session_state.clust_adata is not None:
    adata_result = st.session_state.clust_adata

    if cluster_key not in adata_result.obs.columns:
        st.warning("Cluster information not found. Please run again.")
        st.stop()

    st.divider()
    st.subheader("Results")

    st.info("This result can be used in other apps via 'Use result from previous app'.")

    n_clusters = adata_result.obs[cluster_key].nunique()
    st.write(f"**Number of clusters:** {n_clusters}")

    # --- UMAP plot ---
    col_plot1, col_plot2 = st.columns(2)

    with col_plot1:
        fig, ax = plt.subplots(figsize=(6, 5))
        sc.pl.umap(adata_result, color=cluster_key, ax=ax, show=False,
                    legend_loc='on data', legend_fontsize=8,
                    title=f"{cluster_key} (n={n_clusters})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_plot2:
        # Color by other metadata
        cat_cols = [c for c in adata_result.obs.columns
                    if adata_result.obs[c].dtype.name == 'category'
                    or adata_result.obs[c].nunique() < 50]
        if cat_cols:
            color_col = st.selectbox("Color by other metadata", cat_cols)
            fig2, ax2 = plt.subplots(figsize=(6, 5))
            sc.pl.umap(adata_result, color=color_col, ax=ax2, show=False,
                        legend_loc='right margin', legend_fontsize=7,
                        title=color_col)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

    # --- Cluster statistics ---
    st.subheader("Cluster Statistics")
    cluster_counts = adata_result.obs[cluster_key].value_counts().sort_index()
    stats_df = pd.DataFrame({
        'Cluster': cluster_counts.index,
        'Cell count': cluster_counts.values,
        'Percentage': (cluster_counts.values / adata_result.n_obs * 100).round(2),
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # --- Download / Save ---
    st.divider()
    st.subheader("Download / Save")

    dl_tab1, dl_tab2, dl_tab3 = st.tabs([
        "Download to browser", "Save to server", "Cluster statistics",
    ])

    with dl_tab1:
        if st.button("Prepare h5ad file", type="primary", key="clust_prep_h5ad"):
            with st.spinner("Saving h5ad..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    adata_result.write_h5ad(tmp.name)
                    tmp_path = tmp.name
                with open(tmp_path, 'rb') as f:
                    st.session_state['clust_h5ad_bytes'] = f.read()
                os.unlink(tmp_path)

        if 'clust_h5ad_bytes' in st.session_state:
            base = source_name.replace('.h5ad', '') if source_name else 'adata'
            st.download_button(
                label="Download h5ad",
                data=st.session_state['clust_h5ad_bytes'],
                file_name=f"{base}.clustered.h5ad",
                mime="application/octet-stream",
            )

    with dl_tab2:
        base = source_name.replace('.h5ad', '') if source_name else 'adata'
        server_h5ad_saver(adata_result, f"{base}.clustered.h5ad",
                          prefix="clust")

    with dl_tab3:
        tsv_data = stats_df.to_csv(sep='\t', index=False)
        st.download_button(
            label="Cluster statistics (TSV)",
            data=tsv_data,
            file_name="cluster_stats.tsv",
            mime="text/tab-separated-values",
        )
