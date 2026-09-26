"""
Batch Integration App
Harmony, scVI, scanorama for scRNA-seq data (h5ad)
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
from helper_func import load_h5ad_hybrid, share_adata, server_h5ad_saver

st.set_page_config(page_title="Batch Integration", page_icon="🔗", layout="wide")
st.title("Batch Integration")
st.caption("Integrate scRNA-seq data across multiple samples/batches.")


# Check available packages
@st.cache_data
def check_integration_packages():
    avail = {}
    try:
        import harmonypy
        avail['Harmony'] = True
    except ImportError:
        avail['Harmony'] = False
    try:
        import scvi
        avail['scVI'] = True
    except ImportError:
        avail['scVI'] = False
    try:
        import scanorama
        avail['scanorama'] = True
    except ImportError:
        avail['scanorama'] = False
    return avail


AVAIL_PKGS = check_integration_packages()

# --- Session state ---
if 'integ_adata' not in st.session_state:
    st.session_state.integ_adata = None
if 'integ_completed' not in st.session_state:
    st.session_state.integ_completed = False

# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="integ")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# Show available packages
pkg_status = ", ".join([f"{k}: {'OK' if v else 'N/A'}" for k, v in AVAIL_PKGS.items()])
st.caption(f"Available packages: {pkg_status}")

st.divider()

# ========================================
# Parameters
# ========================================
st.subheader("Parameters")

col1, col2 = st.columns(2)

with col1:
    # Batch key
    obs_cols = adata.obs.columns.tolist()
    batch_key = st.selectbox(
        "Batch column (obs)",
        obs_cols,
        help="Select the column indicating sample or batch",
    )

    if batch_key:
        n_batches = adata.obs[batch_key].nunique()
        st.write(f"Number of batches: {n_batches}")
        if n_batches < 2:
            st.warning("Only 1 batch found. Integration may not be necessary.")

    # Method
    available_methods = [m for m, v in AVAIL_PKGS.items() if v]
    if not available_methods:
        st.error("No integration packages installed. "
                 "Please install harmonypy, scvi-tools, or scanorama.")
        st.stop()

    method = st.selectbox(
        "Integration method",
        available_methods,
        help="Harmony: fast and stable, scVI: deep learning-based, scanorama: panoramic integration"
    )

with col2:
    # HVG
    n_hvg = st.slider(
        "Number of Highly Variable Genes",
        500, 5000, 2000, step=500,
        help="Number of HVGs used for integration"
    )

    # PCA
    n_pcs = st.slider("PCA dimensions", 10, 100, 30)

    # UMAP neighbors
    n_neighbors = st.slider("UMAP neighbors", 5, 100, 15)

    random_state = st.number_input("Random seed", 0, 99999, 0, key='integ_seed')

# Method-specific parameters
if method == "Harmony":
    with st.expander("Harmony parameters", expanded=False):
        harmony_max_iter = st.slider("Max iterations", 5, 50, 20)
        harmony_theta = st.slider("Theta (diversity penalty)", 0.0, 5.0, 2.0, step=0.5)

elif method == "scVI":
    with st.expander("scVI parameters", expanded=False):
        scvi_n_latent = st.slider("Latent dimensions", 5, 50, 10)
        scvi_max_epochs = st.slider("Max epochs", 50, 500, 200)
        scvi_early_stopping = st.checkbox("Early stopping", value=True)

# ========================================
# Run integration
# ========================================
st.divider()

if st.button("Run Integration", type="primary"):
    adata_result = adata.copy()

    with st.spinner("Running integration..."):
        # Preprocessing
        st.text("Selecting HVGs...")
        sc.pp.highly_variable_genes(
            adata_result, n_top_genes=n_hvg, batch_key=batch_key,
            flavor='seurat_v3' if 'counts' in adata_result.layers else 'seurat',
        )

        st.text("Computing PCA...")
        sc.pp.pca(adata_result, n_comps=n_pcs, use_highly_variable=True)

        # Pre-integration UMAP
        st.text("Pre-integration UMAP...")
        sc.pp.neighbors(adata_result, n_neighbors=n_neighbors, n_pcs=n_pcs)
        sc.tl.umap(adata_result, random_state=random_state)
        # Save pre-integration UMAP
        adata_result.obsm['X_umap_pre'] = adata_result.obsm['X_umap'].copy()

        # Integration
        if method == "Harmony":
            st.text("Running Harmony...")
            import harmonypy
            ho = harmonypy.run_harmony(
                adata_result.obsm['X_pca'][:, :n_pcs],
                adata_result.obs,
                batch_key,
                max_iter_harmony=harmony_max_iter,
                theta=harmony_theta,
            )
            adata_result.obsm['X_pca_harmony'] = ho.Z_corr.T
            # Recompute neighbors and UMAP with corrected embedding
            sc.pp.neighbors(adata_result, n_neighbors=n_neighbors,
                            use_rep='X_pca_harmony')
            sc.tl.umap(adata_result, random_state=random_state)

        elif method == "scVI":
            st.text("Running scVI...")
            import scvi
            scvi.model.SCVI.setup_anndata(adata_result, batch_key=batch_key)
            model = scvi.model.SCVI(
                adata_result, n_latent=scvi_n_latent,
            )
            model.train(
                max_epochs=scvi_max_epochs,
                early_stopping=scvi_early_stopping,
            )
            adata_result.obsm['X_scVI'] = model.get_latent_representation()
            sc.pp.neighbors(adata_result, n_neighbors=n_neighbors,
                            use_rep='X_scVI')
            sc.tl.umap(adata_result, random_state=random_state)

        elif method == "scanorama":
            st.text("Running scanorama...")
            import scanorama
            # Split by batch
            batches = adata_result.obs[batch_key].unique().tolist()
            adatas_list = [adata_result[adata_result.obs[batch_key] == b].copy()
                           for b in batches]
            scanorama.integrate_scanpy(adatas_list)
            # Collect corrected embedding
            import anndata
            adata_corrected = anndata.concat(adatas_list)
            # Reorder to match original
            adata_result.obsm['X_scanorama'] = adata_corrected[adata_result.obs_names].obsm['X_scanorama']
            sc.pp.neighbors(adata_result, n_neighbors=n_neighbors,
                            use_rep='X_scanorama')
            sc.tl.umap(adata_result, random_state=random_state)

    st.session_state.integ_adata = adata_result
    st.session_state.integ_completed = True
    st.session_state.integ_method = method
    share_adata(adata_result, source_name, "Batch Integration")
    st.success(f"{method} integration complete")

# ========================================
# Results
# ========================================
if st.session_state.integ_completed and st.session_state.integ_adata is not None:
    adata_result = st.session_state.integ_adata
    used_method = st.session_state.get('integ_method', '')

    st.divider()
    st.subheader("Results: Before vs. After Integration")

    col_before, col_after = st.columns(2)

    with col_before:
        st.write("**Before integration**")
        if 'X_umap_pre' in adata_result.obsm:
            fig1, ax1 = plt.subplots(figsize=(6, 5))
            # Temporarily swap UMAP
            umap_post = adata_result.obsm['X_umap'].copy()
            adata_result.obsm['X_umap'] = adata_result.obsm['X_umap_pre']
            sc.pl.umap(adata_result, color=batch_key, ax=ax1, show=False,
                        title="Before integration",
                        legend_loc='right margin', legend_fontsize=7)
            adata_result.obsm['X_umap'] = umap_post
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close()

    with col_after:
        st.write(f"**After integration ({used_method})**")
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        sc.pl.umap(adata_result, color=batch_key, ax=ax2, show=False,
                    title=f"After {used_method}",
                    legend_loc='right margin', legend_fontsize=7)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # Color by other metadata
    cat_cols = [c for c in adata_result.obs.columns
                if adata_result.obs[c].dtype.name == 'category'
                or adata_result.obs[c].nunique() < 50]
    other_cols = [c for c in cat_cols if c != batch_key]
    if other_cols:
        other_color = st.selectbox("Color by other metadata", other_cols,
                                    key='integ_other_color')
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        sc.pl.umap(adata_result, color=other_color, ax=ax3, show=False,
                    title=f"After {used_method} - {other_color}",
                    legend_loc='right margin', legend_fontsize=7)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    # Download / Save
    st.divider()
    st.subheader("Download / Save")

    st.info("This result can be used in other apps via 'Use result from previous app'.")

    dl_tab1, dl_tab2 = st.tabs(["Download to browser", "Save to server"])

    with dl_tab1:
        if st.button("Prepare h5ad file", type="primary", key="integ_prep"):
            with st.spinner("Saving h5ad..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    adata_result.write_h5ad(tmp.name)
                    tmp_path = tmp.name
                with open(tmp_path, 'rb') as f:
                    st.session_state['integ_h5ad_bytes'] = f.read()
                os.unlink(tmp_path)

        if 'integ_h5ad_bytes' in st.session_state:
            base = source_name.replace('.h5ad', '') if source_name else 'adata'
            st.download_button(
                label="Download h5ad",
                data=st.session_state['integ_h5ad_bytes'],
                file_name=f"{base}.integrated.h5ad",
                mime="application/octet-stream",
            )

    with dl_tab2:
        base = source_name.replace('.h5ad', '') if source_name else 'adata'
        server_h5ad_saver(adata_result, f"{base}.integrated.h5ad",
                          prefix="integ")
