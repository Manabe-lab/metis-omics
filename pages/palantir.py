"""
Palantir Trajectory Analysis
Diffusion map-based pseudotime, entropy, and fate probability analysis
"""

import streamlit as st
import scanpy as sc
import palantir
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os
import time
from helper_func import clear_old_directories, clear_old_files
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT, server_save_file

st.set_page_config(page_title="Palantir Trajectory Analysis", page_icon="🔮", layout="wide")

st.title("🔮 Palantir Trajectory Analysis")
st.markdown("""
Diffusion map-based trajectory analysis with [Palantir](https://github.com/dpeerlab/Palantir).

### Overview
1. **Diffusion Map**: Compute a diffusion map from a selected representation (PCA, Harmony, scVI, MNN, etc.)
2. **Pseudotime**: Compute pseudotime from a start cell
3. **Differentiation potential (Entropy)**: Differentiation potential (entropy) of each cell
4. **Fate probabilities**: Probability of reaching each terminal state

### References
- [Setty et al., Nature Biotechnology 2019](https://doi.org/10.1038/s41587-019-0068-4)
- [Palantir documentation](https://palantir.readthedocs.io/)
""")

# ========================================
# Initialize session state
# ========================================
if "palantir_temp_dir" not in st.session_state:
    palantir_temp_dir = os.path.join("temp", f"palantir_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(palantir_temp_dir, exist_ok=True)
    st.session_state.palantir_temp_dir = palantir_temp_dir
else:
    palantir_temp_dir = st.session_state.palantir_temp_dir

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file",
    type=['h5ad'],
    key="palantir_h5ad_upload",
    help="h5ad file preprocessed with Seurat/Scanpy (must contain embeddings such as PCA)"
)

if uploaded_h5ad is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="pal_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_h5ad = ServerUploadedFile(_server_h5ad)

if uploaded_h5ad is not None:
    st.success("✓ File uploaded")

    # Load data
    if ("palantir_adata" not in st.session_state or
        st.session_state.get("palantir_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Loading data..."):
            temp_h5ad_path = os.path.join(palantir_temp_dir, "input.h5ad")
            with open(temp_h5ad_path, "wb") as f:
                f.write(uploaded_h5ad.read())

            try:
                adata = sc.read_h5ad(temp_h5ad_path)
            except ValueError as e:
                if "Data must be 1-dimensional" in str(e):
                    st.warning("⚠️ Detected malformed metadata. Attempting to fix...")
                    import anndata as ad
                    adata_backed = ad.read_h5ad(temp_h5ad_path, backed='r')
                    adata = ad.AnnData(
                        X=adata_backed.X[:],
                        obs=adata_backed.obs.copy(),
                        var=adata_backed.var.copy(),
                        uns=adata_backed.uns.copy() if len(adata_backed.uns) > 0 else {},
                        obsm=adata_backed.obsm.copy() if len(adata_backed.obsm) > 0 else {},
                        layers={k: adata_backed.layers[k][:] for k in adata_backed.layers.keys()} if len(adata_backed.layers) > 0 else {}
                    )
                    for col in adata.obs.columns:
                        if hasattr(adata.obs[col], 'shape') and len(adata.obs[col].shape) > 1:
                            if adata.obs[col].shape[1] == 1:
                                adata.obs[col] = adata.obs[col].values.flatten()
                            else:
                                adata.obs = adata.obs.drop(columns=[col])
                    st.success("✓ Successfully cleaned and loaded h5ad file")
                else:
                    raise

            st.session_state.palantir_adata = adata
            st.session_state.palantir_uploaded_file = uploaded_h5ad.name
            # Reset downstream results
            for key in ['palantir_dm_computed', 'palantir_results_computed']:
                if key in st.session_state:
                    del st.session_state[key]

            st.info(f"✓ Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    adata = st.session_state.palantir_adata

    # Show available embeddings
    obsm_keys = list(adata.obsm.keys())
    if not obsm_keys:
        st.error("❌ No embeddings found in the h5ad file. Please run PCA/Harmony/scVI first.")
        st.stop()

    # Get categorical columns for cluster identity
    categorical_columns = []
    for col in adata.obs.columns:
        if adata.obs[col].dtype.name == 'category' or (adata.obs[col].dtype == 'object' and adata.obs[col].nunique() < 100):
            categorical_columns.append(col)

    with st.expander("📊 Data overview", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Cells", adata.n_obs)
        with col2:
            st.metric("Genes", adata.n_vars)
        with col3:
            st.metric("Embeddings", len(obsm_keys))
        st.write("**Available embeddings (obsm):**", ", ".join(obsm_keys))
        if categorical_columns:
            st.write("**Categorical metadata:**", ", ".join(categorical_columns))

    # ========================================
    # Step 2: Diffusion Map
    # ========================================
    st.header("Step 2: Compute Diffusion Map")

    col_dm1, col_dm2 = st.columns(2)
    with col_dm1:
        # Filter to representation keys (not UMAP/tSNE)
        repr_keys = [k for k in obsm_keys if not any(x in k.lower() for x in ['umap', 'tsne'])]
        if not repr_keys:
            repr_keys = obsm_keys

        dm_pca_key = st.selectbox(
            "Representation for diffusion map",
            repr_keys,
            help="Representation used to compute the diffusion map: PCA, Harmony, scVI, MNN, etc."
        )

    with col_dm2:
        dm_n_components = st.number_input(
            "Number of diffusion components",
            min_value=2, max_value=50, value=10,
            help="Number of diffusion map dimensions"
        )

    col_dm3, col_dm4 = st.columns(2)
    with col_dm3:
        dm_knn = st.number_input(
            "k-nearest neighbors",
            min_value=5, max_value=200, value=30,
            help="k for the k-nearest-neighbor graph"
        )
    with col_dm4:
        dm_alpha = st.number_input(
            "Alpha (density normalization)",
            min_value=0.0, max_value=1.0, value=0.0, step=0.1,
            help="0=no normalization, 1=full normalization. 0 is usually fine"
        )

    run_dm = st.button("🔄 Compute Diffusion Map", type="primary", key="palantir_run_dm")

    if run_dm:
        with st.spinner("Computing diffusion map..."):
            try:
                palantir.utils.run_diffusion_maps(
                    adata,
                    n_components=dm_n_components,
                    knn=dm_knn,
                    alpha=dm_alpha,
                    pca_key=dm_pca_key
                )
                palantir.utils.determine_multiscale_space(adata)
                st.session_state.palantir_dm_computed = True
                # Reset downstream
                if 'palantir_results_computed' in st.session_state:
                    del st.session_state['palantir_results_computed']
                st.success("✓ Diffusion map computed successfully")
            except Exception as e:
                st.error(f"❌ Error computing diffusion map: {e}")
                st.stop()

    # Check if DM is already computed
    dm_ready = st.session_state.get('palantir_dm_computed', False)
    if not dm_ready:
        if 'DM_EigenVectors_multiscaled' in adata.obsm:
            dm_ready = True
            st.session_state.palantir_dm_computed = True

    if dm_ready:
        st.success("✓ Diffusion map available")
    else:
        st.info("⬆️ Please compute the diffusion map")
        st.stop()

    # ========================================
    # Step 3: Run Palantir
    # ========================================
    st.header("Step 3: Run Palantir")

    st.subheader("Start cell selection")

    start_method = st.radio(
        "Start cell selection method",
        ["Select by cluster", "Enter cell barcode"],
        help="How to choose the start cell"
    )

    if start_method == "Select by cluster":
        col_start1, col_start2 = st.columns(2)
        with col_start1:
            start_cluster_col = st.selectbox(
                "Cluster column",
                categorical_columns if categorical_columns else adata.obs.columns.tolist(),
                key="palantir_start_cluster_col"
            )
        with col_start2:
            if start_cluster_col:
                clusters = sorted(adata.obs[start_cluster_col].unique().astype(str).tolist())
                start_cluster = st.selectbox(
                    "Start cluster (root)",
                    clusters,
                    help="Select the root cluster. The most representative cell of this cluster is chosen automatically"
                )

        # Find representative cell in the cluster
        if start_cluster_col and start_cluster:
            mask = adata.obs[start_cluster_col].astype(str) == start_cluster
            cluster_cells = adata.obs_names[mask]
            if len(cluster_cells) > 0:
                # Use cell closest to cluster centroid in diffusion space
                ms_data = adata.obsm['DM_EigenVectors_multiscaled']
                cluster_indices = np.where(mask)[0]
                cluster_dm = ms_data[cluster_indices]
                centroid = cluster_dm.mean(axis=0)
                dists = np.linalg.norm(cluster_dm - centroid, axis=1)
                best_idx = cluster_indices[np.argmin(dists)]
                early_cell = adata.obs_names[best_idx]
                st.info(f"Selected start cell: `{early_cell}` (closest to centroid of cluster {start_cluster})")
            else:
                st.error("No cells found in selected cluster")
                st.stop()
    else:
        early_cell = st.text_input(
            "Cell barcode",
            help="Enter the barcode of the start cell"
        )
        if early_cell and early_cell not in adata.obs_names:
            st.error(f"❌ Cell '{early_cell}' not found in data")
            st.stop()

    st.subheader("Terminal state selection")

    terminal_method = st.radio(
        "Terminal state selection",
        ["Auto-detect", "Select by cluster", "None (auto)"],
        help="How to specify terminal states. Auto-detect lets Palantir determine them automatically"
    )

    terminal_states = None
    if terminal_method == "Select by cluster":
        col_term1, col_term2 = st.columns(2)
        with col_term1:
            term_cluster_col = st.selectbox(
                "Cluster column for terminal states",
                categorical_columns if categorical_columns else adata.obs.columns.tolist(),
                key="palantir_term_cluster_col"
            )
        with col_term2:
            if term_cluster_col:
                term_clusters_list = sorted(adata.obs[term_cluster_col].unique().astype(str).tolist())
                selected_term_clusters = st.multiselect(
                    "Terminal clusters",
                    term_clusters_list,
                    help="Select terminal-state clusters (multiple allowed)"
                )

        if selected_term_clusters:
            # For each terminal cluster, find representative cell
            terminal_dict = {}
            for tc in selected_term_clusters:
                mask = adata.obs[term_cluster_col].astype(str) == tc
                cluster_indices = np.where(mask)[0]
                if len(cluster_indices) > 0:
                    ms_data = adata.obsm['DM_EigenVectors_multiscaled']
                    cluster_dm = ms_data[cluster_indices]
                    centroid = cluster_dm.mean(axis=0)
                    dists = np.linalg.norm(cluster_dm - centroid, axis=1)
                    best_idx = cluster_indices[np.argmin(dists)]
                    terminal_dict[adata.obs_names[best_idx]] = tc
            terminal_states = pd.Series(terminal_dict)
            st.info(f"Terminal states: {dict(terminal_dict)}")

    st.subheader("Parameters")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        palantir_knn = st.number_input(
            "k-nearest neighbors (Palantir)",
            min_value=5, max_value=200, value=30,
            key="palantir_knn"
        )
    with col_p2:
        num_waypoints = st.number_input(
            "Number of waypoints",
            min_value=100, max_value=5000, value=1200,
            help="Number of waypoints. Increase for large datasets"
        )

    run_palantir = st.button("🚀 Run Palantir", type="primary", key="palantir_run")

    if run_palantir:
        if not early_cell:
            st.error("❌ Please select a start cell")
            st.stop()

        with st.spinner("Running Palantir..."):
            try:
                pr_res = palantir.core.run_palantir(
                    adata,
                    early_cell=early_cell,
                    terminal_states=terminal_states,
                    knn=palantir_knn,
                    num_waypoints=num_waypoints,
                    scale_components=True,
                    use_early_cell_as_start=True
                )
                st.session_state.palantir_results_computed = True
                st.session_state.palantir_pr_res = pr_res
                st.success("✓ Palantir analysis completed")
            except Exception as e:
                st.error(f"❌ Error running Palantir: {e}")
                import traceback
                st.code(traceback.format_exc())
                st.stop()

    # Check if results exist
    results_ready = st.session_state.get('palantir_results_computed', False)
    if not results_ready:
        if 'palantir_pseudotime' in adata.obs.columns:
            results_ready = True
            st.session_state.palantir_results_computed = True

    if not results_ready:
        st.info("⬆️ Please run Palantir")
        st.stop()

    st.success("✓ Palantir results available")

    # ========================================
    # Step 4: Visualization
    # ========================================
    st.header("Step 4: Visualization")

    # Determine embedding for visualization
    vis_keys = [k for k in obsm_keys if any(x in k.lower() for x in ['umap', 'tsne'])]
    if not vis_keys:
        vis_keys = obsm_keys
    embedding_basis = st.selectbox(
        "Embedding for visualization",
        vis_keys,
        help="Embedding used for visualization (UMAP recommended)"
    )

    # Sidebar plot options
    st.sidebar.markdown("### Plot Options")
    plot_dpi = st.sidebar.number_input("DPI", min_value=72, max_value=600, value=150, key="palantir_dpi")
    dot_size = st.sidebar.number_input("Dot size", min_value=0.1, max_value=50.0, value=5.0, step=0.5, key="palantir_dot_size")
    dot_alpha = st.sidebar.slider("Dot opacity", min_value=0.1, max_value=1.0, value=0.7, step=0.05, key="palantir_dot_alpha")

    # Cluster column for coloring
    color_cluster_col = st.sidebar.selectbox(
        "Cluster column (for overlay)",
        ["None"] + categorical_columns,
        key="palantir_color_cluster"
    )

    # Color palette
    palette_name = st.sidebar.selectbox(
        "Color palette",
        ["tab10", "tab20", "Set1", "Set2", "Set3", "Paired", "Dark2"],
        key="palantir_palette"
    )

    # Tabs for different visualizations
    viz_tab1, viz_tab2, viz_tab3, viz_tab4, viz_tab5 = st.tabs([
        "Pseudotime & Entropy",
        "Fate Probabilities",
        "Gene Trends",
        "Cluster Density",
        "Data Download"
    ])

    # --- Tab 1: Pseudotime & Entropy ---
    with viz_tab1:
        st.subheader("Pseudotime & Differentiation Potential")

        embedding = adata.obsm[embedding_basis]
        pseudotime = adata.obs['palantir_pseudotime']
        entropy = adata.obs.get('palantir_entropy')

        n_plots = 2 if entropy is not None else 1
        if color_cluster_col != "None":
            n_plots += 1

        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4), dpi=plot_dpi)
        if n_plots == 1:
            axes = [axes]

        plot_idx = 0

        # Cluster plot
        if color_cluster_col != "None":
            ax = axes[plot_idx]
            clusters = adata.obs[color_cluster_col].astype(str)
            unique_clusters = sorted(clusters.unique())
            color_dict = {c: col for c, col in zip(unique_clusters, sns.color_palette(palette_name, len(unique_clusters)))}
            colors = [color_dict[c] for c in clusters]
            ax.scatter(embedding[:, 0], embedding[:, 1], c=colors, s=dot_size, alpha=dot_alpha, rasterized=True)
            # Legend
            handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_dict[c], markersize=6, label=c) for c in unique_clusters]
            ax.legend(handles=handles, fontsize=6, loc='best', framealpha=0.8, ncol=max(1, len(unique_clusters) // 15))
            ax.set_title(color_cluster_col, fontsize=10)
            ax.set_xlabel(embedding_basis.replace("X_", "").upper() + " 1", fontsize=8)
            ax.set_ylabel(embedding_basis.replace("X_", "").upper() + " 2", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            plot_idx += 1

        # Pseudotime
        ax = axes[plot_idx]
        valid = ~pseudotime.isna()
        sc_pt = ax.scatter(
            embedding[valid.values, 0], embedding[valid.values, 1],
            c=pseudotime[valid], cmap='viridis', s=dot_size, alpha=dot_alpha, rasterized=True
        )
        plt.colorbar(sc_pt, ax=ax, shrink=0.7, label='Pseudotime')
        ax.set_title("Palantir Pseudotime", fontsize=10)
        ax.set_xlabel(embedding_basis.replace("X_", "").upper() + " 1", fontsize=8)
        ax.set_ylabel(embedding_basis.replace("X_", "").upper() + " 2", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        plot_idx += 1

        # Entropy
        if entropy is not None:
            ax = axes[plot_idx]
            valid_e = ~entropy.isna()
            sc_ent = ax.scatter(
                embedding[valid_e.values, 0], embedding[valid_e.values, 1],
                c=entropy[valid_e], cmap='magma', s=dot_size, alpha=dot_alpha, rasterized=True
            )
            plt.colorbar(sc_ent, ax=ax, shrink=0.7, label='Entropy')
            ax.set_title("Differentiation Potential", fontsize=10)
            ax.set_xlabel(embedding_basis.replace("X_", "").upper() + " 1", fontsize=8)
            ax.set_ylabel(embedding_basis.replace("X_", "").upper() + " 2", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Save plot
        fig_path = os.path.join(palantir_temp_dir, "pseudotime_entropy.png")
        fig.savefig(fig_path, dpi=plot_dpi, bbox_inches='tight')
        with open(fig_path, "rb") as f:
            st.download_button("📥 Download plot", f.read(), "palantir_pseudotime_entropy.png", "image/png")

    # --- Tab 2: Fate Probabilities ---
    with viz_tab2:
        st.subheader("Fate Probabilities")

        # Check for fate probability columns
        fate_cols = [c for c in adata.obs.columns if c.startswith('palantir_fate_probabilities')]
        # Also check obsm
        fate_prob_key = 'palantir_fate_probabilities'
        if fate_prob_key in adata.obsm:
            fate_df = pd.DataFrame(
                adata.obsm[fate_prob_key],
                index=adata.obs_names,
                columns=adata.obsm[fate_prob_key].columns if hasattr(adata.obsm[fate_prob_key], 'columns')
                else [f"Fate_{i}" for i in range(adata.obsm[fate_prob_key].shape[1])]
            )
        elif fate_cols:
            fate_df = adata.obs[fate_cols].copy()
            fate_df.columns = [c.replace('palantir_fate_probabilities_', '') for c in fate_cols]
        else:
            st.warning("No fate probability data found")
            fate_df = None

        if fate_df is not None and len(fate_df.columns) > 0:
            n_fates = len(fate_df.columns)
            ncols_fate = min(3, n_fates)
            nrows_fate = (n_fates + ncols_fate - 1) // ncols_fate

            fig_fate, axes_fate = plt.subplots(
                nrows_fate, ncols_fate,
                figsize=(5 * ncols_fate, 4 * nrows_fate),
                dpi=plot_dpi, squeeze=False
            )

            for idx, fate_name in enumerate(fate_df.columns):
                r, c = divmod(idx, ncols_fate)
                ax = axes_fate[r, c]
                sc_f = ax.scatter(
                    embedding[:, 0], embedding[:, 1],
                    c=fate_df[fate_name].values, cmap='RdYlBu_r',
                    s=dot_size, alpha=dot_alpha, rasterized=True,
                    vmin=0, vmax=1
                )
                plt.colorbar(sc_f, ax=ax, shrink=0.7, label='Probability')
                ax.set_title(f"Fate: {fate_name}", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])

            # Hide unused axes
            for idx in range(n_fates, nrows_fate * ncols_fate):
                r, c = divmod(idx, ncols_fate)
                axes_fate[r, c].set_visible(False)

            plt.tight_layout()
            st.pyplot(fig_fate)
            plt.close(fig_fate)

            fig_fate_path = os.path.join(palantir_temp_dir, "fate_probabilities.png")
            fig_fate.savefig(fig_fate_path, dpi=plot_dpi, bbox_inches='tight')
            with open(fig_fate_path, "rb") as f:
                st.download_button("📥 Download fate plot", f.read(), "palantir_fate_probabilities.png", "image/png")
        else:
            st.info("Fate probabilities will be shown here after running Palantir with terminal states")

    # --- Tab 3: Gene Trends ---
    with viz_tab3:
        st.subheader("Gene Expression Trends along Pseudotime")

        gene_list = adata.var_names.tolist()

        gene_input_method = st.radio(
            "Gene input method",
            ["Multi-select", "Text input"],
            key="palantir_gene_input"
        )

        if gene_input_method == "Multi-select":
            selected_genes = st.multiselect(
                "Select genes",
                gene_list,
                max_selections=30,
                help="Select genes to plot (up to 30)",
                key="palantir_gene_select"
            )
        else:
            gene_text = st.text_area(
                "Enter gene names (one per line or comma-separated)",
                height=100,
                key="palantir_gene_text"
            )
            if gene_text:
                import re
                gene_names = re.split(r'[,\n\t]+', gene_text.strip())
                gene_names = [g.strip() for g in gene_names if g.strip()]
                selected_genes = [g for g in gene_names if g in gene_list]
                missing = [g for g in gene_names if g not in gene_list]
                if missing:
                    st.warning(f"Not found: {', '.join(missing[:10])}")
            else:
                selected_genes = []

        trend_type = st.radio(
            "Trend visualization",
            ["Scatter + LOESS", "Palantir gene trends (GAM)"],
            help="Scatter+LOESS: pseudotime vs expression scatter plot. GAM: uses Palantir's gene trend computation",
            key="palantir_trend_type"
        )

        col_trend1, col_trend2 = st.columns(2)
        with col_trend1:
            trend_ncols = st.number_input("Number of columns", min_value=1, max_value=6, value=3, key="palantir_trend_ncols")
        with col_trend2:
            if color_cluster_col != "None":
                trend_color_by = st.selectbox(
                    "Color by",
                    ["Pseudotime", color_cluster_col],
                    key="palantir_trend_color"
                )
            else:
                trend_color_by = "Pseudotime"

        if selected_genes and st.button("📊 Plot Gene Trends", key="palantir_plot_trends"):
            pseudotime = adata.obs['palantir_pseudotime']
            valid = ~pseudotime.isna()

            if trend_type == "Scatter + LOESS":
                from scipy.interpolate import UnivariateSpline

                n_genes = len(selected_genes)
                nrows = (n_genes + trend_ncols - 1) // trend_ncols
                fig_trends, axes_trends = plt.subplots(
                    nrows, trend_ncols,
                    figsize=(4 * trend_ncols, 3 * nrows),
                    dpi=plot_dpi, squeeze=False
                )

                pt_valid = pseudotime[valid].values
                sort_idx = np.argsort(pt_valid)
                pt_sorted = pt_valid[sort_idx]

                # Get expression matrix for selected genes
                from scipy.sparse import issparse
                gene_indices = [adata.var_names.get_loc(g) for g in selected_genes]

                for g_idx, gene in enumerate(selected_genes):
                    r, c = divmod(g_idx, trend_ncols)
                    ax = axes_trends[r, c]

                    # Get expression
                    expr = adata.X[valid.values][:, adata.var_names.get_loc(gene)]
                    if issparse(expr):
                        expr = np.asarray(expr.todense()).flatten()
                    else:
                        expr = np.asarray(expr).flatten()

                    expr_sorted = expr[sort_idx]

                    # Color by cluster or pseudotime
                    if trend_color_by != "Pseudotime" and color_cluster_col != "None":
                        clusters = adata.obs[color_cluster_col].astype(str)[valid].values
                        clusters_sorted = clusters[sort_idx]
                        unique_clusters = sorted(set(clusters_sorted))
                        color_dict = {cl: col for cl, col in zip(unique_clusters, sns.color_palette(palette_name, len(unique_clusters)))}
                        colors = [color_dict[cl] for cl in clusters_sorted]
                        ax.scatter(pt_sorted, expr_sorted, c=colors, s=1, alpha=0.3, rasterized=True)
                    else:
                        ax.scatter(pt_sorted, expr_sorted, c=pt_sorted, cmap='viridis', s=1, alpha=0.3, rasterized=True)

                    # Smoothing line
                    try:
                        n_knots = min(50, len(pt_sorted) // 10)
                        if n_knots > 3:
                            spl = UnivariateSpline(pt_sorted, expr_sorted, s=len(pt_sorted) * np.var(expr_sorted))
                            x_smooth = np.linspace(pt_sorted.min(), pt_sorted.max(), 200)
                            ax.plot(x_smooth, spl(x_smooth), color='red', linewidth=1.5)
                    except Exception:
                        pass

                    ax.set_title(gene, fontsize=9)
                    ax.set_xlabel("Pseudotime", fontsize=7)
                    ax.set_ylabel("Expression", fontsize=7)
                    ax.tick_params(labelsize=6)

                # Hide unused axes
                for idx in range(n_genes, nrows * trend_ncols):
                    r, c = divmod(idx, trend_ncols)
                    axes_trends[r, c].set_visible(False)

                plt.tight_layout()
                st.pyplot(fig_trends)
                plt.close(fig_trends)

                fig_trends_path = os.path.join(palantir_temp_dir, "gene_trends.png")
                fig_trends.savefig(fig_trends_path, dpi=plot_dpi, bbox_inches='tight')
                with open(fig_trends_path, "rb") as f:
                    st.download_button("📥 Download gene trends", f.read(), "palantir_gene_trends.png", "image/png")

            else:  # Palantir gene trends (GAM)
                with st.spinner("Computing gene trends with Palantir GAM..."):
                    try:
                        palantir.utils.compute_gene_trends(
                            adata,
                            expression_key="MAGIC_imputed_data" if "MAGIC_imputed_data" in adata.layers else None
                        )
                        fig_gam = palantir.plot.plot_gene_trends(adata, genes=selected_genes)
                        st.pyplot(fig_gam)
                        plt.close(fig_gam)

                        fig_gam_path = os.path.join(palantir_temp_dir, "gene_trends_gam.png")
                        fig_gam.savefig(fig_gam_path, dpi=plot_dpi, bbox_inches='tight')
                        with open(fig_gam_path, "rb") as f:
                            st.download_button("📥 Download GAM trends", f.read(), "palantir_gene_trends_gam.png", "image/png")
                    except Exception as e:
                        st.error(f"❌ Error computing gene trends: {e}")
                        st.info("💡 GAM computation requires branch_masks. Try 'Scatter + LOESS' instead.")

    # --- Tab 4: Cluster Density ---
    with viz_tab4:
        st.subheader("Cluster Composition along Pseudotime")

        if categorical_columns:
            density_cluster_col = st.selectbox(
                "Cluster column",
                categorical_columns,
                key="palantir_density_cluster"
            )

            density_type = st.radio(
                "Plot type",
                ["Stacked area", "Line plot"],
                key="palantir_density_type"
            )

            n_bins = st.number_input(
                "Number of bins",
                min_value=10, max_value=200, value=50,
                key="palantir_density_bins"
            )

            if st.button("📊 Plot Cluster Density", key="palantir_plot_density"):
                pseudotime = adata.obs['palantir_pseudotime']
                valid = ~pseudotime.isna()
                pt_valid = pseudotime[valid].values
                clusters_valid = adata.obs[density_cluster_col].astype(str)[valid].values
                unique_clusters = sorted(set(clusters_valid))

                bins = np.linspace(pt_valid.min(), pt_valid.max(), n_bins + 1)
                bin_indices = np.digitize(pt_valid, bins)
                bin_centers = (bins[:-1] + bins[1:]) / 2

                # Calculate density
                density_data = np.zeros((len(unique_clusters), n_bins))
                for i in range(1, n_bins + 1):
                    mask = bin_indices == i
                    total = mask.sum()
                    if total > 0:
                        for j, cl in enumerate(unique_clusters):
                            density_data[j, i - 1] = (clusters_valid[mask] == cl).sum() / total

                color_dict = {cl: col for cl, col in zip(unique_clusters, sns.color_palette(palette_name, len(unique_clusters)))}

                fig_density, ax_density = plt.subplots(figsize=(10, 5), dpi=plot_dpi)

                if density_type == "Stacked area":
                    ax_density.stackplot(
                        bin_centers,
                        density_data,
                        labels=unique_clusters,
                        colors=[color_dict[cl] for cl in unique_clusters],
                        alpha=0.8
                    )
                else:
                    for j, cl in enumerate(unique_clusters):
                        ax_density.plot(bin_centers, density_data[j], label=cl, color=color_dict[cl], linewidth=1.5)

                ax_density.set_xlabel("Pseudotime", fontsize=10)
                ax_density.set_ylabel("Proportion" if density_type == "Stacked area" else "Density", fontsize=10)
                ax_density.set_title(f"Cluster composition along pseudotime ({density_cluster_col})", fontsize=11)
                ax_density.legend(fontsize=7, loc='best', framealpha=0.8, ncol=max(1, len(unique_clusters) // 10))

                plt.tight_layout()
                st.pyplot(fig_density)
                plt.close(fig_density)

                fig_density_path = os.path.join(palantir_temp_dir, "cluster_density.png")
                fig_density.savefig(fig_density_path, dpi=plot_dpi, bbox_inches='tight')
                with open(fig_density_path, "rb") as f:
                    st.download_button("📥 Download density plot", f.read(), "palantir_cluster_density.png", "image/png")
        else:
            st.info("No categorical columns available for cluster density analysis")

    # --- Tab 5: Data Download ---
    with viz_tab5:
        st.subheader("Download Results")

        # Pseudotime + entropy table
        result_df = pd.DataFrame(index=adata.obs_names)
        result_df['palantir_pseudotime'] = adata.obs.get('palantir_pseudotime')
        if 'palantir_entropy' in adata.obs.columns:
            result_df['palantir_entropy'] = adata.obs['palantir_entropy']

        # Add fate probabilities
        if fate_prob_key in adata.obsm:
            fate_data = adata.obsm[fate_prob_key]
            if hasattr(fate_data, 'columns'):
                for col in fate_data.columns:
                    result_df[f'fate_prob_{col}'] = fate_data[col].values
            else:
                for i in range(fate_data.shape[1]):
                    result_df[f'fate_prob_{i}'] = fate_data[:, i]

        # Add cluster info
        for col in categorical_columns[:5]:
            result_df[col] = adata.obs[col].values

        st.dataframe(result_df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 of {len(result_df)} cells")

        csv = result_df.to_csv()
        st.download_button(
            "📥 Download results (CSV)",
            csv,
            "palantir_results.csv",
            "text/csv"
        )

        # Save h5ad with Palantir results
        if st.button("💾 Save h5ad with Palantir results", key="palantir_save_h5ad"):
            out_path = os.path.join(palantir_temp_dir, "palantir_results.h5ad")
            with st.spinner("Saving h5ad..."):
                adata.write_h5ad(out_path)
            with open(out_path, "rb") as f:
                st.download_button(
                    "📥 Download h5ad",
                    f.read(),
                    f"palantir_{uploaded_h5ad.name}",
                    "application/octet-stream",
                    key="palantir_download_h5ad"
                )

        server_save_file(
            default_name="palantir_results.h5ad",
            key_prefix="pal_save",
            write_fn=lambda p: adata.write_h5ad(p),
            last_dir_key="last_scrna_save",
        )

else:
    st.info("👆 Please upload an h5ad file")
    st.markdown("""
    ### Required data
    - **h5ad file**: preprocessed with Seurat/Scanpy
    - **Required**: an embedding such as PCA (stored in `obsm`)
    - **Recommended**: UMAP embedding (for visualization)
    - **Optional**: batch-corrected embeddings such as Harmony, scVI, MNN

    ### Using with SCALA
    1. Complete clustering in SCALA
    2. Export via `Save / Load` → `Export h5ad`
    3. Upload the file to this page
    4. Select PCA (or Harmony, etc.) and compute the Diffusion Map
    5. Specify start cell and terminal states, then run Palantir
    """)
