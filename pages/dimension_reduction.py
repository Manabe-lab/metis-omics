"""
Dimension Reduction App
Compute various dimension reduction methods for scRNA-seq data (h5ad)
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import tempfile
import hashlib
from scipy.sparse import issparse

st.set_page_config(page_title="Dimension Reduction", page_icon="📉", layout="wide")

st.title("📉 Dimension Reduction")

st.markdown("""
Apply various dimension reduction methods to scRNA-seq data (h5ad).

**Supported methods:**
- UMAP, t-SNE, Diffusion Map, Force-directed graph (scanpy)
- PHATE, PaCMAP, TriMap (external packages)
""")


def get_file_hash(file_obj):
    """Get MD5 hash of file content"""
    content = file_obj.getvalue()
    return hashlib.md5(content).hexdigest()


@st.cache_resource
def load_h5ad_file(_file_obj, _file_hash):
    """Load h5ad file with caching"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5ad") as tmp:
        tmp.write(_file_obj.getvalue())
        tmp_path = tmp.name

    adata = sc.read_h5ad(tmp_path)
    os.unlink(tmp_path)
    return adata


# Check available packages
def check_packages():
    available = {"scanpy": True}  # scanpy is always available

    try:
        import phate
        available["phate"] = True
    except ImportError:
        available["phate"] = False

    try:
        import pacmap
        available["pacmap"] = True
    except ImportError:
        available["pacmap"] = False

    try:
        import trimap
        available["trimap"] = True
    except ImportError:
        available["trimap"] = False

    return available


AVAILABLE_PACKAGES = check_packages()

# Initialize session state
if "dimred_temp_dir" not in st.session_state:
    temp_dir = os.path.join("temp", f"dimred_{round(time.time())}")
    os.makedirs(temp_dir, exist_ok=True)
    st.session_state.dimred_temp_dir = temp_dir

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_file = st.file_uploader(
    "Upload scRNA-seq data (h5ad)",
    type=['h5ad'],
    key="dimred_upload",
    help="h5ad file processed with scanpy"
)

if uploaded_file is not None:
    file_hash = get_file_hash(uploaded_file)

    # Store original filename (without .h5ad extension)
    original_filename = uploaded_file.name
    if original_filename.endswith('.h5ad'):
        base_filename = original_filename[:-5]
    else:
        base_filename = original_filename
    st.session_state.dimred_base_filename = base_filename

    # Clear cache if file changed
    prev_hash = st.session_state.get('dimred_file_hash')
    if prev_hash != file_hash:
        st.session_state.dimred_file_hash = file_hash
        load_h5ad_file.clear()
        # Clear previous result
        st.session_state.pop('dimred_result', None)
        st.session_state.pop('dimred_completed', None)
        st.session_state.pop('dimred_original_keys', None)
        st.session_state.pop('dimred_output_path', None)
        st.info("🔄 New file detected")

    with st.spinner("Loading file..."):
        adata = load_h5ad_file(uploaded_file, file_hash)
        st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    # Show existing embeddings
    st.subheader("Existing embeddings")
    embedding_keys = [k for k in adata.obsm.keys() if k.startswith('X_')]
    if embedding_keys:
        cols = st.columns(min(4, len(embedding_keys)))
        for i, key in enumerate(embedding_keys):
            with cols[i % 4]:
                shape = adata.obsm[key].shape
                st.write(f"**{key}**: {shape}")
    else:
        st.info("No embeddings found")

    # ========================================
    # Step 2: Preprocessing options
    # ========================================
    st.header("Step 2: Preprocessing")

    # Find available high-dimensional embeddings (PCA-like)
    pca_like_keys = [k for k in adata.obsm.keys()
                    if 'pca' in k.lower() or 'mnn' in k.lower() or k == 'X_pca']
    pca_like_keys = sorted(set(pca_like_keys))
    has_pca = bool(pca_like_keys)

    col1, col2 = st.columns(2)

    with col1:
        if pca_like_keys:
            # Allow user to select which embedding to use as basis
            selected_basis = st.selectbox(
                "Select basis embedding for computation",
                pca_like_keys,
                index=0,
                help="Embedding used for computing PHATE, PaCMAP, TriMap, etc."
            )
            n_dims_available = adata.obsm[selected_basis].shape[1]
            st.success(f"{selected_basis}: {n_dims_available} dimensions")

            use_existing_basis = st.checkbox("Use existing basis (no recompute)", value=True)
            if use_existing_basis:
                n_pcs = st.slider("Dimensions to use", 2, n_dims_available, min(30, n_dims_available))
                recompute_pca = False
            else:
                n_pcs = st.slider("Number of PCs (new)", 10, 100, 50)
                recompute_pca = True
        else:
            st.warning("No PCA-like embedding found - will compute PCA")
            selected_basis = 'X_pca'
            recompute_pca = True
            n_pcs = st.slider("Number of PCs", 10, 100, 50)

    with col2:
        # Check if neighbors exist
        has_neighbors = 'neighbors' in adata.uns

        if has_neighbors:
            st.success("Neighbor graph found")
            recompute_neighbors = st.checkbox("Recompute neighbors", value=False)
        else:
            st.warning("Neighbors not found - will compute")
            recompute_neighbors = True

        if recompute_neighbors or not has_neighbors:
            n_neighbors = st.slider("Number of neighbors", 5, 100, 15)
        else:
            n_neighbors = 15  # default

    # ========================================
    # Step 3: Select methods
    # ========================================
    st.header("Step 3: Select dimension reduction methods")

    st.markdown("**Scanpy methods (always available):**")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        do_umap = st.checkbox("UMAP", value=True)
    with col2:
        do_tsne = st.checkbox("t-SNE", value=False)
    with col3:
        do_diffmap = st.checkbox("Diffusion Map", value=False)
    with col4:
        do_draw_graph = st.checkbox("Force-directed", value=False)

    st.markdown("**External packages:**")
    col1, col2, col3 = st.columns(3)

    with col1:
        if AVAILABLE_PACKAGES.get("phate"):
            do_phate = st.checkbox("PHATE", value=False)
        else:
            st.write("~~PHATE~~ (not installed)")
            do_phate = False

    with col2:
        if AVAILABLE_PACKAGES.get("pacmap"):
            do_pacmap = st.checkbox("PaCMAP", value=False)
        else:
            st.write("~~PaCMAP~~ (not installed)")
            do_pacmap = False

    with col3:
        if AVAILABLE_PACKAGES.get("trimap"):
            do_trimap = st.checkbox("TriMap", value=False)
        else:
            st.write("~~TriMap~~ (not installed)")
            do_trimap = False

    # ========================================
    # Step 4: Method-specific parameters
    # ========================================
    st.header("Step 4: Parameters")

    params = {}

    with st.expander("UMAP parameters", expanded=do_umap):
        col1, col2 = st.columns(2)
        with col1:
            params['umap_min_dist'] = st.slider("min_dist", 0.0, 1.0, 0.5, key="umap_min_dist")
            params['umap_spread'] = st.slider("spread", 0.5, 3.0, 1.0, key="umap_spread")
        with col2:
            params['umap_n_components'] = st.selectbox("n_components", [2, 3], key="umap_n_comp")
            params['umap_random_state'] = st.number_input("random_state", 0, 9999, 42, key="umap_seed")

    with st.expander("t-SNE parameters", expanded=do_tsne):
        col1, col2 = st.columns(2)
        with col1:
            params['tsne_perplexity'] = st.slider("perplexity", 5, 100, 30, key="tsne_perp")
            params['tsne_early_exaggeration'] = st.slider("early_exaggeration", 4.0, 20.0, 12.0, key="tsne_ee")
        with col2:
            params['tsne_learning_rate'] = st.slider("learning_rate", 10.0, 1000.0, 200.0, key="tsne_lr")
            params['tsne_random_state'] = st.number_input("random_state", 0, 9999, 42, key="tsne_seed")

    with st.expander("Diffusion Map parameters", expanded=do_diffmap):
        params['diffmap_n_comps'] = st.slider("n_comps", 2, 20, 10, key="diffmap_nc")

    with st.expander("Force-directed graph parameters", expanded=do_draw_graph):
        params['draw_graph_layout'] = st.selectbox(
            "layout",
            ['fa', 'fr', 'kk', 'lgl', 'drl', 'rt'],
            help="fa=ForceAtlas2, fr=Fruchterman-Reingold, kk=Kamada-Kawai, etc."
        )
        params['draw_graph_random_state'] = st.number_input("random_state", 0, 9999, 42, key="dg_seed")

    if do_phate:
        with st.expander("PHATE parameters", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                params['phate_n_components'] = st.selectbox("n_components", [2, 3], key="phate_nc")
                params['phate_knn'] = st.slider("knn", 2, 30, 5, key="phate_knn")
            with col2:
                params['phate_decay'] = st.slider("decay", 1, 100, 40, key="phate_decay")
                params['phate_t'] = st.selectbox("t (auto or int)", ['auto', 5, 10, 20, 50], key="phate_t")

    if do_pacmap:
        with st.expander("PaCMAP parameters", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                params['pacmap_n_components'] = st.selectbox("n_components", [2, 3], key="pacmap_nc")
                params['pacmap_n_neighbors'] = st.slider("n_neighbors", 5, 50, 10, key="pacmap_nn")
            with col2:
                params['pacmap_mn_ratio'] = st.slider("MN_ratio", 0.1, 2.0, 0.5, key="pacmap_mn")
                params['pacmap_fp_ratio'] = st.slider("FP_ratio", 1.0, 5.0, 2.0, key="pacmap_fp")

    if do_trimap:
        with st.expander("TriMap parameters", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                params['trimap_n_dims'] = st.selectbox("n_dims", [2, 3], key="trimap_nd")
                params['trimap_n_inliers'] = st.slider("n_inliers", 5, 30, 10, key="trimap_ni")
            with col2:
                params['trimap_n_outliers'] = st.slider("n_outliers", 2, 20, 5, key="trimap_no")
                params['trimap_n_random'] = st.slider("n_random", 2, 20, 5, key="trimap_nr")

    # ========================================
    # Step 5: Run computation
    # ========================================
    st.header("Step 5: Compute")

    # Output naming based on selected basis
    # e.g., X_rna.mnn -> X_rna.mnn.umap, X_rna.mnn.tsne
    basis_prefix = selected_basis  # e.g., X_rna.mnn, X_pca
    st.info(f"Output naming: `{basis_prefix}.umap`, `{basis_prefix}.tsne`, etc.")

    if st.button("Run Dimension Reduction", type="primary"):
        adata_result = adata.copy()

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            progress_state = [0]  # Use list as mutable container
            total_steps = sum([
                recompute_pca or not has_pca,
                recompute_neighbors or not has_neighbors,
                do_umap, do_tsne, do_diffmap, do_draw_graph,
                do_phate, do_pacmap, do_trimap
            ])

            def update_progress(msg):
                progress_state[0] += 1
                progress_bar.progress(progress_state[0] / max(total_steps, 1))
                status_text.text(msg)

            # PCA
            if recompute_pca or not has_pca:
                update_progress("Computing PCA...")
                sc.tl.pca(adata_result, n_comps=n_pcs)

            # Neighbors
            if recompute_neighbors or not has_neighbors:
                update_progress("Computing neighbors...")
                sc.pp.neighbors(adata_result, n_neighbors=n_neighbors, n_pcs=n_pcs)

            # UMAP
            if do_umap:
                update_progress("Computing UMAP...")
                sc.tl.umap(
                    adata_result,
                    min_dist=params['umap_min_dist'],
                    spread=params['umap_spread'],
                    n_components=params['umap_n_components'],
                    random_state=params['umap_random_state']
                )
                # Save with basis-based naming: X_rna.mnn.umap
                adata_result.obsm[f'{basis_prefix}.umap'] = adata_result.obsm['X_umap'].copy()

            # t-SNE
            if do_tsne:
                update_progress("Computing t-SNE...")
                sc.tl.tsne(
                    adata_result,
                    perplexity=params['tsne_perplexity'],
                    early_exaggeration=params['tsne_early_exaggeration'],
                    learning_rate=params['tsne_learning_rate'],
                    random_state=params['tsne_random_state'],
                    n_pcs=n_pcs
                )
                # Save with basis-based naming: X_rna.mnn.tsne
                adata_result.obsm[f'{basis_prefix}.tsne'] = adata_result.obsm['X_tsne'].copy()

            # Diffusion Map
            if do_diffmap:
                update_progress("Computing Diffusion Map...")
                sc.tl.diffmap(adata_result, n_comps=params['diffmap_n_comps'])
                # Save with basis-based naming: X_rna.mnn.diffmap
                adata_result.obsm[f'{basis_prefix}.diffmap'] = adata_result.obsm['X_diffmap'].copy()

            # Force-directed graph
            if do_draw_graph:
                update_progress("Computing Force-directed graph...")
                sc.tl.draw_graph(
                    adata_result,
                    layout=params['draw_graph_layout'],
                    random_state=params['draw_graph_random_state']
                )
                # Save with basis-based naming: X_rna.mnn.draw_graph_fa
                layout_name = params['draw_graph_layout']
                adata_result.obsm[f'{basis_prefix}.draw_graph_{layout_name}'] = adata_result.obsm[f'X_draw_graph_{layout_name}'].copy()

            # Determine which basis to use for external methods
            # If PCA was recomputed, use X_pca; otherwise use selected_basis
            basis_for_external = 'X_pca' if recompute_pca else selected_basis
            st.info(f"Using **{basis_for_external}** (first {n_pcs} dims) for PHATE/PaCMAP/TriMap")

            # PHATE
            if do_phate:
                update_progress("Computing PHATE...")
                import phate

                X = adata_result.obsm[basis_for_external][:, :n_pcs]
                phate_op = phate.PHATE(
                    n_components=params['phate_n_components'],
                    knn=params['phate_knn'],
                    decay=params['phate_decay'],
                    t=params['phate_t'] if params['phate_t'] != 'auto' else 'auto',
                    n_jobs=-1
                )
                X_phate = phate_op.fit_transform(X)
                # Save with basis-based naming: X_rna.mnn.phate
                adata_result.obsm[f'{basis_prefix}.phate'] = X_phate

            # PaCMAP
            if do_pacmap:
                update_progress("Computing PaCMAP...")
                import pacmap

                X = adata_result.obsm[basis_for_external][:, :n_pcs]
                pacmap_op = pacmap.PaCMAP(
                    n_components=params['pacmap_n_components'],
                    n_neighbors=params['pacmap_n_neighbors'],
                    MN_ratio=params['pacmap_mn_ratio'],
                    FP_ratio=params['pacmap_fp_ratio']
                )
                X_pacmap = pacmap_op.fit_transform(X)
                # Save with basis-based naming: X_rna.mnn.pacmap
                adata_result.obsm[f'{basis_prefix}.pacmap'] = X_pacmap

            # TriMap
            if do_trimap:
                update_progress("Computing TriMap...")
                import trimap

                X = adata_result.obsm[basis_for_external][:, :n_pcs]
                X_trimap = trimap.TRIMAP(
                    n_dims=params['trimap_n_dims'],
                    n_inliers=params['trimap_n_inliers'],
                    n_outliers=params['trimap_n_outliers'],
                    n_random=params['trimap_n_random']
                ).fit_transform(X)
                # Save with basis-based naming: X_rna.mnn.trimap
                adata_result.obsm[f'{basis_prefix}.trimap'] = X_trimap

            progress_bar.progress(1.0)
            status_text.text("Done!")

            # Save result to temp file for download
            # Output filename: {original_name}.embedding.h5ad
            base_name = st.session_state.get('dimred_base_filename', 'result')
            output_filename = f"{base_name}.embedding.h5ad"
            output_path = os.path.join(st.session_state.dimred_temp_dir, output_filename)
            adata_result.write_h5ad(output_path, compression="gzip")

            # Save result to session state for persistence
            st.session_state.dimred_result = adata_result
            st.session_state.dimred_original_keys = embedding_keys
            st.session_state.dimred_output_path = output_path
            st.session_state.dimred_output_filename = output_filename
            st.session_state.dimred_completed = True

            st.success("Dimension reduction completed!")

        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.exception(e)

    # ========================================
    # Step 6: Visualization (outside button block)
    # ========================================
    if st.session_state.get('dimred_completed', False) and 'dimred_result' in st.session_state:
        adata_result = st.session_state.dimred_result
        original_keys = st.session_state.get('dimred_original_keys', set())

        # Show new embeddings
        st.subheader("Updated embeddings")
        new_embeddings = [k for k in adata_result.obsm.keys() if k.startswith('X_')]
        cols = st.columns(min(4, len(new_embeddings)))
        for i, key in enumerate(new_embeddings):
            with cols[i % 4]:
                shape = adata_result.obsm[key].shape
                is_new = key not in original_keys
                marker = "(new)" if is_new else ""
                st.write(f"{marker} **{key}**: {shape}")

        st.header("Step 6: Visualization")

        # Select color
        color_options = ["None"] + list(adata_result.obs.columns)
        color_by = st.selectbox("Color by", color_options, key="dimred_color")
        color_key = None if color_by == "None" else color_by

        # Select embeddings to plot
        default_embs = [k for k in new_embeddings if 'umap' in k.lower() or 'tsne' in k.lower() or 'phate' in k.lower()][:3]
        plot_embeddings = st.multiselect(
            "Select embeddings to visualize",
            new_embeddings,
            default=default_embs if default_embs else new_embeddings[:3],
            key="dimred_plot_embs"
        )

        if plot_embeddings:
            n_plots = len(plot_embeddings)
            fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 4))
            if n_plots == 1:
                axes = [axes]

            for ax, emb_key in zip(axes, plot_embeddings):
                basis = emb_key.replace('X_', '')
                sc.pl.embedding(adata_result, basis=basis, color=color_key, ax=ax, show=False, title=emb_key)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ========================================
        # Step 7: Download
        # ========================================
        st.header("Step 7: Download")

        # Use cached output file
        output_path = st.session_state.get('dimred_output_path')
        output_filename = st.session_state.get('dimred_output_filename', 'result.embedding.h5ad')
        if output_path and os.path.exists(output_path):
            with open(output_path, "rb") as f:
                st.download_button(
                    label=f"Download {output_filename}",
                    data=f.read(),
                    file_name=output_filename,
                    mime="application/octet-stream",
                    type="primary"
                )
        else:
            st.warning("Output file not found. Please run computation again.")

else:
    st.info("Upload an h5ad file to get started")

    # Show package availability
    st.subheader("Available packages")

    pkg_status = []
    pkg_status.append(("scanpy (UMAP, t-SNE, Diffmap, etc.)", True))
    pkg_status.append(("phate", AVAILABLE_PACKAGES.get("phate", False)))
    pkg_status.append(("pacmap", AVAILABLE_PACKAGES.get("pacmap", False)))
    pkg_status.append(("trimap", AVAILABLE_PACKAGES.get("trimap", False)))

    for pkg, available in pkg_status:
        if available:
            st.write(f"Available: {pkg}")
        else:
            st.write(f"Not installed: {pkg} - `pip install {pkg.split()[0]}`")
