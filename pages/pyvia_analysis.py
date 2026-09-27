"""
PyVIA Trajectory Analysis
Analyze cell trajectories and fate using PyVIA (VIA - Velocity-augmented Inferred Ancestry)
"""

import streamlit as st
import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import subprocess
import time
import tempfile
import io
from pathlib import Path
from helper_func import (clear_old_directories, clear_old_files,
                         server_file_tree_browser, ServerUploadedFile,
                         SCALA_PF_ROOT)

st.set_page_config(page_title="PyVIA Analysis", page_icon="🌊", layout="wide")

st.title("🌊 PyVIA Trajectory Analysis")
st.markdown("""
Infer cell trajectories and lineages with PyVIA. No RNA velocity required — pseudotime and
terminal states are estimated rapidly from gene expression and a kNN graph.
""")

with st.expander("About PyVIA"):
    st.markdown("""
### Differences from CellRank
| | PyVIA | CellRank |
|---|---|---|
| **RNA velocity** | Not required (improves accuracy if available) | Required for VelocityKernel |
| **Root cell** | User-specified (cluster name) | Not required (kernel-dependent) |
| **Speed** | Fast (lazy-teleporting random walk) | Relatively heavy |
| **Output** | pseudotime, terminal states, streamplot | terminal states, fate probabilities |

### Input data
- **SCALA export**: Any obsm space such as PCA / scVI / fastMNN / Harmony can be used (no velocity needed)
- **scVelo results**: A velocity matrix can also be leveraged
- **Data space**: VIA internally builds a kNN graph in the selected obsm space and performs trajectory inference

### Main outputs
- **Pseudotime**: Random walk-based developmental ordering
- **Terminal states**: Automatically detected terminal differentiation states
- **Streamplot**: Visualization of the directional vector field (can be generated without velocity)
- **Lineage probabilities**: Probability of reaching each terminal state

### Tuning the number of terminal states
Terminal states are auto-detected from graph endpoints (clusters with large hitting times).
The number cannot be set directly, but it can be controlled indirectly with these parameters:

| Parameter | Effect on terminal state count |
|-----------|----------------------|
| **too_big_factor ↓** | Finer cluster granularity, more end nodes → **↑ increase** |
| **too_big_factor ↑** | Clusters get merged into larger ones → **↓ decrease** |
| **Resolution ↑** | More Leiden clusters → **↑ increase** |
| **Resolution ↓** | Fewer clusters → **↓ decrease** |
| **kNN ↑** | Denser graph, fewer isolated endpoints → **↓ decrease** |
| **Two-iteration** | Detect in coarse iteration → refine in fine iteration. fine_too_big_factor also matters |

**Recommendation**: Run with defaults first; if there are too many terminal states, raise `too_big_factor`; if too few, lower it.
""")

with st.expander("Use Case: Using a SCALA export"):
    st.markdown("""
1. Export an h5ad from SCALA (with "For cellxgene viewer only?" set to OFF)
2. Upload the h5ad on this page
3. Cluster key: select the clustering result column
4. Root cluster: select the developmental origin cluster
5. Embedding: select the 2D embedding used for visualization (e.g. UMAP)
6. Run → pseudotime, terminal states, and streamplot are produced
""")

with st.expander("Use Case: Using scVelo results"):
    st.markdown("""
1. Upload the h5ad from scVelo results
2. Select the velocity layer (velocity information is incorporated into trajectory inference)
3. Set Root cluster, Embedding, etc.
4. Run → a trajectory with velocity-improved accuracy is obtained
""")

with st.expander("References"):
    st.markdown("""
- Stassen et al. (2021) "Generalized and scalable trajectory inference in single-cell omics data with VIA" *Nature Communications* 12, 5528
- [PyVIA Documentation](https://pyvia.readthedocs.io/)
- [GitHub: ShobiStassen/VIA](https://github.com/ShobiStassen/VIA)
""")

# Sidebar - Environment configuration
with st.sidebar:
    st.header("Environment Settings")

    default_pyvia_python = str(Path.home() / "anaconda3" / "envs" / "pyvia_env" / "bin" / "python")

    pyvia_python = st.text_input(
        "PyVIA Python path",
        value=default_pyvia_python,
        help="Path to the Python binary of the pyvia_env conda environment"
    )

    if os.path.exists(pyvia_python):
        st.success("Python path exists")
    else:
        st.warning("Python path not found")
        st.markdown("""
        **To create PyVIA environment:**
        ```bash
        conda create -n pyvia_env python=3.10
        conda activate pyvia_env
        pip install pyVIA scanpy anndata scvelo
        pip install --use-pep517 s_gd2
        ```
        """)

# Get script path
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pyvia_script = os.path.join(script_dir, "scripts", "run_pyvia.py")

if not os.path.exists(pyvia_script):
    st.error(f"PyVIA script not found: {pyvia_script}")
    st.stop()

# Initialize session state
if "pyvia_temp_dir" not in st.session_state:
    pyvia_temp_dir = os.path.join("temp", f"pyvia_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(pyvia_temp_dir, exist_ok=True)
    st.session_state.pyvia_temp_dir = pyvia_temp_dir
else:
    pyvia_temp_dir = st.session_state.pyvia_temp_dir

if "pyvia_complete" not in st.session_state:
    st.session_state.pyvia_complete = False

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file",
    type=['h5ad'],
    key="pyvia_h5ad_upload",
    help="h5ad file such as a SCALA export, scVelo result, or Scanpy analysis result"
)

if uploaded_h5ad is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="pyvia_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_h5ad = ServerUploadedFile(_server_h5ad)

if uploaded_h5ad is not None:
    st.success("File uploaded")

    # Load metadata
    if ("pyvia_obs_columns" not in st.session_state or
        st.session_state.get("pyvia_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Reading metadata..."):
            temp_h5ad_path = os.path.join(pyvia_temp_dir, "input.h5ad")
            with open(temp_h5ad_path, "wb") as f:
                f.write(uploaded_h5ad.read())

            adata_preview = sc.read_h5ad(temp_h5ad_path)
            # Re-save in compatible format for pyvia_env (anndata 0.11 / Python 3.10)
            adata_preview.write_h5ad(temp_h5ad_path, compression='gzip')
            st.session_state.pyvia_obs_columns = list(adata_preview.obs.columns)
            st.session_state.pyvia_obsm_keys = list(adata_preview.obsm.keys())
            st.session_state.pyvia_layer_keys = list(adata_preview.layers.keys())
            st.session_state.pyvia_uploaded_file = uploaded_h5ad.name
            st.session_state.pyvia_n_cells = adata_preview.n_obs
            st.session_state.pyvia_n_genes = adata_preview.n_vars

            # Get categorical/cluster columns and their unique values
            cluster_candidates = {}
            for col in adata_preview.obs.columns:
                if adata_preview.obs[col].dtype.name == 'category' or adata_preview.obs[col].nunique() < 100:
                    cluster_candidates[col] = sorted(adata_preview.obs[col].astype(str).unique())
            st.session_state.pyvia_cluster_candidates = cluster_candidates

            # Get 2D embeddings
            embedding_keys = [k for k in adata_preview.obsm if adata_preview.obsm[k].shape[1] == 2]
            st.session_state.pyvia_embedding_keys = embedding_keys

            # Get high-dimensional obsm keys (data spaces for VIA input)
            data_space_keys = {}
            for k in adata_preview.obsm:
                ndim = adata_preview.obsm[k].shape[1]
                if ndim > 2:
                    data_space_keys[k] = ndim
            st.session_state.pyvia_data_space_keys = data_space_keys

            # Check velocity
            st.session_state.pyvia_has_velocity = 'velocity' in adata_preview.layers

            st.info(f"Loaded: {adata_preview.n_obs} cells, {adata_preview.n_vars} genes")

            del adata_preview

    input_path = os.path.join(pyvia_temp_dir, "input.h5ad")
    output_path = os.path.join(pyvia_temp_dir, "pyvia_result.h5ad")
    plot_dir = os.path.join(pyvia_temp_dir, "plots")

    obs_columns = st.session_state.pyvia_obs_columns
    cluster_candidates = st.session_state.pyvia_cluster_candidates
    embedding_keys = st.session_state.pyvia_embedding_keys
    data_space_keys = st.session_state.pyvia_data_space_keys

    # Show data summary
    with st.expander("Data summary", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Cells:** {st.session_state.pyvia_n_cells}")
            st.write(f"**Genes:** {st.session_state.pyvia_n_genes}")
            st.write(f"**Layers:** {st.session_state.pyvia_layer_keys}")
        with col2:
            st.write(f"**Embeddings (2D):** {embedding_keys}")
            st.write(f"**Data spaces:** {', '.join(f'{k} ({v}d)' for k, v in data_space_keys.items())}")
            st.write(f"**Velocity:** {'Yes' if st.session_state.pyvia_has_velocity else 'No'}")

    # ========================================
    # Step 2: Settings
    # ========================================
    st.header("Step 2: Settings")

    # Cluster key and root — outside form for reactive updates
    st.subheader("Cluster & Root")

    # Cluster key selection
    default_cluster_options = ['seurat_clusters', 'leiden', 'louvain', 'clusters']
    default_cluster_key = None
    for opt in default_cluster_options:
        if opt in cluster_candidates:
            default_cluster_key = opt
            break
    if default_cluster_key is None and cluster_candidates:
        default_cluster_key = list(cluster_candidates.keys())[0]

    cluster_key = st.selectbox(
        "Cluster key",
        options=list(cluster_candidates.keys()),
        index=list(cluster_candidates.keys()).index(default_cluster_key) if default_cluster_key else 0,
        help="Select the cell cluster column",
        key="pyvia_cluster_key"
    )

    # Root cluster selection — updates reactively when cluster key changes
    if cluster_key and cluster_key in cluster_candidates:
        root_cluster = st.selectbox(
            "Root cluster (trajectory starting point)",
            options=cluster_candidates[cluster_key],
            help="Select the cluster that serves as the trajectory origin, e.g. a stem or progenitor cell cluster.",
            key="pyvia_root_cluster"
        )
    else:
        root_cluster = st.text_input("Root cluster name", help="Enter the root cluster name")

    # ---- Sidebar: Cluster color settings ----
    cluster_list = cluster_candidates.get(cluster_key, [])
    with st.sidebar:
        st.header("Cluster Colors")

        palette_options = ["tab10", "Set1", "Set2", "Set3", "tab20", "Paired", "Dark2",
                           "tab20b", "tab20c", "Pastel1", "Pastel2", "Accent"]
        pyvia_cmap = st.selectbox(
            "Color palette:",
            palette_options,
            index=0,
            key="pyvia_cmap"
        )

        # Initialize or update cluster order
        if "pyvia_cluster_order" not in st.session_state or \
           set(st.session_state.pyvia_cluster_order) != set(cluster_list):
            st.session_state.pyvia_cluster_order = list(cluster_list)

        sort_clusters = st.checkbox("Change cluster order?", key="pyvia_sort_clusters")
        if sort_clusters:
            from streamlit_sortables import sort_items
            with st.form("pyvia_sorter"):
                new_order = sort_items(st.session_state.pyvia_cluster_order.copy())
                sort_submitted = st.form_submit_button("Done sorting")
            st.session_state.pyvia_cluster_order = new_order

        # Generate color_dict
        import seaborn as sns
        ordered_clusters = st.session_state.pyvia_cluster_order
        n_clusters = len(ordered_clusters)
        base_palette = sns.color_palette(pyvia_cmap)
        if n_clusters <= len(base_palette):
            colors = base_palette[:n_clusters]
        else:
            colors = sns.color_palette(pyvia_cmap, n_colors=n_clusters)

        import json
        pyvia_color_dict = {}
        for cl, col in zip(ordered_clusters, colors):
            hex_color = "#{:02x}{:02x}{:02x}".format(int(col[0]*255), int(col[1]*255), int(col[2]*255))
            pyvia_color_dict[cl] = hex_color
        st.session_state.pyvia_color_dict_json = json.dumps(pyvia_color_dict)

        # Show color preview
        if ordered_clusters:
            color_preview = " ".join(
                [f'<span style="color:{pyvia_color_dict[c]}; font-weight:bold;">⬤ {c}</span>'
                 for c in ordered_clusters]
            )
            st.markdown(color_preview, unsafe_allow_html=True)

    with st.form("pyvia_settings"):
        # Data space and Embedding
        st.subheader("Data space & Embedding")

        col1, col2 = st.columns(2)
        with col1:
            # Data space for VIA (any obsm key with >2 dims)
            data_space_options = list(data_space_keys.keys())
            # Determine default: prefer scVI > harmony > mnn > pca
            default_data_idx = 0
            for priority in ['scvi', 'harmony', 'mnn', 'pca']:
                for i, k in enumerate(data_space_options):
                    if priority in k.lower():
                        default_data_idx = i
                        break
                else:
                    continue
                break

            data_key = st.selectbox(
                "Data space (used for kNN construction)",
                options=data_space_options if data_space_options else ["(none)"],
                index=default_data_idx,
                format_func=lambda k: f"{k} ({data_space_keys.get(k, '?')} dims)" if k in data_space_keys else k,
                help="Space in which VIA internally builds the kNN graph. PCA, scVI, fastMNN, Harmony, etc. can be selected"
            )

            # Number of dimensions
            if data_key in data_space_keys:
                max_dims = data_space_keys[data_key]
                default_n_dims = min(30, max_dims)
                n_dims = st.number_input(
                    "Number of dimensions to use",
                    value=default_n_dims,
                    min_value=2,
                    max_value=max_dims,
                    help=f"Number of dimensions to use out of the {max_dims} available in the selected space (0 = use all)"
                )
            else:
                n_dims = 30

        with col2:
            # 2D embedding for visualization
            default_emb_idx = 0
            for i, k in enumerate(embedding_keys):
                if 'umap' in k.lower():
                    default_emb_idx = i
                    break
            embedding_key = st.selectbox(
                "2D embedding (visualization)",
                options=embedding_keys if embedding_keys else ["(none)"],
                index=default_emb_idx,
                help="2D embedding used for visualization"
            )

        # Parameters
        st.subheader("VIA Parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            knn = st.number_input("kNN", value=30, min_value=5, max_value=100,
                                  help="Number of neighbors. Larger values give smoother trajectories. **Terminal state count ↓**")
            too_big_factor = st.slider("too_big_factor", 0.05, 1.0, 0.3, 0.05,
                                       help="Cluster granularity. Smaller values yield finer clusters. "
                                            "**Small → more terminal states / Large → fewer terminal states**")
            resolution = st.slider("Resolution", 0.1, 3.0, 1.0, 0.1,
                                   help="Leiden resolution. Higher values yield more clusters. "
                                        "**High → more terminal states / Low → fewer terminal states**")
        with col2:
            x_lazy = st.slider("x_lazy", 0.5, 0.99, 0.95, 0.01,
                                help="Lazy-teleporting random walk parameter. Higher values give lazier transitions")
            alpha_teleport = st.slider("alpha_teleport", 0.5, 0.99, 0.99, 0.01,
                                        help="Teleportation probability. Higher values give more local exploration")
        with col3:
            # Velocity option
            if st.session_state.pyvia_has_velocity:
                use_velocity = st.checkbox("Use velocity", value=True,
                                           help="Use RNA velocity in trajectory inference")
                if use_velocity:
                    velo_weight = st.slider("Velocity weight", 0.0, 1.0, 0.5, 0.1,
                                           help="Weight of the velocity information")
                else:
                    velo_weight = 0.0
            else:
                st.info("Velocity layer not found")
                use_velocity = False
                velo_weight = 0.0

        # Two-iteration VIA
        st.subheader("Iteration Mode")
        do_fine = st.checkbox("Two-iteration VIA (coarse → fine)",
                              value=True,
                              help="Pattern recommended by the tutorial. Terminal states are identified in the "
                                   "coarse iteration and refined in the fine iteration. Roughly doubles compute time")
        if do_fine:
            fine_too_big = st.slider("Fine iteration too_big_factor", 0.01, 0.3, 0.05, 0.01,
                                     help="Cluster granularity for the fine iteration. Usually smaller than the coarse value")

        submitted = st.form_submit_button("Run PyVIA Analysis", type="primary")

    # ========================================
    # Step 3: Run Analysis
    # ========================================
    if submitted:
        if not os.path.exists(pyvia_python):
            st.error(f"PyVIA Python not found: {pyvia_python}")
            st.stop()

        if not root_cluster:
            st.error("Please select a root cluster")
            st.stop()

        # Build command
        cmd = [
            pyvia_python,
            pyvia_script,
            input_path,
            output_path,
            "--root-cluster", str(root_cluster),
            "--cluster-key", cluster_key,
            "--knn", str(knn),
            "--too-big-factor", str(too_big_factor),
            "--resolution", str(resolution),
            "--x-lazy", str(x_lazy),
            "--alpha-teleport", str(alpha_teleport),
            "--plot-dir", plot_dir,
        ]

        if data_key and data_key != "(none)":
            cmd.extend(["--data-key", data_key])
            cmd.extend(["--n-dims", str(n_dims)])

        if embedding_key and embedding_key != "(none)":
            cmd.extend(["--embedding-key", embedding_key])

        if use_velocity:
            cmd.extend(["--velocity-key", "velocity", "--velo-weight", str(velo_weight)])

        if do_fine:
            cmd.extend(["--do-fine-iteration", "--fine-too-big-factor", str(fine_too_big)])

        # Pass color_dict as JSON
        import json
        if pyvia_color_dict:
            cmd.extend(["--color-dict", json.dumps(pyvia_color_dict)])

        try:
            log_lines = []
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            with st.status("PyVIA analysis running...", expanded=True) as status:
                log_placeholder = st.empty()

                for line in iter(process.stdout.readline, ''):
                    log_lines.append(line.strip())
                    log_placeholder.code('\n'.join(log_lines[-50:]))

                    # Update status label
                    if "loaded" in line.lower():
                        status.update(label="Data loaded...")
                    elif "initializing via" in line.lower():
                        status.update(label="Initializing VIA...")
                    elif "running via" in line.lower():
                        status.update(label="Running VIA (this may take several minutes)...")
                    elif "via computation complete" in line.lower():
                        status.update(label="Extracting results...")
                    elif "saving plots" in line.lower():
                        status.update(label="Generating plots...")
                    elif "saving result" in line.lower():
                        status.update(label="Saving results...")

                process.wait()

                if process.returncode != 0:
                    status.update(label="PyVIA failed", state="error", expanded=True)
                    st.error(f"Return code: {process.returncode}")
                    st.stop()

                status.update(label="PyVIA analysis complete!", state="complete", expanded=False)

            # Save paths to session state
            if os.path.exists(output_path):
                st.session_state.pyvia_complete = True
                st.session_state.pyvia_result_path = output_path
                st.session_state.pyvia_plot_dir = plot_dir
                st.session_state.pyvia_uploaded_filename = uploaded_h5ad.name
            else:
                st.error("Output file not found")

        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.exception(e)

else:
    if not st.session_state.pyvia_complete:
        st.info("Upload an h5ad file to get started")

# ========================================
# Results display (session_state based — survives rerun from download_button)
# ========================================
if st.session_state.pyvia_complete and os.path.exists(st.session_state.get("pyvia_result_path", "")):
    result_path = st.session_state.pyvia_result_path
    plot_dir_result = st.session_state.pyvia_plot_dir

    st.header("Results")

    result_adata = sc.read_h5ad(result_path)

    # Show summary
    st.subheader("Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cells", result_adata.n_obs)
    with col2:
        if 'pyvia_params' in result_adata.uns:
            params = result_adata.uns['pyvia_params']
            n_terminal = len(params.get('terminal_labels', []))
            st.metric("Terminal states", n_terminal)
    with col3:
        if 'via_pseudotime' in result_adata.obs:
            pt_range = f"{result_adata.obs['via_pseudotime'].min():.1f} - {result_adata.obs['via_pseudotime'].max():.1f}"
            st.metric("Pseudotime range", pt_range)

    # Terminal states info
    if 'pyvia_params' in result_adata.uns:
        params = result_adata.uns['pyvia_params']
        st.write(f"**Data space:** {params.get('data_key', 'N/A')} ({params.get('n_dims', '?')} dims)")
        st.write(f"**Root cluster:** {params.get('root_cluster', 'N/A')}")
        st.write(f"**Terminal states:** {params.get('terminal_labels', [])}")

    # ---- Plot settings & regenerate ----
    st.subheader("Plot Settings")

    with st.expander("Figure Size Settings", expanded=True):
        fs_col1, fs_col2, fs_col3 = st.columns(3)
        with fs_col1:
            fig_width = st.number_input("Width (inches)", value=8, min_value=3, max_value=30, step=1,
                                         key="pyvia_fig_w")
        with fs_col2:
            fig_height = st.number_input("Height (inches)", value=6, min_value=3, max_value=30, step=1,
                                          key="pyvia_fig_h")
        with fs_col3:
            fig_dpi = st.number_input("DPI", value=150, min_value=72, max_value=600, step=50,
                                       key="pyvia_fig_dpi")

    # Default values from session_state for tab-specific settings
    # (actual widgets are rendered inside their respective tabs)
    cg_fontsize = st.session_state.get("pyvia_cg_fs", 8)
    cg_pie_scale = st.session_state.get("pyvia_cg_pie", 0.8)
    cg_linewidth = st.session_state.get("pyvia_cg_lw", 2.0)
    cg_alpha_edge = st.session_state.get("pyvia_cg_alpha", 0.4)
    cg_show_legend = st.session_state.get("pyvia_cg_legend", True)
    cg_ax_text = st.session_state.get("pyvia_cg_text", True)
    cg_edge_color = st.session_state.get("pyvia_cg_ec", "darkblue")

    # Helper: build replot command with optional plot_types filter
    def build_replot_cmd(plot_types_str=None):
        cmd = [
            pyvia_python,
            pyvia_script,
            result_path, result_path,
            "--root-cluster", "dummy",
            "--replot",
            "--plot-dir", plot_dir_result,
            "--fig-width", str(fig_width),
            "--fig-height", str(fig_height),
            "--fig-dpi", str(fig_dpi),
            "--cg-fontsize", str(st.session_state.get("pyvia_cg_fs", 8)),
            "--cg-pie-scale", str(st.session_state.get("pyvia_cg_pie", 0.8)),
            "--cg-linewidth", str(st.session_state.get("pyvia_cg_lw", 2.0)),
            "--cg-alpha-edge", str(st.session_state.get("pyvia_cg_alpha", 0.4)),
            "--cg-edge-color", st.session_state.get("pyvia_cg_ec", "darkblue"),
            "--sc-scatter-alpha", str(st.session_state.get("pyvia_sc_alpha", 0.7)),
            "--atlas-edge-color", st.session_state.get("pyvia_atlas_edge_color", "pseudotime"),
            "--atlas-bg-color", st.session_state.get("pyvia_atlas_bg_color", "pseudotime"),
            "--atlas-n-milestones", str(st.session_state.get("pyvia_atlas_nms", 150)),
            "--atlas-pruning", str(st.session_state.get("pyvia_atlas_prune", 0.5)),
        ]
        if plot_types_str:
            cmd.extend(["--plot-types", plot_types_str])
        if not st.session_state.get("pyvia_atlas_bg", True):
            cmd.append("--atlas-no-bg")
        if not st.session_state.get("pyvia_cg_legend", True):
            cmd.append("--cg-no-legend")
        if not st.session_state.get("pyvia_cg_text", True):
            cmd.append("--cg-no-text")
        if st.session_state.get("pyvia_color_dict_json"):
            cmd.extend(["--color-dict", st.session_state.pyvia_color_dict_json])
        return cmd

    def run_replot(plot_types_str=None):
        via_pickle = os.path.join(plot_dir_result, 'via_object.pkl')
        if not os.path.exists(via_pickle):
            st.error("VIA object not found. Re-run the full analysis.")
            return
        replot_cmd = build_replot_cmd(plot_types_str)
        label = f"Regenerating {plot_types_str or 'all plots'}..."
        with st.status(label, expanded=True) as replot_status:
            replot_log = st.empty()
            proc = subprocess.Popen(replot_cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            lines = []
            for line in iter(proc.stdout.readline, ''):
                lines.append(line.strip())
                replot_log.code('\n'.join(lines[-20:]))
            proc.wait()
            if proc.returncode == 0:
                replot_status.update(label="Done!", state="complete", expanded=False)
                st.rerun()
            else:
                replot_status.update(label="Replot failed", state="error", expanded=True)

    # Show plots in tabs
    # Single-image tabs
    single_plot_files = [
        ('pseudotime.png', 'Pseudotime', 'pseudotime'),
        ('terminal_states.png', 'Terminal States', 'terminal_states'),
        ('streamplot.png', 'Stream Plot', 'streamplot'),
        ('trajectory_curves.png', 'Trajectory Curves', 'trajectory_curves'),
        ('lineage_probability.png', 'Lineage Prob', 'lineage_probability'),
    ]
    # Cluster graph: two images in one tab
    cg_files = ['piechart_pseudotime.png', 'piechart_composition.png']
    has_cg = any(os.path.exists(os.path.join(plot_dir_result, f)) for f in cg_files)
    has_atlas = os.path.exists(os.path.join(plot_dir_result, 'atlas_view.png'))

    existing_singles = [(f, t, pt) for f, t, pt in single_plot_files
                         if os.path.exists(os.path.join(plot_dir_result, f))]

    # Build tab list
    tab_titles = [t for _, t, _ in existing_singles]
    if has_cg:
        tab_titles.append('Cluster Graph')
    if has_atlas:
        tab_titles.append('Atlas View')

    def _show_plot_with_buttons(plot_path, pf, plot_type):
        """Show image with download and regenerate buttons."""
        with open(plot_path, "rb") as img_f:
            png_bytes = img_f.read()
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])
        with btn_col1:
            st.download_button("PNG", data=png_bytes, file_name=pf,
                               mime="image/png", key=f"pyvia_dl_{pf}")
        with btn_col2:
            try:
                from PIL import Image as PILImage
                import io
                img = PILImage.open(plot_path)
                pdf_buf = io.BytesIO()
                img.convert('RGB').save(pdf_buf, format='PDF', resolution=150)
                st.download_button("PDF", data=pdf_buf.getvalue(),
                                   file_name=pf.replace('.png', '.pdf'),
                                   mime="application/pdf", key=f"pyvia_pdf_{pf}")
            except Exception:
                pass
        with btn_col3:
            if st.button("Regenerate", key=f"pyvia_regen_{pf}"):
                run_replot(plot_type)
        st.image(plot_path)

    if tab_titles:
        tabs = st.tabs(tab_titles)
        tab_idx = 0

        # Single-image tabs
        for pf, title, plot_type in existing_singles:
            with tabs[tab_idx]:
                _show_plot_with_buttons(os.path.join(plot_dir_result, pf), pf, plot_type)
            tab_idx += 1

        # Cluster Graph tab
        if has_cg:
            with tabs[tab_idx]:
                with st.expander("Cluster Graph Settings", expanded=True):
                    cg_col1, cg_col2, cg_col3 = st.columns(3)
                    with cg_col1:
                        cg_fontsize = st.number_input("Font size", value=8, min_value=2, max_value=24,
                                                       key="pyvia_cg_fs")
                        cg_pie_scale = st.slider("Pie size", 0.1, 3.0, 0.8, 0.1, key="pyvia_cg_pie")
                    with cg_col2:
                        cg_linewidth = st.slider("Edge width", 0.5, 10.0, 2.0, 0.5, key="pyvia_cg_lw")
                        cg_alpha_edge = st.slider("Edge alpha", 0.05, 1.0, 0.4, 0.05, key="pyvia_cg_alpha")
                    with cg_col3:
                        cg_edge_color = st.selectbox("Edge color",
                                                      ["darkblue", "gray", "black", "navy", "slategray"],
                                                      index=0, key="pyvia_cg_ec")
                        cg_show_legend = st.checkbox("Show legend", value=True, key="pyvia_cg_legend")
                        cg_ax_text = st.checkbox("Show node labels", value=True, key="pyvia_cg_text")

                if st.button("Regenerate", key="pyvia_regen_cg"):
                    run_replot('cluster_graph')

                for cg_f in cg_files:
                    cg_path = os.path.join(plot_dir_result, cg_f)
                    if os.path.exists(cg_path):
                        st.image(cg_path)
                        with open(cg_path, "rb") as img_f:
                            png_bytes = img_f.read()
                        dl1, dl2 = st.columns(2)
                        with dl1:
                            st.download_button("PNG", data=png_bytes, file_name=cg_f,
                                               mime="image/png", key=f"pyvia_dl_{cg_f}")
                        with dl2:
                            try:
                                from PIL import Image as PILImage
                                import io
                                img = PILImage.open(cg_path)
                                pdf_buf = io.BytesIO()
                                img.convert('RGB').save(pdf_buf, format='PDF', resolution=150)
                                st.download_button("PDF", data=pdf_buf.getvalue(),
                                                   file_name=cg_f.replace('.png', '.pdf'),
                                                   mime="application/pdf", key=f"pyvia_pdf_{cg_f}")
                            except Exception:
                                pass
            tab_idx += 1

        # Atlas View tab
        if has_atlas:
            with tabs[tab_idx]:
                with st.expander("Atlas View Settings", expanded=True):
                    av_col1, av_col2 = st.columns(2)
                    with av_col1:
                        atlas_edge_color = st.selectbox("Edge coloring",
                                                         ["pseudotime", "cluster"],
                                                         index=0, key="pyvia_atlas_edge_color",
                                                         help="Coloring mode for edges (lines)")
                    with av_col2:
                        atlas_bg_color = st.selectbox("Background coloring",
                                                       ["pseudotime", "cluster"],
                                                       index=0, key="pyvia_atlas_bg_color",
                                                       help="Coloring mode for the background scatter")
                    av_col3, av_col4, av_col5, av_col6 = st.columns(4)
                    with av_col3:
                        atlas_n_milestones = st.number_input("n_milestones",
                                                               value=150, min_value=50, max_value=2000, step=50,
                                                               key="pyvia_atlas_nms",
                                                               help="Number of milestones. More milestones give finer edges")
                    with av_col4:
                        atlas_pruning = st.slider("Edge pruning",
                                                   0.0, 1.0, 0.5, 0.05, key="pyvia_atlas_prune",
                                                   help="Lower values retain more edges")
                    with av_col5:
                        atlas_show_bg = st.checkbox("Show background", value=True,
                                                     key="pyvia_atlas_bg",
                                                     help="Show the background UMAP cell scatter")
                    with av_col6:
                        sc_scatter_alpha = st.slider("BG alpha",
                                                      0.1, 1.0, 0.7, 0.05, key="pyvia_sc_alpha",
                                                      help="Higher values make the background scatter more visible",
                                                      disabled=not atlas_show_bg)

                _show_plot_with_buttons(os.path.join(plot_dir_result, 'atlas_view.png'),
                                        'atlas_view.png', 'atlas_view')

    # ---- Lineage Classification Results ----
    lineage_prob_cols = sorted([c for c in result_adata.obs.columns if c.startswith('via_lineage_prob_') and not c.startswith('via_lineage_prob_norm_')])
    lineage_prob_norm_cols = sorted([c for c in result_adata.obs.columns if c.startswith('via_lineage_prob_norm_')])
    has_lineage = 'via_lineage' in result_adata.obs.columns

    if lineage_prob_cols or has_lineage:
        st.subheader("Lineage Classification")

        with st.expander("About lineage classification", expanded=False):
            st.markdown("""
#### Meaning of each metric

| Column | Description |
|--------|------|
| `via_pseudotime_norm` | Pseudotime normalized to 0-1. Used for comparisons across datasets and for stage classification |
| `via_lineage_prob_<TS name>` | Probability of reaching each terminal state (TS) (raw). Also called absorption probability. The probability that each cell reaches that TS via random walk |
| `via_lineage_prob_norm_<TS name>` | Row-normalized reaching probability. For each cell the probabilities across all TSs sum to 1.0. **Use this for classification** |
| `via_lineage` | **Argmax classification**: Assigned to the TS with the highest normalized probability. Every cell is assigned to some lineage |
| `via_lineage_confidence` | **Assignment confidence**: Maximum normalized probability (0-1). Higher values mean clearer lineage membership. Low-confidence cells are undecided cells near branch points |
| `via_lineage_threshold` | **Thresholded classification**: "Uncommitted" if the max probability is below 0.5. Distinguishes cells near branch points where probabilities toward multiple lineages are comparable |
| `via_lineage_stage` | **Differentiation stage classification**: lineage × pseudotime. Committed cells are split into 3 stages (early/mid/late) by pseudotime. Uncommitted is a separate category |

#### Interpretation tips

- **High-confidence cells** (>0.8): Commitment to that lineage is clear
- **Medium confidence** (0.5-0.8): Heading toward the lineage but other possibilities remain
- **Low-confidence cells** (<0.5 = Uncommitted): Near branch points. Probabilities toward multiple TSs are comparable and the differentiation direction is still undecided
- **Stage**: Position along pseudotime within the same lineage. early = early differentiation, late = near the terminal state
""")

        # TS probability table (per-cell × per-TS)
        if lineage_prob_norm_cols:
            st.markdown("##### Probability toward each Terminal State")

            # Per-TS summary: mean probability and cell count per TS
            prob_df = result_adata.obs[lineage_prob_norm_cols].copy()
            ts_names = [c.replace('via_lineage_prob_norm_', '') for c in prob_df.columns]
            prob_df.columns = ts_names

            ts_summary = pd.DataFrame({
                'Terminal State': ts_names,
                'Mean prob': prob_df.mean().round(4).values,
                'Median prob': prob_df.median().round(4).values,
                'Max prob': prob_df.max().round(4).values,
                'Cells (argmax)': [(prob_df.idxmax(axis=1) == ts).sum() for ts in ts_names],
                'Cells (>0.5)': [(prob_df[ts] > 0.5).sum() for ts in ts_names],
            })
            ts_summary['% (argmax)'] = (ts_summary['Cells (argmax)'] / len(prob_df) * 100).round(1)
            st.dataframe(ts_summary.set_index('Terminal State'), use_container_width=True)

            # Individual TS probability distributions
            with st.expander("Probability distribution per TS (histograms)"):
                n_ts = len(ts_names)
                hist_cols = st.columns(min(n_ts, 4))
                for i, ts in enumerate(ts_names):
                    with hist_cols[i % len(hist_cols)]:
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(figsize=(3, 2))
                        ax.hist(prob_df[ts], bins=50, color='steelblue', edgecolor='none', alpha=0.8)
                        ax.axvline(0.5, color='red', linestyle='--', linewidth=0.8, label='threshold')
                        ax.set_title(ts, fontsize=9)
                        ax.set_xlabel('Probability', fontsize=8)
                        ax.set_ylabel('Cells', fontsize=8)
                        ax.tick_params(labelsize=7)
                        st.pyplot(fig)
                        plt.close(fig)

            # Full per-cell TS probability table
            with st.expander("Per-cell TS probability table (all cells)"):
                full_prob = prob_df.copy()
                full_prob.insert(0, 'Assigned TS', prob_df.idxmax(axis=1))
                full_prob.insert(1, 'Max prob', prob_df.max(axis=1).round(4))
                st.dataframe(full_prob.round(4), use_container_width=True, height=400)

                # CSV download
                csv_buf = full_prob.to_csv()
                st.download_button("Download CSV", data=csv_buf,
                                   file_name="via_ts_probabilities.csv",
                                   mime="text/csv", key="pyvia_dl_ts_prob")

        if has_lineage:
            lin_col1, lin_col2 = st.columns(2)

            with lin_col1:
                st.markdown("##### Lineage classification summary (threshold = 0.5)")
                thresh_counts = result_adata.obs['via_lineage_threshold'].value_counts()
                thresh_pct = (thresh_counts / len(result_adata) * 100).round(1)
                thresh_summary = pd.DataFrame({
                    'Cells': thresh_counts,
                    '%': thresh_pct
                })
                st.dataframe(thresh_summary, use_container_width=True)

            with lin_col2:
                st.markdown("##### Confidence distribution")
                if 'via_lineage_confidence' in result_adata.obs:
                    conf = result_adata.obs['via_lineage_confidence']
                    bins = {'High (>0.8)': (conf > 0.8).sum(),
                            'Medium (0.5-0.8)': ((conf >= 0.5) & (conf <= 0.8)).sum(),
                            'Low (<0.5 = Uncommitted)': (conf < 0.5).sum()}
                    conf_df = pd.DataFrame({
                        'Cells': bins.values(),
                        '%': [round(v/len(conf)*100, 1) for v in bins.values()]
                    }, index=bins.keys())
                    st.dataframe(conf_df, use_container_width=True)

            if 'via_lineage_stage' in result_adata.obs:
                st.markdown("##### Differentiation stage classification")
                stage_counts = result_adata.obs['via_lineage_stage'].value_counts()
                stage_pct = (stage_counts / len(result_adata) * 100).round(1)
                stage_df = pd.DataFrame({
                    'Cells': stage_counts,
                    '%': stage_pct
                })
                st.dataframe(stage_df, use_container_width=True)

            # Full table (first 500 cells for preview)
            with st.expander("Per-cell lineage classification table (preview)"):
                show_cols = ['via_lineage', 'via_lineage_confidence', 'via_lineage_threshold', 'via_lineage_stage']
                show_cols = [c for c in show_cols if c in result_adata.obs.columns]
                if lineage_prob_norm_cols:
                    show_cols += lineage_prob_norm_cols
                preview_df = result_adata.obs[show_cols].head(500).copy()
                # Rename prob columns for readability
                rename_map = {c: c.replace('via_lineage_prob_norm_', 'P(') + ')' for c in lineage_prob_norm_cols if c in preview_df.columns}
                preview_df = preview_df.rename(columns=rename_map)
                st.dataframe(preview_df.round(4), use_container_width=True, height=400)

    # Added columns
    via_cols = [c for c in result_adata.obs.columns if c.startswith('via_')]
    if via_cols:
        with st.expander("Added obs columns"):
            st.write(via_cols)

    del result_adata

    # Download h5ad result
    st.subheader("Download results")
    with open(result_path, "rb") as f:
        result_bytes = f.read()

    uploaded_name = st.session_state.get("pyvia_uploaded_filename", "result")
    h5ad_basename = os.path.splitext(uploaded_name)[0]
    output_filename = f"{h5ad_basename}.PyVIA.h5ad"

    st.download_button(
        label="Download PyVIA result (h5ad)",
        data=result_bytes,
        file_name=output_filename,
        mime="application/octet-stream",
        type="primary"
    )

    st.info("""
    ### Using the results

    The downloaded h5ad file contains:
    - `via_pseudotime`: Pseudotime estimated by PyVIA (raw values)
    - `via_pseudotime_norm`: Pseudotime normalized to 0-1
    - `via_terminal_states`: Estimated terminal states (category)
    - `via_clusters`: VIA internal clusters (category)
    - `via_lineage_prob_<TS name>`: Probability of reaching each terminal state (raw)
    - `via_lineage_prob_norm_<TS name>`: Normalized reaching probability (sums to 1 per cell)
    - `via_lineage`: Assignment to the highest-probability TS (argmax)
    - `via_lineage_confidence`: Assignment confidence (max probability value)
    - `via_lineage_threshold`: Thresholded classification (probability < 0.5 → Uncommitted) (category)
    - `via_lineage_stage`: lineage × pseudotime stage (early/mid/late) (category)

    Use the **Pseudotime Gene Expression app** to visualize gene expression trends with `via_pseudotime` on the x-axis.
    Reload the file into SCALA and color by `via_lineage` etc. to inspect cell distributions along each differentiation path.
    """)
