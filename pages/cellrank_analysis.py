"""
CellRank Analysis
Analyze cell fate and lineage using CellRank
"""

import streamlit as st
import scanpy as sc
import anndata as ad
import scvelo as scv
import cellrank as cr
import numpy as np
import pandas as pd
import os
import io
import tempfile
import time
from helper_func import (clear_old_directories, clear_old_files,
                         server_file_tree_browser, ServerUploadedFile,
                         server_save_file, SCALA_PF_ROOT)

def clean_adata_metadata(adata):
    """
    Clean malformed metadata in adata.obs and adata.var before saving.
    Fixes 2D arrays by flattening or removing problematic columns.
    """
    # Clean obs columns
    cols_to_drop = []
    for col in adata.obs.columns:
        try:
            col_data = adata.obs[col]
            if hasattr(col_data, 'shape') and len(col_data.shape) > 1:
                if col_data.shape[1] == 1:
                    # Flatten 2D array
                    try:
                        adata.obs[col] = col_data.values.ravel()
                    except:
                        try:
                            adata.obs[col] = np.asarray(col_data).ravel()
                        except:
                            # Last resort: list comprehension
                            adata.obs[col] = [x[0] if isinstance(x, (list, np.ndarray)) and len(x) > 0 else x for x in col_data]
                else:
                    # Cannot fix, mark for removal
                    cols_to_drop.append(col)
        except Exception:
            # If any error occurs, mark for removal
            cols_to_drop.append(col)

    if cols_to_drop:
        adata.obs = adata.obs.drop(columns=cols_to_drop)

    # Clean var columns
    cols_to_drop = []
    for col in adata.var.columns:
        try:
            col_data = adata.var[col]
            if hasattr(col_data, 'shape') and len(col_data.shape) > 1:
                if col_data.shape[1] == 1:
                    # Flatten 2D array
                    try:
                        adata.var[col] = col_data.values.ravel()
                    except:
                        try:
                            adata.var[col] = np.asarray(col_data).ravel()
                        except:
                            adata.var[col] = [x[0] if isinstance(x, (list, np.ndarray)) and len(x) > 0 else x for x in col_data]
                else:
                    cols_to_drop.append(col)
        except Exception:
            cols_to_drop.append(col)

    if cols_to_drop:
        adata.var = adata.var.drop(columns=cols_to_drop)

    return adata

st.set_page_config(page_title="CellRank Analysis", page_icon="🎯", layout="wide")

st.title("🎯 CellRank 2 Analysis")
st.markdown("""
Analyze cell fate and lineage using CellRank 2.

### Workflow
1. **Load file**: h5ad file (scVelo result, SCALA export, Scanpy result, etc.)
2. **Kernel setup**: Select and combine kernels according to your data
3. **State estimation**: Estimate terminal states / initial states
4. **Fate probabilities**: Compute fate probabilities
5. **Save results**: Download the analysis result as an h5ad file

### Available kernels
| Kernel | Required data | Purpose |
|--------|-----------|------|
| VelocityKernel | RNA velocity (scVelo result) | Transition probabilities based on velocity direction |
| CytoTRACEKernel | Gene expression (Ms layer recommended) | Direction inferred from differentiation potential (no velocity needed) |
| PseudotimeKernel | Pseudotime (obs column) | Direction based on external pseudotime (Monocle3/Slingshot, etc.) |
| ConnectivityKernel | kNN graph | Neighborhood structure only (no direction; used as a complement) |
""")

with st.expander("Use Case 1: Using scVelo results (standard workflow)"):
    st.markdown("""
#### Prerequisites
An h5ad file with the following already computed by scVelo:
- `scv.pp.moments(adata)` → `Ms` (smoothed spliced), `Mu` (smoothed unspliced) layers
- `scv.tl.velocity(adata)` → `velocity` layer
- `scv.tl.velocity_graph(adata)` → velocity graph

#### Steps
1. Upload the scVelo result h5ad file
2. Kernel: select **VelocityKernel**
   - For more robust results, use **Combined** with `VelocityKernel` + `ConnectivityKernel` (e.g. 0.8 / 0.2)
3. Cluster key: select the clustering column used in scVelo
4. Specify the number of terminal states (auto or manual)
5. Run → download results

#### Combining with CytoTRACEKernel
scVelo results include the Ms layer, so CytoTRACEKernel can also be used with high accuracy:
- Combined: `CytoTRACEKernel` + `VelocityKernel` (integrates velocity and differentiation potential)
""")

with st.expander("Use Case 2: Using a SCALA export (no velocity needed)"):
    st.markdown("""
#### Prerequisites
Export an h5ad from SCALA:
- Export with "For cellxgene viewer only?" turned **OFF**
- The kNN graph (obsp), Slingshot/Monocle3 pseudotime, etc. are preserved
- Slingshot Lineage columns containing NA are preserved automatically

#### Using CytoTRACEKernel
Differentiation direction can be inferred without velocity:
1. Upload the SCALA-exported h5ad
2. Kernel: select **CytoTRACEKernel**
3. Since there is no Ms layer, check "Use X instead"
4. Neighbor graph: select the graph of the reduction you want to use (e.g. `rna.scvi_snn`)
5. Works standalone, but **Combined** with `CytoTRACEKernel` + `ConnectivityKernel` (e.g. 0.9 / 0.1) is also effective

#### Using PseudotimeKernel (Slingshot / Monocle3)
Use the pseudotime computed in SCALA as directional information:
1. Upload the SCALA-exported h5ad (Lineage columns with NA must be preserved)
2. Kernel: select **PseudotimeKernel**
3. Pseudotime column: select `Lineage1`, `Lineage2`, `monocle3_pseudotime`, etc.
   - Slingshot: each Lineage is an independent trajectory; select the lineage of interest
   - Monocle3: `monocle3_pseudotime` (values for all cells)
4. Threshold scheme: `hard` (only along the pseudotime direction) or `soft` (backward transitions allowed with low probability)
5. **Combined** with `PseudotimeKernel` + `ConnectivityKernel` (e.g. 0.8 / 0.2) is also recommended
""")

with st.expander("Use Case 3: Combining kernels (Combined mode)"):
    st.markdown("""
#### Basic idea
- Integrate information that a single kernel cannot capture, via a weighted sum of two kernels
- `weight × Kernel1 + (1 - weight) × Kernel2`

#### Recommended combinations
| Combination | Example weights | Purpose |
|-----------|--------|------|
| VelocityKernel + ConnectivityKernel | 0.8 / 0.2 | Standard. Velocity + neighborhood structure for improved robustness |
| CytoTRACEKernel + ConnectivityKernel | 0.9 / 0.1 | No velocity needed. Differentiation potential + neighborhood structure |
| PseudotimeKernel + ConnectivityKernel | 0.8 / 0.2 | External pseudotime + neighborhood structure |
| VelocityKernel + CytoTRACEKernel | 0.7 / 0.3 | Integration of velocity and differentiation potential |

#### Role of ConnectivityKernel
- Cannot infer direction by itself (neighborhood relations only)
- When combined with another kernel, it smooths the transition matrix and improves robustness to noise
""")

with st.expander("References & Links"):
    st.markdown("""
#### CellRank
- [CellRank 2 Documentation](https://cellrank.readthedocs.io/)
- [CellRank 2 Tutorials](https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/index.html)
- Lange et al. (2022) "CellRank for directed single-cell fate mapping" *Nature Methods* 19, 159-170
- Weiler et al. (2024) "CellRank 2: unified fate mapping in multiview single-cell data" *Nature Methods* 21, 1196-1205

#### Kernel principles
- **VelocityKernel**: Estimates transition probabilities from RNA velocity. Bergen et al. (2020) *Nature Biotechnology*
- **CytoTRACEKernel**: Estimates differentiation potential from transcriptional diversity (number of expressed genes). Gulati et al. (2020) "Single-cell transcriptional diversity is a hallmark of developmental potential" *Science* 367, 405-411
- **PseudotimeKernel**: Converts direction along an external pseudotime into transition probabilities. Leverages results from Monocle3, Slingshot, etc.
- **ConnectivityKernel**: Uses only the connectivity of the kNN graph. No directional information

#### Pseudotime tools
- **Slingshot**: Street et al. (2018) *BMC Genomics*. Infers multiple lineages; each Lineage column contains NA (cells not on that lineage)
- **Monocle3**: Cao et al. (2019) *Nature*. Assigns a single pseudotime to all cells
""")


# Initialize session state
if "cellrank_temp_dir" not in st.session_state:
    cellrank_temp_dir = os.path.join("temp", f"cellrank_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(cellrank_temp_dir, exist_ok=True)
    st.session_state.cellrank_temp_dir = cellrank_temp_dir
else:
    cellrank_temp_dir = st.session_state.cellrank_temp_dir

if "cellrank_complete" not in st.session_state:
    st.session_state.cellrank_complete = False

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file",
    type=['h5ad'],
    key="cellrank_h5ad_upload",
    help="h5ad file containing scVelo results, Scanpy analysis results, or pseudotime information"
)

if uploaded_h5ad is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="cra_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_h5ad = ServerUploadedFile(_server_h5ad)

if uploaded_h5ad is not None:
    st.success("✓ File uploaded")

    # Load metadata to get available columns
    if ("cellrank_obs_columns" not in st.session_state or
        st.session_state.get("cellrank_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Reading metadata..."):
            # Save uploaded file temporarily
            temp_h5ad_path = os.path.join(cellrank_temp_dir, "preview.h5ad")
            with open(temp_h5ad_path, "wb") as f:
                f.write(uploaded_h5ad.read())

            # Read only metadata (fast)
            adata_preview = sc.read_h5ad(temp_h5ad_path)
            st.session_state.cellrank_obs_columns = list(adata_preview.obs.columns)
            st.session_state.cellrank_has_velocity = 'velocity' in adata_preview.layers
            st.session_state.cellrank_has_velocity_graph = 'velocity_graph' in adata_preview.uns
            st.session_state.cellrank_layers = list(adata_preview.layers.keys())
            st.session_state.cellrank_uploaded_file = uploaded_h5ad.name

            # Detect numeric obs columns (potential pseudotime)
            numeric_cols = []
            for col in adata_preview.obs.columns:
                if pd.api.types.is_numeric_dtype(adata_preview.obs[col]):
                    numeric_cols.append(col)
            st.session_state.cellrank_numeric_obs_columns = numeric_cols

            # Detect obsp keys (neighbor graphs)
            st.session_state.cellrank_obsp_keys = list(adata_preview.obsp.keys())

            # Detect layer keys (for CytoTRACEKernel)
            st.session_state.cellrank_layer_keys = list(adata_preview.layers.keys())

            st.info(f"✓ Detected {len(st.session_state.cellrank_obs_columns)} metadata columns")

    obs_columns = st.session_state.cellrank_obs_columns

    # Find default cluster key from common options
    default_cluster_options = ['clusters', 'leiden', 'louvain', 'seurat_clusters']
    default_cluster_key = None
    default_index = 0

    for opt in default_cluster_options:
        if opt in obs_columns:
            default_cluster_key = opt
            default_index = obs_columns.index(opt)
            break

    if default_cluster_key is None and len(obs_columns) > 0:
        default_cluster_key = obs_columns[0]
        default_index = 0

    # ========================================
    # Step 2: Configure analysis parameters
    # ========================================
    st.header("Step 2: Configure analysis parameters")

    # Show data availability info
    has_velocity = st.session_state.get("cellrank_has_velocity", False)
    has_velocity_graph = st.session_state.get("cellrank_has_velocity_graph", False)
    numeric_cols = st.session_state.get("cellrank_numeric_obs_columns", [])
    obsp_keys = st.session_state.get("cellrank_obsp_keys", [])

    with st.expander("📊 Data availability", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            if has_velocity:
                st.success("✓ Velocity layer detected — VelocityKernel available")
            else:
                st.warning("✗ Velocity layer not found — VelocityKernel not available")
            if numeric_cols:
                st.info(f"Numeric obs columns (pseudotime candidates): {len(numeric_cols)}")
        with col_b:
            st.info("CytoTRACEKernel — always available (no velocity needed)")
            if numeric_cols:
                st.info("PseudotimeKernel — available (numeric obs columns present)")
        if obsp_keys:
            st.success(f"✓ Neighbor graphs (obsp): {', '.join(obsp_keys)}")
        else:
            st.warning("✗ Neighbor graphs not found — 'Compute neighbors graph' is required")

    with st.expander("📚 Parameter Guide", expanded=False):
        st.markdown("""
        ### Kernel types

        #### VelocityKernel
        - Transition probabilities based on RNA velocity
        - **Required data**: scVelo results (velocity layer + velocity_graph)
        - The most common method. Estimates the future direction of cells from RNA velocity computed by scVelo
        - Ref: La Manno et al. (2018) Nature; Bergen et al. (2020) Nature Biotechnology

        #### CytoTRACEKernel
        - Estimates differentiation potential from transcriptional diversity
        - **Required data**: gene expression only (no velocity needed)
        - Exploits the tendency of undifferentiated cells to express more genes
        - Particularly useful for data where RNA velocity is difficult to compute (e.g. snRNA-seq)
        - Ref: Gulati et al. (2020) Science

        #### PseudotimeKernel
        - Direction estimation based on an externally computed pseudotime
        - **Required data**: pseudotime values in an obs column (Monocle3, Slingshot, DPT, etc.)
        - Integrates existing trajectory analysis results into CellRank
        - threshold_scheme: filtering that only allows transitions along the pseudotime direction

        #### ConnectivityKernel
        - Based only on kNN graph connectivity (no directional information)
        - **Required data**: kNN graph (usually already computed)
        - Cannot infer direction alone; used as a complement to other kernels
        - Reduces noise by taking neighborhood relations into account

        ### Combined mode
        - Any two kernels can be combined with weights
        - Example: `0.8 × VelocityKernel + 0.2 × ConnectivityKernel` (improved robustness)
        - Example: `0.7 × CytoTRACEKernel + 0.3 × ConnectivityKernel`
        - Example: `0.6 × VelocityKernel + 0.4 × PseudotimeKernel` (integration of multiple sources)

        ### Terminal States
        - **Number of terminal states**:
          - **None (default)**: automatically estimated from the data (recommended)
          - **Manual**: set manually in the range 1-20
          - Terminal states are the final fates of cell differentiation (e.g. mature cell types)

        - **Cluster key**:
          - Name of the obs column containing cluster labels (e.g. 'leiden', 'louvain', 'clusters')
          - Existing clustering results are used as a reference when estimating terminal states

        ### Fate Probability
        - Computes the probability that each cell reaches each terminal state
        - Quantifies the cell fate decision process

        Lange et al. (2022) Nature Methods; Weiler et al. (2024) Nature Methods
        """)

    # Build kernel options based on data availability
    kernel_options = []
    if has_velocity and has_velocity_graph:
        kernel_options.append("VelocityKernel")
    kernel_options.append("CytoTRACEKernel")
    if numeric_cols:
        kernel_options.append("PseudotimeKernel")
    kernel_options.append("ConnectivityKernel")
    kernel_options.append("Combined (2 kernels)")

    # --- Kernel type selection (outside form for dynamic UI) ---
    kernel_type = st.selectbox(
        "Kernel type",
        kernel_options,
        index=0,
        help="How transition probabilities are computed. Choose the kernel appropriate for your data"
    )

    # --- All other parameters in form ---
    with st.form("cellrank_params_form"):

        # Kernel-specific settings
        pseudotime_col = None
        pseudotime_threshold = "hard"
        combined_kernel1 = None
        combined_kernel2 = None
        combined_k1_weight = 0.8
        combined_pt_col = None
        combined_pt_threshold = "hard"

        # CytoTRACE layer setting
        cytotrace_layer = None
        cytotrace_use_x = False
        if kernel_type == "CytoTRACEKernel" or kernel_type == "Combined (2 kernels)":
            layer_keys = st.session_state.get("cellrank_layer_keys", [])
            if "Ms" in layer_keys:
                cytotrace_layer = "Ms"
            else:
                st.warning("CytoTRACEKernel normally uses the 'Ms' layer (computed by scVelo: scv.pp.moments()), but this data has no Ms layer.")
                cytotrace_use_x = st.checkbox(
                    "Use X (normalized expression data) instead",
                    value=False,
                    help="If Ms is missing, X can substitute for it, but accuracy may decrease because it is not kNN-smoothed."
                )
                if cytotrace_use_x:
                    cytotrace_layer = "X"

        if kernel_type == "PseudotimeKernel":
            st.subheader("PseudotimeKernel settings")
            pseudotime_col = st.selectbox(
                "Pseudotime column",
                options=numeric_cols,
                help="Select the obs column containing pseudotime values (Monocle3, Slingshot, DPT, etc.)"
            )
            pseudotime_threshold = st.selectbox(
                "Threshold scheme",
                ["hard", "soft"],
                index=0,
                help="hard: only transitions along the pseudotime direction. soft: backward transitions allowed with low probability"
            )

        if kernel_type == "Combined (2 kernels)":
            st.subheader("Combined kernel settings")
            single_kernels = [k for k in kernel_options if k != "Combined (2 kernels)"]
            col1, col2 = st.columns(2)
            with col1:
                combined_kernel1 = st.selectbox(
                    "Kernel 1 (primary)",
                    single_kernels,
                    index=0,
                    help="Primary kernel"
                )
            with col2:
                combined_kernel2 = st.selectbox(
                    "Kernel 2 (secondary)",
                    single_kernels,
                    index=min(len(single_kernels)-1, single_kernels.index("ConnectivityKernel") if "ConnectivityKernel" in single_kernels else 0),
                    help="Auxiliary kernel"
                )

            col1, col2 = st.columns(2)
            with col1:
                combined_k1_weight = st.slider(
                    "Kernel 1 weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.8,
                    step=0.1,
                )
            with col2:
                st.metric("Kernel 2 weight", f"{1.0 - combined_k1_weight:.1f}")

            # If either combined kernel is PseudotimeKernel, ask for column
            if "PseudotimeKernel" in single_kernels:
                combined_pt_col = st.selectbox(
                    "Pseudotime column (for PseudotimeKernel, if selected above)",
                    options=numeric_cols,
                    key="combined_pt_col",
                    help="Select the obs column containing pseudotime values (only used if PseudotimeKernel is selected)"
                )
                combined_pt_threshold = st.selectbox(
                    "Threshold scheme (for PseudotimeKernel)",
                    ["hard", "soft"],
                    index=0,
                    key="combined_pt_threshold"
                )

        # Neighbor graph settings
        st.subheader("Neighbor graph")

        # Filter obsp keys to show only SNN/connectivity graphs
        conn_candidates = [k for k in obsp_keys if 'snn' in k.lower() or 'connect' in k.lower()]
        if not conn_candidates:
            conn_candidates = obsp_keys if obsp_keys else ["connectivities"]

        conn_key = st.selectbox(
            "Connectivities key (obsp)",
            conn_candidates,
            index=conn_candidates.index("connectivities") if "connectivities" in conn_candidates else 0,
            help="Neighbor graph used by CellRank. h5ads exported from SCALA include one graph per reduction (e.g. rna.scvi_snn, pca_snn)."
        )

        compute_neighbors = st.checkbox(
            "Compute neighbors graph (if not present in h5ad)",
            value=False,
            help="Automatically compute the kNN graph when it is missing."
        )

        st.subheader("Terminal states estimation")

        col1, col2 = st.columns(2)
        with col1:
            cluster_key = st.selectbox(
                "Cluster key",
                options=obs_columns,
                index=default_index,
                help="Used to estimate terminal states with reference to existing clustering results. Choose from obs columns"
            )

        with col2:
            n_states = st.number_input(
                "Number of terminal states (None = auto)",
                min_value=1,
                max_value=20,
                value=None,
                help="Number of terminal states. Leave empty (None, default) for automatic estimation (recommended), or set manually in the range 1-20."
            )

            if n_states is None or n_states == 0:
                st.info("✨ **Auto-estimation mode** (Default / Recommended)")

        st.subheader("Optional analyses")

        compute_initial_states = st.checkbox(
            "Compute initial states",
            value=False,
            help="Also estimate initial states (takes longer)"
        )

        st.markdown("---")

        submit_analysis = st.form_submit_button("🎯 Run Analysis", type="primary")

    # ========================================
    # Step 3: Run analysis
    # ========================================
    if submit_analysis:
        st.header("Step 3: Running analysis")

        with st.spinner("Loading and processing..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # Load h5ad (use the preview file already saved)
                status_text.text("Loading h5ad file...")
                progress_bar.progress(10)

                # Use the preview.h5ad file that was already saved
                preview_h5ad_path = os.path.join(cellrank_temp_dir, "preview.h5ad")
                adata = sc.read_h5ad(preview_h5ad_path)
                st.info(f"✓ Loaded h5ad: {adata.n_obs} cells, {adata.n_vars} genes")

                # Check required data based on kernel type
                status_text.text("Checking required data...")
                progress_bar.progress(15)

                # Determine which kernels need velocity
                kernels_needing_velocity = []
                if kernel_type == "VelocityKernel":
                    kernels_needing_velocity = ["VelocityKernel"]
                elif kernel_type == "Combined (2 kernels)":
                    if combined_kernel1 == "VelocityKernel":
                        kernels_needing_velocity.append("VelocityKernel")
                    if combined_kernel2 == "VelocityKernel":
                        kernels_needing_velocity.append("VelocityKernel")

                if kernels_needing_velocity:
                    missing_data = []
                    if 'velocity' not in adata.layers:
                        missing_data.append("velocity layer")
                    if 'velocity_graph' not in adata.uns:
                        missing_data.append("velocity_graph")
                    if missing_data:
                        st.error(f"""
                        ❌ **Missing required data for VelocityKernel: {', '.join(missing_data)}**

                        VelocityKernel requires scVelo analysis results.
                        Please use a kernel that does not require velocity (CytoTRACEKernel, PseudotimeKernel).
                        """)
                        st.stop()

                # Check pseudotime column if needed
                pt_col_to_use = pseudotime_col if kernel_type == "PseudotimeKernel" else combined_pt_col
                if kernel_type == "PseudotimeKernel" or (
                    kernel_type == "Combined (2 kernels)" and
                    (combined_kernel1 == "PseudotimeKernel" or combined_kernel2 == "PseudotimeKernel")):
                    if pt_col_to_use not in adata.obs.columns:
                        st.error(f"❌ Pseudotime column '{pt_col_to_use}' not found in obs")
                        st.stop()
                    if adata.obs[pt_col_to_use].isna().any():
                        st.warning(f"⚠️ '{pt_col_to_use}' contains NaN values. These cells will be handled by CellRank.")

                # Check cluster key
                if cluster_key not in adata.obs.columns:
                    st.warning(f"""
                    ⚠️ Cluster key '{cluster_key}' not found in obs.

                    Available columns: {', '.join(adata.obs.columns[:10])}...

                    Using 'louvain' or 'leiden' if available, otherwise skipping cluster-based analysis.
                    """)
                    for alt_key in ['leiden', 'louvain', 'seurat_clusters']:
                        if alt_key in adata.obs.columns:
                            cluster_key = alt_key
                            st.info(f"Using '{cluster_key}' instead")
                            break
                    else:
                        cluster_key = None

                st.success("✓ All required data present")

                # Check if selected connectivity graph exists; compute if requested
                if conn_key not in adata.obsp:
                    if compute_neighbors:
                        status_text.text("Computing neighbors graph...")
                        sc.pp.neighbors(adata)
                        conn_key = "connectivities"  # sc.pp.neighbors creates 'connectivities'
                        st.info("✓ Computed neighbors graph")
                    else:
                        st.error(f"""
                        ❌ **Neighbor graph '{conn_key}' not found**

                        All CellRank kernels require a kNN graph.
                        Please do one of the following:
                        - Check "Compute neighbors graph" above and rerun
                        - Re-export the h5ad from SCALA using full export
                        - Available obsp keys: {list(adata.obsp.keys())}
                        """)
                        st.stop()

                # Set selected graph as 'connectivities' for CellRank
                if conn_key != "connectivities":
                    adata.obsp["connectivities"] = adata.obsp[conn_key].copy()
                    st.info(f"✓ Using '{conn_key}' as connectivities")

                # Ensure distances exists (some kernels expect it)
                if "distances" not in adata.obsp:
                    # Look for a matching _nn graph
                    dist_key = conn_key.replace("_snn", "_nn").replace("connectivities", "distances")
                    if dist_key in adata.obsp:
                        adata.obsp["distances"] = adata.obsp[dist_key].copy()
                    else:
                        # Create a binary distance matrix from connectivities
                        import scipy.sparse as sp_sparse
                        conn_mat = adata.obsp["connectivities"]
                        adata.obsp["distances"] = (conn_mat > 0).astype(np.float64)

                # Ensure uns['neighbors'] metadata exists
                if "neighbors" not in adata.uns:
                    adata.uns["neighbors"] = {
                        "connectivities_key": "connectivities",
                        "distances_key": "distances",
                        "params": {"method": "umap", "metric": "euclidean"},
                    }

                # Helper function to compute a single kernel
                def _compute_single_kernel(ktype, adata_obj, pt_col=None, pt_thresh="hard", ct_layer="X"):
                    if ktype == "VelocityKernel":
                        return cr.kernels.VelocityKernel(adata_obj).compute_transition_matrix()
                    elif ktype == "CytoTRACEKernel":
                        ctk = cr.kernels.CytoTRACEKernel(adata_obj)
                        ctk.compute_cytotrace(layer=ct_layer)
                        return ctk.compute_transition_matrix()
                    elif ktype == "PseudotimeKernel":
                        pk = cr.kernels.PseudotimeKernel(adata_obj, time_key=pt_col)
                        pk.compute_transition_matrix(threshold_scheme=pt_thresh)
                        return pk
                    elif ktype == "ConnectivityKernel":
                        return cr.kernels.ConnectivityKernel(adata_obj).compute_transition_matrix()
                    else:
                        raise ValueError(f"Unknown kernel type: {ktype}")

                # Compute kernel
                status_text.text("Computing transition matrix...")
                progress_bar.progress(25)

                # Check CytoTRACE layer availability
                needs_cytotrace = (kernel_type == "CytoTRACEKernel" or
                    (kernel_type == "Combined (2 kernels)" and
                     ("CytoTRACEKernel" in [combined_kernel1, combined_kernel2])))
                if needs_cytotrace and cytotrace_layer is None:
                    st.error("CytoTRACEKernel requires the Ms layer, or allow using X instead.")
                    st.stop()

                if kernel_type == "Combined (2 kernels)":
                    pt_thresh_to_use = combined_pt_threshold
                    k1 = _compute_single_kernel(combined_kernel1, adata, pt_col_to_use, pt_thresh_to_use, cytotrace_layer)
                    k2 = _compute_single_kernel(combined_kernel2, adata, pt_col_to_use, pt_thresh_to_use, cytotrace_layer)
                    combined_kernel = (combined_k1_weight * k1 + (1 - combined_k1_weight) * k2)
                    combined_kernel = combined_kernel.compute_transition_matrix()
                    st.info(f"✓ Combined kernel: {combined_k1_weight:.1f}×{combined_kernel1} + {1-combined_k1_weight:.1f}×{combined_kernel2}")
                else:
                    combined_kernel = _compute_single_kernel(
                        kernel_type, adata, pt_col_to_use,
                        pseudotime_threshold if kernel_type == "PseudotimeKernel" else "hard",
                        cytotrace_layer
                    )
                    st.info(f"✓ {kernel_type} computed")

                # Estimate terminal states
                status_text.text("Estimating terminal states...")
                progress_bar.progress(50)

                g = cr.estimators.GPCCA(combined_kernel)

                if n_states is None or n_states == 0:
                    # Auto-estimate number of states
                    st.info("Auto-estimating number of terminal states...")
                    g.compute_schur(n_components=20)
                    g.compute_macrostates(cluster_key=cluster_key if cluster_key else None)
                else:
                    g.compute_schur(n_components=max(n_states + 5, 20))
                    g.compute_macrostates(n_states=n_states, cluster_key=cluster_key if cluster_key else None)

                g.predict_terminal_states()

                n_terminal = len(g.terminal_states.cat.categories)
                st.success(f"✓ Identified {n_terminal} terminal states")

                # Show terminal states
                terminal_states_df = pd.DataFrame({
                    'Terminal State': g.terminal_states.cat.categories,
                    'Count': [np.sum(g.terminal_states == state) for state in g.terminal_states.cat.categories]
                })
                st.write("**Terminal states:**")
                st.dataframe(terminal_states_df)

                # Compute fate probabilities
                status_text.text("Computing fate probabilities...")
                progress_bar.progress(70)

                g.compute_fate_probabilities()
                st.success("✓ Fate probabilities computed")

                # Store results in adata
                adata.obsm['terminal_states_probs'] = g.fate_probabilities
                adata.obs['terminal_states'] = g.terminal_states
                # Convert Lineage object to numpy array for max calculation
                fate_probs_array = np.array(g.fate_probabilities)
                adata.obs['terminal_states_probs_max'] = fate_probs_array.max(axis=1)

                # Add individual fate probabilities as obs columns for pseudotime analysis
                # This allows each terminal state's probability to be used as pseudotime in visualization apps
                fate_probs_df = pd.DataFrame(
                    fate_probs_array,
                    columns=g.terminal_states.cat.categories,
                    index=adata.obs_names
                )
                for state in fate_probs_df.columns:
                    # Column name format: fate_prob_{state_name}
                    adata.obs[f'fate_prob_{state}'] = fate_probs_df[state].values

                st.info(f"✓ Added individual fate probability columns: {', '.join([f'fate_prob_{s}' for s in fate_probs_df.columns])}")

                # Compute initial states (optional)
                if compute_initial_states:
                    status_text.text("Estimating initial states...")
                    progress_bar.progress(85)

                    g.predict_initial_states()
                    n_initial = len(g.initial_states.cat.categories)
                    st.success(f"✓ Identified {n_initial} initial states")

                    adata.obs['initial_states'] = g.initial_states

                    # Show initial states
                    initial_states_df = pd.DataFrame({
                        'Initial State': g.initial_states.cat.categories,
                        'Count': [np.sum(g.initial_states == state) for state in g.initial_states.cat.categories]
                    })
                    st.write("**Initial states:**")
                    st.dataframe(initial_states_df)

                # Save result
                status_text.text("Saving results...")
                progress_bar.progress(95)

                # Store estimator for later use
                adata.uns['cellrank_kernel'] = kernel_type
                cellrank_params = {
                    'kernel_type': kernel_type,
                    'cluster_key': cluster_key,
                    'n_states': n_terminal,
                    'compute_initial_states': compute_initial_states
                }
                if kernel_type == "Combined (2 kernels)":
                    cellrank_params['combined_kernel1'] = combined_kernel1
                    cellrank_params['combined_kernel2'] = combined_kernel2
                    cellrank_params['kernel1_weight'] = combined_k1_weight
                if kernel_type == "PseudotimeKernel":
                    cellrank_params['pseudotime_col'] = pseudotime_col
                    cellrank_params['threshold_scheme'] = pseudotime_threshold
                if kernel_type == "Combined (2 kernels)" and pt_col_to_use:
                    cellrank_params['pseudotime_col'] = pt_col_to_use
                    cellrank_params['threshold_scheme'] = combined_pt_threshold
                adata.uns['cellrank_params'] = cellrank_params

                # Clean metadata before saving to prevent malformed h5ad
                status_text.text("Cleaning metadata...")
                adata = clean_adata_metadata(adata)

                output_path = os.path.join(cellrank_temp_dir, "cellrank_result.h5ad")
                if os.path.exists(output_path):
                    os.remove(output_path)

                adata.write_h5ad(output_path, compression="gzip")
                st.info("✓ Saved cleaned h5ad file")

                # Store in session state
                st.session_state.cellrank_result_path = output_path
                st.session_state.cellrank_adata = adata
                st.session_state.cellrank_kernel_type = kernel_type
                st.session_state.cellrank_complete = True

                progress_bar.progress(100)
                status_text.text("Analysis complete!")

                st.success("""
                ✅ **Analysis completed successfully!**

                Computed results:
                - Terminal states
                - Fate probabilities
                - Initial states (if requested)
                """)

                # Show summary statistics
                st.subheader("Summary Statistics")

                summary_col1, summary_col2, summary_col3 = st.columns(3)

                with summary_col1:
                    st.metric("Total cells", adata.n_obs)
                    st.metric("Terminal states", n_terminal)

                with summary_col2:
                    mean_confidence = adata.obs['terminal_states_probs_max'].mean()
                    st.metric("Mean fate confidence", f"{mean_confidence:.3f}")

                    if compute_initial_states:
                        st.metric("Initial states", n_initial)

                with summary_col3:
                    # Distribution of cells across terminal states
                    most_common_state = adata.obs['terminal_states'].value_counts().index[0]
                    st.metric("Most common terminal state", most_common_state)

                # Show available data
                with st.expander("📊 Available data in result", expanded=False):
                    st.write("**Obs (cell metadata):**")
                    st.write([col for col in adata.obs.columns if 'terminal' in col or 'initial' in col])

                    st.write("**Obsm (fate probabilities):**")
                    st.write([key for key in adata.obsm.keys() if 'terminal' in key or 'fate' in key])

            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)
                st.session_state.cellrank_complete = False

            finally:
                progress_bar.empty()
                status_text.empty()

    # ========================================
    # Step 4: Download results
    # ========================================
    if st.session_state.cellrank_complete:
        st.header("Step 4: Download results")

        with open(st.session_state.cellrank_result_path, "rb") as f:
            result_bytes = f.read()

        # Create filename based on input h5ad
        h5ad_basename = os.path.splitext(uploaded_h5ad.name)[0]
        kernel_type_saved = st.session_state.cellrank_kernel_type
        if kernel_type_saved == "Combined (2 kernels)":
            kernel_type_short = "Combined"
        else:
            kernel_type_short = kernel_type_saved.replace("Kernel", "")
        output_filename = f"{h5ad_basename}.CellRank.{kernel_type_short}.h5ad"

        st.download_button(
            label="⬇️ Download CellRank result (h5ad)",
            data=result_bytes,
            file_name=output_filename,
            mime="application/octet-stream",
            type="primary"
        )

        server_save_file(
            default_name=output_filename,
            key_prefix="cra_save",
            write_fn=lambda p: open(p, "wb").write(result_bytes),
            last_dir_key="last_velocity_save",
        )

        st.info("""
        ### Next steps

        The downloaded h5ad file contains:
        - Terminal states (`adata.obs['terminal_states']`)
        - Fate probabilities (`adata.obsm['terminal_states_probs']`)
        - **Individual fate probability columns** (`adata.obs['fate_prob_{state}']`) - usable in the Pseudotime app
        - Initial states (`adata.obs['initial_states']`) (if computed)

        #### Recommended: visualize with the CellRank Visualization app

        First visualize the results with the **CellRank Visualization** app:
        1. Go to the **CellRank visualization** page
        2. Upload this h5ad file
        3. The following visualizations are available:
           - Terminal states (UMAP display of terminal states)
           - Fate probabilities (fate probability toward each terminal state)
           - Fate probability heatmap (all cells × all states)
           - Gene expression trends (gene expression along lineages)
           - Initial states (if computed)

        #### More detailed analysis: Pseudotime Gene Expression app

        Analyze gene expression trends in detail using the fate probability toward each terminal state as the x-axis:
        1. Go to the **Pseudotime gene expression** page
        2. Upload this h5ad file
        3. In Pseudotime selection, choose `fate_prob_{state}`
        4. With x-axis = probability toward that terminal state (0-1), you can:
           - Heatmaps, line plots, stacked area plots
           - Z-score normalization
           - Cluster density analysis
           - Overlay of multiple genes
        """)

else:
    st.info("👆 Upload an h5ad file to get started (scVelo result, Scanpy result, etc.)")
