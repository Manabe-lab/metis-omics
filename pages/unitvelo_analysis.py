"""
UniTVelo Analysis (Subprocess version)
Temporally unified RNA velocity analysis using UniTVelo

This app calls UniTVelo via subprocess using a separate conda environment.
"""

import streamlit as st
import scanpy as sc
import scvelo as scv
import numpy as np
import os
import subprocess
import tempfile
import time
from pathlib import Path
from helper_func import (server_file_tree_browser, ServerUploadedFile,
                         server_save_file, SCALA_PF_ROOT)

st.set_page_config(
    page_title="UniTVelo Analysis",
    page_icon="🕐",
    layout="wide"
)

st.title("🕐 UniTVelo Analysis")

# Important notice at the top
st.warning("""
**⚠️ Important: This app uses data processed by scVelo**

First run RNA velocity analysis in **scVelo analysis**, then use the output h5ad file in this app.
""")

st.markdown("""
Temporally unified RNA velocity estimation using UniTVelo.

**Reference**: [Gao et al. (2022) "UniTVelo: temporally unified RNA velocity reinforces single-cell trajectory inference" Nature Communications](https://www.nature.com/articles/s41467-022-34188-7)

### Workflow
```
Data filtering → scVelo analysis → UniTVelo analysis (this app)
```

### Features
- **Unified-time mode**: Single latent time across entire transcriptome (recommended)
- **Independent mode**: Gene-specific time metrics for complex datasets
- **TensorFlow 2 acceleration**: GPU support for faster computation
- **Comparison with scVelo results**: Keeps both velocity_scvelo and velocity_unitvelo

This app runs UniTVelo in a separate conda environment via subprocess.
""")

# Sidebar - Environment configuration
with st.sidebar:
    st.header("Environment Settings")

    # UniTVelo environment Python path
    default_unitvelo_python = str(Path.home() / "anaconda3" / "envs" / "unitvelo_env" / "bin" / "python")

    unitvelo_python = st.text_input(
        "UniTVelo Python path",
        value=default_unitvelo_python,
        help="Path to Python interpreter in UniTVelo conda environment"
    )

    # Check if the path exists
    if os.path.exists(unitvelo_python):
        st.success("Python path exists")
    else:
        st.warning("Python path not found")
        st.markdown("""
        **To create UniTVelo environment:**
        ```bash
        conda create -n unitvelo_env python=3.9
        conda activate unitvelo_env
        pip install unitvelo scvelo scanpy
        pip install tensorflow
        # For GPU support:
        # pip install tensorflow[and-cuda]
        ```
        """)

    st.markdown("---")
    st.header("About UniTVelo")
    st.markdown("""
    UniTVelo uses temporally unified modeling
    for RNA velocity estimation.

    **Advantages:**
    - Unified latent time across genes
    - Better trajectory inference
    - Handles monotonic gene changes
    - TensorFlow GPU acceleration
    """)

# Get script path
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
unitvelo_script = os.path.join(script_dir, "scripts", "run_unitvelo.py")

if not os.path.exists(unitvelo_script):
    st.error(f"UniTVelo script not found: {unitvelo_script}")
    st.info("Please ensure the script exists at the specified path.")
    st.stop()

# File upload
st.header("Step 1: Upload Data")

input_type = st.radio(
    "Input data type",
    ["scVelo preprocessed h5ad (Recommended)", "Raw h5ad (with spliced/unspliced)"],
    help="Choose whether your data needs preprocessing or is already processed by scVelo"
)

st.success("""
**Recommended workflow:**
1. Filter loom files in **Data filtering**
2. Run velocity analysis in **scVelo analysis** → download the h5ad file
3. Use the scVelo output h5ad in **UniTVelo analysis (this app)**
4. Compare scVelo and UniTVelo results
""")

uploaded_file = st.file_uploader(
    "Upload h5ad file",
    type=["h5ad"],
    help="AnnData file with spliced and unspliced counts"
)

if uploaded_file is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="utv_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_file = ServerUploadedFile(_server_h5ad)

if uploaded_file is not None:
    # Create temp directory
    temp_dir = tempfile.mkdtemp(prefix="unitvelo_")
    input_path = os.path.join(temp_dir, "input.h5ad")
    output_path = os.path.join(temp_dir, "output.h5ad")

    # Generate output filename: original_name.UniTVelo.h5ad
    original_name = uploaded_file.name
    if original_name.endswith('.h5ad'):
        output_filename = original_name[:-5] + ".UniTVelo.h5ad"
    else:
        output_filename = original_name + ".UniTVelo.h5ad"

    # Save uploaded file
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    # Load data for preview
    with st.spinner("Loading data..."):
        adata = sc.read_h5ad(input_path)

    st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    # Show data info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Layers")
        if adata.layers:
            for layer in adata.layers.keys():
                st.write(f"- {layer}")
        else:
            st.warning("No layers found")

    with col2:
        st.subheader("Embeddings")
        embeddings = [k for k in adata.obsm.keys() if k.startswith("X_")]
        if embeddings:
            for emb in embeddings:
                st.write(f"- {emb}")
        else:
            st.warning("No embeddings found")

    with col3:
        st.subheader("Metadata")
        categorical_cols = [col for col in adata.obs.columns
                          if adata.obs[col].dtype.name == 'category' or
                          adata.obs[col].dtype == 'object']
        if categorical_cols:
            for col in categorical_cols[:10]:  # Show first 10
                st.write(f"- {col}")
        else:
            st.warning("No categorical columns found")

    # Check required data
    has_spliced = 'spliced' in adata.layers
    has_unspliced = 'unspliced' in adata.layers

    if not has_spliced or not has_unspliced:
        st.error("Missing spliced/unspliced layers. Please provide data with RNA velocity information.")
        st.stop()

    # Settings
    st.header("Step 2: Settings")

    need_preprocess = "Raw" in input_type

    # Get cluster/celltype columns
    cluster_cols = [col for col in adata.obs.columns
                   if adata.obs[col].dtype.name == 'category' or
                   adata.obs[col].dtype == 'object']

    if not cluster_cols:
        st.error("No categorical columns found for cell type labels.")
        st.error("UniTVelo requires cell type/cluster annotations.")
        st.stop()

    # Find default cluster column
    priority_names = ['celltype', 'cell_type', 'leiden', 'louvain', 'clusters', 'seurat_clusters', 'cluster']
    default_col = cluster_cols[0]
    for name in priority_names:
        if name in cluster_cols:
            default_col = name
            break

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Required Settings")

        # Label column selection (REQUIRED for UniTVelo)
        label_col = st.selectbox(
            "Cell type/cluster column (required)",
            cluster_cols,
            index=cluster_cols.index(default_col) if default_col in cluster_cols else 0,
            help="Column containing cell type or cluster annotations. UniTVelo uses this for velocity estimation."
        )

        # Show unique values in selected column
        unique_labels = adata.obs[label_col].unique()
        st.info(f"Found {len(unique_labels)} unique labels in '{label_col}'")

        if need_preprocess:
            st.subheader("Preprocessing")
            min_shared_counts = st.number_input("Min shared counts", value=20, min_value=1)
            n_top_genes = st.number_input("Number of top genes", value=2000, min_value=100)
        else:
            st.info("Using existing preprocessing (scVelo output)")
            min_shared_counts = 20
            n_top_genes = 2000

    with col2:
        st.subheader("UniTVelo Parameters")

        # Fit option
        fit_option = st.selectbox(
            "Fitting mode",
            ["1 - Unified-time (Recommended)", "2 - Independent"],
            index=0,
            help="""
            **Unified-time (1)**: Single latent time across all genes.
            Recommended for most datasets. Better for trajectory inference.

            **Independent (2)**: Gene-specific time metrics.
            Use for complex datasets with multiple independent processes.
            """
        )
        fit_option_value = fit_option[0]  # Extract '1' or '2'

        # GPU selection (dynamic detection)
        from gpu_utils import render_simple_gpu_selector
        gpu_value = render_simple_gpu_selector(key_prefix="unitvelo")

        # R2 adjustment
        r2_adjust = st.checkbox(
            "R2 adjustment",
            value=True,
            help="Use extreme quantile for linear regression R-squared calculation (recommended)"
        )

        # Advanced options
        with st.expander("Advanced Options"):
            learning_rate = st.number_input(
                "Learning rate",
                value=0.01,
                min_value=0.001,
                max_value=0.1,
                step=0.001,
                format="%.3f",
                help="Optimizer learning rate"
            )

            max_iter = st.number_input(
                "Maximum iterations",
                value=12000,
                min_value=1000,
                max_value=50000,
                step=1000,
                help="Maximum optimization iterations"
            )

            n_pcs = st.number_input("Number of PCs", value=30, min_value=5)
            n_neighbors = st.number_input("Number of neighbors", value=30, min_value=5)

            # Root cell option
            iroot = st.selectbox(
                "Root cluster (optional)",
                ["None (auto)"] + list(unique_labels),
                index=0,
                help="Specify root cell cluster for time initialization. Leave as 'None' for automatic detection."
            )
            iroot_value = None if iroot == "None (auto)" else iroot

    # Run analysis
    st.header("Step 3: Run Analysis")

    # Estimate computation time
    n_cells = adata.n_obs
    device_str = "CPU" if gpu_value == -1 else f"GPU:{gpu_value}"
    mode_str = "Unified-time" if fit_option_value == '1' else "Independent"

    st.info(f"""
    **Configuration Summary:**
    - Cells: {n_cells:,}
    - Genes: {adata.n_vars:,}
    - Label column: {label_col}
    - Mode: {mode_str}
    - Device: {device_str}
    - Preprocessing: {"Yes" if need_preprocess else "No (using scVelo output)"}
    """)

    if st.button("Run UniTVelo Analysis", type="primary"):
        if not os.path.exists(unitvelo_python):
            st.error(f"UniTVelo Python not found: {unitvelo_python}")
            st.error("Please configure the correct path in the sidebar.")
            st.stop()

        progress_bar = st.progress(0)
        status_text = st.empty()
        log_container = st.empty()

        # Build command
        cmd = [
            unitvelo_python,
            unitvelo_script,
            input_path,
            output_path,
            "--label", label_col,
            "--fit-option", fit_option_value,
            "--gpu", str(gpu_value),
            "--learning-rate", str(learning_rate),
            "--max-iter", str(max_iter),
            "--n-pcs", str(n_pcs),
            "--n-neighbors", str(n_neighbors),
        ]

        if r2_adjust:
            cmd.append("--r2-adjust")
        else:
            cmd.append("--no-r2-adjust")

        if need_preprocess:
            cmd.extend([
                "--preprocess",
                "--min-shared-counts", str(min_shared_counts),
                "--n-top-genes", str(n_top_genes),
            ])

        if iroot_value:
            cmd.extend(["--iroot", iroot_value])

        status_text.text("Starting UniTVelo analysis...")
        progress_bar.progress(10)

        with st.expander("Command", expanded=False):
            st.code(' '.join(cmd))

        # Run subprocess
        try:
            log_lines = []
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            # Stream output
            with st.expander("UniTVelo Log", expanded=True):
                log_placeholder = st.empty()

                for line in iter(process.stdout.readline, ''):
                    log_lines.append(line.strip())
                    log_placeholder.code('\n'.join(log_lines[-50:]))  # Show last 50 lines

                    # Update progress based on log
                    line_lower = line.lower()
                    if "preprocessing" in line_lower:
                        progress_bar.progress(20)
                        status_text.text("Preprocessing...")
                    elif "configuring" in line_lower:
                        progress_bar.progress(30)
                        status_text.text("Configuring UniTVelo...")
                    elif "running unitvelo" in line_lower or "velocity estimation" in line_lower:
                        progress_bar.progress(40)
                        status_text.text("Running UniTVelo (this may take several minutes)...")
                    elif "iteration" in line_lower or "epoch" in line_lower:
                        progress_bar.progress(60)
                        status_text.text("Training model...")
                    elif "velocity graph" in line_lower:
                        progress_bar.progress(80)
                        status_text.text("Computing velocity graph...")
                    elif "velocity confidence" in line_lower:
                        progress_bar.progress(85)
                        status_text.text("Computing velocity confidence...")
                    elif "velocity pseudotime" in line_lower:
                        progress_bar.progress(90)
                        status_text.text("Computing velocity pseudotime...")
                    elif "saving output" in line_lower:
                        progress_bar.progress(95)
                        status_text.text("Saving results...")

                process.wait()

            if process.returncode != 0:
                st.error(f"UniTVelo failed with return code {process.returncode}")
                st.error("Check the log above for details.")

                # Common error hints
                if any("tensorflow" in line.lower() for line in log_lines):
                    st.warning("""
                    **TensorFlow Error Detected**

                    Try the following:
                    1. Ensure TensorFlow is installed in the UniTVelo environment
                    2. For GPU issues, try using CPU mode (GPU: -1)
                    3. Check CUDA compatibility if using GPU
                    """)
                st.stop()

            progress_bar.progress(100)
            status_text.text("Complete!")

            # Load result
            if os.path.exists(output_path):
                st.success("UniTVelo analysis complete!")

                result_adata = sc.read_h5ad(output_path)
                st.session_state.unitvelo_result = result_adata

                # Show result info
                st.subheader("Result Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Cells", result_adata.n_obs)
                    st.metric("Genes", result_adata.n_vars)
                with col2:
                    st.write("**Velocity layers:**")
                    for layer in result_adata.layers.keys():
                        if 'velocity' in layer.lower():
                            st.write(f"- {layer}")
                with col3:
                    st.write("**Computed metrics:**")
                    if 'velocity_confidence' in result_adata.obs:
                        mean_conf = result_adata.obs['velocity_confidence'].mean()
                        st.write(f"- Mean confidence: {mean_conf:.4f}")
                    if 'velocity_pseudotime' in result_adata.obs:
                        st.write("- Velocity pseudotime")

                # Download
                st.header("Step 4: Download Results")

                with open(output_path, "rb") as f:
                    st.download_button(
                        label=f"Download {output_filename}",
                        data=f.read(),
                        file_name=output_filename,
                        mime="application/octet-stream",
                        type="primary"
                    )

                server_save_file(
                    default_name=output_filename,
                    key_prefix="utv_save",
                    write_fn=lambda p, src=output_path: open(p, "wb").write(
                        open(src, "rb").read()),
                    last_dir_key="last_velocity_save",
                )

                st.info("""
                **Result contains:**
                - `velocity`: UniTVelo velocity estimates
                - `velocity_unitvelo`: Copy of UniTVelo velocity
                - `velocity_scvelo`: Original scVelo velocity (if present in input)
                - `velocity_graph`: Velocity transition matrix
                - `velocity_confidence`: Confidence scores
                - `velocity_pseudotime`: Pseudotime estimates

                **Next steps:**
                - Load this file in **scVelo Visualization** to visualize results
                - Compare UniTVelo and scVelo velocities using different velocity layers
                """)

            else:
                st.error("Output file not found. Check the log for errors.")

        except Exception as e:
            st.error(f"Error running UniTVelo: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

else:
    st.info("Please upload an h5ad file analyzed with scVelo analysis")

    st.markdown("""
    ### Recommended workflow

    1. **Data filtering**
       - Filter the velocyto-generated loom file based on the cells in the h5ad

    2. **scVelo analysis** ← run this first
       - Merge h5ad + loom files
       - Preprocess and compute velocity with scVelo
       - **Download the output h5ad file**

    3. **UniTVelo analysis** (this app)
       - Use the scVelo output h5ad as input
       - Choose Unified-time / Independent mode
       - Results can be compared with scVelo
    """)

# Footer
st.markdown("---")
st.caption("""
**Note**: UniTVelo runs in a separate conda environment via subprocess.
Configure the Python path in the sidebar if needed.
""")
