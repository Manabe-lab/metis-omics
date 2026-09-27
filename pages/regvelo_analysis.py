"""
RegVelo Analysis (Subprocess version)
Gene-regulatory-informed RNA velocity using RegVelo (theislab/regvelo)

Unlike other velocity methods, RegVelo couples splicing dynamics to a *prior
gene regulatory network* (GRN): a TF -> target skeleton that constrains the
estimated dynamics and lets you do TF perturbation analysis downstream.

This app calls RegVelo via subprocess using a separate conda environment.
"""

import streamlit as st
import scanpy as sc
import os
import subprocess
import tempfile
from pathlib import Path
from helper_func import (server_file_tree_browser, ServerUploadedFile,
                         server_save_file, SCALA_PF_ROOT)

st.set_page_config(
    page_title="RegVelo Analysis",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 RegVelo Analysis")

# Important notice at the top
st.warning("""
**⚠️ Important: this app requires scVelo-analyzed data + a prior GRN (gene regulatory network)**

1. First run RNA velocity analysis in **scVelo analysis** and prepare its output h5ad.
2. In addition, a **prior GRN** (a TF→target regulatory network, e.g. pySCENIC adjacencies) is required.
""")

st.markdown("""
RegVelo estimates **gene-regulatory-informed** RNA velocity by coupling the
splicing dynamics of each gene to a prior gene regulatory network (GRN).

**Reference**: [Wang et al. (2024) "RegVelo: gene-regulatory-informed dynamics of single cells" bioRxiv](https://doi.org/10.1101/2024.12.11.627935) · [GitHub](https://github.com/theislab/regvelo)

### Workflow
```
Data filtering → scVelo analysis → (prepare a prior GRN) → RegVelo analysis (this app)
```

### Features
- **GRN-constrained velocity**: velocity is estimated using the regulatory network as prior knowledge
- **Hard / soft constraint**: choose whether the skeleton is enforced strictly or loosely
- **veloVI-based**: kinetic parameters (α/β/γ) and latent time are estimated with scvi-tools variational inference
- **Comparison with scVelo results**: keeps both velocity_regvelo and velocity_scvelo

This app runs RegVelo in a separate conda environment via subprocess.
""")

# Sidebar - Environment configuration
with st.sidebar:
    st.header("Environment Settings")

    default_regvelo_python = str(Path.home() / "anaconda3" / "envs" / "regvelo_env" / "bin" / "python")

    regvelo_python = st.text_input(
        "RegVelo Python path",
        value=default_regvelo_python,
        help="Path to Python interpreter in RegVelo conda environment"
    )

    if os.path.exists(regvelo_python):
        st.success("Python path exists")
    else:
        st.warning("Python path not found")
        st.markdown("""
        **To create RegVelo environment:**
        ```bash
        conda create -n regvelo_env python=3.10
        conda activate regvelo_env
        pip install regvelo
        # (pulls in scvi-tools, scvelo, scanpy, torch)
        ```
        RegVelo requires **Python 3.10+**.
        """)

    st.markdown("---")
    st.header("About RegVelo")
    st.markdown("""
    RegVelo informs RNA velocity with a prior GRN.

    **Advantages:**
    - Regulatory constraints on the dynamics
    - Estimates per-gene kinetic rates (α/β/γ)
    - Enables downstream TF perturbation analysis
    - Built on scvi-tools / veloVI

    Pipeline follows the official RegVelo tutorial:
    `preprocess_data → set_prior_grn → REGVELOVI → train → set_output`.
    """)

    st.markdown("---")
    st.caption("""
    **GPU note**: if training fails with *"no kernel image is available for
    execution on the device"*, the selected GPU's compute capability is not
    supported by this environment's PyTorch build. Pick a different GPU or use
    CPU.
    """)

# Get script path
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
regvelo_script = os.path.join(script_dir, "scripts", "run_regvelo.py")

if not os.path.exists(regvelo_script):
    st.error(f"RegVelo script not found: {regvelo_script}")
    st.info("Please ensure the script exists at the specified path.")
    st.stop()

# ---------------------------------------------------------------------------
# Step 1: Upload AnnData
# ---------------------------------------------------------------------------
st.header("Step 1: Upload Data")

st.success("""
**Recommended workflow:**
1. Filter loom files in **Data filtering**
2. Run velocity analysis in **scVelo analysis** → download the h5ad file
3. Prepare a prior GRN (e.g. pySCENIC adjacencies)
4. Use the h5ad + GRN in **RegVelo analysis** (this app)
""")

uploaded_file = st.file_uploader(
    "Upload h5ad file (scVelo output)",
    type=["h5ad"],
    help="AnnData with spliced/unspliced layers (Ms/Mu moments are computed if missing)"
)

if uploaded_file is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="rgv_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_file = ServerUploadedFile(_server_h5ad)

# ---------------------------------------------------------------------------
# Step 1b: Upload prior GRN (required)
# ---------------------------------------------------------------------------
st.header("Step 1b: Upload Prior GRN (required)")

st.markdown("""
RegVelo needs a **prior gene regulatory network**. Two formats are accepted:

- **Edge list** (recommended, e.g. pySCENIC `adjacencies.tsv`): one row per
  TF→target edge. Columns are auto-detected:
  `TF`/`regulator`/`source` and `target`/`gene`, with optional
  `importance`/`weight`.
- **Adjacency matrix**: first column = gene names (index), header = gene names.
  Use the orientation toggle to indicate whether rows are targets or TFs.

Gene names in the GRN must match `adata.var_names`.
""")

grn_file = st.file_uploader(
    "Upload prior GRN file",
    type=["csv", "tsv", "txt", "parquet"],
    help="Edge list (TF/target[/weight]) or adjacency matrix"
)

grn_orientation = st.radio(
    "Matrix orientation (ignored for edge lists)",
    ["Rows = targets, Cols = TFs", "Rows = TFs, Cols = targets"],
    index=0,
    horizontal=True,
    help="Only used when the GRN is an adjacency matrix"
)
grn_orientation_value = "target_x_tf" if grn_orientation.startswith("Rows = targets") else "tf_x_target"

if uploaded_file is not None and grn_file is not None:
    # Create temp directory
    temp_dir = tempfile.mkdtemp(prefix="regvelo_")
    input_path = os.path.join(temp_dir, "input.h5ad")
    output_path = os.path.join(temp_dir, "output.h5ad")

    grn_suffix = os.path.splitext(grn_file.name)[1] or ".csv"
    grn_path = os.path.join(temp_dir, "grn" + grn_suffix)

    # Output filename: original_name.RegVelo.h5ad
    original_name = uploaded_file.name
    if original_name.endswith(".h5ad"):
        output_filename = original_name[:-5] + ".RegVelo.h5ad"
    else:
        output_filename = original_name + ".RegVelo.h5ad"

    # Save uploaded files
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getvalue())
    with open(grn_path, "wb") as f:
        f.write(grn_file.getvalue())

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
                            if adata.obs[col].dtype.name == "category" or
                            adata.obs[col].dtype == "object"]
        if categorical_cols:
            for col in categorical_cols[:10]:
                st.write(f"- {col}")
        else:
            st.warning("No categorical columns found")

    # Check required data
    has_spliced = "spliced" in adata.layers
    has_unspliced = "unspliced" in adata.layers

    if not has_spliced or not has_unspliced:
        st.error("Missing spliced/unspliced layers. Please provide data with RNA velocity information.")
        st.stop()

    has_moments = "Ms" in adata.layers and "Mu" in adata.layers
    if has_moments:
        st.info("Ms/Mu moments found — they will be reused.")
    else:
        st.info("Ms/Mu moments not found — they will be computed (neighbors + moments).")

    has_is_tf = "is_tf" in adata.var.columns

    # -----------------------------------------------------------------------
    # Step 2: Settings
    # -----------------------------------------------------------------------
    st.header("Step 2: Settings")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("GRN / TF settings")

        tf_options = ["GRN regulators (from prior network)"]
        if has_is_tf:
            tf_options.append("adata.var['is_tf']")
        tf_source_label = st.selectbox(
            "Transcription factor (TF) source",
            tf_options,
            index=0,
            help="Which genes are treated as regulators. By default, the TFs are "
                 "taken from the prior GRN. If your AnnData has a boolean "
                 "var['is_tf'] column, you can use that instead."
        )
        tf_source_value = "is_tf" if tf_source_label == "adata.var['is_tf']" else "grn"

        soft_constraint = st.checkbox(
            "Soft GRN constraint",
            value=False,
            help="Hard constraint (default, unchecked) strictly enforces the GRN "
                 "skeleton. Soft constraint allows the model to deviate from it."
        )

        save_model = st.checkbox(
            "Save trained model (for in silico perturbation)",
            value=True,
            help="Save the trained REGVELOVI model so it can be reused in the "
                 "**RegVelo perturbation** app for TF knock-out analysis. "
                 "Adds a model bundle (.zip) to the downloads."
        )

    with col2:
        st.subheader("Model parameters")

        from gpu_utils import render_simple_gpu_selector
        gpu_value = render_simple_gpu_selector(key_prefix="regvelo")

        with st.expander("Advanced Options"):
            max_epochs = st.number_input(
                "Max training epochs (0 = RegVelo default 1500)",
                value=0, min_value=0, max_value=20000, step=100,
                help="0 uses RegVelo's default of 1500 epochs (with early stopping)."
            )
            lr = st.number_input(
                "Learning rate", value=0.01, min_value=0.0001, max_value=0.1,
                step=0.001, format="%.4f",
                help="RegVelo train() default is 0.01."
            )
            lam = st.number_input(
                "lam (λ1: prior GRN weight)", value=1.0, min_value=0.0, step=0.5,
                help="Weight of the prior-GRN term in the loss (REGVELOVI default 1)."
            )
            lam2 = st.number_input(
                "lam2 (λ2: GRN sparsity / L1)", value=0.0, min_value=0.0, step=0.1,
                help="L1 sparsity regularization on the learned GRN (REGVELOVI default 0)."
            )
            n_samples = st.number_input(
                "Posterior samples (set_output)",
                value=30, min_value=1, max_value=200,
                help="Number of posterior samples used to summarize velocity/latent time."
            )
            n_pcs = st.number_input("Number of PCs (for moments)", value=50, min_value=5)
            n_neighbors = st.number_input("Number of neighbors (for moments)", value=30, min_value=5)
            seed = st.number_input("Random seed", value=0, min_value=0)

    # -----------------------------------------------------------------------
    # Step 3: Run
    # -----------------------------------------------------------------------
    st.header("Step 3: Run Analysis")

    device_str = "CPU" if gpu_value == -1 else f"GPU:{gpu_value}"
    constraint_str = "Soft" if soft_constraint else "Hard"

    st.info(f"""
    **Configuration Summary:**
    - Cells: {adata.n_obs:,}
    - Genes: {adata.n_vars:,}
    - Prior GRN: {grn_file.name}
    - TF source: {tf_source_label}
    - Constraint: {constraint_str}
    - Device: {device_str}
    - Max epochs: {"auto" if max_epochs == 0 else max_epochs}
    """)

    if st.button("Run RegVelo Analysis", type="primary"):
        if not os.path.exists(regvelo_python):
            st.error(f"RegVelo Python not found: {regvelo_python}")
            st.error("Please configure the correct path in the sidebar.")
            st.stop()

        progress_bar = st.progress(0)
        status_text = st.empty()

        # Build command
        cmd = [
            regvelo_python,
            regvelo_script,
            input_path,
            output_path,
            "--grn", grn_path,
            "--grn-orientation", grn_orientation_value,
            "--tf-source", tf_source_value,
            "--gpu", str(gpu_value),
            "--n-pcs", str(n_pcs),
            "--n-neighbors", str(n_neighbors),
            "--max-epochs", str(max_epochs),
            "--lr", str(lr),
            "--lam", str(lam),
            "--lam2", str(lam2),
            "--n-samples", str(n_samples),
            "--seed", str(seed),
        ]
        if soft_constraint:
            cmd.append("--soft-constraint")

        model_dir = os.path.join(temp_dir, "model")
        if save_model:
            cmd.extend(["--save-model", model_dir])

        status_text.text("Starting RegVelo analysis...")
        progress_bar.progress(10)

        with st.expander("Command", expanded=False):
            st.code(" ".join(cmd))

        try:
            log_lines = []
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            with st.expander("RegVelo Log", expanded=True):
                log_placeholder = st.empty()

                for line in iter(process.stdout.readline, ""):
                    log_lines.append(line.strip())
                    log_placeholder.code("\n".join(log_lines[-50:]))

                    line_lower = line.lower()
                    if "computing neighbors" in line_lower or "moments" in line_lower:
                        progress_bar.progress(20)
                        status_text.text("Computing moments...")
                    elif "loading prior grn" in line_lower:
                        progress_bar.progress(25)
                        status_text.text("Loading prior GRN...")
                    elif "preprocess_data" in line_lower:
                        progress_bar.progress(35)
                        status_text.text("RegVelo preprocessing...")
                    elif "set_prior_grn" in line_lower:
                        progress_bar.progress(45)
                        status_text.text("Setting prior GRN...")
                    elif "training model" in line_lower:
                        progress_bar.progress(55)
                        status_text.text("Training RegVelo (this may take several minutes)...")
                    elif "epoch" in line_lower:
                        progress_bar.progress(70)
                        status_text.text("Training model...")
                    elif "set_output" in line_lower:
                        progress_bar.progress(85)
                        status_text.text("Writing model outputs...")
                    elif "velocity graph" in line_lower:
                        progress_bar.progress(90)
                        status_text.text("Computing velocity graph...")
                    elif "saving output" in line_lower:
                        progress_bar.progress(95)
                        status_text.text("Saving results...")

                process.wait()

            if process.returncode != 0:
                st.error(f"RegVelo failed with return code {process.returncode}")
                st.error("Check the log above for details.")

                if any("no tfs from the prior grn" in line.lower() for line in log_lines):
                    st.warning("""
                    **No matching TFs**

                    None of the regulators in your prior GRN were found in the
                    data. Make sure the GRN gene names use the same identifiers
                    (e.g. gene symbols) as `adata.var_names`.
                    """)
                if any("cuda" in line.lower() or "out of memory" in line.lower() for line in log_lines):
                    st.warning("""
                    **GPU / CUDA error**

                    Try running on CPU (Device: -1), or reduce the dataset size.
                    """)
                st.stop()

            progress_bar.progress(100)
            status_text.text("Complete!")

            if os.path.exists(output_path):
                st.success("RegVelo analysis complete!")

                result_adata = sc.read_h5ad(output_path)
                st.session_state.regvelo_result = result_adata

                st.subheader("Result Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Cells", result_adata.n_obs)
                    st.metric("Genes", result_adata.n_vars)
                with col2:
                    st.write("**Velocity layers:**")
                    for layer in result_adata.layers.keys():
                        if "velocity" in layer.lower():
                            st.write(f"- {layer}")
                with col3:
                    st.write("**Computed metrics:**")
                    if "velocity_confidence" in result_adata.obs:
                        mean_conf = result_adata.obs["velocity_confidence"].mean()
                        st.write(f"- Mean confidence: {mean_conf:.4f}")
                    if "velocity_pseudotime" in result_adata.obs:
                        st.write("- Velocity pseudotime")
                    if "fit_alpha" in result_adata.var:
                        st.write("- Kinetic rates (α/β/γ)")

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
                    key_prefix="rgv_save",
                    write_fn=lambda p, src=output_path: open(p, "wb").write(
                        open(src, "rb").read()),
                    last_dir_key="last_velocity_save",
                )

                # Model bundle (for perturbation app)
                if save_model and os.path.isdir(model_dir):
                    import shutil
                    bundle_base = os.path.join(temp_dir, output_filename[:-5] + ".model")
                    zip_path = shutil.make_archive(bundle_base, "zip", model_dir)
                    model_zip_name = os.path.basename(zip_path)
                    with open(zip_path, "rb") as f:
                        st.download_button(
                            label=f"Download model bundle ({model_zip_name})",
                            data=f.read(),
                            file_name=model_zip_name,
                            mime="application/zip",
                            help="Contains model.pt + adata.h5ad. Upload this in the "
                                 "RegVelo perturbation app."
                        )
                    st.caption("Model bundle enables **in silico TF perturbation** "
                               "in the RegVelo perturbation app.")

                st.info("""
                **Result contains:**
                - `velocity`: RegVelo velocity estimates
                - `velocity_regvelo`: Copy of RegVelo velocity
                - `velocity_scvelo`: Original scVelo velocity (if present in input)
                - `fit_t` / `latent_time_velovi`: latent time estimates
                - `fit_alpha` / `fit_beta` / `fit_gamma`: per-gene kinetic rates
                - `skeleton` (uns): the prior GRN skeleton used
                - `velocity_graph`, `velocity_confidence`, `velocity_pseudotime`

                **Next steps:**
                - Load this file in **scVelo Visualization** to visualize results
                - Compare RegVelo and scVelo velocities using different velocity layers
                """)
            else:
                st.error("Output file not found. Check the log for errors.")

        except Exception as e:
            st.error(f"Error running RegVelo: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

elif uploaded_file is not None and grn_file is None:
    st.info("Please also upload a prior GRN file (Step 1b). RegVelo requires a GRN.")
else:
    st.info("Please upload the scVelo output h5ad file (Step 1) and a prior GRN (Step 1b)")

    st.markdown("""
    ### Recommended workflow

    1. **Data filtering**
       - Filter loom files generated by velocyto based on the h5ad cells

    2. **scVelo analysis** ← run this first
       - Merge the h5ad and loom files
       - Preprocess and compute velocity with scVelo
       - **Download the output h5ad file**

    3. **Prepare a prior GRN**
       - e.g. pySCENIC adjacencies (TF, target, importance)
       - Gene names must match the h5ad's var_names

    4. **RegVelo analysis** (this app)
       - Use the h5ad + GRN as input
       - Choose Hard / Soft constraint
       - Compare results with scVelo
    """)

# Footer
st.markdown("---")
st.caption("""
**Note**: RegVelo runs in a separate conda environment via subprocess.
Configure the Python path in the sidebar if needed.
""")
