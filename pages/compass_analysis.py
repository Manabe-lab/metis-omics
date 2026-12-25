"""
COMPASS - Metabolic Flux Analysis
Characterizing metabolic pathway activity states in single cells
"""

import streamlit as st
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import os
import tempfile
import time
import subprocess
from metis_detach import detached_prefix
import shutil
import zipfile
from io import BytesIO
from helper_func import (clear_old_directories, clear_old_files, check_species_index,
                         server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT)

# --- background job constants ---
_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPASS_JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "compass_jobs")
COMPASS_WORKER = os.path.join(_STREAMLIT_DIR, "compass_worker.py")
COMPASS_PYTHON = os.path.join(os.path.expanduser("~"), "anaconda3", "envs",
                              "shiny", "bin", "python3")
os.makedirs(COMPASS_JOBS_DIR, exist_ok=True)


def convert_penalty_to_score(penalty_df, min_range=1e-3):
    """
    Convert COMPASS penalties to scores.

    Based on official COMPASS postprocessing:
    score = -log(penalty + 1)
    Then subtract minimum to make non-negative.
    Remove reactions with max-min < min_range (not informative).

    Reference: https://yoseflab.github.io/Compass/Compass-Postprocessing-Tutorial.html

    Parameters
    ----------
    penalty_df : pd.DataFrame
        Reaction penalties (reactions x cells)
    min_range : float
        Minimum range threshold for filtering reactions

    Returns
    -------
    score_df : pd.DataFrame
        Converted scores (higher = more active)
    """
    # Convert: score = -log(penalty + 1)
    score_df = -np.log(penalty_df + 1)

    # Subtract minimum to make non-negative
    score_df = score_df - score_df.min().min()

    # Filter reactions with low variance (max - min < min_range)
    reaction_range = score_df.max(axis=1) - score_df.min(axis=1)
    informative_reactions = reaction_range >= min_range
    score_df = score_df.loc[informative_reactions]

    return score_df

st.set_page_config(page_title="COMPASS Analysis", page_icon="🧬", layout="wide")

st.title("🧬 COMPASS - Metabolic Flux Analysis")
st.markdown("""
[COMPASS](https://github.com/wagnerlab-berkeley/Compass) is an algorithm to characterize
the metabolic state of cells based on single-cell RNA-seq and flux balance analysis (FBA).

### Features
- Estimates metabolic reaction activity from gene expression
- Supports both human and mouse data
- Uses genome-scale metabolic models (RECON2, Human1, Mouse1)

### ⚠️ Computation Time
- COMPASS solves an FBA optimization problem per cell, so runtime scales with the number of cells
- **Rule of thumb**: a few hundred cells take tens of minutes to hours; thousands of cells take hours to more than a day

### ⚡ Speed-up Options
1. **Micropooling (recommended)**: groups similar cells to cut runtime to 1/10 or less
2. **Subsystem selection**: compute only specific pathways
3. **Parallel processing**: match `Number of processes` to your CPU core count
4. **SEACells**: for large datasets, build metacells first and then run COMPASS

### Requirements
- **Gurobi License**: COMPASS requires a Gurobi WLS license (free for academic use)
- Install: `pip install git+https://github.com/wagnerlab-berkeley/Compass.git`

### References
- Wagner et al. (2021) "Metabolic modeling of single Th17 cells reveals regulators of autoimmunity" Cell
""")

# Check if COMPASS is installed
def check_compass_installed():
    """Check if COMPASS is available in PATH"""
    result = subprocess.run(['which', 'compass'], capture_output=True, text=True)
    return result.returncode == 0

# Initialize session state
if "compass_temp_dir" not in st.session_state:
    compass_temp_dir = os.path.join("temp", f"compass_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(compass_temp_dir, exist_ok=True)
    st.session_state.compass_temp_dir = compass_temp_dir
else:
    compass_temp_dir = st.session_state.compass_temp_dir

if "compass_complete" not in st.session_state:
    st.session_state.compass_complete = False

# Check COMPASS installation
compass_available = check_compass_installed()

if not compass_available:
    st.error("""
    ⚠️ **COMPASS is not installed or not in PATH**

    Please install COMPASS:
    ```bash
    pip install git+https://github.com/wagnerlab-berkeley/Compass.git
    ```

    And set up Gurobi license:
    ```bash
    compass --set-license <PATH_TO_LICENSE>
    ```

    Academic licenses are available free at: https://www.gurobi.com/academia/academic-program-and-licenses/
    """)

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file (single-cell RNA-seq data)",
    type=['h5ad'],
    key="compass_h5ad_upload",
    help="AnnData h5ad file. Raw counts in layers/raw.X are automatically CPM normalized"
)
if uploaded_h5ad is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select h5ad from server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="cmp_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_h5ad = ServerUploadedFile(_server_h5ad)

if uploaded_h5ad is not None:
    st.success("✓ File uploaded")

    # Load and preview data
    if ("compass_adata_info" not in st.session_state or
        st.session_state.get("compass_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Reading file..."):
            # Save uploaded file
            temp_h5ad_path = os.path.join(compass_temp_dir, "input.h5ad")
            if os.path.exists(temp_h5ad_path):
                # The previous file may be a hardlink, so remove it and
                # write a fresh copy instead of overwriting in place
                os.remove(temp_h5ad_path)
            if isinstance(uploaded_h5ad, ServerUploadedFile):
                # Server-side files are hardlinked/copied instead of loading into memory
                try:
                    os.link(uploaded_h5ad.path, temp_h5ad_path)
                except OSError:
                    shutil.copy2(uploaded_h5ad.path, temp_h5ad_path)
            else:
                with open(temp_h5ad_path, "wb") as f:
                    f.write(uploaded_h5ad.read())

            # Read metadata
            adata = sc.read_h5ad(temp_h5ad_path)

            # Detect species from gene names
            gene_list = adata.var_names.tolist()
            detected_species_idx = check_species_index(gene_list)

            st.session_state.compass_adata_info = {
                'n_cells': adata.n_obs,
                'n_genes': adata.n_vars,
                'obs_columns': list(adata.obs.columns),
                'gene_sample': gene_list[:10],
                'detected_species_idx': detected_species_idx
            }
            st.session_state.compass_uploaded_file = uploaded_h5ad.name
            st.session_state.compass_h5ad_path = temp_h5ad_path

    info = st.session_state.compass_adata_info

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cells", info['n_cells'])
    with col2:
        st.metric("Genes", info['n_genes'])
    with col3:
        detected = "Human" if info['detected_species_idx'] == 1 else "Mouse"
        st.metric("Detected Species", detected)

    # Show data matrix information
    with st.expander("📊 Data matrix info (COMPASS uses .X)", expanded=True):
        adata_check = sc.read_h5ad(st.session_state.compass_h5ad_path)

        # Get X matrix stats
        if hasattr(adata_check.X, 'toarray'):
            X_sample = adata_check.X[:100, :100].toarray()
        else:
            X_sample = adata_check.X[:100, :100]

        x_max = float(X_sample.max())
        x_min = float(X_sample.min())
        x_mean = float(X_sample.mean())

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("X max", f"{x_max:.2f}")
        with col2:
            st.metric("X min", f"{x_min:.2f}")
        with col3:
            st.metric("X mean", f"{x_mean:.2f}")

        # Detect data type
        if x_max > 100:
            data_type = "Raw counts (not normalized)"
            data_warning = True
        elif x_max > 50:
            data_type = "Normalized (no log transform)"
            data_warning = False
        else:
            data_type = "Normalized + log transformed"
            data_warning = False

        st.write(f"**Detected data type:** {data_type}")

        if data_warning:
            st.info("""
            📝 **Raw counts detected**

            Select the layer containing raw counts under "Raw Counts Layer Selection"
            below, and **CPM normalization** will be applied automatically.
            """)
        else:
            st.success("✓ Data appears to be normalized (can be used as-is)")

        # Show available layers
        available_layers = list(adata_check.layers.keys()) if adata_check.layers else []
        has_raw = hasattr(adata_check, 'raw') and adata_check.raw is not None

        if available_layers:
            st.write(f"**Available layers:** {available_layers}")
        if has_raw:
            st.write("**adata.raw.X:** available")

        # Show available reductions
        obsm_keys = list(adata_check.obsm.keys())
        if obsm_keys:
            st.write(f"**Available reductions (obsm):** {obsm_keys}")

        # Store for layer selection
        st.session_state.compass_available_layers = available_layers
        st.session_state.compass_has_raw = has_raw
        st.session_state.compass_x_max = x_max
        st.session_state.compass_x_has_decimals = not np.allclose(
            X_sample[X_sample != 0],
            np.round(X_sample[X_sample != 0])
        ) if X_sample[X_sample != 0].size > 0 else False

        del adata_check

    with st.expander("Sample genes"):
        st.write(info['gene_sample'])

    # ========================================
    # Raw Counts Layer Selection & CPM Normalization
    # ========================================
    st.subheader("📊 Raw Counts Layer Selection")
    st.markdown("""
    **COMPASS recommends CPM-normalized data.**

    1. Select the layer containing **raw counts**
    2. The selected layer will be automatically **CPM normalized** (no log transform)
    """)

    # Build layer options
    layer_options = [
        "adata.X → CPM normalize (if raw counts)",
        "adata.X (use as-is, already CPM/TPM normalized)"
    ]
    if st.session_state.get('compass_has_raw', False):
        layer_options.insert(0, "adata.raw.X → CPM normalize")
    for layer_name in st.session_state.get('compass_available_layers', []):
        layer_options.insert(0, f"adata.layers['{layer_name}'] → CPM normalize")

    # Show info about each layer
    with st.expander("📋 Layer information", expanded=False):
        x_max = st.session_state.get('compass_x_max', 0)
        x_has_decimals = st.session_state.get('compass_x_has_decimals', False)

        st.markdown("**adata.X:**")
        if x_max > 100:
            st.text(f"  Max value: {x_max:.2f} → likely raw counts")
        elif x_has_decimals:
            st.text(f"  Max value: {x_max:.2f}, has decimals → likely normalized")
        else:
            st.text(f"  Max value: {x_max:.2f}")

        st.markdown("""
        **How to decide:**
        - Max > 100 and integer values → Raw counts (needs CPM normalization)
        - Max < 50 with decimals → already normalized
        - Max ≈ 10,000-1,000,000 → already CPM/TPM normalized
        """)

    selected_raw_layer = st.selectbox(
        "Select data source:",
        options=layer_options,
        index=0,
        key="compass_raw_layer_selection",
        help="Selecting a raw-counts source applies CPM normalization. If the data is already CPM/TPM normalized, choose 'adata.X (use as-is)'"
    )

    # Store selection
    st.session_state.compass_selected_layer = selected_raw_layer

    # Show warning/info based on selection
    if "use as-is" in selected_raw_layer:
        x_max = st.session_state.get('compass_x_max', 0)
        if x_max > 100:
            st.warning("""
            ⚠️ **Warning:** adata.X may contain raw counts (max > 100).

            If it holds raw counts, select "adata.X → CPM normalize" instead.
            """)
        else:
            st.info("✓ adata.X will be used as-is (no CPM normalization applied)")
    elif "CPM normalize" in selected_raw_layer:
        st.success(f"""
        ✅ **{selected_raw_layer.split(' →')[0]}** → **CPM normalization**

        CPM normalization (target_sum=1,000,000, no log transform) will be applied
        automatically before running COMPASS.
        """)

    # ========================================
    # Step 2: Configure analysis parameters
    # ========================================
    st.header("Step 2: Configure analysis")

    with st.expander("📚 Parameter Guide", expanded=False):
        st.markdown("""
        ### Species
        - **Human**: Uses RECON2 or Human1 metabolic model (HGNC gene symbols)
        - **Mouse**: Uses Mouse1 metabolic model (MGI gene symbols)

        ### Metabolic Model
        | Model | Species | Reactions | Features |
        |-------|---------|-----------|----------|
        | **RECON2** | Human | ~7,440 | Classic model (2013). Rich literature, good for comparisons with prior studies |
        | **Human1** | Human | ~13,000 | Latest consensus model (2020). High quality and comprehensive. Browsable at [Metabolic Atlas](https://metabolicatlas.org/) |
        | **Mouse1** | Mouse | - | Derived from Human1. Shared reaction IDs make cross-species comparisons easy |

        **Model differences:**
        - **RECON2**: widely used with abundant literature, but has issues such as non-standard IDs and duplicated components
        - **Human1**: integrates RECON3D, HMR2, iHsa and more, achieving 100% stoichiometric consistency

        **Recommendation:**
        - New studies → **Human1** (higher quality, more comprehensive)
        - Comparisons with earlier work → **RECON2** (consistency with the literature)
        - Mouse data → **Mouse1**

        ### Number of Processes
        - Parallel processing for faster computation
        - Recommended: number of CPU cores available

        ### ⚡ Micropooling (key to speed)
        **An important feature that can cut runtime by an order of magnitude**

        - Groups similar cells into microclusters
        - Computation is done per cluster (using mean values)
        - Example: 10,000 cells → microcluster-size=10 reduces to about 1,000 clusters

        | Cells | Without micropooling | With micropooling (size=10) |
        |--------|------------------|---------------------------|
        | 1,000 | hours | tens of minutes |
        | 10,000 | more than a day | hours |

        **Recommended settings:**
        - Small (<500 cells): micropooling not needed
        - Medium (500-5,000 cells): microcluster-size = 5-10
        - Large (>5,000 cells): microcluster-size = 10-20, or use SEACells

        ### Output
        - **reactions.tsv**: Reaction penalty scores (lower = more likely active)
        - **Compass score**: Alignment of cell's metabolic program with reaction flux
        """)

    with st.form("compass_params_form"):
        col1, col2 = st.columns(2)

        with col1:
            species = st.radio(
                "Species:",
                ('mouse', 'human'),
                index=info['detected_species_idx'],
                help="Species for metabolic model selection"
            )

            # Show gene symbol format hint
            if species == "human":
                st.caption("Gene symbols: HGNC format (e.g., GAPDH, ACTB)")
            else:
                st.caption("Gene symbols: MGI format (e.g., Gapdh, Actb)")

        with col2:
            cpu_count = os.cpu_count() or 8
            num_processes = st.number_input(
                "Number of processes",
                min_value=1,
                max_value=cpu_count,
                value=8,
                help=f"Number of parallel processes (this system: {cpu_count} cores)\n\n"
                     f"**Approximate memory usage:**\n"
                     f"- RECON2: ~400-500 MB/process\n"
                     f"- Human1: ~500-700 MB/process\n\n"
                     f"Example: 8 processes need roughly 4-6 GB"
            )

        col1, col2 = st.columns(2)

        with col1:
            metabolic_model = st.selectbox(
                "Metabolic model",
                options=["Human1 (recommended)", "RECON2 (legacy)", "Mouse1"],
                index=0 if species == "human" else 2,
                help="Human1: latest, high quality (2020); RECON2: classic model with rich literature (2013)"
            )

        with col2:
            # Get base name from uploaded file
            uploaded_filename = st.session_state.get("compass_uploaded_file", "compass_result.h5ad")
            base_name = os.path.splitext(uploaded_filename)[0]

            output_prefix = st.text_input(
                "Output prefix",
                value=f"{base_name}.COMPASS",
                help="Prefix for output files (based on uploaded filename)"
            )

        # Speed optimization options
        st.subheader("⚡ Speed Optimization")

        col1, col2 = st.columns(2)

        with col1:
            use_micropooling = st.checkbox(
                "Enable Micropooling",
                value=False,
                help="Group similar cells to drastically reduce runtime"
            )

        with col2:
            if use_micropooling:
                microcluster_size = st.number_input(
                    "Microcluster size",
                    min_value=2,
                    max_value=100,
                    value=10,
                    help="Target cluster size"
                )
            else:
                microcluster_size = None

        # Micropooling warning about UMAP
        if use_micropooling:
            st.info("""
            **⚠️ Notes when using Micropooling:**
            - Results are output **per microcluster** (not per cell)
            - Direct overlay onto a UMAP is not possible
            - If you need cell-level visualization, disable Micropooling
            - The output file `micropools.tsv` gives the cell → microcluster mapping

            **💡 If you want to use SEACells:**
            - Build metacells beforehand with the metis **SEACells** tool
            - Feed the metacell h5ad file into COMPASS (with Micropooling disabled)
            - Results are output per metacell and can be visualized on the SEACells UMAP
            """)

        # Advanced options
        st.subheader("Advanced options")

        col1, col2 = st.columns(2)

        with col1:
            calc_metabolites = st.checkbox(
                "Calculate metabolite scores",
                value=False,
                help="Also calculate metabolite uptake/secretion scores (slower)"
            )

        with col2:
            test_mode = st.checkbox(
                "Test mode (subset of reactions)",
                value=False,
                help="Run on subset of reactions for quick testing"
            )

        col1, col2 = st.columns(2)

        with col1:
            lambda_value = st.number_input(
                "Lambda (information sharing)",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
                help="0 = independent processing (fast); >0 = share information across cells (0 recommended with Micropooling)"
            )

        with col2:
            select_subsystems = st.text_input(
                "Select subsystems (optional)",
                value="",
                help="Compute only specific pathways (comma-separated, e.g., Glycolysis,TCA cycle)"
            )

        st.markdown("---")

        submit_analysis = st.form_submit_button(
            "🧬 Run COMPASS Analysis",
            type="primary",
            disabled=not compass_available
        )

    # ========================================
    # Step 3: Run analysis
    # ========================================
    if submit_analysis:
        st.header("Step 3: Submit background job")
        try:
            import json as _json
            from datetime import datetime as _dt

            job_id = str(int(time.time()))
            job_dir = os.path.join(COMPASS_JOBS_DIR, job_id)
            os.makedirs(job_dir, exist_ok=True)

            # Move input h5ad into job_dir (hardlink on the same FS, copy on failure)
            src = st.session_state.compass_h5ad_path
            dst = os.path.join(job_dir, "input.h5ad")
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

            selected_layer = st.session_state.get(
                'compass_raw_layer_selection',
                st.session_state.get('compass_selected_layer',
                                     'adata.X → CPM normalize'))
            config = {
                "input_h5ad": dst,
                "selected_layer": selected_layer,
                "species": species,
                "metabolic_model": metabolic_model,
                "num_processes": int(num_processes),
                "use_micropooling": bool(use_micropooling),
                "microcluster_size": int(microcluster_size)
                if use_micropooling and microcluster_size else None,
                "lambda_value": float(lambda_value),
                "select_subsystems": select_subsystems,
                "calc_metabolites": bool(calc_metabolites),
                "test_mode": bool(test_mode),
                "output_prefix": output_prefix,
                "job_id": job_id,
                "created_at": _dt.now().isoformat(timespec="seconds"),
            }
            with open(os.path.join(job_dir, "config.json"), "w") as f:
                _json.dump(config, f, indent=2, ensure_ascii=False)
            with open(os.path.join(job_dir, "status.json"), "w") as f:
                _json.dump({"status": "queued", "step": "Waiting to start",
                            "progress_pct": 0, "started_at": None,
                            "finished_at": None, "error": None}, f, indent=2)
            log_file = open(os.path.join(job_dir, "nohup.out"), "w")
            subprocess.Popen(
                detached_prefix("compass-analysis") + [COMPASS_PYTHON, COMPASS_WORKER, job_dir],
                stdout=log_file, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            st.success(f"✅ COMPASS job submitted (ID: {job_id}). "
                       "Track progress in the Job Monitor below, and press "
                       "\"Load results\" when it finishes.")
            st.info("The computation continues even if you close the browser "
                    "(tens of minutes for hundreds of cells, hours for thousands).")
        except Exception as e:
            st.error(f"Job submission failed: {e}")
            st.exception(e)


else:
    st.info("👆 Upload an h5ad file to begin COMPASS analysis")

    # Show installation instructions
    st.markdown("""
    ### Getting Started

    1. **Install COMPASS:**
    ```bash
    pip install numpy
    pip install git+https://github.com/wagnerlab-berkeley/Compass.git
    ```

    2. **Get Gurobi license** (free for academic use):
       - Visit: https://www.gurobi.com/academia/academic-program-and-licenses/
       - Download license file
       - Register: `compass --set-license <PATH_TO_LICENSE>`

    3. **Prepare data:**
       - h5ad file with normalized gene expression (CPM/TPM)
       - Gene symbols: HGNC (human) or MGI (mouse)

    4. **Run analysis** and download reaction scores
    """)

# Footer
st.markdown("---")
st.markdown("""
**Reference:** Wagner, A., et al. (2021). Metabolic modeling of single Th17 cells reveals
regulators of autoimmunity. Cell, 184(16), 4168-4185.

**Documentation:** [COMPASS Docs](https://compass-wagnerlab.readthedocs.io/)
""")


# ========================================
# Step 3b: Job Monitor (results are loaded from here too)
# ========================================
st.header("Step 3b: Job Monitor")
_cm_auto = st.checkbox("Auto-refresh (10 sec)", value=False,
                       key="compass_auto_refresh")
if st.button("Refresh", key="compass_refresh"):
    st.rerun()

def _compass_load_json(path, default):
    import json as _json
    try:
        with open(path) as f:
            return _json.load(f)
    except Exception:
        return default

def _compass_load_results(jd, s, c):
    """Restore a finished job's results into session_state (rendered by the existing Step 4)"""
    penalties_df = pd.read_csv(s["reactions_tsv"], sep="\t", index_col=0)
    scores_df = pd.read_csv(s["scores_tsv"], sep="\t", index_col=0)
    st.session_state.compass_penalties = penalties_df
    st.session_state.compass_scores = scores_df
    st.session_state.compass_output_dir = s["output_dir"]
    st.session_state.compass_output_prefix = c.get("output_prefix",
                                                   "compass_result")
    st.session_state.compass_used_micropooling = bool(
        c.get("use_micropooling"))
    st.session_state.compass_microcluster_size = c.get("microcluster_size")
    # Point the input path at the in-job copy so the h5ad can be regenerated
    if os.path.isfile(c.get("input_h5ad", "")):
        st.session_state.compass_h5ad_path = c["input_h5ad"]
    if s.get("metabolites_tsv") and os.path.isfile(s["metabolites_tsv"]):
        st.session_state.compass_metabolites = pd.read_csv(
            s["metabolites_tsv"], sep="\t", index_col=0)
    st.session_state.compass_complete = True

@st.fragment(run_every=10 if _cm_auto else None)
def _compass_monitor():
    jobs = []
    if os.path.isdir(COMPASS_JOBS_DIR):
        for name in sorted(os.listdir(COMPASS_JOBS_DIR), reverse=True):
            jd = os.path.join(COMPASS_JOBS_DIR, name)
            if os.path.isdir(jd):
                jobs.append((
                    name, jd,
                    _compass_load_json(os.path.join(jd, "status.json"),
                                       {"status": "unknown", "step": "",
                                        "progress_pct": 0}),
                    _compass_load_json(os.path.join(jd, "config.json"), {}),
                ))
    if not jobs:
        st.info("No jobs found.")
    _colors = {"queued": "gray", "processing": "orange",
               "done": "green", "error": "red"}
    for name, jd, s, c in jobs:
        status_str = s.get("status", "unknown")
        col_id, col_st, col_info = st.columns([2, 2, 5])
        with col_id:
            st.markdown(f"**Job {name}**")
        with col_st:
            st.markdown(
                f":{_colors.get(status_str, 'gray')}[{status_str.upper()}]")
        with col_info:
            st.markdown(
                f"{c.get('species', '?')} / {c.get('metabolic_model', '?')}"
                f" / micropool={c.get('use_micropooling', False)}")
        st.progress(min(s.get("progress_pct", 0), 100) / 100,
                    text=s.get("step", ""))
        with st.expander("Details"):
            st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                        f"**Started:** {s.get('started_at', '-')}  \n"
                        f"**Finished:** {s.get('finished_at', '-')}")
            if s.get("command"):
                st.code(s["command"], language="bash")
            if s.get("error"):
                st.error(s["error"])
            if s.get("qc_png") and os.path.isfile(s["qc_png"]):
                st.image(s["qc_png"],
                         caption="Library size QC (before/after CPM)")
            if status_str == "done":
                if st.button("📥 Load results (show in Step 4)",
                             key=f"compass_load_{name}", type="primary"):
                    _compass_load_results(jd, s, c)
                    st.rerun(scope="app")
            log_path = os.path.join(jd, "compass_stdout.log")
            if os.path.exists(log_path) and \
                    st.button("Show COMPASS log", key=f"compass_log_{name}"):
                with open(log_path) as f:
                    lines = f.readlines()
                st.code("".join(lines[-60:]), language="text")
        st.markdown("---")

_compass_monitor()


# ========================================
# Step 4: Results and Download
# ========================================
if st.session_state.compass_complete:
    st.header("Step 4: Results")

    penalties_df = st.session_state.compass_penalties
    scores_df = st.session_state.compass_scores
    output_prefix = st.session_state.get("compass_output_prefix", "compass_result")

    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Raw reactions", len(penalties_df))
    with col2:
        st.metric("Filtered reactions", len(scores_df))
    with col3:
        st.metric("Cells", scores_df.shape[1])
    with col4:
        # Count reactions with high variation
        reaction_var = scores_df.var(axis=1)
        high_var_reactions = (reaction_var > reaction_var.median()).sum()
        st.metric("High variance", high_var_reactions)

    st.info("""
    **Score conversion**: `score = -log(penalty + 1)` has already been applied
    - **Higher score** = more active reaction
    - **Lower score** = less active reaction
    - Uninformative reactions (max-min < 1e-3) have been removed
    """)

    # Show top variable reactions
    st.subheader("Top variable reactions (by score)")

    reaction_stats = pd.DataFrame({
        'mean': scores_df.mean(axis=1),
        'std': scores_df.std(axis=1),
        'min': scores_df.min(axis=1),
        'max': scores_df.max(axis=1)
    })
    reaction_stats = reaction_stats.sort_values('std', ascending=False)

    st.dataframe(reaction_stats.head(50))

    # Reaction score distribution
    st.subheader("Score distribution")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Mean scores histogram
    axes[0].hist(scores_df.mean(axis=1), bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Mean COMPASS score')
    axes[0].set_ylabel('Number of reactions')
    axes[0].set_title('Distribution of mean reaction scores (higher = more active)')

    # Variance histogram
    axes[1].hist(scores_df.var(axis=1), bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Variance')
    axes[1].set_ylabel('Number of reactions')
    axes[1].set_title('Distribution of reaction score variance')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Preview data
    with st.expander("Preview reaction scores (converted)"):
        st.dataframe(scores_df.head(100))

    with st.expander("Preview raw penalties (original COMPASS output)"):
        st.dataframe(penalties_df.head(100))

    # Metabolites if available
    if 'compass_metabolites' in st.session_state:
        st.subheader("Metabolite scores")
        metabolites_df = st.session_state.compass_metabolites
        st.write(f"Metabolites analyzed: {len(metabolites_df)}")

        with st.expander("Preview metabolite scores"):
            st.dataframe(metabolites_df.head(50))

    # Download section
    st.subheader("Download results")

    # Create h5ad with COMPASS scores for SCALA
    st.markdown("#### h5ad for SCALA")
    st.markdown("""
    Download h5ad file with COMPASS scores. This file can be loaded in SCALA
    and analyzed like gene expression data (FeaturePlot, FindMarkers, etc.)
    """)

    # Check if micropooling was used
    used_micropooling = st.session_state.get('compass_used_micropooling', False)

    if used_micropooling:
        st.warning("""
        ⚠️ **Micropooling was used**

        Output is per microcluster. Generating the h5ad requires the following settings:
        - Selecting reductions (UMAP etc.) to aggregate
        - Selecting a cell type column (assigned by majority vote)
        """)

        st.info("""
        💡 **Alternative: SEACells**

        For more precise metacell generation, the **SEACells** app is also available.
        You can also apply COMPASS to metacell data generated with SEACells.
        """)

        # Load original adata to get available options
        original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

        # Get available reductions
        available_reductions = [k for k in original_adata.obsm.keys() if k.startswith('X_')]

        # Get available obs columns for cell type
        obs_columns = list(original_adata.obs.columns)

        with st.form("micropooling_h5ad_options"):
            st.markdown("##### Aggregation settings")

            # Select reductions to aggregate
            selected_reductions = st.multiselect(
                "Reductions to aggregate (coordinates are averaged)",
                available_reductions,
                default=[k for k in available_reductions if 'umap' in k.lower()][:1],
                help="Coordinates of the selected reductions are averaged per microcluster"
            )

            # Select cell type column
            celltype_col = st.selectbox(
                "Cell type column (assigned by majority vote)",
                obs_columns,
                index=0,
                help="Assigns the most frequent cell type within each microcluster"
            )

            generate_h5ad = st.form_submit_button("🔄 Generate h5ad", type="primary")

        if generate_h5ad:
            with st.spinner("Creating h5ad file with aggregation..."):
                try:
                    # Load microcluster assignments
                    microcluster_file = os.path.join(
                        st.session_state.compass_output_dir,
                        "microcluster_assignments.tsv"
                    )

                    if not os.path.exists(microcluster_file):
                        st.error("Microcluster assignments file not found.")
                        st.stop()

                    # Read microcluster assignments
                    microcluster_df = pd.read_csv(microcluster_file, sep='\t', index_col=0)

                    # Transpose scores_df: reactions×micropools → micropools×reactions
                    compass_matrix = scores_df.T

                    # Create aggregated obs
                    microcluster_ids = compass_matrix.index.tolist()

                    # Aggregate cell type by majority voting
                    new_obs = pd.DataFrame(index=microcluster_ids)

                    # Get cell to microcluster mapping
                    cell_to_cluster = microcluster_df.iloc[:, 0].to_dict()

                    # Group cells by microcluster
                    cluster_to_cells = {}
                    for cell, cluster in cell_to_cluster.items():
                        if cluster not in cluster_to_cells:
                            cluster_to_cells[cluster] = []
                        cluster_to_cells[cluster].append(cell)

                    # Assign cell type by majority voting
                    celltype_assignments = []
                    n_cells_list = []
                    for cluster_id in microcluster_ids:
                        cells_in_cluster = cluster_to_cells.get(cluster_id, [])
                        n_cells_list.append(len(cells_in_cluster))

                        if cells_in_cluster:
                            # Get cell types for cells in this cluster
                            cluster_celltypes = original_adata.obs.loc[
                                [c for c in cells_in_cluster if c in original_adata.obs_names],
                                celltype_col
                            ]
                            if len(cluster_celltypes) > 0:
                                # Majority voting
                                majority_type = cluster_celltypes.value_counts().idxmax()
                                celltype_assignments.append(majority_type)
                            else:
                                celltype_assignments.append("Unknown")
                        else:
                            celltype_assignments.append("Unknown")

                    new_obs[celltype_col] = celltype_assignments
                    new_obs['n_cells'] = n_cells_list

                    # Create new AnnData
                    compass_adata = ad.AnnData(
                        X=compass_matrix.values,
                        obs=new_obs,
                        var=pd.DataFrame(index=compass_matrix.columns)
                    )

                    # Add reaction statistics to var
                    compass_adata.var['mean_score'] = scores_df.loc[compass_matrix.columns].mean(axis=1).values
                    compass_adata.var['std_score'] = scores_df.loc[compass_matrix.columns].std(axis=1).values

                    # Aggregate reductions
                    for reduction_key in selected_reductions:
                        if reduction_key in original_adata.obsm:
                            # Get reduction coordinates
                            reduction_coords = pd.DataFrame(
                                original_adata.obsm[reduction_key],
                                index=original_adata.obs_names
                            )

                            # Aggregate by microcluster (mean)
                            aggregated_coords = []
                            for cluster_id in microcluster_ids:
                                cells_in_cluster = cluster_to_cells.get(cluster_id, [])
                                valid_cells = [c for c in cells_in_cluster if c in reduction_coords.index]

                                if valid_cells:
                                    mean_coord = reduction_coords.loc[valid_cells].mean().values
                                else:
                                    mean_coord = np.zeros(reduction_coords.shape[1])

                                aggregated_coords.append(mean_coord)

                            compass_adata.obsm[reduction_key] = np.array(aggregated_coords)

                    # Copy uns (unstructured annotations)
                    compass_adata.uns = original_adata.uns.copy()

                    # Save to temp file
                    compass_h5ad_path = os.path.join(compass_temp_dir, "compass_scores.h5ad")
                    compass_adata.write_h5ad(compass_h5ad_path)

                    st.session_state.compass_h5ad_result_path = compass_h5ad_path
                    st.success(f"""
                    ✅ **h5ad created (micropooled)**

                    - Microclusters: {len(microcluster_ids)}
                    - Reactions: {len(compass_matrix.columns)}
                    - Cell type column: {celltype_col}
                    - Aggregated reductions: {', '.join(selected_reductions) if selected_reductions else 'None'}
                    - uns: {len(compass_adata.uns)} items
                    """)

                except Exception as e:
                    st.error(f"Error creating h5ad: {e}")
                    st.exception(e)

    else:
        # Non-micropooling case: direct cell-level output
        if st.button("🔄 Generate h5ad with COMPASS scores"):
            with st.spinner("Creating h5ad file..."):
                try:
                    # Load original h5ad
                    original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

                    # Transpose scores_df: reactions×cells → cells×reactions
                    compass_matrix = scores_df.T

                    # Align cell order
                    common_cells = compass_matrix.index.intersection(original_adata.obs_names)
                    if len(common_cells) < len(compass_matrix):
                        st.warning(f"Some cells not found in original h5ad. Using {len(common_cells)} cells.")
                    compass_matrix = compass_matrix.loc[common_cells]

                    # Create new AnnData with COMPASS scores
                    compass_adata = ad.AnnData(
                        X=compass_matrix.values,
                        obs=original_adata[common_cells].obs.copy(),
                        var=pd.DataFrame(index=compass_matrix.columns)
                    )

                    # Add reaction statistics to var
                    compass_adata.var['mean_score'] = scores_df.loc[compass_matrix.columns].mean(axis=1).values
                    compass_adata.var['std_score'] = scores_df.loc[compass_matrix.columns].std(axis=1).values

                    # Copy ALL obsm (reductions) from original
                    for key in original_adata.obsm.keys():
                        compass_adata.obsm[key] = original_adata[common_cells].obsm[key]

                    # Copy obsp (pairwise annotations) if available
                    for key in original_adata.obsp.keys():
                        # Need to subset the sparse matrix
                        cell_indices = [original_adata.obs_names.get_loc(c) for c in common_cells]
                        compass_adata.obsp[key] = original_adata.obsp[key][cell_indices, :][:, cell_indices]

                    # Copy uns (unstructured annotations)
                    compass_adata.uns = original_adata.uns.copy()

                    # Save to temp file
                    compass_h5ad_path = os.path.join(compass_temp_dir, "compass_scores.h5ad")
                    compass_adata.write_h5ad(compass_h5ad_path)

                    # Show what was copied
                    copied_obsm = list(compass_adata.obsm.keys())
                    st.session_state.compass_h5ad_result_path = compass_h5ad_path
                    st.success(f"""
                    ✅ h5ad created: {len(common_cells)} cells × {len(compass_matrix.columns)} reactions

                    **Copied from original:**
                    - obsm (reductions): {', '.join(copied_obsm) if copied_obsm else 'None'}
                    - uns: {len(compass_adata.uns)} items
                    """)

                except Exception as e:
                    st.error(f"Error creating h5ad: {e}")
                    st.exception(e)

    # Download h5ad button
    if 'compass_h5ad_result_path' in st.session_state:
        with open(st.session_state.compass_h5ad_result_path, 'rb') as f:
            h5ad_bytes = f.read()
        st.download_button(
            label="⬇️ Download COMPASS h5ad (for SCALA)",
            data=h5ad_bytes,
            file_name=f"{output_prefix}.h5ad",
            mime="application/octet-stream",
            type="primary"
        )

    st.markdown("---")
    st.markdown("#### TSV files (includes compassR input files)")

    # Create ZIP with all files including compassR inputs
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Scores (converted)
        zf.writestr(f"{output_prefix}.scores.tsv", scores_df.to_csv(sep='\t'))
        # Penalties (raw)
        zf.writestr(f"{output_prefix}.penalties.tsv", penalties_df.to_csv(sep='\t'))
        # Statistics
        zf.writestr(f"{output_prefix}.statistics.tsv", reaction_stats.to_csv(sep='\t'))
        # Metabolites if available
        if 'compass_metabolites' in st.session_state:
            zf.writestr(f"{output_prefix}.metabolites.tsv",
                       st.session_state.compass_metabolites.to_csv(sep='\t'))

        # compassR input files
        try:
            # Load original h5ad for metadata
            original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

            # Load CPM-normalized h5ad for expression matrix
            prepared_h5ad_path = os.path.join(compass_temp_dir, "prepared_for_compass.h5ad")
            if os.path.exists(prepared_h5ad_path):
                prepared_adata = sc.read_h5ad(prepared_h5ad_path)
                use_prepared = True
            else:
                # Fallback to original if prepared doesn't exist
                prepared_adata = original_adata
                use_prepared = False

            # 1. cell_metadata.csv
            cell_metadata = original_adata.obs.copy()
            cell_metadata.index.name = 'cell_id'
            zf.writestr("compassR/cell_metadata.csv", cell_metadata.to_csv())

            # 2. reactions.tsv (scores aligned with cell IDs)
            common_cells = [c for c in cell_metadata.index if c in scores_df.columns]
            reactions_aligned = scores_df.loc[:, common_cells]
            zf.writestr("compassR/reactions.tsv", reactions_aligned.to_csv(sep='\t'))

            # 3. linear_gene_expression_matrix.tsv (genes × cells, CPM normalized)
            if hasattr(prepared_adata.X, 'toarray'):
                expr_matrix = pd.DataFrame(
                    prepared_adata.X.toarray().T,
                    index=prepared_adata.var_names,
                    columns=prepared_adata.obs_names
                )
            else:
                expr_matrix = pd.DataFrame(
                    prepared_adata.X.T,
                    index=prepared_adata.var_names,
                    columns=prepared_adata.obs_names
                )
            zf.writestr("compassR/linear_gene_expression_matrix.tsv", expr_matrix.to_csv(sep='\t'))

            compassr_included = True
            if use_prepared:
                del prepared_adata
            del original_adata
        except Exception as e:
            st.warning(f"Error generating compassR files: {e}")
            compassr_included = False

    zip_buffer.seek(0)

    st.download_button(
        label="📦 Download all files (ZIP)",
        data=zip_buffer.getvalue(),
        file_name=f"{output_prefix}.zip",
        mime="application/zip",
        type="primary"
    )

    st.markdown("**ZIP contains:**")
    st.markdown(f"""
    - `{output_prefix}.scores.tsv` - converted scores (higher = more active)
    - `{output_prefix}.penalties.tsv` - raw penalty values
    - `{output_prefix}.statistics.tsv` - per-reaction statistics
    """ + (f"- `{output_prefix}.metabolites.tsv` - metabolite scores\n" if 'compass_metabolites' in st.session_state else "") + """
    - `compassR/cell_metadata.csv` - cell metadata (for compassR)
    - `compassR/reactions.tsv` - reaction scores (for compassR)
    - `compassR/linear_gene_expression_matrix.tsv` - gene expression matrix, **CPM normalized** (for compassR)
    """)

    # Individual file downloads
    with st.expander("Individual file downloads"):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.download_button(
                label="⬇️ scores.tsv",
                data=scores_df.to_csv(sep='\t'),
                file_name=f"{output_prefix}.scores.tsv",
                mime="text/tab-separated-values"
            )

        with col2:
            st.download_button(
                label="⬇️ penalties.tsv",
                data=penalties_df.to_csv(sep='\t'),
                file_name=f"{output_prefix}.penalties.tsv",
                mime="text/tab-separated-values"
            )

        with col3:
            st.download_button(
                label="⬇️ statistics.tsv",
                data=reaction_stats.to_csv(sep='\t'),
                file_name=f"{output_prefix}.statistics.tsv",
                mime="text/tab-separated-values"
            )

        with col4:
            if 'compass_metabolites' in st.session_state:
                st.download_button(
                    label="⬇️ metabolites.tsv",
                    data=st.session_state.compass_metabolites.to_csv(sep='\t'),
                    file_name=f"{output_prefix}.metabolites.tsv",
                    mime="text/tab-separated-values"
                )

    # Usage instructions
    st.markdown("""
    ---
    ### Interpreting Results

    **About the score conversion:**
    - The original COMPASS output is a "penalty" (lower = more active)
    - This tool has already converted it with `-log(penalty + 1)`
    - **Higher score** = more active reaction
    - **Lower score** = less active reaction

    ### Using COMPASS h5ad in SCALA

    **Step 1: Load h5ad**
    1. Go to SCALA → FILE → h5ad file (anndata) tab
    2. Upload or select the COMPASS h5ad file
    3. **Do NOT check "Load X as counts"** (scores are already normalized)
    4. Click "Load Anndata object"

    **Step 2: Visualize reaction activity**
    - **FeaturePlot**: Enter reaction name (e.g., "HEX1", "PFK") to visualize on UMAP
    - **VlnPlot**: Compare reaction scores across clusters
    - **DotPlot**: Overview of multiple reactions across clusters
    - **Higher score** = redder color = more active

    **Step 3: Find differentially active reactions**
    - **FindMarkers**: Identify reactions with different activity between clusters
    - **Positive log2FC** = reactions more active in that cluster
    - Results show reactions (not genes) with differential metabolic activity

    **Step 4: Downstream analysis**
    - **Heatmap**: Visualize reaction patterns across cells/clusters
    - **Correlation**: Correlate reaction scores with metadata
    - Export results for pathway mapping

    **Note:** Reactions are treated as "genes" in SCALA. Do NOT run NormalizeData
    on COMPASS data (already processed scores).

    ### Using COMPASS h5ad in cellxgene

    COMPASS h5ad files are compatible with cellxgene viewer:
    ```bash
    cellxgene launch compass_scores.h5ad
    ```
    - Reactions appear as "genes" in the gene search
    - UMAP/tSNE embeddings are preserved from original data
    - Color cells by reaction activity scores (higher = more active)

    ### Using compassR (R package)

    The files in the `compassR/` folder of the ZIP can be analyzed in R.

    ```r
    library(compassR)

    # Initialize settings
    settings <- CompassSettings(
        user_data_directory = "path/to/compassR/",
        cell_id_col_name = "cell_id",
        gene_id_col_name = "HGNC.symbol"  # human
        # gene_id_col_name = "MGI.symbol"  # mouse
    )

    # Load data
    data <- CompassData(settings)

    # Create analyzer
    analyzer <- CompassAnalyzer(data)

    # Wilcoxon test between groups
    results <- analyzer$conduct_wilcoxon_test(
        group_column = "cond",  # group column name in the metadata
        group1 = "CTRL",
        group2 = "HFD"
    )

    # View top differential reactions
    head(results[order(results$p_value), ])
    ```

    **Note:** compassR is slated for deprecation; analysis in Python is recommended.

    ### Resources
    - [Virtual Metabolic Human](https://www.vmh.life/) - RECON2 reaction information
    - [Metabolic Atlas](https://metabolicatlas.org/) - Human1/Mouse1 models
    - [COMPASS Postprocessing](https://yoseflab.github.io/Compass/Compass-Postprocessing-Tutorial.html) - Score conversion
    - [compassR GitHub](https://github.com/YosefLab/compassR) - R package (deprecated)
    """)
