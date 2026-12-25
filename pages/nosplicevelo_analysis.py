"""
noSpliceVelo Analysis (Background Job version)
RNA velocity inference without unspliced/spliced separation

Runs noSpliceVelo as a background job so the browser tab can be closed.
Reference: https://github.com/Tarun-Mahajan/noSpliceVelo
"""

import streamlit as st

st.set_page_config(
    page_title="noSpliceVelo Analysis",
    page_icon="🔮",
    layout="wide"
)

import scanpy as sc
import numpy as np
import os
import json
import subprocess
from metis_detach import detached_prefix
import time
from pathlib import Path
from datetime import datetime
from helper_func import (clear_old_directories, server_file_browser,
                         server_file_tree_browser, SCALA_PF_ROOT, NGS_ROOT_DIR)

# =============================================================================
#  Job infrastructure constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "nosplicevelo_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "nosplicevelo_worker.py")
PYTHON_PATH = os.path.join(str(Path.home()), "anaconda3", "envs", "shiny", "bin", "python3")

DEFAULT_NOSPLICEVELO_PYTHON = str(Path.home() / "anaconda3" / "envs" / "nosplicevelo_env" / "bin" / "python")

STATUS_COLORS = {
    "queued": "gray",
    "processing": "blue",
    "done": "green",
    "error": "red",
}

os.makedirs(JOBS_DIR, exist_ok=True)


# =============================================================================
#  Job management helpers
# =============================================================================

def load_job_status(job_dir):
    path = os.path.join(job_dir, "status.json")
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {"status": "unknown"}


def load_job_config(job_dir):
    path = os.path.join(job_dir, "config.json")
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def get_all_jobs():
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        job_dir = os.path.join(JOBS_DIR, name)
        if os.path.isdir(job_dir):
            status = load_job_status(job_dir)
            config = load_job_config(job_dir)
            jobs.append({"name": name, "dir": job_dir, "status": status, "config": config})
    jobs.sort(key=lambda x: x["name"], reverse=True)
    return jobs


def submit_job(config, input_h5ad_path):
    """Create job_dir, copy h5ad, write config/status, launch worker."""
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    # Copy h5ad to job directory
    import shutil
    h5ad_dest = os.path.join(job_dir, "input.h5ad")
    shutil.copy2(input_h5ad_path, h5ad_dest)

    # Save config
    config["job_id"] = job_id
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # Initial status
    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({
            "status": "queued", "step": "Waiting to start",
            "progress_pct": 0, "started_at": None, "finished_at": None, "error": None,
        }, f, indent=2)

    # Launch worker (detached)
    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    subprocess.Popen(
        detached_prefix("nosplicevelo-analysis") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
    )
    return job_id


# =============================================================================
#  Tab 1: New Analysis
# =============================================================================

def render_analysis_tab():
    st.header("New Analysis")

    st.info("""
    **Input data requirements:**
    - h5ad file (standard scRNA-seq count data)
    - spliced/unspliced layers are **NOT required**
    - Cluster/cell type annotations are required
    """)

    # --- Data source selection ---
    source = st.radio(
        "Data source",
        ["Upload h5ad file", "Server file browser"],
        key="nsv_data_source",
        horizontal=True,
    )

    input_path = None
    original_name = None

    if source == "Upload h5ad file":
        uploaded_file = st.file_uploader(
            "Upload h5ad file",
            type=["h5ad"],
            help="AnnData file with count matrix and cell annotations",
            key="nsv_upload",
        )
        if uploaded_file is not None:
            # Save to a temp location for loading
            import tempfile
            temp_dir = os.path.join(JOBS_DIR, "_upload_tmp")
            os.makedirs(temp_dir, exist_ok=True)
            input_path = os.path.join(temp_dir, uploaded_file.name)
            with open(input_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            original_name = uploaded_file.name
    else:
        server_path = server_file_browser(
            label="Select h5ad file",
            root_dir=NGS_ROOT_DIR,
            file_extensions=(".h5ad",),
            key_prefix="nsv_server",
            multiple=False,
        )
        if server_path and os.path.isfile(server_path):
            input_path = server_path
            original_name = os.path.basename(server_path)

    if input_path is None or not os.path.exists(input_path):
        st.markdown("---")
        st.markdown("""
        ### Advantages of noSpliceVelo

        | Feature | scVelo | noSpliceVelo |
        |------|--------|--------------|
        | Input data | spliced + unspliced | count data only |
        | loom file | required | **not required** |
        | Principle | transcriptional dynamics model | variance-mean relationship |
        """)
        return

    # --- Load & preview ---
    cache_key = f"nsv_adata_{input_path}"
    if cache_key not in st.session_state:
        with st.spinner("Loading data..."):
            st.session_state[cache_key] = sc.read_h5ad(input_path)
    adata = st.session_state[cache_key]

    st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Layers")
        if adata.layers:
            for layer in list(adata.layers.keys())[:10]:
                st.write(f"- {layer}")
        else:
            st.write("- X (main matrix)")
    with col2:
        st.subheader("Embeddings")
        embeddings = [k for k in adata.obsm.keys() if k.startswith("X_")]
        for emb in embeddings[:5]:
            st.write(f"- {emb}")
        if not embeddings:
            st.warning("No embeddings (will be computed)")
    with col3:
        st.subheader("Metadata")
        categorical_cols = [c for c in adata.obs.columns
                            if adata.obs[c].dtype.name == 'category' or
                            adata.obs[c].dtype == 'object']
        for c in categorical_cols[:10]:
            st.write(f"- {c}")
        if not categorical_cols:
            st.warning("No categorical columns")

    # --- Settings ---
    st.header("Settings")

    cluster_cols = [c for c in adata.obs.columns
                    if adata.obs[c].dtype.name == 'category' or
                    adata.obs[c].dtype == 'object']
    if not cluster_cols:
        st.error("No categorical columns found for cell type labels.")
        return

    priority_names = ['celltype', 'cell_type', 'leiden', 'louvain', 'clusters', 'seurat_clusters']
    default_col = cluster_cols[0]
    for name in priority_names:
        if name in cluster_cols:
            default_col = name
            break

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Basic Settings")

        label_col = st.selectbox(
            "Cell type/cluster column (required)",
            cluster_cols,
            index=cluster_cols.index(default_col) if default_col in cluster_cols else 0,
            help="Column containing cell type or cluster annotations",
            key="nsv_label_col",
        )
        unique_labels = adata.obs[label_col].unique()
        st.info(f"Found {len(unique_labels)} unique labels")

        n_top_genes = st.number_input(
            "Number of HVGs", value=2000, min_value=500, max_value=5000, step=500,
            key="nsv_n_top_genes",
        )

        st.subheader("Computation Device")
        from gpu_utils import render_simple_gpu_selector
        gpu_value = render_simple_gpu_selector(key_prefix="nosplicevelo")

    with col2:
        st.subheader("Model Parameters")

        n_hidden = st.number_input(
            "Hidden layer dimension", value=128, min_value=32, max_value=512, step=32,
            key="nsv_n_hidden",
        )
        n_latent = st.number_input(
            "Latent dimension", value=10, min_value=5, max_value=50, step=5,
            key="nsv_n_latent",
        )
        tmax = st.number_input(
            "Maximum time (tmax)", value=24.0, min_value=1.0, max_value=100.0, step=1.0,
            key="nsv_tmax",
        )

        st.subheader("Training")
        with st.expander("Training Parameters", expanded=False):
            batch_size = st.number_input(
                "Batch size", value=512, min_value=64, max_value=2048, step=64,
                key="nsv_batch_size",
            )
            scvi_epochs = st.number_input(
                "Stage 1 max epochs (SCVIModified)", value=10000, min_value=1000, max_value=50000, step=1000,
                key="nsv_scvi_epochs",
            )
            velo_epochs = st.number_input(
                "Stage 2 max epochs (noSpliceVelo)", value=100000, min_value=10000, max_value=500000, step=10000,
                key="nsv_velo_epochs",
            )
            early_patience = st.number_input(
                "Stage 1 early stopping patience", value=100, min_value=10, max_value=500, step=10,
                key="nsv_early_patience",
            )
            velo_patience = st.number_input(
                "Stage 2 early stopping patience", value=1500, min_value=100, max_value=5000, step=100,
                key="nsv_velo_patience",
            )

    # --- Save directory ---
    st.header("Output")
    if source == "Server file browser":
        default_save_dir = os.path.dirname(input_path)
    else:
        default_save_dir = ""
    save_dir = st.text_input(
        "Save directory (server path, optional)",
        value=default_save_dir,
        help="If set, the output h5ad will be copied here upon completion. Leave empty for download-only.",
        key="nsv_save_dir",
    )

    # Output filename
    if original_name and original_name.endswith('.h5ad'):
        default_output = original_name[:-5] + ".noSpliceVelo.h5ad"
    elif original_name:
        default_output = original_name + ".noSpliceVelo.h5ad"
    else:
        default_output = "output.noSpliceVelo.h5ad"
    output_filename = st.text_input("Output filename", value=default_output, key="nsv_output_filename")

    # --- noSpliceVelo environment ---
    nosplicevelo_python = st.text_input(
        "noSpliceVelo Python path",
        value=DEFAULT_NOSPLICEVELO_PYTHON,
        key="nsv_python_path",
        help="Path to Python interpreter in noSpliceVelo conda environment",
    )

    # --- Summary ---
    device_str = "CPU" if gpu_value == -1 else f"GPU:{gpu_value}"
    st.info(f"""
    **Configuration Summary:**
    - Cells: {adata.n_obs:,} / Genes: {adata.n_vars:,} (filter to {n_top_genes} HVGs)
    - Label column: {label_col} / Device: {device_str}
    - Training: Stage1 {scvi_epochs:,} epochs + Stage2 {velo_epochs:,} epochs
    """)

    # --- Submit ---
    if st.button("Run (Background)", type="primary", key="nsv_run"):
        if not os.path.exists(nosplicevelo_python):
            st.error(f"noSpliceVelo Python not found: {nosplicevelo_python}")
            return

        config = {
            "input_file": input_path,
            "save_dir": save_dir,
            "output_filename": output_filename,
            "nosplicevelo_python": nosplicevelo_python,
            "label": label_col,
            "gpu": gpu_value,
            "n_top_genes": n_top_genes,
            "n_hidden": n_hidden,
            "n_latent": n_latent,
            "tmax": tmax,
            "batch_size": batch_size,
            "scvi_epochs": scvi_epochs,
            "velo_epochs": velo_epochs,
            "early_patience": early_patience,
            "velo_patience": velo_patience,
        }

        job_id = submit_job(config, input_path)
        st.success(f"Job submitted: {job_id}")
        st.info("Switch to the **Job Monitor** tab to track progress. You can close the browser tab safely.")


# =============================================================================
#  Tab 2: Job Monitor
# =============================================================================

def render_monitor_tab():
    st.subheader("Job Monitor")

    clear_old_directories(JOBS_DIR, date=7)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False, key="nsv_auto_refresh")

    if st.button("Refresh", key="nsv_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _monitor_fragment():
        jobs = get_all_jobs()

        if not jobs:
            st.info("No jobs found.")
            return

        for job in jobs:
            s = job["status"]
            c = job["config"]
            status_str = s.get("status", "unknown")
            color = STATUS_COLORS.get(status_str, "gray")

            col_id, col_status, col_info = st.columns([2, 2, 4])
            with col_id:
                fname = c.get("output_filename", job["name"])
                st.markdown(f"**{fname}**")
            with col_status:
                st.markdown(f":{color}[{status_str.upper()}]")
            with col_info:
                device = "CPU" if c.get("gpu", -1) == -1 else f"GPU:{c.get('gpu')}"
                label = c.get("label", "?")
                st.markdown(f"{label} / {device}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Job ID:** {job['name']}")
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Input:** {c.get('input_file', '?')}")
                st.markdown(f"**Save dir:** {c.get('save_dir', 'N/A')}")
                st.markdown(f"**HVGs:** {c.get('n_top_genes', '?')} / **Batch:** {c.get('batch_size', '?')}")
                st.markdown(f"**Epochs:** Stage1={c.get('scvi_epochs', '?')} / Stage2={c.get('velo_epochs', '?')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                # Show log
                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"nsv_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

                # Download button for completed jobs
                if status_str == "done":
                    output_path = os.path.join(job["dir"], "output.h5ad")
                    if os.path.exists(output_path):
                        fname_dl = c.get("output_filename", "output.noSpliceVelo.h5ad")
                        with open(output_path, "rb") as f:
                            st.download_button(
                                label=f"Download {fname_dl}",
                                data=f.read(),
                                file_name=fname_dl,
                                mime="application/octet-stream",
                                key=f"nsv_dl_{job['name']}",
                            )

                        # Load into session state for Results tab
                        if st.button("Load into Results tab", key=f"nsv_load_{job['name']}"):
                            st.session_state.nsv_result_path = output_path
                            st.session_state.nsv_result_job = job["name"]
                            st.session_state.nsv_result_config = c
                            st.success("Loaded. Switch to **Results** tab.")

    _monitor_fragment()


# =============================================================================
#  Tab 3: Results
# =============================================================================

def render_results_tab():
    st.subheader("Results Viewer")

    # Source selection
    result_source = st.radio(
        "Result source",
        ["From Job Monitor", "Upload h5ad"],
        key="nsv_result_source",
        horizontal=True,
    )

    result_adata = None
    result_label = ""

    if result_source == "Upload h5ad":
        uploaded = st.file_uploader(
            "Upload noSpliceVelo result h5ad",
            type=["h5ad"],
            key="nsv_result_upload",
        )
        if uploaded is not None:
            with st.spinner("Loading..."):
                import tempfile
                tmp = os.path.join(JOBS_DIR, "_result_tmp")
                os.makedirs(tmp, exist_ok=True)
                tmp_path = os.path.join(tmp, uploaded.name)
                with open(tmp_path, "wb") as f:
                    f.write(uploaded.getvalue())
                result_adata = sc.read_h5ad(tmp_path)
                result_label = uploaded.name
        else:
            _srv_h5ad = server_file_tree_browser(
                label="Or select an h5ad from the server (SCALA Personal Folders)",
                root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                key_prefix="nsv_res", multiple=False)
            if _srv_h5ad:
                with st.spinner("Loading..."):
                    result_adata = sc.read_h5ad(_srv_h5ad)
                    result_label = os.path.basename(_srv_h5ad)
    else:
        # From Job Monitor
        if "nsv_result_path" in st.session_state:
            path = st.session_state.nsv_result_path
            if os.path.exists(path):
                with st.spinner("Loading result..."):
                    result_adata = sc.read_h5ad(path)
                config = st.session_state.get("nsv_result_config", {})
                result_label = config.get("output_filename", os.path.basename(path))
            else:
                st.warning("Result file no longer exists.")
        else:
            # Also check for latest done job
            jobs = get_all_jobs()
            done_jobs = [j for j in jobs if j["status"].get("status") == "done"]
            if done_jobs:
                latest = done_jobs[0]
                output_path = os.path.join(latest["dir"], "output.h5ad")
                if os.path.exists(output_path):
                    st.info(f"Latest completed job: {latest['name']}")
                    if st.button("Load latest result", key="nsv_load_latest"):
                        st.session_state.nsv_result_path = output_path
                        st.session_state.nsv_result_job = latest["name"]
                        st.session_state.nsv_result_config = latest["config"]
                        st.rerun()

            if result_adata is None:
                st.info("Load results from the **Job Monitor** tab, or upload an h5ad file.")
                return

    if result_adata is None:
        return

    # --- Display result summary ---
    st.success(f"Loaded: {result_label}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cells", result_adata.n_obs)
        st.metric("Genes", result_adata.n_vars)
    with col2:
        st.write("**Layers:**")
        for layer in result_adata.layers.keys():
            marker = " (velocity)" if 'velocity' in layer.lower() else ""
            st.write(f"- {layer}{marker}")
    with col3:
        st.write("**Computed:**")
        if 'velocity_pseudotime' in result_adata.obs:
            st.write("- Velocity pseudotime")
        if 'velocity_confidence' in result_adata.obs:
            st.write("- Velocity confidence")
        if 'X_umap' in result_adata.obsm:
            st.write("- UMAP embedding")
        if 'X_latent' in result_adata.obsm:
            st.write("- Latent representation")

    # Download
    if result_source == "From Job Monitor" and "nsv_result_path" in st.session_state:
        path = st.session_state.nsv_result_path
        if os.path.exists(path):
            config = st.session_state.get("nsv_result_config", {})
            fname = config.get("output_filename", "output.noSpliceVelo.h5ad")
            with open(path, "rb") as f:
                st.download_button(
                    label=f"Download {fname}",
                    data=f.read(),
                    file_name=fname,
                    mime="application/octet-stream",
                    key="nsv_result_dl",
                )

    st.info("""
    **Result contains:**
    - `velocity`: noSpliceVelo velocity estimates
    - `velocity_nosplicevelo`: Copy of velocity
    - `mu_nosplicevelo`: Mean expression estimates
    - `velocity_graph`: Velocity transition matrix
    - `velocity_pseudotime`: Pseudotime estimates

    **Next steps:**
    - Load in **scVelo visualization** to visualize velocity streams
    - Compare with scVelo/UniTVelo results if available
    """)


# =============================================================================
#  Entry point
# =============================================================================

if __name__ == "__main__":
    st.title("🔮 noSpliceVelo Analysis")

    st.markdown("""
    **RNA velocity inference without unspliced/spliced transcript separation**

    noSpliceVelo estimates RNA velocity without separating spliced/unspliced transcripts.
    It runs as a background job, so processing continues even if you close the browser.
    """)

    # Sidebar
    with st.sidebar:
        st.header("About noSpliceVelo")
        st.markdown("""
        **Principle:**
        Variance always leads and mean follows
        in gene expression dynamics.

        **Advantages:**
        - No loom file needed
        - Works with standard scRNA-seq
        - Background job (browser can be closed)
        - Deep learning based
        """)

    # Tabs
    tab_analysis, tab_monitor, tab_results = st.tabs(["New Analysis", "Job Monitor", "Results"])

    with tab_analysis:
        render_analysis_tab()

    with tab_monitor:
        render_monitor_tab()

    with tab_results:
        render_results_tab()
