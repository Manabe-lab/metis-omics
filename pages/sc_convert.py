"""
scRNA-seq Format Conversion
Seurat RDS/qs/qs2 → h5ad conversion using R subprocess + Python native AnnData
Based on SCALA's seurat2ann() extraction logic.
"""

import streamlit as st
import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse
import os
import sys
import tempfile
import subprocess
import shutil
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import (server_h5ad_selector, server_h5ad_saver,
                          share_adata, H5AD_DIRECTORIES)

st.set_page_config(page_title="Format Conversion", page_icon="🔄", layout="wide")
st.title("scRNA-seq Format Conversion")
st.caption("Convert Seurat RDS/qs/qs2 files to h5ad (based on SCALA conversion logic).")

# Path to R conversion script
SCRIPT_DIR = os.path.join(os.path.dirname(__file__), '..', 'scripts')
R_SCRIPT = os.path.join(SCRIPT_DIR, 'seurat2h5ad_export.R')


def _find_rscript():
    """Find Rscript executable, preferring the same env as Python."""
    # 1st priority: Rscript next to current Python executable
    py_bin = os.path.dirname(sys.executable)
    sibling = os.path.join(py_bin, 'Rscript')
    if os.path.isfile(sibling):
        return sibling
    # 2nd: CONDA_PREFIX
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    if conda_prefix:
        conda_rscript = os.path.join(conda_prefix, 'bin', 'Rscript')
        if os.path.isfile(conda_rscript):
            return conda_rscript
    # 3rd: system
    found = shutil.which('Rscript')
    if found:
        return found
    return None


def _assemble_anndata(export_dir):
    """Assemble AnnData from R-exported intermediate files."""
    # Read manifest
    manifest_path = os.path.join(export_dir, 'manifest.tsv')
    manifest = pd.read_csv(manifest_path, sep='\t')

    # Read X matrix (cells x genes, Matrix Market)
    X = scipy.io.mmread(os.path.join(export_dir, 'X.mtx'))
    X = scipy.sparse.csr_matrix(X)

    # Read cell and gene names
    with open(os.path.join(export_dir, 'X_cells.txt')) as f:
        cells = [line.strip() for line in f]
    with open(os.path.join(export_dir, 'X_genes.txt')) as f:
        genes = [line.strip() for line in f]

    # Read obs (cell metadata)
    obs = pd.read_csv(os.path.join(export_dir, 'obs.tsv'), sep='\t',
                       index_col=0)
    # Ensure index matches X
    obs = obs.loc[cells]

    # Read var (gene metadata)
    var = pd.read_csv(os.path.join(export_dir, 'var.tsv'), sep='\t',
                       index_col=0)
    var = var.loc[genes]

    # Create AnnData
    adata = ad.AnnData(X=X, obs=obs, var=var)

    # Read obsm (embeddings)
    obsm_files = manifest[manifest['type'] == 'obsm']['file'].tolist()
    for fname in obsm_files:
        # Extract key name: obsm_X_pca.tsv -> X_pca
        key = fname.replace('obsm_', '').replace('.tsv', '')
        emb = pd.read_csv(os.path.join(export_dir, fname), sep='\t',
                           index_col=0)
        # Align to adata.obs index
        emb = emb.loc[adata.obs_names]
        adata.obsm[key] = emb.values

    # Read raw counts if available
    if 'raw_X' in manifest['type'].values:
        raw_X = scipy.io.mmread(os.path.join(export_dir, 'raw_X.mtx'))
        raw_X = scipy.sparse.csr_matrix(raw_X)
        adata.layers['counts'] = raw_X
        # Set raw: create a temporary AnnData with counts as X
        adata_raw = ad.AnnData(X=raw_X, obs=adata.obs, var=adata.var)
        adata.raw = adata_raw

    # Read obsp (neighbor graphs) if available
    obsp_files = manifest[manifest['type'] == 'obsp']['file'].tolist()
    for fname in obsp_files:
        key = fname.replace('obsp_', '').replace('.mtx', '')
        mat = scipy.io.mmread(os.path.join(export_dir, fname))
        adata.obsp[key] = scipy.sparse.csr_matrix(mat)

    return adata


def _server_seurat_selector(prefix=""):
    """Server-side Seurat file selector (RDS/qs/qs2)."""
    base_key = f'{prefix}_srv'

    available_dirs = {k: v for k, v in H5AD_DIRECTORIES.items()
                      if os.path.isdir(v)}
    if not available_dirs:
        st.warning("No available server directories.")
        return None

    base_name = st.selectbox("Directory", list(available_dirs.keys()),
                             key=f'{base_key}_base')
    base_path = available_dirs[base_name]

    # Subdirectory navigation
    cur_key = f'{base_key}_cur'
    if cur_key not in st.session_state or \
       not st.session_state[cur_key].startswith(base_path):
        st.session_state[cur_key] = base_path
    cur_path = st.session_state[cur_key]

    if not os.path.isdir(cur_path):
        st.session_state[cur_key] = base_path
        cur_path = base_path

    try:
        subdirs = sorted([d for d in os.listdir(cur_path)
                          if os.path.isdir(os.path.join(cur_path, d))
                          and not d.startswith('.')])
    except PermissionError:
        st.warning("Permission denied.")
        return None

    choices = ["(Current folder)"]
    if cur_path != base_path:
        choices.append("..")
    choices.extend(subdirs)

    nav = st.selectbox("Folder", choices, key=f'{base_key}_nav')
    if nav == ".." and cur_path != base_path:
        st.session_state[cur_key] = os.path.dirname(cur_path)
        st.rerun()
    elif nav not in ("(Current folder)", ".."):
        st.session_state[cur_key] = os.path.join(cur_path, nav)
        st.rerun()

    rel = cur_path.replace(base_path, "") or "/"
    st.caption(f"📂 {base_name}{rel}")

    # Seurat file listing (rds, qs, qs2)
    SEURAT_EXTS = ('.rds', '.qs', '.qs2')
    try:
        seurat_files = sorted([f for f in os.listdir(cur_path)
                               if f.lower().endswith(SEURAT_EXTS)])
    except PermissionError:
        st.warning("Cannot list files.")
        return None

    if not seurat_files:
        st.info("No RDS/qs/qs2 files in this folder.")
        return None

    file_labels = []
    for f in seurat_files:
        fp = os.path.join(cur_path, f)
        size_mb = os.path.getsize(fp) / (1024 * 1024)
        file_labels.append(f"{f}  ({size_mb:.0f} MB)")

    sel_idx = st.selectbox("Seurat file", range(len(seurat_files)),
                           format_func=lambda i: file_labels[i],
                           key=f'{base_key}_file')
    return os.path.join(cur_path, seurat_files[sel_idx])


# ============================================================
# Check Rscript availability
# ============================================================
rscript_path = _find_rscript()
if not rscript_path:
    st.error("Rscript not found. Please make sure R is installed.")
    st.stop()

if not os.path.isfile(R_SCRIPT):
    st.error(f"Conversion script not found: {R_SCRIPT}")
    st.stop()

# ============================================================
# File source selection
# ============================================================
st.subheader("Seurat RDS / qs / qs2 → h5ad")

source = st.radio("File source", ["Upload", "Load from server"],
                  horizontal=True, key="convert_source")

input_path = None
source_name = None

if source == "Upload":
    uploaded = st.file_uploader(
        "RDS / qs / qs2 file",
        type=['rds', 'qs', 'qs2'],
        key="convert_upload",
    )
    if uploaded is not None:
        # Save to temp file
        ext = uploaded.name.rsplit('.', 1)[-1].lower()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f'.{ext}')
        tmp.write(uploaded.getvalue())
        tmp.close()
        input_path = tmp.name
        source_name = uploaded.name
        st.session_state['convert_tmp_input'] = input_path
    elif 'convert_tmp_input' in st.session_state:
        # Clean up previous temp
        if os.path.exists(st.session_state['convert_tmp_input']):
            os.unlink(st.session_state['convert_tmp_input'])
        del st.session_state['convert_tmp_input']

else:  # Load from server
    path = _server_seurat_selector(prefix="convert")
    if path is not None:
        input_path = path
        source_name = os.path.basename(path)

if input_path is None:
    st.info("Please select a file to convert.")
    st.stop()

st.write(f"**Input file:** {source_name}")

# ============================================================
# Conversion options
# ============================================================
col1, col2, col3 = st.columns(3)
with col1:
    assay = st.text_input("Assay name", value="RNA",
                          help="Assay name of the Seurat object")
with col2:
    main_layer = st.selectbox("Main layer", ["data", "counts", "scale.data"],
                              help="data: normalized, counts: raw counts")
with col3:
    export_graphs = st.checkbox(
        "Export neighbor graphs",
        value=False,
        help="Save SNN/kNN graphs to obsp. "
             "Not needed if you plan to recompute.",
    )

# ============================================================
# Run conversion
# ============================================================
st.divider()

if st.button("Run Conversion", type="primary", key="run_convert"):
    t_start = time.time()

    # Create temp dir for intermediate files
    export_dir = tempfile.mkdtemp(prefix="seurat2h5ad_")

    try:
        # Step 1: Run R script
        with st.spinner("Loading and extracting Seurat object in R..."):
            cmd = [rscript_path, R_SCRIPT, input_path, export_dir,
                   assay, main_layer,
                   "true" if export_graphs else "false"]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600,
            )

        if result.returncode != 0:
            st.error("R script error:")
            st.code(result.stderr, language="text")
            st.stop()

        # Show R output
        with st.expander("R output log", expanded=False):
            st.code(result.stdout, language="text")

        # Step 2: Assemble AnnData from intermediate files
        with st.spinner("Assembling AnnData in Python..."):
            adata = _assemble_anndata(export_dir)

        elapsed = time.time() - t_start
        st.success(f"Conversion complete: {adata.n_obs} cells, {adata.n_vars} genes "
                   f"({elapsed:.1f}s)")

        # Show summary
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.write(f"**Cells:** {adata.n_obs}")
            st.write(f"**Genes:** {adata.n_vars}")
            st.write(f"**Metadata columns:** {len(adata.obs.columns)}")
        with col_s2:
            if adata.obsm:
                st.write("**Embeddings:**",
                         ", ".join(adata.obsm.keys()))
            if 'counts' in adata.layers:
                st.write("**Raw counts:** Available (layers['counts'])")
            if adata.obsp:
                st.write("**Graphs:**",
                         ", ".join(adata.obsp.keys()))

        # Store result
        st.session_state['convert_adata'] = adata
        st.session_state['convert_source_name'] = source_name

        # Share to other apps
        share_adata(adata, source_name, "Format Conversion")

    except subprocess.TimeoutExpired:
        st.error("Conversion timed out (10 min). The file may be too large.")
    except Exception as e:
        st.error(f"Conversion error: {e}")
        import traceback
        st.code(traceback.format_exc(), language="text")
    finally:
        # Clean up intermediate files
        if os.path.isdir(export_dir):
            shutil.rmtree(export_dir, ignore_errors=True)
        # Clean up uploaded temp file
        if source == "Upload" and 'convert_tmp_input' in st.session_state:
            tmp_path = st.session_state['convert_tmp_input']
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            del st.session_state['convert_tmp_input']

# ============================================================
# Results: Download / Save
# ============================================================
if 'convert_adata' in st.session_state:
    adata = st.session_state['convert_adata']
    sname = st.session_state.get('convert_source_name', 'converted')

    st.divider()
    st.subheader("Download / Save")

    st.info("This result can be used in other apps via 'Use result from previous app'.")

    dl_tab1, dl_tab2 = st.tabs(["Download to browser", "Save to server"])

    with dl_tab1:
        if st.button("Prepare h5ad file", type="primary",
                     key="convert_prep_h5ad"):
            with st.spinner("Saving h5ad..."):
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix='.h5ad'
                ) as tmp:
                    adata.write_h5ad(tmp.name)
                    with open(tmp.name, 'rb') as f:
                        st.session_state['convert_h5ad_bytes'] = f.read()
                    os.unlink(tmp.name)

        if 'convert_h5ad_bytes' in st.session_state:
            base = sname.rsplit('.', 1)[0] if sname else 'converted'
            st.download_button(
                label="Download h5ad",
                data=st.session_state['convert_h5ad_bytes'],
                file_name=f"{base}.h5ad",
                mime="application/octet-stream",
            )

    with dl_tab2:
        base = sname.rsplit('.', 1)[0] if sname else 'converted'
        server_h5ad_saver(adata, f"{base}.h5ad", prefix="convert")
