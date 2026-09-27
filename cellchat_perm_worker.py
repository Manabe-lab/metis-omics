#!/usr/bin/env python3
"""
cellchat_perm_worker.py - Background worker for CellChat permutation analysis

Usage: python3 cellchat_perm_worker.py /path/to/job_dir

Reads config.json and input.h5ad from job_dir, executes the full
CellChat permutation pipeline, and updates status.json for UI polling.
Results are saved to job_dir/results.pkl.

Designed to run detached from Streamlit via nohup.
"""

import sys
import os
import json
import time
import types
import pickle
import logging
import traceback
import contextlib
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
#  Streamlit mock -- must be installed BEFORE importing cellchat modules
# ---------------------------------------------------------------------------

_JOB_DIR = None  # set in main()
_LOGGER = None


def _update_status(**kwargs):
    """Atomically update status.json in the job directory."""
    status_path = os.path.join(_JOB_DIR, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as f:
            status = json.load(f)
    else:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


class _StEmpty:
    """Mock for st.empty() -- acts as a text placeholder."""
    def text(self, msg):
        if _LOGGER:
            _LOGGER.info(msg)

    def progress(self, val, **kw):
        pass

    def empty(self):
        pass


class _StStatus:
    """Mock for st.status() context manager."""
    def __init__(self, label, **kw):
        if _LOGGER:
            _LOGGER.info(f"[status] {label}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update(self, **kw):
        label = kw.get("label", "")
        if _LOGGER and label:
            _LOGGER.info(f"[status] {label}")

    def write(self, msg):
        if _LOGGER:
            _LOGGER.info(msg)


@contextlib.contextmanager
def _st_spinner(text=""):
    if _LOGGER:
        _LOGGER.info(f"[spinner] {text}")
    yield


def _build_st_mock():
    """Create a mock 'streamlit' module that redirects UI calls to logging."""
    st = types.ModuleType("streamlit")

    def _write(*args, **kwargs):
        if _LOGGER and args:
            _LOGGER.info(str(args[0]))

    def _noop(*args, **kwargs):
        pass

    def _progress(val, **kw):
        return _StEmpty()  # return mock with .progress() method

    def _empty():
        return _StEmpty()

    def _status(label, **kw):
        return _StStatus(label, **kw)

    def _stop():
        raise SystemExit("st.stop() called")

    def _error(msg, **kw):
        if _LOGGER:
            _LOGGER.error(msg)

    def _warning(msg, **kw):
        if _LOGGER:
            _LOGGER.warning(msg)

    def _success(msg, **kw):
        if _LOGGER:
            _LOGGER.info(f"[success] {msg}")

    def _info(msg, **kw):
        if _LOGGER:
            _LOGGER.info(f"[info] {msg}")

    st.write = _write
    st.info = _info
    st.success = _success
    st.warning = _warning
    st.error = _error
    st.spinner = _st_spinner
    st.progress = _progress
    st.empty = _empty
    st.status = _status
    st.stop = _stop
    st.markdown = _noop
    st.header = _noop
    st.subheader = _noop
    st.caption = _noop
    st.divider = _noop
    st.rerun = _noop
    st.set_page_config = _noop

    # session_state mock (supports attribute access like st.session_state.foo)
    class _AttrDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name)
        def __setattr__(self, name, value):
            self[name] = value
        def __delattr__(self, name):
            try:
                del self[name]
            except KeyError:
                raise AttributeError(name)
    st.session_state = _AttrDict()

    # columns mock
    class _ColCtx:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
    def _columns(*a, **kw):
        return [_ColCtx() for _ in range(a[0] if a and isinstance(a[0], int) else 2)]
    st.columns = _columns

    # selectbox, radio, etc. return defaults
    def _selectbox(label, options, index=0, **kw):
        if options:
            return options[index] if index < len(options) else options[0]
        return None
    st.selectbox = _selectbox
    st.radio = _selectbox
    st.multiselect = lambda label, options, default=None, **kw: default or []
    st.slider = lambda label, min_value=0, max_value=1, value=0, **kw: value
    st.number_input = lambda label, value=0, **kw: value
    st.text_input = lambda label, value="", **kw: value
    st.checkbox = lambda label, value=False, **kw: value
    st.button = lambda label, **kw: False
    st.file_uploader = lambda *a, **kw: None
    st.expander = lambda label, **kw: _ColCtx()
    st.container = lambda **kw: _ColCtx()
    st.tabs = lambda labels: [_ColCtx() for _ in labels]
    st.download_button = _noop
    st.exception = _noop
    st.form = lambda label, **kw: _ColCtx()
    st.form_submit_button = lambda label, **kw: False

    # Cache decorators
    def _cache_deco(*args, **kwargs):
        def wrapper(func):
            return func
        if args and callable(args[0]):
            return args[0]
        return wrapper

    st.cache_data = _cache_deco
    st.cache_resource = _cache_deco

    # Secrets mock (empty)
    st.secrets = {}

    return st


# Install the mock BEFORE any cellchat imports
_st_mock = _build_st_mock()
sys.modules["streamlit"] = _st_mock
# Also mock streamlit_sortables which is imported in cellchat_permutation
_sortables_mock = types.ModuleType("streamlit_sortables")
_sortables_mock.sort_items = lambda *a, **kw: a[0] if a else []
sys.modules["streamlit_sortables"] = _sortables_mock


# Now safe to import cellchat modules
_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_STREAMLIT_DIR, "pages"))
sys.path.insert(0, _STREAMLIT_DIR)

import scanpy as sc
import numpy as np

from pages.cellchat import (
    get_cellchatdb_from_r, debug_cellchatdb, check_species_index,
    identify_overexpressed_genes, extractGene,
)
from pages.cellchat_permutation import (
    run_permutation_cellchat,
    split_anndata,
    calculate_actual_diff,
    calculate_p_values_vectorized,
    adjust_p_values,
    cellchat_minimal_analysis_optimized,
    determine_optimal_batch_size,
)


# ---------------------------------------------------------------------------
#  Logging setup
# ---------------------------------------------------------------------------

def setup_logging(job_dir):
    global _LOGGER
    log_path = os.path.join(job_dir, "pipeline.log")
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                           datefmt="%Y-%m-%d %H:%M:%S"))
    logger = logging.getLogger("cellchat_perm_worker")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    # Also log to stdout (captured by nohup.out)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    _LOGGER = logger
    return logger


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(job_dir, config, logger):
    """Execute the full CellChat permutation pipeline."""

    # --- 1. Load h5ad ---
    _update_status(status="loading_data", step="Loading h5ad data...",
                   progress_pct=2, started_at=now_iso())
    h5ad_path = os.path.join(job_dir, "input.h5ad")
    logger.info(f"Loading {h5ad_path}")
    adata = sc.read_h5ad(h5ad_path)
    logger.info(f"Loaded: {adata.shape[0]} cells x {adata.shape[1]} genes")

    # Extract parameters
    celltype_key = config["celltype_key"]
    splitby_key = config["splitby_key"]
    group1 = config["group1"]
    group2 = config["group2"]
    data_layer = config.get("data_layer")
    species = config["species"]
    selected_types = config["selected_types"]
    expr_prop = config["expr_prop"]
    thresh_p = config["thresh_p"]
    min_cells = config["min_cells"]
    n_perms = config["n_perms"]
    n_cpus = config["n_cpus"]
    use_gpu = config.get("use_gpu", False)
    gpu_precision = config.get("gpu_precision", False)
    do_every_deg = config.get("do_every_deg", False)
    union_mode = config.get("union_mode", "individual")
    population_size = config.get("population_size", False)
    fun_type = config.get("fun_type", "triMean")
    trim = config.get("trim", 0.10)
    apply_pval_filter = config.get("apply_pval_filter", True)
    trim_threshold = config.get("trim_threshold", 0.05)
    r_patcher = config.get("r_patcher", False)
    cell_list = config["cell_list"]

    # --- 2. Split data ---
    _update_status(status="splitting_data", step=f"Splitting data into {group1} and {group2}...",
                   progress_pct=5)
    adata1, adata2 = split_anndata(adata, splitby_key, group1, group2)
    logger.info(f"Split: {group1}={adata1.n_obs} cells, {group2}={adata2.n_obs} cells")

    if adata1.n_obs < min_cells:
        raise ValueError(f"Group '{group1}' has fewer than {min_cells} cells.")
    if adata2.n_obs < min_cells:
        raise ValueError(f"Group '{group2}' has fewer than {min_cells} cells.")

    # --- 3. Load CellChatDB ---
    _update_status(status="loading_db", step=f"Loading {species} CellChatDB...",
                   progress_pct=8)
    cellchatdb = get_cellchatdb_from_r(species=species)
    cellchatdb = debug_cellchatdb(cellchatdb)
    logger.info(f"CellChatDB loaded: {len(cellchatdb['interaction'])} interactions")

    # Filter by signaling types
    interaction = cellchatdb["interaction"]
    interaction_filtered = interaction[interaction["annotation"].isin(selected_types)]
    cellchatdb["interaction"] = interaction_filtered
    logger.info(f"Filtered to {len(interaction_filtered)} L-R pairs")

    gene_use, resource, complex_input, cofactor_input, gene_info = extractGene(cellchatdb)

    if resource.empty:
        raise ValueError("DB interaction resource is empty.")
    for col in ["ligand", "receptor"]:
        if col not in resource.columns:
            raise ValueError(f"Resource missing '{col}' column")

    # --- 4. Filter cells ---
    _update_status(status="filtering", step="Filtering cells by min_cells...",
                   progress_pct=12)

    # Group 1
    cell_counts = adata1.obs[celltype_key].value_counts()
    valid_groups = cell_counts[cell_counts >= min_cells].index.tolist()
    adata1_filtered = adata1[adata1.obs[celltype_key].isin(valid_groups)].copy()
    valid_sig = [g for g in gene_use if g in adata1_filtered.var_names]
    adata1_filtered = adata1_filtered[:, valid_sig].copy()
    logger.info(f"Group1 filtered: {adata1_filtered.shape[0]} cells x {adata1_filtered.shape[1]} genes")

    # Group 2
    cell_counts = adata2.obs[celltype_key].value_counts()
    valid_groups = cell_counts[cell_counts >= min_cells].index.tolist()
    adata2_filtered = adata2[adata2.obs[celltype_key].isin(valid_groups)].copy()
    valid_sig = [g for g in gene_use if g in adata2_filtered.var_names]
    adata2_filtered = adata2_filtered[:, valid_sig].copy()
    logger.info(f"Group2 filtered: {adata2_filtered.shape[0]} cells x {adata2_filtered.shape[1]} genes")

    # --- 5. DE analysis ---
    _update_status(status="deg_analysis", step="Running DE analysis for Group 1...",
                   progress_pct=15)
    de_result_g1 = identify_overexpressed_genes(
        adata1_filtered, group_by=celltype_key,
        do_de=True, do_fast=True, thresh_p=thresh_p,
        thresh_pct=expr_prop, min_cells=min_cells
    )
    feature_list_g1 = set(de_result_g1["features"])
    logger.info(f"Group1 DE: {len(feature_list_g1)} genes")

    _update_status(step="Running DE analysis for Group 2...", progress_pct=20)
    de_result_g2 = identify_overexpressed_genes(
        adata2_filtered, group_by=celltype_key,
        do_de=True, do_fast=True, thresh_p=thresh_p,
        thresh_pct=expr_prop, min_cells=min_cells
    )
    feature_list_g2 = set(de_result_g2["features"])
    logger.info(f"Group2 DE: {len(feature_list_g2)} genes")

    # Union / intersection
    if union_mode == "union":
        feature_list = list(feature_list_g1.union(feature_list_g2))
    elif union_mode == "intersection":
        feature_list = list(feature_list_g1 & feature_list_g2)
    else:
        feature_list = []
    logger.info(f"DE gene union ({union_mode}): {len(feature_list)} genes")

    # --- 6. Permutation analysis ---
    _update_status(status="permutation", step=f"Running {n_perms} permutations...",
                   progress_pct=25, current_perm=0, total_perms=n_perms)

    cellchat_params = {
        "use_layer": data_layer,
        "min_cells": min_cells,
        "expr_prop": expr_prop,
        "pseudocount": 1.0,
        "trim_threshold": trim_threshold,
        "k": 0.5,
        "n": 1,
        "type_mean": fun_type,
        "raw_use": True,
        "population_size": population_size,
        "nboot": 100,
        "seed": 4,  # Item C: match R CellChat's default seed.use = 4L
        "key_added": "cellchat_res",
        "trim": trim,
        "apply_pval_filter": apply_pval_filter,
        "features": feature_list,
    }

    cell_types = cell_list

    # Item F: pass user-specified DEG thresholds into per-permutation DEG
    # calls so they match the actual DEG step.
    # NOTE: R CellChat identifyOverExpressedGenes uses thresh.pc=0 by default
    # (expr_prop is a Python-specific Hill function floor, NOT the DE pct
    # threshold). thresh.fc=0 by default. Use the config-supplied
    # de_thresh_pc / de_thresh_fc if provided, else the R-standard 0.
    # Confirmed against R CellChat 2.1.2's identifyOverExpressedGenes,
    # where thresh.pc = 0 and thresh.fc = 0 (2026-09).
    deg_params = {
        "thresh_p": thresh_p,
        "thresh_pct": config.get("de_thresh_pc", 0),
        "thresh_fc": config.get("de_thresh_fc", 0),
        "min_cells": min_cells,
    }
    perm_results = run_permutation_cellchat(
        adata1_filtered=adata1_filtered,
        adata2_filtered=adata2_filtered,
        groupby=celltype_key,
        gene_use=gene_use,
        complex_input=complex_input,
        cofactor_input=cofactor_input,
        resource=resource,
        cell_types=cell_types,
        n_perm=n_perms,
        n_jobs=n_cpus,
        use_gpu=use_gpu,
        gpu_precision=gpu_precision,
        hybrid_mode=False,
        do_every_deg=do_every_deg,
        union_mode=union_mode,
        feature_list_g1=list(feature_list_g1) if union_mode == "individual" else None,
        feature_list_g2=list(feature_list_g2) if union_mode == "individual" else None,
        r_patcher=r_patcher,
        deg_params=deg_params,
        **cellchat_params,
    )

    # --- 7. Save results ---
    _update_status(status="saving", step="Saving results...", progress_pct=95)

    result_data = {
        "group1": group1,
        "group2": group2,
        "n_perms": n_perms,
        "actual_diff": perm_results["actual_diff"],
        "adjusted_p_values": perm_results["adjusted_p_values"],
        "parameters": config,
        "timestamp": time.time(),
        "cell_types": cell_types,
    }
    if "result1" in perm_results and "netP" in perm_results.get("result1", {}):
        result_data["result1"] = {"netP": perm_results["result1"]["netP"]}
    if "result2" in perm_results and "netP" in perm_results.get("result2", {}):
        result_data["result2"] = {"netP": perm_results["result2"]["netP"]}

    results_path = os.path.join(job_dir, "results.pkl")
    with open(results_path, "wb") as f:
        pickle.dump(result_data, f)
    logger.info(f"Results saved to {results_path}")

    _update_status(status="done", step="Completed",
                   progress_pct=100, finished_at=now_iso(), error=None)
    logger.info("Pipeline completed successfully.")


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main():
    global _JOB_DIR

    if len(sys.argv) < 2:
        print("Usage: python3 cellchat_perm_worker.py /path/to/job_dir")
        sys.exit(1)

    _JOB_DIR = sys.argv[1]
    logger = setup_logging(_JOB_DIR)
    logger.info(f"Worker started for job: {_JOB_DIR}")

    # Load config
    config_path = os.path.join(_JOB_DIR, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    try:
        run_pipeline(_JOB_DIR, config, logger)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        logger.error(traceback.format_exc())
        _update_status(status="error", step=f"Error: {str(e)}",
                       finished_at=now_iso(), error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
