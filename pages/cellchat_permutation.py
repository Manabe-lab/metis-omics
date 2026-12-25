import streamlit as st

# Set page config - must be the first Streamlit command
st.set_page_config(page_title="CellChat Permutation Comparison", page_icon="💬", layout="wide")

import scanpy as sc
import numpy as np
import pandas as pd
import os
import pickle
import re
import time
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import seaborn as sns
import zipfile
import io
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm
import copy
import gc
from streamlit_sortables import sort_items
import logging
import traceback
import scipy
from pages.cellchat import (
    get_cellchatdb_from_r,  debug_cellchatdb, check_species_index, identify_overexpressed_genes, extractGene,
    preprocess_data,  computeExpr_LR,computeExpr_coreceptor, compute_hill_outer, computeExpr_agonist, 
    computeExpr_antagonist, precompute_gene_expressions, computeCommunProbPathway,
    aggregateCell_Cell_Communication
)

from pages.cellchat_vis import (
    netVisual_circle, netVisual_circle_individual, netVisual_chord_by_pathway,
    plotGeneExpression, plot_lr_contribution,
    netVisual_heatmap, create_chord_diagram_pycirclize, netAnalysis_signalingRole_scatter,
    netAnalysis_signalingChanges_scatter
)


logger = logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context")
logger.disabled = True
#import warnings
#warnings.filterwarnings("ignore", message=".*missing ScriptRunContext.*")

import json
import subprocess
from metis_detach import detached_prefix
from pathlib import Path
from datetime import datetime
from helper_func import clear_old_directories, server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT

# =============================================================================
#  Job infrastructure constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "cellchat_perm_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "cellchat_perm_worker.py")
PYTHON_PATH = os.path.join(str(Path.home()), "anaconda3", "envs", "shiny", "bin", "python3")

STATUS_COLORS = {
    "queued": "gray",
    "loading_data": "blue",
    "splitting_data": "blue",
    "loading_db": "blue",
    "filtering": "orange",
    "deg_analysis": "orange",
    "permutation": "violet",
    "saving": "violet",
    "done": "green",
    "error": "red",
}

os.makedirs(JOBS_DIR, exist_ok=True)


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


def get_all_perm_jobs():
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


def submit_perm_job(config, adata):
    """Save h5ad + config to job_dir and launch background worker."""
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    # Save h5ad
    h5ad_path = os.path.join(job_dir, "input.h5ad")
    adata.write_h5ad(h5ad_path)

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

    # Launch worker
    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    _home = str(Path.home())
    extra_paths = [
        os.path.join(_home, "bin"),
        os.path.join(_home, "Programs", "NGStools"),
        os.path.join(_home, "Programs", "scripts"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("cellchat-permutation") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# GPU initialization helper: use float64 if gpu_precision is True, else float32
def init_gpu(use_gpu, gpu_precision):
    has_gpu = False
    cp = None
    gpu_dtype = None
    if use_gpu:
        try:
            import cupy as cp
            has_gpu = True
            # float64 if gpu_precision is True, else float32
            gpu_dtype = cp.float64 if gpu_precision else cp.float32
            st.write("GPU available for permutation testing")
        except (ImportError, ModuleNotFoundError):
            st.write("GPU requested but cupy not available, falling back to CPU")
            use_gpu = False
            cp = None
    return use_gpu, has_gpu, cp, gpu_dtype


# Main permutation test function
def run_permutation_cellchat(adata1_filtered, adata2_filtered, groupby,
                        gene_use,
                        complex_input,
                        cofactor_input,
                        resource,
                        cell_types, n_perm=100, n_jobs=4,
                        use_gpu=False, gpu_precision=True, hybrid_mode=True, do_every_deg=False,
                        union_mode="individual",feature_list_g1=None, feature_list_g2=None, r_patcher=False,
                        deg_params=None, **kwargs):
    # GPU initialization: gpu_precision is a bool
    use_gpu, has_gpu, cp, gpu_dtype = init_gpu(use_gpu, gpu_precision)


    # Concatenate the two AnnData objects and create group labels
    adata_combined = adata1_filtered.concatenate(adata2_filtered)
    group_labels = np.zeros(adata_combined.n_obs)
    group_labels[:adata1_filtered.n_obs] = 0  # Group 1
    group_labels[adata1_filtered.n_obs:] = 1  # Group 2



    # Run the actual analysis (real data)
    st.write("Calculating actual difference between groups...")
    with st.spinner("Running CellChat analysis for Group 1"):
        if feature_list_g1 is not None:  # if do_every_deg
            kwargs["features"] = feature_list_g1
        result1 = cellchat_minimal_analysis_optimized(
            adata1_filtered, groupby=groupby,
            gene_use=gene_use,
            complex_input=complex_input,
            cofactor_input=cofactor_input,
            resource=resource, 
            use_gpu=use_gpu, gpu_precision=gpu_precision, 
            validate_gpu_results=False, **kwargs
        )
    with st.spinner("Running CellChat analysis for Group 2"):
        if feature_list_g2 is not None:
            kwargs["features"] = feature_list_g2
        result2 = cellchat_minimal_analysis_optimized(
            adata2_filtered, groupby=groupby,
            gene_use=gene_use,
            complex_input=complex_input,
            cofactor_input=cofactor_input,
            resource=resource, 
            use_gpu=use_gpu, gpu_precision=gpu_precision, 
            validate_gpu_results=False, **kwargs
        )
    actual_diff = calculate_actual_diff(result1, result2, cell_types)

    # Generate permutations: original implementation
    if use_gpu and has_gpu:
        try:
            permutation_gpu = cp.stack([cp.random.permutation(adata_combined.n_obs) for _ in range(n_perm)], axis=1)
            permutation = cp.asnumpy(permutation_gpu)
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as e:
            st.warning(f"GPU permutation generation failed: {str(e)}, falling back to CPU")
            permutation = np.array([np.random.permutation(adata_combined.n_obs) for _ in range(n_perm)]).T
    else:
        permutation = np.array([np.random.permutation(adata_combined.n_obs) for _ in range(n_perm)]).T

    # Batch processing configuration
    batch_size = determine_optimal_batch_size(n_perm, n_jobs)
    num_batches = (n_perm + batch_size - 1) // batch_size
    st.write(f"Running {n_perm} permutations in {num_batches} batches using {n_jobs} cores...")
    st.write(f"Batch size: {batch_size} permutations per batch")

    # Placeholders for progress display
    batch_progress_placeholder = st.empty()
    overall_progress_bar = st.progress(0)
    batch_progress_bar = st.progress(0)

    permutation_results = []
    valid_results_count = 0
    start_time = time.time()

    # Run permutation analysis in parallel for each batch
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, n_perm)
        batch_count = end_idx - start_idx

        batch_progress_placeholder.text(f"Running batch {batch_idx+1}/{num_batches}: permutations {start_idx} to {end_idx-1}")
        batch_start_time = time.time()

        batch_results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_permutation_batch_gpu)(
                batch_idx, start_idx + i, min(start_idx + i + 1, end_idx),
                adata_combined, group_labels, groupby,
                gene_use,
                complex_input,
                cofactor_input,
                resource, 
                cell_types,
                adata1_filtered.n_obs, permutation,
                use_gpu=use_gpu and (i % 4 == 0 if hybrid_mode else True),
                gpu_precision=gpu_precision,
                do_every_deg=do_every_deg,
                union_mode=union_mode,
                deg_params=deg_params,  # Item F: propagate user-specified DEG params
                r_patcher=r_patcher,
                kwargs=kwargs
            ) for i in range(batch_count)
        )
        # Flatten batch results
        flattened_results = [result for sublist in batch_results for result in sublist if result is not None]
        valid_results_count += len(flattened_results)
        permutation_results.extend(flattened_results)

        overall_progress_bar.progress((batch_idx + 1) / num_batches)
        batch_progress_bar.progress(1.0)
        batch_elapsed_time = time.time() - batch_start_time
        batch_progress_placeholder.text(
            f"Completed batch {batch_idx+1}/{num_batches}: {len(flattened_results)}/{batch_count} valid permutations in {batch_elapsed_time:.1f} sec."
        )
        if has_gpu and use_gpu:
            # Clear memory pool more frequently
            cp.get_default_memory_pool().free_all_blocks()
            
        time.sleep(0.1)
        batch_progress_bar.progress(0.0)

    elapsed_time = time.time() - start_time
    overall_progress_bar.progress(1.0)
    st.success(f"Completed {valid_results_count} valid permutations out of {n_perm} total in {elapsed_time:.1f} seconds.")

    
    p_values = calculate_p_values_vectorized(actual_diff, permutation_results)
    adjusted_p_values = adjust_p_values(p_values)

    return {
        "actual_diff": actual_diff,
        "permutation_results": permutation_results,
        "p_values": p_values,
        "adjusted_p_values": adjusted_p_values,
        "result1": result1,
        "result2": result2
    }

# Function to run permutation analysis for one batch
def run_permutation_batch_gpu(
    batch_idx, start_idx, end_idx,
    adata_combined,
    group_labels,
    groupby,
    gene_use,
    complex_input,
    cofactor_input,
    resource,  
    cell_types, n1, permutation,
    use_gpu=False,
    gpu_precision=True,
    do_every_deg=False,
    union_mode="individual",
    deg_params=None,
    r_patcher=False,
    kwargs=None,

):
    print(f"Starting batch {batch_idx}: permutations {start_idx} to {end_idx-1}")
    batch_results = []

    use_gpu, has_gpu, cp, gpu_dtype = init_gpu(use_gpu, gpu_precision)

    if kwargs is None:
        kwargs = {}
    if deg_params is None:
        deg_params = {}

    for i in range(start_idx, end_idx):
        try:
            pid = os.getpid()
            print(f"[Batch {batch_idx}, Permutation {i}] Starting in process {pid}")

            # (1) Split by permutation
            permuted_indices = permutation[:, i]
            permuted_labels = group_labels[permuted_indices]
            mask1 = (permuted_labels == 0)
            mask2 = (permuted_labels == 1)
            adata_perm1 = adata_combined[mask1].copy()
            adata_perm2 = adata_combined[mask2].copy()

            # (2) If do_every_deg=True, compute DEGs -> determine gene set
            #     then call cellchat_minimal_analysis_optimized with features=...
            #     if do_every_deg=False, analyze using the external kwargs' features as-is (or None)
            if do_every_deg:  # probably a redundant repeat
                # Ignore 'features' even if passed externally
                if "features" in kwargs:
                    del kwargs["features"]

                # DEG computation
                deg_res1 = identify_overexpressed_genes(adata_perm1, group_by=groupby, **deg_params)
                deg_res2 = identify_overexpressed_genes(adata_perm2, group_by=groupby, **deg_params)

                feats1 = set(deg_res1["features"])
                feats2 = set(deg_res2["features"])

                if union_mode == "union":
                    final_feats_1 = final_feats_2 = feats1.union(feats2)
                elif union_mode == "intersection":
                    final_feats_1 = final_feats_2 = feats1.intersection(feats2)
                elif union_mode == "individual":
                    # Analyze each separately
                    final_feats_1 = feats1
                    final_feats_2 = feats2
                else:
                    raise ValueError(f"Invalid union_mode: {union_mode}")
                
                # Determine GPU logic here and call only once
                use_gpu_now = (use_gpu and has_gpu)
                cellchat_res1 = cellchat_minimal_analysis_optimized(
                    adata_perm1,
                    groupby=groupby,
                    gene_use=gene_use,
                    complex_input=complex_input,
                    cofactor_input=cofactor_input,
                    resource=resource,
                    use_gpu=use_gpu_now,
                    gpu_precision=gpu_precision,
                    features=list(final_feats_1),
                    r_patcher=r_patcher,
                    **kwargs
                )
                cellchat_res2 = cellchat_minimal_analysis_optimized(
                    adata_perm2,
                    groupby=groupby,
                    gene_use=gene_use,
                    complex_input=complex_input,
                    cofactor_input=cofactor_input,
                    resource=resource,
                    use_gpu=use_gpu_now,
                    gpu_precision=gpu_precision,
                    features=list(final_feats_2),
                    r_patcher=r_patcher,
                    **kwargs
                )
            else:
                # If do_every_deg=False, features is left to the external kwargs (None = all genes)
                use_gpu_now = (use_gpu and has_gpu)
                cellchat_res1 = cellchat_minimal_analysis_optimized(
                    adata_perm1,
                    groupby=groupby,
                    gene_use=gene_use,
                    complex_input=complex_input,
                    cofactor_input=cofactor_input,
                    resource=resource,
                  #  db=db,
                    use_gpu=use_gpu_now,
                    gpu_precision=gpu_precision,
                    r_patcher=r_patcher,
                    **kwargs
                )
                cellchat_res2 = cellchat_minimal_analysis_optimized(
                    adata_perm2,
                    groupby=groupby,
                    gene_use=gene_use,
                    complex_input=complex_input,
                    cofactor_input=cofactor_input,
                    resource=resource,
                    use_gpu=use_gpu_now,
                    gpu_precision=gpu_precision,
                    r_patcher=r_patcher,
                    **kwargs
                )

            # (3) Compute difference
            print(f"[Batch {batch_idx}, Permutation {i}] Calculating differences in process {pid}")
            perm_diff = calculate_actual_diff(cellchat_res1, cellchat_res2, cell_types)
            print(f"[Batch {batch_idx}, Permutation {i}] Completed in process {pid}")

            # (4) Append result
            batch_results.append(perm_diff)

            # Free GPU memory
            if use_gpu and has_gpu:
                cp.get_default_memory_pool().free_all_blocks()

        except Exception as e:
            print(f"[Batch {batch_idx}, Permutation {i}] Error: {str(e)}")
            import traceback
            print(traceback.format_exc())

    if use_gpu and has_gpu:
        cp.get_default_memory_pool().free_all_blocks()

    return batch_results


def cellchat_minimal_analysis_optimized(
    adata,
    groupby,
    gene_use,  # this is LR gene information
    complex_input,
    cofactor_input,
    resource,
    use_layer=None,
    min_cells=10,
    expr_prop=0.1,
    pseudocount=1.0,
    trim_threshold=0.05,
    k=0.5,
    n=1,
    type_mean="triMean",
    raw_use=True,
    population_size=False,
    nboot=100,
    seed=1,
    n_jobs=8,
    key_added="cellchat_res",
    trim=0.1,
    apply_pval_filter=True,
    features=None,
    use_gpu=False,
    gpu_precision='float64',
    validate_gpu_results=False,
    gpu_memory_limit=0.8,
    optimize_memory=True,
    r_patcher=False
):
    """
    GPU-optimized minimal version of CellChat algorithm for permutation testing.

    ⚠️  IMPORTANT — DUPLICATE OF cellchat_analysis (cellchat.py) ⚠️
    ================================================================
    This function is a stripped-down COPY of `cellchat_analysis` in
    `pages/cellchat.py`, written to skip the per-pathway
    `netAnalysis_computeCentrality` (which calls R igraph + sna via rpy2 ~116
    times per call → ~15-20 min overhead in a 100-perm × 2-cond test).

    Because this is a copy, **any fix landed in cellchat_analysis must be
    manually mirrored here**. Past divergences caused major numerical bugs
    (commits 7208b1f, c9a0fde, c0d37b1, f069990 + cellchat_permutation fixes):

      Fix 1 — `only_pos` filter in identify_overexpressed_genes
              (drop logFC <= 0 markers; missing → CD44 etc. wrongly enrolled
               → COLLAGEN PBS prob inflated 2.5×)
      Fix 2 — `thresh_pct=expr_prop` (default 0.1) wrongly used as the
              identifyOverExpressedGenes pct threshold; R uses thresh.pc=0
              (~185 low-pct DEGs and 358 LR pairs lost in PBS)
      Fix 3 — `aggregateNet` pval `>=` (R) vs `>` (Py) → 17 entries with
              pval==0.05 inflated count_matrix
      Fix 4 — max-normalization (data/max(data.signaling)) silently skipped
              on the CPU path (L635 was commented out) → weight values 14×
              actual; uses adata_filtered.uns['cellchat_sig_max'] from
              preprocess_data
      Fix 5 — preprocess_data missing `complex_input` positional arg in the
              `else` branch (L575)

    THIS FUNCTION'S CHECKLIST WHEN cellchat_analysis CHANGES:
    --------------------------------------------------------
    1. If the change touches identifyOverExpressedGenes / preprocess_data /
       computeCommunProb / aggregateCell_Cell_Communication / max-norm /
       pval threshold → **mirror it here** and re-validate.
    2. If unsure whether a fix needs mirroring, run
       `/tmp/compare_full_py.py` (per-condition R vs Py bit-for-bit test)
       and a 100-perm test, comparing actual_diff and p-value distributions
       against R notebook outputs.
    3. To pinpoint a divergence: load both result1 from this function AND
       the same data through cellchat_analysis (cellchat.py); diff their
       `prob`, `pval`, `count_matrix`, `strength_matrix`, `netP['prob']`.

    PROBLEM RESPONSE PROTOCOL:
    --------------------------
    • R-vs-Py count/weight differs after a code change → likely max-norm,
      pval threshold, or DE filter divergence (Fix 2/3/4 above).
    • Pathways set differs → likely identifyOverExpressedGenes (Fix 1/2).
    • Unhandled exception in actual run with empty actual_diff → check
      preprocess_data signature compatibility (Fix 5).
    • Still stuck → consider replacing this function with
      `cellchat_analysis(..., skip_centrality=True)` after adding the
      skip_centrality option there. That removes the duplication entirely.

    Parameters
    ----------
    adata : AnnData
        AnnData object
    groupby : str
        Column name in .obs containing cell type/cluster information
    db : dict
        CellChatDB dictionary
    use_layer : str, optional
        Data layer to use
    [other existing parameters]
    use_gpu : bool, optional
        Whether to use GPU acceleration. Default is True
    gpu_precision : str, optional
        Precision for GPU calculations ('float64' or 'float32'). Default is 'float64'
    validate_gpu_results : bool, optional
        Whether to validate GPU results against CPU. Default is False
    gpu_memory_limit : float, optional
        GPU memory usage limit (0-1). Default is 0.8
    optimize_memory : bool, optional
        Whether to optimize memory usage. Default is True
        
    Returns
    -------
    dict
        Minimal cell-cell communication analysis results
    """
    
    # Initialize logger
    logger = logging.getLogger("CellChat-Minimal-Optimized")
    logger.setLevel(logging.INFO)
    
    # GPU initialization
    has_gpu = False
    cp = None
    
    if use_gpu:
        try:
            import cupy as cp
            has_gpu = True
            # Limit GPU memory usage
            if gpu_memory_limit > 0 and gpu_memory_limit <= 1.0:
                mempool = cp.get_default_memory_pool()
                mempool.set_limit(cp.cuda.Device().mem_info[1] * gpu_memory_limit)
            # Set precision
            gpu_dtype = cp.float64 if gpu_precision else cp.float32
            logger.info(f"GPU acceleration enabled using {gpu_precision} precision")
        except ImportError:
            st.warning("GPU acceleration requested but cupy not available, falling back to CPU")
            use_gpu = False
    
    try:
        # Set the random seed
        np.random.seed(seed)
        if has_gpu and use_gpu:
            cp.random.seed(seed)

  #      gene_use, resource, complex_input, cofactor_input, gene_info = extractGene(db)
        
        # Import GPU helper functions (if available)
        if has_gpu and use_gpu:
            try:
                from pages.gpu_cellchat_helpers import (
                    compute_hill_outer_gpu,
                    precompute_gene_expressions_gpu,
                    geometricMean_gpu
                )
            except ImportError:
                st.warning("GPU helper functions not available, falling back to CPU implementations")
        
        # Data preprocessing
        if features is not None:
            # Use the provided gene list
            logger.info(f"Using provided gene list: {len(features)} genes")
            # Keep only existing genes
            
            adata_filtered, resource_filtered = preprocess_data(adata, groupby, complex_input, gene_use=gene_use, min_cells=min_cells,
                thresh_pct=0, resource=resource, features =features)

        else:
            adata_filtered, resource_filtered = preprocess_data(
                adata, groupby, complex_input,
                gene_use=gene_use, min_cells=min_cells,
                thresh_pct=0, resource=resource, features=None)
        
        
        # Get expression data
        if use_layer is not None and use_layer in adata_filtered.layers:
            logger.info(f"Using layer '{use_layer}'")
            X = adata_filtered.layers[use_layer]
        else:
            logger.info("Using default X matrix")
            X = adata_filtered.X
        
        # Convert sparse matrix to dense matrix (efficient approach with GPU option)
        if scipy.sparse.issparse(X):
            data_size = X.shape[0] * X.shape[1]
            
            # If using GPU, try converting large sparse matrices directly on the GPU
            if has_gpu and use_gpu and data_size < cp.cuda.Device().mem_info[0] * 0.3:
                try:
                    import cupyx.scipy.sparse as cusparse
                    logger.info("Converting sparse matrix on GPU")
                    X_gpu = cusparse.csr_matrix(X)
                    X = cp.asnumpy(X_gpu.toarray())
                    del X_gpu
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception as e:
                    logger.warning(f"GPU sparse conversion failed: {str(e)}, falling back to CPU")
                    # Efficient conversion on CPU
                    if optimize_memory and X.shape[0] > 5000:
                        chunk_size = 5000
                        result = []
                        for i in range(0, X.shape[0], chunk_size):
                            end = min(i + chunk_size, X.shape[0])
                            result.append(X[i:end].toarray())
                        X = np.vstack(result)
                    else:
                        X = X.toarray()
            else:
                # Efficient conversion on CPU
                if optimize_memory and X.shape[0] > 5000:
                    chunk_size = 5000
                    result = []
                    for i in range(0, X.shape[0], chunk_size):
                        end = min(i + chunk_size, X.shape[0])
                        result.append(X[i:end].toarray())
                    X = np.vstack(result)
                else:
                    X = X.toarray()
        
        # Get cell type labels
        cell_labels = adata_filtered.obs[groupby].copy()
        cell_types = np.array(sorted(cell_labels.unique()))
        
        logger.info(f"Number of cell types: {len(cell_types)}")
        if len(cell_types) < 2:
            raise ValueError(f"Only {len(cell_types)} cell type found. At least 2 required.")
        
        # CPU data normalization — R CellChat: data.use <- data / max(data.signaling)
        # Uses the same sig_max as cellchat_analysis (preprocess_data
        # already stores the max of the LR-genes matrix in adata_filtered.uns['cellchat_sig_max'])
        sig_max = adata_filtered.uns.get('cellchat_sig_max', None)
        if sig_max is None:
            sig_max = float(np.asarray(X).max())  # fallback
            logger.warning(f"cellchat_sig_max not in uns; using local X max = {sig_max:.6f}")
        data_use_cpu = X.astype(np.float64) / np.float64(sig_max)
        
        if has_gpu and use_gpu:
            # GPU version — share sig_max (cp.max(X) on LR-restricted X can differ from the
            # full-signaling max, so use the same value as CPU)
            X_gpu = cp.array(X, dtype=gpu_dtype)
            data_use_gpu = X_gpu / gpu_dtype(sig_max)
            
            # Validation
            if validate_gpu_results:
                # Compare GPU and CPU results
                data_use_gpu_cpu = cp.asnumpy(data_use_gpu)
                max_diff = np.max(np.abs(data_use_cpu - data_use_gpu_cpu))
                if max_diff > 1e-5:
                    logger.warning(f"GPU and CPU normalization results differ: {max_diff}. Using CPU.")
                    data_use = data_use_cpu
                    del X_gpu, data_use_gpu
                    cp.get_default_memory_pool().free_all_blocks()
                else:
                    data_use = data_use_gpu
            else:
                data_use = data_use_gpu
        else:
            # CPU only
            data_use = data_use_cpu.copy()
        
        nC = data_use.shape[0] if isinstance(data_use, np.ndarray) else data_use.shape[0]
        
        # Free the original data for memory optimization
        if optimize_memory:
            del X
            gc.collect()
            if has_gpu and use_gpu:
                if 'X_gpu' in locals():
                    del X_gpu
                cp.get_default_memory_pool().free_all_blocks()
        
        # Define the mean function
        if type_mean == "triMean":
            # GPU-compatible trimean
            def FunMean_gpu(x):
                if has_gpu and use_gpu and isinstance(x, cp.ndarray):
                    x_no_nan = x[~cp.isnan(x)]
                    if len(x_no_nan) == 0:
                        return cp.nan
                    q = cp.quantile(x_no_nan, cp.array([0.25, 0.5, 0.5, 0.75]))
                    return cp.mean(q)
                else:
                    x_no_nan = x[~np.isnan(x)]
                    if len(x_no_nan) == 0:
                        return np.nan
                    q = np.quantile(x_no_nan, [0.25, 0.5, 0.5, 0.75], method='linear')
                    return np.mean(q)
            
            # Original CPU version
            def FunMean(x):
                x_no_nan = x[~np.isnan(x)]
                if len(x_no_nan) == 0:
                    return np.nan
                q = np.quantile(x_no_nan, [0.25, 0.5, 0.5, 0.75], method='linear')
                return np.mean(q)
        elif type_mean == "truncatedMean":
            from scipy.stats import trim_mean
            def FunMean(x):
                return trim_mean(x, proportiontocut=trim)
            # A GPU version could be defined similarly
        elif type_mean == "median":
            def FunMean(x):
                return np.median(x)
        else:
            def FunMean(x):
                return np.mean(x)
        
        # Compute mean expression per cell type (optimized)
        # Precompute cell indices to avoid repeated lookups
        cell_counts = {}
        cell_type_indices = {}
        for cell_type in cell_types:
            indices = np.where(cell_labels == cell_type)[0]
            cell_counts[cell_type] = len(indices)
            cell_type_indices[cell_type] = indices
        
        # Identify valid cell types
    #    cell_types = [ct for ct in cell_types if cell_counts.get(ct, 0) >= min_cells]
    #    if len(cell_types) < 2:
    #        raise ValueError(f"Less than 2 cell types have at least {min_cells} cells.")
        
        # GPU-compatible mean expression computation
        data_use_avg_dict = {}
        
        # Efficient mean expression computation when using GPU
        if has_gpu and use_gpu and cp is not None:
            for cell_type in cell_types:
                indices = cell_type_indices[cell_type]
                indices_gpu = cp.array(indices)
                
                # Batch processing for large datasets
                if optimize_memory and data_use.shape[1] > 10000:
                    gene_chunk_size = 1000
                    n_genes = data_use.shape[1]
                    avg_expr = cp.zeros(n_genes, dtype=gpu_dtype)
                    
                    for i in range(0, n_genes, gene_chunk_size):
                        end = min(i + gene_chunk_size, n_genes)
                        data_subset = data_use[indices_gpu, i:end]
                        temp_result = cp.apply_along_axis(FunMean_gpu, 0, data_subset)
                        avg_expr[i:end] = temp_result
                else:
                    data_subset = data_use[indices_gpu]
                    avg_expr = cp.apply_along_axis(FunMean_gpu, 0, data_subset)
                
                # Validate GPU results
                if validate_gpu_results:
                    cpu_indices = np.array(indices)
                    cpu_data_subset = data_use_cpu[cpu_indices]
                    cpu_avg_expr = np.apply_along_axis(FunMean, 0, cpu_data_subset)
                    
                    # Compare CPU and GPU results
                    avg_expr_cpu = cp.asnumpy(avg_expr)
                    max_diff = np.max(np.abs(cpu_avg_expr - avg_expr_cpu))
                    if max_diff > 1e-5:
                        logger.warning(f"GPU and CPU mean calculation differ: {max_diff}. Using CPU.")
                        data_use_avg_dict[cell_type] = cpu_avg_expr
                    else:
                        data_use_avg_dict[cell_type] = cp.asnumpy(avg_expr)
                else:
                    data_use_avg_dict[cell_type] = cp.asnumpy(avg_expr)
        else:
            # CPU computation (optimized)
            for cell_type in cell_types:
                indices = cell_type_indices[cell_type]
                
                # Chunk processing for large datasets
                if optimize_memory and data_use_cpu.shape[1] > 10000:
                    gene_chunk_size = 1000
                    n_genes = data_use_cpu.shape[1]
                    avg_expr = np.zeros(n_genes)
                    
                    for i in range(0, n_genes, gene_chunk_size):
                        end = min(i + gene_chunk_size, n_genes)
                        data_subset = data_use_cpu[indices, i:end]
                        avg_expr[i:end] = np.apply_along_axis(FunMean, 0, data_subset)
                else:
                    data_subset = data_use_cpu[indices]
                    avg_expr = np.apply_along_axis(FunMean, 0, data_subset)
                
                data_use_avg_dict[cell_type] = avg_expr
        
        # Convert to DataFrame
        data_use_avg_df = pd.DataFrame(data_use_avg_dict, index=adata_filtered.var_names)
        
        # Mapping from gene name to index
        gene_to_index = {gene: i for i, gene in enumerate(adata_filtered.var_names)}
        
        # Compute ligand/receptor expression levels - using original functions
        dataLavg = computeExpr_LR(resource['ligand'].values, data_use_avg_df, complex_input)
        dataRavg = computeExpr_LR(resource['receptor'].values, data_use_avg_df, complex_input)
        
        # Compute co-receptor - using original functions
        dataRavg_co_A_receptor = computeExpr_coreceptor(cofactor_input, data_use_avg_df, resource, "A")
        dataRavg_co_I_receptor = computeExpr_coreceptor(cofactor_input, data_use_avg_df, resource, "I")
        dataRavg = dataRavg * dataRavg_co_A_receptor / dataRavg_co_I_receptor
        
        # When population size effect is enabled - same computation as original
        if population_size:
            cell_proportions = np.array([np.sum(cell_labels == ct) for ct in cell_types]) / nC
            dataLavg2 = np.tile(cell_proportions, (len(resource), 1))
            dataRavg2 = dataLavg2
        else:
            dataLavg2 = np.ones((len(resource), len(cell_types)))
            dataRavg2 = np.ones((len(resource), len(cell_types)))
        
        # Identify agonist/antagonist indices - same as original
        index_agonist = np.where(resource['agonist'].notna() & (resource['agonist'] != ""))[0] if 'agonist' in resource.columns else []
        index_antagonist = np.where(resource['antagonist'].notna() & (resource['antagonist'] != ""))[0] if 'antagonist' in resource.columns else []
        
        # Prepare permutation data - GPU-compatible
        permutation = np.zeros((nC, nboot), dtype=np.int32)
        
        # Original implementation: simple NumPy permutation
        if has_gpu and use_gpu:
            # Generate on GPU
            for i in range(nboot):
                perm_gpu = cp.random.permutation(nC)
                permutation[:, i] = cp.asnumpy(perm_gpu)
        else:
            # CPU version
            for i in range(nboot):
                permutation[:, i] = np.random.permutation(nC)
        
        # Precompute gene expression - GPU-compatible
        if nboot > 0:
            # Select the appropriate function depending on GPU availability
            if has_gpu and use_gpu:
                try:
                    all_gene_expr = precompute_gene_expressions_gpu(
                        data_use_cpu,  # always pass CPU data
                        cell_labels, 
                        permutation, 
                        cell_types, 
                        FunMean_gpu if has_gpu and use_gpu else FunMean, 
                        nboot, 
                        n_jobs,
                        gpu_dtype=gpu_dtype
                    )
                    
                    if validate_gpu_results:
                        # Validate against CPU computation on a subset of samples
                        sample_size = min(5, nboot)
                        cpu_result = precompute_gene_expressions(
                            data_use_cpu,
                            cell_labels,
                            permutation[:, :sample_size],
                            cell_types,
                            FunMean,
                            sample_size,
                            n_jobs
                        )
                        
                        # Compare the first few results
                        max_diff = np.max(np.abs(cpu_result[:, :, :3] - all_gene_expr[:, :, :3]))
                        if max_diff > 1e-5:
                            logger.warning(f"GPU and CPU precomputation differ: {max_diff}. Using CPU.")
                            all_gene_expr = precompute_gene_expressions(
                                data_use_cpu,
                                cell_labels,
                                permutation,
                                cell_types,
                                FunMean,
                                nboot,
                                n_jobs
                            )
                except Exception as e:
                    logger.warning(f"GPU gene expression precomputation failed: {str(e)}. Using CPU.")
                    all_gene_expr = precompute_gene_expressions(
                        data_use_cpu,
                        cell_labels,
                        permutation,
                        cell_types,
                        FunMean,
                        nboot,
                        n_jobs
                    )
            else:
                # CPU version
                all_gene_expr = precompute_gene_expressions(
                    data_use_cpu,
                    cell_labels,
                    permutation,
                    cell_types,
                    FunMean,
                    nboot,
                    n_jobs
                )
        
            # Free memory for optimization
            if optimize_memory:
                # Fix: check that cp is not None
                if has_gpu and use_gpu and cp is not None and isinstance(data_use, cp.ndarray):
                    del data_use
                    cp.get_default_memory_pool().free_all_blocks()
                else:
                    # If cp is None or data_use is not a cp.ndarray
                    if 'data_use' in locals():
                        del data_use
                # Keep data_use_cpu if still needed elsewhere
                gc.collect()
        
        # Precompute complex mapping - optimization that doesn't affect the result
        complex_mapping = {}
        if not complex_input.empty:
            for complex_name in complex_input.index:
                subunits_cols = [col for col in complex_input.columns if 'subunit' in col]
                subunits = complex_input.loc[complex_name, subunits_cols].dropna().astype(str)
                subunits = [s for s in subunits if s != "" and s in gene_to_index]
                
                if subunits:
                    complex_mapping[complex_name] = [gene_to_index[s] for s in subunits]
        
        # Initialize probability and significance matrices
        numCluster = len(cell_types)
        nLR = len(resource)
        Prob = np.zeros((numCluster, numCluster, nLR))
        Pval = np.zeros((numCluster, numCluster, nLR))
        
        # Precompute ligand/receptor gene indices - optimization that doesn't affect the result
        ligand_indices = []
        receptor_indices = []
        
        for i in range(nLR):
            ligand = resource['ligand'].iloc[i]
            receptor = resource['receptor'].iloc[i]
            
            # Determine whether it's a single gene or a complex
            if isinstance(ligand, str) and ligand in gene_to_index:
                ligand_indices.append((i, [gene_to_index[ligand]], False))
            elif isinstance(ligand, str) and ligand in complex_mapping:
                ligand_indices.append((i, complex_mapping[ligand], True))
            else:
                ligand_indices.append((i, [], None))
            
            if isinstance(receptor, str) and receptor in gene_to_index:
                receptor_indices.append((i, [gene_to_index[receptor]], False))
            elif isinstance(receptor, str) and receptor in complex_mapping:
                receptor_indices.append((i, complex_mapping[receptor], True))
            else:
                receptor_indices.append((i, [], None))
        
        # Process each LR pair - GPU-optimized
        for i in range(nLR):
            # Compute interaction probability via the Hill function - GPU or CPU
            if has_gpu and use_gpu:
                try:
                    # GPU implementation
                    dataLavg_gpu = cp.array(dataLavg[i, :], dtype=gpu_dtype)
                    dataRavg_gpu = cp.array(dataRavg[i, :], dtype=gpu_dtype)
                    
                    # Call the GPU Hill function
                    P1_gpu = compute_hill_outer_gpu(dataLavg_gpu, dataRavg_gpu, k, n, dtype=gpu_dtype)
                    
                    # Validate against CPU result (optional)
                    if validate_gpu_results:
                        P1_cpu = compute_hill_outer(dataLavg[i, :], dataRavg[i, :], k, n)
                        P1_gpu_cpu = cp.asnumpy(P1_gpu)
                        max_diff = np.max(np.abs(P1_cpu - P1_gpu_cpu))
                        
                        if max_diff > 1e-5:
                            logger.warning(f"GPU and CPU Hill function differ: {max_diff}. Using CPU.")
                            P1 = P1_cpu
                        else:
                            P1 = cp.asnumpy(P1_gpu)
                    else:
                        P1 = cp.asnumpy(P1_gpu)
                    
                    # Free memory
                    del dataLavg_gpu, dataRavg_gpu, P1_gpu
                    if i % 50 == 0:  # periodic memory cleanup
                        cp.get_default_memory_pool().free_all_blocks()
                except Exception as e:
                    logger.warning(f"GPU Hill function failed: {str(e)}. Using CPU.")
                    P1 = compute_hill_outer(dataLavg[i, :], dataRavg[i, :], k, n)
            else:
                # CPU implementation
                P1 = compute_hill_outer(dataLavg[i, :], dataRavg[i, :], k, n)
            
            # Agonist effect - using original functions
            P2 = np.ones((numCluster, numCluster))
            if i in index_agonist:
                data_agonist = computeExpr_agonist(data_use_avg_df, resource, cofactor_input, i, k, n)
                P2 = np.outer(data_agonist, data_agonist)
            
            # Antagonist effect - using original functions
            P3 = np.ones((numCluster, numCluster))
            if i in index_antagonist:
                data_antagonist = computeExpr_antagonist(data_use_avg_df, resource, cofactor_input, i, k, n)
                P3 = np.outer(data_antagonist, data_antagonist)
            
            # Population size effect - same computation as original
            P4 = np.ones((numCluster, numCluster))
            if population_size:
                P4 = np.outer(dataLavg2[i, :], dataRavg2[i, :])
            
            # Final probability - same computation as original
            Pnull = P1 * P2 * P3 * P4
            Prob[:, :, i] = Pnull
            
            # Skip p-value computation if there is no interaction
            if np.sum(Pnull) == 0 or nboot == 0:
                Pval[:, :, i] = 1
                continue
            
            Pnull_vec = Pnull.flatten()
            
            # Get ligand/receptor information
            ligand_info = ligand_indices[i]
            receptor_info = receptor_indices[i]
            
            # Skip if expression cannot be obtained
            if ligand_info[2] is None or receptor_info[2] is None:
                Pval[:, :, i] = 1
                continue
            
            # Initialize bootstrap probabilities
            Pboot = np.zeros((numCluster * numCluster, nboot))
            
            # Adjust batch size for memory efficiency
            batch_size = min(20, nboot)  
            
            # Compute efficiently via parallel processing
            n_jobs_effective = min(n_jobs, os.cpu_count() or 1, nboot)
            
            # Control GPU usage
            use_gpu_for_batches = has_gpu and use_gpu
            
            # Per-batch processing
            from joblib import Parallel, delayed
            
            # Define the permutation batch computation function
            def compute_permutation_batch(batch_indices, ligand_info, receptor_info,
                                         numCluster, n, k, population_size, cell_labels,
                                         permutation, cell_types, nC, use_gpu_compute=False):
                batch_results = np.zeros((numCluster * numCluster, len(batch_indices)))
                
                for idx, j in enumerate(batch_indices):
                    # Get ligand expression
                    lr_i, ligand_gene_indices, is_ligand_complex = ligand_info
                    
                    if not is_ligand_complex:
                        # Single gene
                        if ligand_gene_indices:
                            ligand_idx = ligand_gene_indices[0]
                            dataLavgB = all_gene_expr[ligand_idx, :, j].reshape(1, -1)
                        else:
                            dataLavgB = np.zeros((1, numCluster))
                    else:
                        # Complex - geometric mean computation
                        expr_values = np.array([all_gene_expr[idx, :, j] for idx in ligand_gene_indices])
                        if len(expr_values) > 0:
                            # Log transform, compute mean, inverse transform
                            log_values = np.log(expr_values + 1e-10)
                            dataLavgB = np.exp(np.mean(log_values, axis=0)).reshape(1, -1)
                        else:
                            dataLavgB = np.zeros((1, numCluster))
                    
                    # Get receptor expression
                    lr_i, receptor_gene_indices, is_receptor_complex = receptor_info
                    
                    if not is_receptor_complex:
                        if receptor_gene_indices:
                            receptor_idx = receptor_gene_indices[0]
                            dataRavgB = all_gene_expr[receptor_idx, :, j].reshape(1, -1)
                        else:
                            dataRavgB = np.zeros((1, numCluster))
                    else:
                        expr_values = np.array([all_gene_expr[idx, :, j] for idx in receptor_gene_indices])
                        if len(expr_values) > 0:
                            log_values = np.log(expr_values + 1e-10)
                            dataRavgB = np.exp(np.mean(log_values, axis=0)).reshape(1, -1)
                        else:
                            dataRavgB = np.zeros((1, numCluster))
                    
                    # Compute interaction probability - optional GPU use
                    if use_gpu_compute and has_gpu:
                        try:
                            dataLavgB_gpu = cp.array(dataLavgB[0, :], dtype=gpu_dtype)
                            dataRavgB_gpu = cp.array(dataRavgB[0, :], dtype=gpu_dtype)
                            
                            # GPU computation
                            dataLRB_gpu = cp.outer(dataLavgB_gpu, dataRavgB_gpu)
                            P1_boot_gpu = dataLRB_gpu**n / (k**n + dataLRB_gpu**n)
                            
                            # Move back to CPU
                            P1_boot = cp.asnumpy(P1_boot_gpu)
                            
                            # Cleanup
                            del dataLavgB_gpu, dataRavgB_gpu, dataLRB_gpu, P1_boot_gpu
                            # Free memory
                            if idx % 10 == 0:
                                cp.get_default_memory_pool().free_all_blocks()
                        except Exception as e:
                            # Fall back to CPU on error
                            dataLRB = np.outer(dataLavgB[0, :], dataRavgB[0, :])
                            P1_boot = dataLRB**n / (k**n + dataLRB**n)
                    else:
                        # CPU computation
                        dataLRB = np.outer(dataLavgB[0, :], dataRavgB[0, :])
                        P1_boot = dataLRB**n / (k**n + dataLRB**n)
                    
                    # Simplified approach for permutation (same as original)
                    P2_boot = np.ones((numCluster, numCluster))
                    P3_boot = np.ones((numCluster, numCluster))
                    
                    # Population size effect
                    P4_boot = np.ones((numCluster, numCluster))
                    if population_size:
                        group_boot = cell_labels.values[permutation[:, j]]
                        cell_proportions_boot = np.array([np.sum(group_boot == ct) for ct in cell_types]) / nC
                        P4_boot = np.outer(cell_proportions_boot, cell_proportions_boot)
                    
                    # Final probability
                    Pboot_result = P1_boot * P2_boot * P3_boot * P4_boot
                    batch_results[:, idx] = Pboot_result.flatten()
                
                return batch_results
            
            # Execute batch processing
            for b_start in range(0, nboot, batch_size):
                b_end = min(b_start + batch_size, nboot)
                batch_indices = list(range(b_start, b_end))
                
                if n_jobs_effective > 1 and len(batch_indices) > 1:
                    # Parallel processing - pass the GPU-use flag to each worker
                    batch_results_list = Parallel(n_jobs=n_jobs_effective, backend="loky")(
                        delayed(compute_permutation_batch)(
                            [j], 
                            ligand_info, 
                            receptor_info,
                            numCluster,
                            n,
                            k,
                            population_size,
                            cell_labels,
                            permutation,
                            cell_types,
                            nC,
                            use_gpu_compute=use_gpu_for_batches and (j % 5 == 0)  # use GPU every 5 batches
                        ) for j in batch_indices
                    )
                    # Combine results
                    for j_idx, j in enumerate(batch_indices):
                        Pboot[:, j] = batch_results_list[j_idx][:, 0]
                else:
                    # Single-threaded processing
                    batch_results = compute_permutation_batch(
                        batch_indices, 
                        ligand_info, 
                        receptor_info,
                        numCluster,
                        n,
                        k,
                        population_size,
                        cell_labels,
                        permutation,
                        cell_types,
                        nC,
                        use_gpu_compute=use_gpu_for_batches
                    )
                    for j_idx, j in enumerate(batch_indices):
                        Pboot[:, j] = batch_results[:, j_idx]
                
                # Free GPU memory
                if has_gpu and use_gpu and b_start % 100 == 0:
                    cp.get_default_memory_pool().free_all_blocks()
            
            # Compute p-value - GPU-compatible
            if has_gpu and use_gpu:
                try:
                    # GPU computation
                    Pnull_vec_gpu = cp.array(Pnull_vec, dtype=gpu_dtype)
                    Pboot_gpu = cp.array(Pboot, dtype=gpu_dtype)
                    
                    # Count values exceeding the threshold
                    nReject_gpu = cp.sum(Pboot_gpu > cp.expand_dims(Pnull_vec_gpu, 1), axis=1)
                    p_gpu = nReject_gpu / nboot
                    
                    # Transfer to CPU
                    p = cp.asnumpy(p_gpu)
                    
                    # Validation
                    if validate_gpu_results:
                        nReject_cpu = np.sum(Pboot > (np.expand_dims(Pnull_vec, 1) + 1.49e-8), axis=1)
                        p_cpu = nReject_cpu / nboot
                        
                        max_diff = np.max(np.abs(p_cpu - p))
                        if max_diff > 1e-5:
                            logger.warning(f"GPU and CPU p-values differ: {max_diff}. Using CPU.")
                            p = p_cpu
                    
                    # Free memory
                    del Pnull_vec_gpu, Pboot_gpu, nReject_gpu, p_gpu
                    if i % 50 == 0:
                        cp.get_default_memory_pool().free_all_blocks()
                except Exception as e:
                    logger.warning(f"GPU p-value calculation failed: {str(e)}. Using CPU.")
                    nReject = np.sum(Pboot > np.expand_dims(Pnull_vec, 1), axis=1)
                    p = nReject / nboot
            else:
                # CPU computation
                nReject = np.sum(Pboot > np.expand_dims(Pnull_vec, 1), axis=1)
                p = nReject / nboot
            
            Pval[:, :, i] = p.reshape(numCluster, numCluster)
        
        # Set p-value to 1 where probability is 0
        Pval[Prob == 0] = 1
        
        # Apply if p-value filtering is enabled

        if apply_pval_filter:
            if r_patcher:
                Prob[Pval >= (trim_threshold - 1.49e-8)] = 0
            else:
                Prob[Pval >= trim_threshold] = 0


        # Filter out communication for cell types with few cells
        cell_counts = {ct: np.sum(cell_labels == ct) for ct in cell_types}
        # Item E: R CellChat::filterCommunication uses '<' (strict), not '<='.
        # A cluster with exactly min_cells cells is KEPT in R.
        cell_excludes = [ct for ct, count in cell_counts.items() if count < min_cells]

        if cell_excludes:
            print(f"The cell-cell communication related with the following cell groups are excluded due to the few number of cells: {cell_excludes}")
            
            # Get the indices of excluded cell types
            exclude_indices = [i for i, ct in enumerate(cell_types) if ct in cell_excludes]
            
            # Set entire rows and columns to zero for excluded cell types
            for idx in exclude_indices:
                Prob[idx, :, :] = 0  # Sender is excluded
                Prob[:, idx, :] = 0  # Receiver is excluded
            
            # Update p-values
            Pval[Prob == 0] = 1
        
        # Set dimension names
        dimnames = [list(cell_types), list(cell_types), list(resource.index)]
        
        # Compute communication probability at the pathway level
        netP = computeCommunProbPathway({"prob": Prob, "pval": Pval}, resource, 
                                       thresh=trim_threshold, apply_pval_filter=apply_pval_filter)
        
        # Compute the aggregated network
        net_summary = aggregateCell_Cell_Communication({"prob": Prob, "pval": Pval}, 
                                                     cell_types, pval_threshold=0.05, 
                                                     apply_pval_filter=apply_pval_filter)
        
        logger.info("CellChat minimal analysis completed")
        
        # Prepare the results DataFrame
        results_data = {
            'source': [],
            'target': [],
            'interaction_name': [],
            'ligand': [],
            'receptor': [],
            'prob': [],
            'pval': []
        }
        
        for i in range(len(cell_types)):
            for j in range(len(cell_types)):
                for k in range(nLR):
                    if Prob[i, j, k] > 0:
                        results_data['source'].append(cell_types[i])
                        results_data['target'].append(cell_types[j])
                        results_data['interaction_name'].append(resource.index[k])
                        results_data['ligand'].append(resource['ligand'].iloc[k])
                        results_data['receptor'].append(resource['receptor'].iloc[k])
                        results_data['prob'].append(Prob[i, j, k])
                        results_data['pval'].append(Pval[i, j, k])
        
        results_df = pd.DataFrame(results_data)
        
        # Final GPU memory cleanup
        if has_gpu and use_gpu:
            cp.get_default_memory_pool().free_all_blocks()
        
        # Return the minimal structure needed for visualization
        return {
            'adata': adata_filtered,
            'results': results_df,
            'net': {
                "prob": Prob,
                "pval": Pval,
                "dimnames": dimnames,
                "centr": None  # centrality is not computed (not needed for visualization)
            },
            'netP': netP,
            'network': net_summary,
            'groupby': groupby 
        }
    
    except Exception as e:
        print(f"Error in minimal CellChat analysis: {str(e)}")
        print("Full traceback:")
        print(traceback.format_exc())
        logger.error(f"Error in minimal CellChat analysis: {str(e)}")
        logger.error(traceback.format_exc())
        
        # Free GPU memory on error too
        if has_gpu and use_gpu:
            cp.get_default_memory_pool().free_all_blocks()
            
        return {'error': str(e), 'traceback': traceback.format_exc()}



# Create temp directory for saving files
if "cellchat_temp_dir" not in st.session_state:
    st.session_state.cellchat_temp_dir = True
    cellchat_temp_dir = "temp/" + str(round(time.time()))
    os.makedirs(cellchat_temp_dir, exist_ok=True)
    st.session_state.cellchat_temp_dir = cellchat_temp_dir
else:
    cellchat_temp_dir = st.session_state.cellchat_temp_dir

# Function for splitting AnnData by a grouping variable
def split_anndata(adata, split_key, group1, group2):
    """Split AnnData object into two based on a grouping variable"""
    # Create masks for each group
    mask1 = adata.obs[split_key] == group1
    mask2 = adata.obs[split_key] == group2
    
    # Create subsets
    adata1 = adata[mask1].copy()
    adata2 = adata[mask2].copy()
    
    return adata1, adata2

# Function for finding the first matching index
def find_first_index_or_default(lst, elements, default=0):
    """Find the first matching element in a list or return default index"""
    for element in elements:
        try:
            return lst.index(element)
        except ValueError:
            continue
    return default

def determine_optimal_batch_size(n_perms, n_jobs):
    """
    Determine optimal batch size based on number of permutations and available jobs
    
    Parameters
    ----------
    n_perms : int
        Total number of permutations
    n_jobs : int
        Number of parallel jobs
    
    Returns
    -------
    int
        Optimal batch size
    """
    # Aim for at least 4 batches to show progress, but no more than 20
#    min_batch_count = 4
#    max_batch_count = 20
    
    # Aim for batch size to be a multiple of n_jobs for optimal parallelization
#    ideal_batch_size = max(1, n_jobs * 2)
    
    # Ensure we have at least min_batch_count batches
#    batch_size = min(ideal_batch_size, n_perms // min_batch_count)
    
    # Ensure we don't have more than max_batch_count batches
#    batch_size = max(batch_size, n_perms // max_batch_count)
    
    # Ensure batch size is at least 1
#    batch_size = max(1, batch_size)

    # Basic policy: first split n_perms into roughly 5-10 batches
    # here, divide by 8 to get the number of batches
    batch_size = n_perms // 8
    
    # Also refer to n_jobs to avoid extremely small or large batches
    # e.g., if batch size is smaller than n_jobs * 2, align it to n_jobs * 2
    # (a balance that's easy to distribute across jobs)
    batch_size = max(batch_size, n_jobs * 2)
    
    return max(1, batch_size)    
 #   return batch_size


def calculate_actual_diff(result1, result2, cell_types):
    """
    Calculate actual differences between two CellChat results
    
    Parameters
    ----------
    result1 : dict
        First CellChat result
    result2 : dict
        Second CellChat result
    cell_types : list
        List of cell types
        
    Returns
    -------
    dict
        Dictionary containing probability and weight differences
    """
    # Prepare dicts for probability and weight differences
    prob_diff = []
    weight_diff = []
    
    # Extract values from results
    if ('netP' in result1 and 'pathways' in result1['netP'] and
        'netP' in result2 and 'pathways' in result2['netP']):
        
        # Get all pathways from both results
        pathways1 = result1['netP']['pathways']
        pathways2 = result2['netP']['pathways']
        all_pathways = sorted(set(pathways1).union(set(pathways2)))
        
        # Get actual cell types from results to handle potential mismatches
        if 'net' in result1 and 'dimnames' in result1['net'] and len(result1['net']['dimnames']) > 0:
            cells1 = result1['net']['dimnames'][0]
        else:
            cells1 = []
            
        if 'net' in result2 and 'dimnames' in result2['net'] and len(result2['net']['dimnames']) > 0:
            cells2 = result2['net']['dimnames'][0]
        else:
            cells2 = []
        
        # Use UNION of cell types (matches R notebook's merge(..., all=TRUE) with NA->0).
        # The previous intersection-only behavior dropped (source,target) pairs whenever
        # one side lacked that cell type, biasing the comparison.
        union_cells = [ct for ct in cell_types if ct in cells1 or ct in cells2]
        common_cells = union_cells  # rename for downstream code, kept variable name

        # Print debug info
        print(f"Cell types from input: {cell_types}")
        print(f"Cell types from result1: {cells1}")
        print(f"Cell types from result2: {cells2}")
        print(f"Union (used) cell types: {common_cells}")

        if not common_cells:
            st.warning("No cell types from input found in either result!")
            common_cells = cell_types
        
        # For each pathway, get probability differences
        for pathway in all_pathways:
            pathway_idx1 = list(pathways1).index(pathway) if pathway in pathways1 else None
            pathway_idx2 = list(pathways2).index(pathway) if pathway in pathways2 else None
            
            # Get the indices within each result
            for source in common_cells:
                for target in common_cells:
                    # Get source and target indices in each result
                    if source in cells1 and target in cells1:
                        i1 = cells1.index(source)
                        j1 = cells1.index(target)
                    else:
                        i1 = j1 = None
                        
                    if source in cells2 and target in cells2:
                        i2 = cells2.index(source)
                        j2 = cells2.index(target)
                    else:
                        i2 = j2 = None
                    
                    # Get probability values
                    prob1 = (result1['netP']['prob'][i1, j1, pathway_idx1] 
                             if i1 is not None and j1 is not None and pathway_idx1 is not None else 0)
                    prob2 = (result2['netP']['prob'][i2, j2, pathway_idx2] 
                             if i2 is not None and j2 is not None and pathway_idx2 is not None else 0)
                    
                    prob_diff.append({
                        'source': source,
                        'target': target,
                        'pathway': pathway,
                        'actual_prob_diff': prob2 - prob1  # Group 2 - Group 1
                    })
    
    # Calculate weight differences
    if ('network' in result1 and 'strength_matrix' in result1['network'] and 
        'network' in result2 and 'strength_matrix' in result2['network']):
        
        matrix1 = result1['network']['strength_matrix']
        matrix2 = result2['network']['strength_matrix']
        
        # Use intersection of cell types
        common_cells = [ct for ct in cell_types if ct in matrix1.index and ct in matrix1.columns
                      and ct in matrix2.index and ct in matrix2.columns]
                      
        if not common_cells:
            st.warning("No common cell types found in strength matrices!")
            # Fallback to provided cell types with checks
            for source in cell_types:
                for target in cell_types:
                    if (source in matrix1.index and target in matrix1.columns and
                        source in matrix2.index and target in matrix2.columns):
                        
                        weight1 = matrix1.loc[source, target]
                        weight2 = matrix2.loc[source, target]
                        
                        weight_diff.append({
                            'source': source,
                            'target': target,
                            'actual_weight_diff': weight2 - weight1  # Group 2 - Group 1
                        })
        else:
            # Use common cells
            for source in common_cells:
                for target in common_cells:
                    weight1 = matrix1.loc[source, target]
                    weight2 = matrix2.loc[source, target]
                    
                    weight_diff.append({
                        'source': source,
                        'target': target,
                        'actual_weight_diff': weight2 - weight1  # Group 2 - Group 1
                    })
    
    return {
        'prob_diff': pd.DataFrame(prob_diff),
        'weight_diff': pd.DataFrame(weight_diff)
    }




def calculate_p_values_vectorized(actual_diff, perm_results):
    """
    Optimized version that computes p-values using matrix operations (guarantees the same results as the original function)
    
    Parameters
    ----------
    actual_diff : dict
        Dictionary containing actual differences
    perm_results : list
        List of permutation result dictionaries
        
    Returns
    -------
    dict
        Dictionary containing p-values for probability and weight differences
    """
    # Setup: get the number of permutations
    n_perms = len(perm_results)
    if n_perms == 0:
        return {'p_values_prob': actual_diff['prob_diff'].copy(), 
                'p_values_weight': actual_diff['weight_diff'].copy()}
    
    # Compute p-values for probability differences
    prob_p_values = actual_diff['prob_diff'].copy()
    weight_p_values = actual_diff['weight_diff'].copy()
    
    # Initialize dictionaries for counting (same as the original function)
    prob_counts = {}
    for _, row in prob_p_values.iterrows():
        key = (row['source'], row['target'], row['pathway'])
        prob_counts[key] = {
            'greater_equal': 0,
            'less_equal': 0
        }
    
    weight_counts = {}
    for _, row in weight_p_values.iterrows():
        key = (row['source'], row['target'])
        weight_counts[key] = {
            'greater_equal': 0,
            'less_equal': 0
        }
    
    # Count permutation results (sped up via matrix operations)
    # 1. Collect permutation values for each key
    prob_keys = list(prob_counts.keys())
    weight_keys = list(weight_counts.keys())
    
    # Extract values from permutation results and convert to matrix form
    prob_perm_values = {key: np.zeros(n_perms) for key in prob_keys}
    weight_perm_values = {key: np.zeros(n_perms) for key in weight_keys}
    
    # Extract values from each permutation result
    for p_idx, perm_result in enumerate(perm_results):
        # Probability difference
        for _, row in perm_result['prob_diff'].iterrows():
            key = (row['source'], row['target'], row['pathway'])
            if key in prob_perm_values:
                prob_perm_values[key][p_idx] = row['actual_prob_diff']
        
        # Weight difference
        for _, row in perm_result['weight_diff'].iterrows():
            key = (row['source'], row['target'])
            if key in weight_perm_values:
                weight_perm_values[key][p_idx] = row['actual_weight_diff']
 
    # 2. For each key, count permutation values meeting the condition (matrix operations)
    for key in prob_keys:
        perm_values = prob_perm_values[key]
        # Get the actual difference value
        actual_diff_val = next((row['actual_prob_diff'] for _, row in prob_p_values.iterrows() 
                            if (row['source'], row['target'], row['pathway']) == key), 0)
        
        # Changed to compare against the actual difference value
        if actual_diff_val >= 0:
            prob_counts[key]['greater_equal'] = np.sum(perm_values >= actual_diff_val)
        else:
            prob_counts[key]['less_equal'] = np.sum(perm_values <= actual_diff_val)
    
    # Apply the same fix for weight differences
    for key in weight_keys:
        perm_values = weight_perm_values[key]
        actual_diff_val = next((row['actual_weight_diff'] for _, row in weight_p_values.iterrows() 
                            if (row['source'], row['target']) == key), 0)
        
        if actual_diff_val >= 0:
            weight_counts[key]['greater_equal'] = np.sum(perm_values >= actual_diff_val)
        else:
            weight_counts[key]['less_equal'] = np.sum(perm_values <= actual_diff_val)
    
    
    # 3. Compute p-values (logic identical to the original function)
    # p-value for probability
    for i, row in prob_p_values.iterrows():
        key = (row['source'], row['target'], row['pathway'])
        actual_diff_val = row['actual_prob_diff']
        
        if actual_diff_val >= 0:
            p_val = prob_counts[key]['greater_equal'] / n_perms
        else:
            p_val = prob_counts[key]['less_equal'] / n_perms
        
        prob_p_values.at[i, 'p_value_prob'] = p_val
    
    # p-value for weight
    for i, row in weight_p_values.iterrows():
        key = (row['source'], row['target'])
        actual_diff_val = row['actual_weight_diff']
        
        if actual_diff_val >= 0:
            p_val = weight_counts[key]['greater_equal'] / n_perms
        else:
            p_val = weight_counts[key]['less_equal'] / n_perms
        
        weight_p_values.at[i, 'p_value_weight'] = p_val
    
    return {
        'p_values_prob': prob_p_values,
        'p_values_weight': weight_p_values
    }

def calculate_p_values(actual_diff, perm_results):
    """
    Calculate p-values based on permutation results
    
    Parameters
    ----------
    actual_diff : dict
        Dictionary containing actual differences
    perm_results : list
        List of permutation result dictionaries
        
    Returns
    -------
    dict
        Dictionary containing p-values for probability and weight differences
    """
    # Initialize DataFrames to store p-values
    prob_p_values = actual_diff['prob_diff'].copy()
    weight_p_values = actual_diff['weight_diff'].copy()
    
    # Add columns for p-values
    prob_p_values['p_value_prob'] = 1.0
    weight_p_values['p_value_weight'] = 1.0
    
    # Initialize counting dictionaries for calculating p-values
    prob_counts = {}
    for _, row in prob_p_values.iterrows():
        key = (row['source'], row['target'], row['pathway'])
        prob_counts[key] = {
            'greater_equal': 0,
            'less_equal': 0
        }
    
    weight_counts = {}
    for _, row in weight_p_values.iterrows():
        key = (row['source'], row['target'])
        weight_counts[key] = {
            'greater_equal': 0,
            'less_equal': 0
        }
    
    # Count permutation results
    for perm_result in perm_results:
        # Count for probability
        for _, row in perm_result['prob_diff'].iterrows():
            key = (row['source'], row['target'], row['pathway'])
            if key in prob_counts:
                perm_diff = row['actual_prob_diff']
                prob_counts[key]['greater_equal'] += (perm_diff >= 0)
                prob_counts[key]['less_equal'] += (perm_diff <= 0)
        
        # Count for weight
        for _, row in perm_result['weight_diff'].iterrows():
            key = (row['source'], row['target'])
            if key in weight_counts:
                perm_diff = row['actual_weight_diff']
                weight_counts[key]['greater_equal'] += (perm_diff >= 0)
                weight_counts[key]['less_equal'] += (perm_diff <= 0)
    
    # Calculate p-values
    n_perms = len(perm_results)
    
    # For probability
    for i, row in prob_p_values.iterrows():
        key = (row['source'], row['target'], row['pathway'])
        actual_diff_val = row['actual_prob_diff']
        
        if actual_diff_val >= 0:
            p_val = prob_counts[key]['greater_equal'] / n_perms
        else:
            p_val = prob_counts[key]['less_equal'] / n_perms
        
        prob_p_values.at[i, 'p_value_prob'] = p_val
    
    # For weight
    for i, row in weight_p_values.iterrows():
        key = (row['source'], row['target'])
        actual_diff_val = row['actual_weight_diff']
        
        if actual_diff_val >= 0:
            p_val = weight_counts[key]['greater_equal'] / n_perms
        else:
            p_val = weight_counts[key]['less_equal'] / n_perms
        
        weight_p_values.at[i, 'p_value_weight'] = p_val
    
    return {
        'p_values_prob': prob_p_values,
        'p_values_weight': weight_p_values
    }

def adjust_p_values(p_values):
    """
    Adjust p-values for multiple testing
    
    Parameters
    ----------
    p_values : dict
        Dictionary containing p-values
        
    Returns
    -------
    dict
        Dictionary containing adjusted p-values
    """

    # Add debug info
    print("p_values keys:", p_values.keys())
    print("p_values_prob shape:", p_values['p_values_prob'].shape)
    print("p_values_prob head:", p_values['p_values_prob'].head())
    # Added error handling
    if 'p_value_prob' in p_values['p_values_prob'].columns:
        print("p_value_prob unique values:", p_values['p_values_prob']['p_value_prob'].unique())
    else:
        print("Warning: p_value_prob column not found. Available columns:", p_values['p_values_prob'].columns.tolist())
        # If the p_value_prob column does not exist, create it with a default value
        p_values['p_values_prob']['p_value_prob'] = 1.0

    # Adjust probability p-values
    prob_adjusted = p_values['p_values_prob'].copy()
    
    # Check if p_values are valid and not all the same value
    if prob_adjusted.empty or 'p_value_prob' not in prob_adjusted.columns or prob_adjusted['p_value_prob'].nunique() <= 1:
        # Handle the case where there's no valid p-values to adjust
        if 'p_value_prob' not in prob_adjusted.columns:
            prob_adjusted['p_value_prob'] = 1.0
        prob_adjusted['p_adj_bonferroni_prob'] = prob_adjusted['p_value_prob']
        prob_adjusted['p_adj_BH_prob'] = prob_adjusted['p_value_prob']
    else:
        prob_adjusted['p_adj_bonferroni_prob'] = multipletests(
            prob_adjusted['p_value_prob'], method='bonferroni'
        )[1]
        prob_adjusted['p_adj_BH_prob'] = multipletests(
            prob_adjusted['p_value_prob'], method='fdr_bh'
        )[1]
    
    # Do the same for weight p-values
    weight_adjusted = p_values['p_values_weight'].copy()
    
    # Added error handling: in case the p_value_weight column does not exist
    if 'p_value_weight' not in weight_adjusted.columns:
        print("Warning: p_value_weight column not found. Creating with default values.")
        weight_adjusted['p_value_weight'] = 1.0
    
    if weight_adjusted.empty or weight_adjusted['p_value_weight'].nunique() <= 1:
        weight_adjusted['p_adj_bonferroni_weight'] = weight_adjusted['p_value_weight']
        weight_adjusted['p_adj_BH_weight'] = weight_adjusted['p_value_weight']
    else:
        weight_adjusted['p_adj_bonferroni_weight'] = multipletests(
            weight_adjusted['p_value_weight'], method='bonferroni'
        )[1]
        weight_adjusted['p_adj_BH_weight'] = multipletests(
            weight_adjusted['p_value_weight'], method='fdr_bh'
        )[1]
    
    return {
        'p_values_prob_adjusted': prob_adjusted,
        'p_values_weight_adjusted': weight_adjusted
    }

def plot_p_value_distribution(p_values_adjusted):
    """
    Plot the distribution of p-values
    
    Parameters
    ----------
    p_values_adjusted : dict
        Dictionary containing adjusted p-values
        
    Returns
    -------
    tuple
        Tuple of matplotlib figures
    """
    # Probability p-values
    fig_prob, ax_prob = plt.subplots(figsize=(10, 6))
    sns.histplot(p_values_adjusted['p_values_prob_adjusted']['p_value_prob'], 
                bins=50, color='blue', alpha=0.7, ax=ax_prob)
    ax_prob.set_title('Distribution of P-values (Probability)')
    ax_prob.set_xlabel('P-value')
    ax_prob.set_ylabel('Count')
    
    # Weight p-values
    fig_weight, ax_weight = plt.subplots(figsize=(10, 6))
    sns.histplot(p_values_adjusted['p_values_weight_adjusted']['p_value_weight'], 
                bins=50, color='red', alpha=0.7, ax=ax_weight)
    ax_weight.set_title('Distribution of P-values (Weight)')
    ax_weight.set_xlabel('P-value')
    ax_weight.set_ylabel('Count')
    
    return fig_prob, fig_weight

def filter_significant_results(p_values_adjusted, threshold=0.05):
    """
    Filter significant results based on adjusted p-values
    
    Parameters
    ----------
    p_values_adjusted : dict
        Dictionary containing adjusted p-values
    threshold : float
        P-value threshold
        
    Returns
    -------
    dict
        Dictionary containing significant results
    """
    # Filter probability results
    significant_prob = p_values_adjusted['p_values_prob_adjusted'][
        p_values_adjusted['p_values_prob_adjusted']['p_adj_BH_prob'] < threshold
    ].sort_values('p_adj_BH_prob')
    
    # Filter weight results
    significant_weight = p_values_adjusted['p_values_weight_adjusted'][
        p_values_adjusted['p_values_weight_adjusted']['p_adj_BH_weight'] < threshold
    ].sort_values('p_adj_BH_weight')
    
    return {
        'prob': significant_prob,
        'weight': significant_weight
    }

# Colormap categories for heatmap color selection
COLORMAP_CATEGORIES = {
    'Sequential': [
        'viridis', 'plasma', 'inferno', 'magma', 'cividis',
        'Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds',
        'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu',
        'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn'
    ],
    'Seaborn': [
        'rocket', 'mako', 'flare', 'crest', 'vlag', 'icefire'
    ],
    'Diverging': [
        'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu',
        'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic'
    ],
    'Miscellaneous': [
        'ocean', 'gist_earth', 'terrain', 'gnuplot', 'gnuplot2',
        'CMRmap', 'cubehelix', 'brg', 'rainbow', 'jet', 'turbo',
        'nipy_spectral'
    ]
}

def create_custom_cmap(colors, name='custom'):
    """Create a custom colormap from a list of 2 or 3 colors."""
    if len(colors) == 2:
        return mcolors.LinearSegmentedColormap.from_list(name, colors, N=256)
    elif len(colors) == 3:
        return mcolors.LinearSegmentedColormap.from_list(name, colors, N=256)
    return mcolors.LinearSegmentedColormap.from_list(name, colors, N=256)

def show_colormap(cmap_name):
    """Display a colormap preview."""
    gradient = np.linspace(0, 1, 256)
    gradient = np.vstack((gradient, gradient))
    fig, ax = plt.subplots(figsize=(10, 1))
    if isinstance(cmap_name, str):
        ax.imshow(gradient, aspect='auto', cmap=plt.get_cmap(cmap_name))
    else:
        ax.imshow(gradient, aspect='auto', cmap=cmap_name)
    ax.set_axis_off()
    st.pyplot(fig)
    plt.close(fig)

def create_refined_heatmap(data, diff_var, p_value_var, title=None, adj_p_value_var=None, use_adjusted_p=False,
                          n_perm=1000, is_pathway=False, cell_types=None, cell_order=None, reverse_diff=False,
                          cmap_name=None, figsize=(10, 9), font_size=12,
                          dot_color='black', dot_alpha=1.0, dot_edge_color='black', dot_edge_width=0.1,
                          max_dot_size=20, annot=False, linewidths=0.5, linecolor='white'):
    """
    Create a refined heatmap showing differences and p-values with improved visualization
    
    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing difference and p-value data
    diff_var : str
        Column name for difference values
    p_value_var : str
        Column name for nominal p-values
    adj_p_value_var : str, optional
        Column name for adjusted p-values
    use_adjusted_p : bool, optional
        Whether to use adjusted p-values for dot size
    title : str
        Plot title
    n_perm : int
        Number of permutations performed (default=1000)
    is_pathway : bool
        Whether the data is pathway-specific
    cell_types : list
        List of cell types to include
    cell_order : list
        List specifying the order of cell types
    reverse_diff : bool
        Whether to reverse the direction of the difference values
        
    Returns
    -------
    matplotlib.figure.Figure
        The heatmap figure
    """
    # Create a copy of the data
    plot_data = data.copy()
    
    # Apply reverse_diff if needed with improved error checking
    if reverse_diff:
        # Ensure the column is numeric before reversing
        if pd.api.types.is_numeric_dtype(plot_data[diff_var]):
            plot_data[diff_var] = plot_data[diff_var].multiply(-1)
            print(f"Values in {diff_var} have been reversed successfully")
        else:
            print(f"Warning: Column {diff_var} is not numeric. Cannot reverse values.")
    
    # Debug info
    print(f"Data shape: {plot_data.shape}")
    print(f"P-value column: {p_value_var}")
    if adj_p_value_var:
        print(f"Adjusted P-value column: {adj_p_value_var}")
    print(f"Using adjusted P-values: {use_adjusted_p}")
    print(f"Difference direction reversed: {reverse_diff}")
    
    # Determine which p-value column to use
    p_value_to_use = adj_p_value_var if use_adjusted_p and adj_p_value_var else p_value_var
    
    # Determine the minimum achievable p-value based on permutation count
    if n_perm <= 10:
        min_p_value = 0.1
        max_log_p = 1  # -log10(0.1) = 1
        p_thresholds = [0.1]  # Only show 0.1 in legend
    elif n_perm <= 100:
        min_p_value = 0.01
        max_log_p = 2  # -log10(0.01) = 2
        p_thresholds = [0.1, 0.01]  # Show 0.1 and 0.01 in legend
    else:
        min_p_value = 0.001
        max_log_p = 3  # -log10(0.001) = 3
        p_thresholds = [0.1, 0.01, 0.001]  # Show all thresholds in legend
    
    print(f"Minimum p-value for {n_perm} permutations: {min_p_value}")
    print(f"P-value thresholds to display in legend: {p_thresholds}")
    
    # Use cell_order if provided, otherwise use cell_types
    if cell_order is not None:
        ordered_cells = cell_order
    else:
        ordered_cells = cell_types
    
    # Ensure we have all source and target combinations
    if cell_types is not None:
        # Create a grid of all source and target combinations
        all_combinations = []
        for source in ordered_cells:
            for target in ordered_cells:
                if source in cell_types and target in cell_types:
                    all_combinations.append({
                        'source': source,
                        'target': target
                    })
        
        all_combinations_df = pd.DataFrame(all_combinations)
        
        # Merge with the actual data
        plot_data = pd.merge(
            all_combinations_df, plot_data, on=['source', 'target'], how='left'
        )
        
        # Fill NA values
        plot_data[diff_var] = plot_data[diff_var].fillna(0)
        plot_data[p_value_to_use] = plot_data[p_value_to_use].fillna(1)
    
    # Create a pivot table for the heatmap
    pivot_data = plot_data.pivot_table(
        index='source', columns='target', values=diff_var, fill_value=0
    )
    
    # Create a pivot table for p-values
    pivot_pvals = plot_data.pivot_table(
        index='source', columns='target', values=p_value_to_use, fill_value=1
    )
    
    # Reorder rows and columns if custom order is provided
    if cell_order is not None:
        # Filter to include only cells that exist in the pivot table
        valid_ordered_cells = [cell for cell in ordered_cells if cell in pivot_data.index]
        
        # Reorder the rows and columns
        pivot_data = pivot_data.reindex(index=valid_ordered_cells, columns=valid_ordered_cells)
        pivot_pvals = pivot_pvals.reindex(index=valid_ordered_cells, columns=valid_ordered_cells)
    
    # Set up the figure with additional bottom space for legend
    fig, ax = plt.subplots(figsize=figsize)

    # Calculate max absolute value for symmetric color scale
    vmax = np.max(np.abs(pivot_data.values))
    vmin = -vmax

    # Define colormap: use provided cmap_name or default diverging palette
    if cmap_name is not None:
        if isinstance(cmap_name, str):
            cmap = plt.get_cmap(cmap_name)
        else:
            # Custom colormap object (e.g., from LinearSegmentedColormap)
            cmap = cmap_name
    else:
        cmap = sns.diverging_palette(200, 10, s=99, l=55, sep=10, as_cmap=True)

    # Create the heatmap with light grey background for the grid
    ax.set_facecolor('#f5f5f5')  # Light grey background

    # Create the heatmap with a smaller colorbar
    cbar_kws = {
        'label': 'Difference',
        'shrink': 0.4,     # Make colorbar 40% of original height
        'aspect': 15,      # Lower aspect ratio makes colorbar wider
        'pad': 0.02        # Less space between heatmap and colorbar
    }

    # Generate the heatmap
    heatmap = sns.heatmap(
        pivot_data,
        cmap=cmap,
        center=0,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt='.2f',
        linewidths=linewidths,
        linecolor=linecolor,
        ax=ax,
        cbar_kws=cbar_kws
    )
    
    # Base size for dots (to indicate significance)
    base_size = max_dot_size  # Use parameter instead of hardcoded value

    # Add dots with continuous scaling based on p-values
    for i in range(pivot_data.shape[0]):
        for j in range(pivot_data.shape[1]):
            p_val = pivot_pvals.iloc[i, j]

            # Skip if invalid p-value
            if p_val >= 1 or pd.isna(p_val):
                continue

            # Calculate -log10(p) value capped at max_log_p
            log_p_val = min(-np.log10(p_val), max_log_p)

            # Continuous scaling from 0 to max_log_p, mapped to size 0.25 to 1.0
            # This ensures the smallest p-value gets the largest dot
            if log_p_val >= 0:
                # Normalize to range [0, 1] based on max_log_p
                normalized = log_p_val / max_log_p

                # Scale to range [0.25, 1.0] for dot sizes
                scaled_size = 0.25 + 0.75 * normalized

                # Calculate final dot size
                final_size = base_size * scaled_size

                # Add dot to indicate significance
                ax.plot(j + 0.5, i + 0.5, 'o', markersize=final_size,
                        markerfacecolor=dot_color, markeredgecolor=dot_edge_color,
                        markeredgewidth=dot_edge_width, alpha=dot_alpha)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=90, ha='right', fontsize=font_size)
    plt.yticks(fontsize=font_size)

    # Add axis labels
    ax.set_xlabel('Target Cell Type', fontsize=font_size)
    ax.set_ylabel('Source Cell Type', fontsize=font_size)

    # Add p-value type to title if using adjusted p-values
    if use_adjusted_p:
        title = f"{title} (BH-adjusted p-values)"
    else:
        title = f"{title} (nominal p-values)"

    # Set title
    ax.set_title(title, fontsize=font_size + 2)
    
    # Create a legend for p-value thresholds
    legend_elements = []
    
    # Create legend elements for the p-value thresholds
    for p in p_thresholds:
        # Calculate -log10(p)
        log_p = -np.log10(p)
        
        # Normalize to range [0, 1] based on max_log_p
        normalized = log_p / max_log_p
        
        # Scale to range [0.25, 1.0] for dot sizes
        scaled_size = 0.25 + 0.75 * normalized
        
        # Calculate legend size
        legend_size = base_size * scaled_size
        
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor=dot_color,
                   markeredgecolor=dot_edge_color, markeredgewidth=dot_edge_width,
                   markersize=legend_size, label=f'{p}')
        )
    
    # Add the legend below the heatmap in a horizontal layout
    p_legend = ax.legend(
        handles=legend_elements, 
        title="p-value", 
        loc='upper center',        # Position at upper center
        bbox_to_anchor=(0.5, -0.15),  # Position below the heatmap
        fontsize=9,                # Increased font size
        title_fontsize=10,         # Increased title font size
        frameon=True,
        framealpha=0.8,     
        ncol=len(p_thresholds),    # Horizontal layout with one column per p-value
        borderpad=0.3,      
        handletextpad=0.5,  
        columnspacing=1.5,         # More space between columns
        labelspacing=0.3    
    )
    
    # Make room for the colorbar and legends at bottom
    fig.tight_layout(rect=[0, 0.05, 0.88, 0.95])
    
    return fig


def suggest_optimal_n_jobs():
    """
    Suggest optimal number of jobs based on available CPU cores
    
    Returns
    -------
    int
        Suggested optimal number of jobs
    """
    total_cores = os.cpu_count()
    
    # For less than 8 cores, use all but 1
    if total_cores <= 8:
        return max(1, total_cores - 1)
    
    # For 8-32 cores, use half of available cores
    if total_cores <= 32:
        return max(8, total_cores // 2)
    
    # For more than 32 cores, use 16 cores
    return 16

def display_visualizations(perm_results, cell_types, group1, group2, significance_threshold=0.05):
    """
    Display visualizations based on permutation results
    
    Parameters
    ----------
    perm_results : dict
        Permutation analysis results
    cell_types : list
        List of cell types
    group1 : str
        Name of first group
    group2 : str
        Name of second group
    significance_threshold : float
        P-value threshold for significance
    
    Returns
    -------
    None
    """
    # Get number of permutations from the results (if available, otherwise use default)
    n_perms = 1000  # Default value
    if 'permutation_results' in perm_results:
        n_perms = len(perm_results['permutation_results'])
        st.write(f"Analysis based on {n_perms} permutations")
    
    # Create tabs for visualization
    results_tabs = st.tabs([
        "P-value Distribution", 
        "Significant Results",
        "Weight Heatmap",
        "Pathway Heatmaps"
    ])
    
    # Tab 1: P-value Distribution
    with results_tabs[0]:
        st.header("P-value Distribution")
        
        col1, col2 = st.columns(2)
        
        # Plot the p-value distribution
        fig_prob, fig_weight = plot_p_value_distribution(perm_results['adjusted_p_values'])
        
        with col1:
            st.pyplot(fig_prob)
            
            # Save and download
            prob_pdf_path = f"{cellchat_temp_dir}/pval_distribution_prob.pdf"
            fig_prob.savefig(prob_pdf_path, bbox_inches='tight')
            
            with open(prob_pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="Download Probability P-value Distribution",
                    data=pdf_file.read(),
                    file_name="pval_distribution_prob.pdf",
                    mime="application/pdf"
                )
        
        with col2:
            st.pyplot(fig_weight)
            
            # Save and download
            weight_pdf_path = f"{cellchat_temp_dir}/pval_distribution_weight.pdf"
            fig_weight.savefig(weight_pdf_path, bbox_inches='tight')
            
            with open(weight_pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="Download Weight P-value Distribution",
                    data=pdf_file.read(),
                    file_name="pval_distribution_weight.pdf",
                    mime="application/pdf"
                )
    
    # Tab 2: Significant Results
    with results_tabs[1]:
        st.header("Significant Results")
        
        # Significance threshold
        local_threshold = st.slider(
            "Significance threshold (adjusted p-value):",
            min_value=0.001,
            max_value=0.1,
            value=significance_threshold,
            step=0.001,
            key="significance_threshold_slider"
        )
        
        # Filter significant results
        significant_results = filter_significant_results(
            perm_results['adjusted_p_values'],
            threshold=local_threshold
        )
        
        # Display results in tabs
        sig_tabs = st.tabs(["Probability", "Weight"])
        
        with sig_tabs[0]:
            st.subheader(f"Significant Probability Differences (BH-adjusted p < {local_threshold})")
            
            if len(significant_results['prob']) > 0:
                st.write(f"Found {len(significant_results['prob'])} significant probability differences")
                
                # Display the top significant results
                st.dataframe(
                    significant_results['prob'][['source', 'target', 'pathway', 
                                              'actual_prob_diff', 'p_value_prob', 
                                              'p_adj_BH_prob']]
                )
                
                # Download as CSV
                csv = significant_results['prob'].to_csv(index=False)
                st.download_button(
                    label="Download significant probability results as CSV",
                    data=csv,
                    file_name="significant_probability_differences.csv",
                    mime="text/csv"
                )
            else:
                st.write("No significant probability differences found at this threshold.")
        
        with sig_tabs[1]:
            st.subheader(f"Significant Weight Differences (BH-adjusted p < {local_threshold})")
            
            if len(significant_results['weight']) > 0:
                st.write(f"Found {len(significant_results['weight'])} significant weight differences")
                
                # Display the top significant results
                st.dataframe(
                    significant_results['weight'][['source', 'target', 
                                               'actual_weight_diff', 'p_value_weight', 
                                               'p_adj_BH_weight']]
                )
                
                # Download as CSV
                csv = significant_results['weight'].to_csv(index=False)
                st.download_button(
                    label="Download significant weight results as CSV",
                    data=csv,
                    file_name="significant_weight_differences.csv",
                    mime="text/csv"
                )
            else:
                st.write("No significant weight differences found at this threshold.")
    
    # Tab 3: Weight Heatmap
    with results_tabs[2]:
        st.header("Weight Difference Heatmap")

        # Checkbox for whether to use BH-adjusted p-values
        use_adjusted_p_weight = st.checkbox("Use BH-adjusted p-values", value=False, key="use_adjusted_p_weight")

        # Set which p-value column to use
        p_val_col_weight = 'p_value_weight'
        adj_p_val_col_weight = 'p_adj_BH_weight'

        reverse_direction = st.checkbox("Switch control group?", value=False,
                               help="Toggle to view Group2 vs Group1 or Group1 vs Group2")

        # --- Heatmap display options ---
        with st.expander("Heatmap display options", expanded=False):
            # Colormap selection
            st.markdown("##### Colormap")
            w_change_cmap = st.checkbox("Change color map?", key="w_change_cmap")
            w_cmap_name = None  # Default: use built-in diverging palette
            if w_change_cmap:
                w_create_custom = st.checkbox("Create custom color map?", key="w_create_custom")
                if not w_create_custom:
                    w_cat_list = list(COLORMAP_CATEGORIES.keys())
                    w_cmap_cat = st.selectbox("Select colormap category",
                                             options=w_cat_list,
                                             index=w_cat_list.index('Diverging'),
                                             key="w_cmap_cat")
                    w_cmap_options = COLORMAP_CATEGORIES[w_cmap_cat]
                    w_default_idx = w_cmap_options.index('bwr') if 'bwr' in w_cmap_options else 0
                    w_cmap_name = st.selectbox("Select colormap",
                                              options=w_cmap_options,
                                              index=w_default_idx,
                                              key="w_cmap_sel")
                    w_inv_cmap = st.checkbox("Inverse color map?", key="w_inv_cmap")
                    if w_inv_cmap:
                        w_cmap_name = w_cmap_name + "_r"
                    show_colormap(w_cmap_name)
                else:
                    w_min_c = st.color_picker("Min color:", "#0096FF", key="w_min_c")
                    w_center_c = st.color_picker("Center color:", "#ffffff", key="w_center_c")
                    w_max_c = st.color_picker("Max color:", "#EE4B2B", key="w_max_c")
                    w_cmap_name = create_custom_cmap([w_min_c, w_center_c, w_max_c], name="custom_weight")
                    show_colormap(w_cmap_name)

            # Figure size
            st.markdown("##### Plot size")
            w_col_size1, w_col_size2 = st.columns(2)
            with w_col_size1:
                w_fig_x = st.number_input("Width:", value=10.0, min_value=4.0, max_value=30.0, step=0.5, key="w_fig_x")
            with w_col_size2:
                w_fig_y = st.number_input("Height:", value=9.0, min_value=4.0, max_value=30.0, step=0.5, key="w_fig_y")

            # Font size
            w_font_size = st.slider("Font size:", min_value=6, max_value=24, value=12, key="w_font_size")

            # Annotation
            w_annot = st.checkbox("Show values on cells", value=False, key="w_annot")

            # Grid lines
            st.markdown("##### Grid lines")
            w_col_grid1, w_col_grid2 = st.columns(2)
            with w_col_grid1:
                w_linewidths = st.slider("Line width:", min_value=0.0, max_value=3.0, value=0.5, step=0.1, key="w_linewidths")
            with w_col_grid2:
                w_linecolor = st.color_picker("Line color:", "#FFFFFF", key="w_linecolor")

            # Dot options
            st.markdown("##### P-value dot settings")
            w_col_dot1, w_col_dot2 = st.columns(2)
            with w_col_dot1:
                w_dot_color = st.color_picker("Dot fill color:", "#000000", key="w_dot_color")
            with w_col_dot2:
                w_dot_alpha = st.slider("Dot transparency:", min_value=0.0, max_value=1.0, value=1.0, step=0.1, key="w_dot_alpha")

            w_col_dot3, w_col_dot4 = st.columns(2)
            with w_col_dot3:
                w_dot_edge_color = st.color_picker("Dot edge color:", "#000000", key="w_dot_edge_color")
            with w_col_dot4:
                w_dot_edge_width = st.slider("Dot edge width:", min_value=0.0, max_value=3.0, value=0.1, step=0.1, key="w_dot_edge_width")

            w_max_dot_size = st.slider("Max dot size:", min_value=5, max_value=50, value=20, key="w_max_dot_size")

        # Create the heatmap with custom cell order if available
        if reverse_direction:
            heatmap_title = f"Weight Differences: {group1} vs {group2}"
        else:
            heatmap_title = f"Weight Differences: {group2} vs {group1}"

        fig_weight_heatmap = create_refined_heatmap(
            perm_results['adjusted_p_values']['p_values_weight_adjusted'],
            'actual_weight_diff',
            p_val_col_weight,
            title=heatmap_title,
            adj_p_value_var=adj_p_val_col_weight,
            use_adjusted_p=use_adjusted_p_weight,
            cell_types=cell_types,
            cell_order=st.session_state.cell_type_order,
            n_perm=n_perms,
            reverse_diff=reverse_direction,
            cmap_name=w_cmap_name,
            figsize=(w_fig_x, w_fig_y),
            font_size=w_font_size,
            dot_color=w_dot_color,
            dot_alpha=w_dot_alpha,
            dot_edge_color=w_dot_edge_color,
            dot_edge_width=w_dot_edge_width,
            max_dot_size=w_max_dot_size,
            annot=w_annot,
            linewidths=w_linewidths,
            linecolor=w_linecolor
        )
        
        st.pyplot(fig_weight_heatmap)
        
        # Save and download
        weight_heatmap_path = f"{cellchat_temp_dir}/weight_difference_heatmap{'_adjP' if use_adjusted_p_weight else ''}.pdf"
        fig_weight_heatmap.savefig(weight_heatmap_path, bbox_inches='tight')
        
        with open(weight_heatmap_path, "rb") as pdf_file:
            st.download_button(
                label="Download Weight Difference Heatmap",
                data=pdf_file.read(),
                file_name=f"weight_difference_heatmap{'_adjP' if use_adjusted_p_weight else ''}.pdf",
                mime="application/pdf"
            )

    
    with results_tabs[3]:
        st.header("Pathway-Specific Heatmaps")
        
        # Get all available pathways
        if 'result1' in perm_results and 'netP' in perm_results['result1'] and 'pathways' in perm_results['result1']['netP']:
            pathways1 = set(perm_results['result1']['netP']['pathways'])
        else:
            pathways1 = set()
            
        if 'result2' in perm_results and 'netP' in perm_results['result2'] and 'pathways' in perm_results['result2']['netP']:
            pathways2 = set(perm_results['result2']['netP']['pathways'])
        else:
            pathways2 = set()
            
        all_pathways = sorted(pathways1.union(pathways2))
        
        if not all_pathways:
            st.warning("No pathways available for heatmap visualization.")
        else:
            # Initialize session state for pathway selection if not exists
            if 'selected_pathway' not in st.session_state:
                st.session_state.selected_pathway = all_pathways[0]
                
            # Add a checkbox to toggle p-value display
            use_adjusted_p = st.checkbox("Use BH-adjusted p-values", value=False, key="use_adjusted_p_pathway")

            # Pathway selection with callback function to update session state
            def on_pathway_change():
                st.session_state.selected_pathway = st.session_state.pathway_selector

            selected_pathway = st.selectbox(
                "Select pathway for heatmap:",
                all_pathways,
                key="pathway_selector",
                index=all_pathways.index(st.session_state.selected_pathway) if st.session_state.selected_pathway in all_pathways else 0,
                on_change=on_pathway_change
            )

            # Use the pathway from session state
            current_pathway = st.session_state.selected_pathway

            # Filter data for the selected pathway
            pathway_data = perm_results['adjusted_p_values']['p_values_prob_adjusted'][
                perm_results['adjusted_p_values']['p_values_prob_adjusted']['pathway'] == current_pathway
            ]

            # Set which p-value column to use
            p_val_col = 'p_value_prob'
            adj_p_val_col = 'p_adj_BH_prob'
            reverse_direction = st.checkbox("Change control group", value=False,
                               help="Toggle to view Group2 vs Group1 or Group1 vs Group2")

            # --- Heatmap display options ---
            with st.expander("Heatmap display options", expanded=False):
                # Colormap selection
                st.markdown("##### Colormap")
                p_change_cmap = st.checkbox("Change color map?", key="p_change_cmap")
                p_cmap_name = None  # Default: use built-in diverging palette
                if p_change_cmap:
                    p_create_custom = st.checkbox("Create custom color map?", key="p_create_custom")
                    if not p_create_custom:
                        p_cat_list = list(COLORMAP_CATEGORIES.keys())
                        p_cmap_cat = st.selectbox("Select colormap category",
                                                  options=p_cat_list,
                                                  index=p_cat_list.index('Diverging'),
                                                  key="p_cmap_cat")
                        p_cmap_options = COLORMAP_CATEGORIES[p_cmap_cat]
                        p_default_idx = p_cmap_options.index('bwr') if 'bwr' in p_cmap_options else 0
                        p_cmap_name = st.selectbox("Select colormap",
                                                   options=p_cmap_options,
                                                   index=p_default_idx,
                                                   key="p_cmap_sel")
                        p_inv_cmap = st.checkbox("Inverse color map?", key="p_inv_cmap")
                        if p_inv_cmap:
                            p_cmap_name = p_cmap_name + "_r"
                        show_colormap(p_cmap_name)
                    else:
                        p_min_c = st.color_picker("Min color:", "#0096FF", key="p_min_c")
                        p_center_c = st.color_picker("Center color:", "#ffffff", key="p_center_c")
                        p_max_c = st.color_picker("Max color:", "#EE4B2B", key="p_max_c")
                        p_cmap_name = create_custom_cmap([p_min_c, p_center_c, p_max_c], name="custom_pathway")
                        show_colormap(p_cmap_name)

                # Figure size
                st.markdown("##### Plot size")
                p_col_size1, p_col_size2 = st.columns(2)
                with p_col_size1:
                    p_fig_x = st.number_input("Width:", value=10.0, min_value=4.0, max_value=30.0, step=0.5, key="p_fig_x")
                with p_col_size2:
                    p_fig_y = st.number_input("Height:", value=9.0, min_value=4.0, max_value=30.0, step=0.5, key="p_fig_y")

                # Font size
                p_font_size = st.slider("Font size:", min_value=6, max_value=24, value=12, key="p_font_size")

                # Annotation
                p_annot = st.checkbox("Show values on cells", value=False, key="p_annot")

                # Grid lines
                st.markdown("##### Grid lines")
                p_col_grid1, p_col_grid2 = st.columns(2)
                with p_col_grid1:
                    p_linewidths = st.slider("Line width:", min_value=0.0, max_value=3.0, value=0.5, step=0.1, key="p_linewidths")
                with p_col_grid2:
                    p_linecolor = st.color_picker("Line color:", "#FFFFFF", key="p_linecolor")

                # Dot options
                st.markdown("##### P-value dot settings")
                p_col_dot1, p_col_dot2 = st.columns(2)
                with p_col_dot1:
                    p_dot_color = st.color_picker("Dot fill color:", "#000000", key="p_dot_color")
                with p_col_dot2:
                    p_dot_alpha = st.slider("Dot transparency:", min_value=0.0, max_value=1.0, value=1.0, step=0.1, key="p_dot_alpha")

                p_col_dot3, p_col_dot4 = st.columns(2)
                with p_col_dot3:
                    p_dot_edge_color = st.color_picker("Dot edge color:", "#000000", key="p_dot_edge_color")
                with p_col_dot4:
                    p_dot_edge_width = st.slider("Dot edge width:", min_value=0.0, max_value=3.0, value=0.1, step=0.1, key="p_dot_edge_width")

                p_max_dot_size = st.slider("Max dot size:", min_value=5, max_value=50, value=20, key="p_max_dot_size")

            # Create the heatmap with custom cell order if available
            if reverse_direction:
                pathway_title = f"Probability Differences - {current_pathway}: {group1} vs {group2}"
            else:
                pathway_title = f"Probability Differences - {current_pathway}: {group2} vs {group1}"

            fig_pathway = create_refined_heatmap(
                pathway_data,
                'actual_prob_diff',
                p_val_col,
                title=pathway_title,
                adj_p_value_var=adj_p_val_col,
                use_adjusted_p=use_adjusted_p,
                is_pathway=True,
                cell_types=cell_types,
                cell_order=st.session_state.cell_type_order,
                n_perm=n_perms,
                reverse_diff=reverse_direction,
                cmap_name=p_cmap_name,
                figsize=(p_fig_x, p_fig_y),
                font_size=p_font_size,
                dot_color=p_dot_color,
                dot_alpha=p_dot_alpha,
                dot_edge_color=p_dot_edge_color,
                dot_edge_width=p_dot_edge_width,
                max_dot_size=p_max_dot_size,
                annot=p_annot,
                linewidths=p_linewidths,
                linecolor=p_linecolor
            )
            
            st.pyplot(fig_pathway)
            
            # Save and download
            pathway_pdf_path = f"{cellchat_temp_dir}/pathway_{current_pathway}_heatmap{'_adjP' if use_adjusted_p else ''}.pdf"
            fig_pathway.savefig(pathway_pdf_path, bbox_inches='tight')
            
            with open(pathway_pdf_path, "rb") as pdf_file:
                st.download_button(
                    label=f"Download {current_pathway} Pathway Heatmap",
                    data=pdf_file.read(),
                    file_name=f"pathway_{current_pathway}_heatmap{'_adjP' if use_adjusted_p else ''}.pdf",
                    mime="application/pdf"
                )


def render_monitor_tab():
    """Job Monitor tab - shows running/completed permutation jobs."""
    st.subheader("Job Monitor")

    clear_old_directories(JOBS_DIR, date=7)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False, key="perm_auto_refresh")

    if st.button("Refresh", key="perm_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _perm_monitor_fragment():
        jobs = get_all_perm_jobs()

        if not jobs:
            st.info("No jobs found.")
        else:
            for job in jobs:
                s = job["status"]
                c = job["config"]
                status_str = s.get("status", "unknown")
                color = STATUS_COLORS.get(status_str, "gray")

                col_id, col_status, col_info = st.columns([2, 2, 4])
                with col_id:
                    g1 = c.get("group1", "?")
                    g2 = c.get("group2", "?")
                    label = f"**{g1} vs {g2}**"
                    st.markdown(label)
                with col_status:
                    st.markdown(f":{color}[{status_str.upper()}]")
                with col_info:
                    n_perms = c.get("n_perms", "?")
                    n_cpus = c.get("n_cpus", "?")
                    species = c.get("species", "?")
                    st.markdown(f"{species} / {n_perms} perms / {n_cpus} CPUs")

                progress = s.get("progress_pct", 0) / 100
                st.progress(progress, text=s.get("step", ""))

                with st.expander("Details"):
                    st.markdown(f"**Created:** {c.get('created_at', '?')}")
                    st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                    st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                    st.markdown(f"**Celltype key:** {c.get('celltype_key', '?')}")
                    st.markdown(f"**Union mode:** {c.get('union_mode', '?')}")
                    st.markdown(f"**DEG every perm:** {c.get('do_every_deg', '?')}")

                    if s.get("error"):
                        st.error(f"Error: {s['error']}")

                    log_path = os.path.join(job["dir"], "pipeline.log")
                    if os.path.exists(log_path):
                        if st.button("Show log", key=f"perm_log_{job['name']}"):
                            with open(log_path) as f:
                                lines = f.readlines()
                                tail = lines[-80:] if len(lines) > 80 else lines
                                st.code("".join(tail), language="text")

                    if status_str == "done":
                        results_path = os.path.join(job["dir"], "results.pkl")
                        if os.path.exists(results_path):
                            # Automatically load into session state (most recently completed job)
                            if "perm_results_job" not in st.session_state or st.session_state.perm_results_job != job["name"]:
                                with open(results_path, "rb") as f:
                                    result_data = pickle.load(f)
                                perm_results = {
                                    "actual_diff": result_data["actual_diff"],
                                    "adjusted_p_values": result_data["adjusted_p_values"],
                                }
                                if "result1" in result_data:
                                    perm_results["result1"] = result_data["result1"]
                                if "result2" in result_data:
                                    perm_results["result2"] = result_data["result2"]
                                st.session_state.perm_results = perm_results
                                st.session_state.cell_types = result_data.get("cell_types", [])
                                st.session_state.group1 = result_data["group1"]
                                st.session_state.group2 = result_data["group2"]
                                st.session_state.perm_results_job = job["name"]
                                if "significance_threshold" not in st.session_state:
                                    st.session_state.significance_threshold = 0.05

                            st.success("Results available in **Results** tab.")

                            # Download button
                            with open(results_path, "rb") as f:
                                st.download_button(
                                    label="Download results.pkl",
                                    data=f.read(),
                                    file_name=f"cellchat_perm_{c.get('group1', '')}_{c.get('group2', '')}_{c.get('n_perms', '')}perms.pkl",
                                    mime="application/octet-stream",
                                    key=f"perm_dl_{job['name']}",
                                )

    _perm_monitor_fragment()


def _load_pkl_and_visualize(pickled_data):
    """Shared helper that builds perm_results from PKL data and renders the visualization."""
    required_keys = ['group1', 'group2', 'actual_diff', 'adjusted_p_values']
    missing_keys = [key for key in required_keys if key not in pickled_data]
    if missing_keys:
        st.error(f"Invalid permutation results file. Missing required data: {', '.join(missing_keys)}")
        return

    group1 = pickled_data['group1']
    group2 = pickled_data['group2']
    perm_results = {
        'actual_diff': pickled_data['actual_diff'],
        'adjusted_p_values': pickled_data['adjusted_p_values']
    }

    if 'cell_types' in pickled_data:
        cell_types = pickled_data['cell_types']
    elif 'prob_diff' in pickled_data['actual_diff'] and len(pickled_data['actual_diff']['prob_diff']) > 0:
        cell_types_from_source = pickled_data['actual_diff']['prob_diff']['source'].unique()
        cell_types_from_target = pickled_data['actual_diff']['prob_diff']['target'].unique()
        cell_types = sorted(set(cell_types_from_source) | set(cell_types_from_target))
    else:
        st.error("Could not determine cell types from the pickle file.")
        return

    if 'result1' in pickled_data:
        perm_results['result1'] = pickled_data['result1']
    if 'result2' in pickled_data:
        perm_results['result2'] = pickled_data['result2']
    if 'permutation_results' in pickled_data:
        perm_results['permutation_results'] = pickled_data['permutation_results']

    n_perms = pickled_data.get('n_perms',
              pickled_data.get('parameters', {}).get('n_perms', '?'))

    st.success(f"Loaded: {group1} vs {group2} ({n_perms} permutations, {len(cell_types)} cell types)")

    if 'significance_threshold' not in st.session_state:
        st.session_state.significance_threshold = 0.05

    display_visualizations(
        perm_results=perm_results,
        cell_types=cell_types,
        group1=group1,
        group2=group2,
        significance_threshold=st.session_state.significance_threshold
    )


def render_results_tab():
    """Results tab - upload PKL or load from job monitor, visualize."""
    st.subheader("Results Viewer")

    # Source 1: Upload PKL file
    uploaded_pkl = st.file_uploader(
        "Upload results PKL file",
        type=['pkl'],
        help="Previously saved permutation results (.pkl)",
        key="results_tab_pkl_uploader",
    )
    if uploaded_pkl is not None:
        try:
            with st.spinner('Loading permutation results...'):
                pickled_data = pickle.load(uploaded_pkl)
            _load_pkl_and_visualize(pickled_data)
            return
        except Exception as e:
            st.error(f"Error loading pickle file: {str(e)}")
            st.exception(e)
            return

    # Source 2: Loaded from Job Monitor via session state
    if 'perm_results' in st.session_state:
        g1 = st.session_state.get('group1', '?')
        g2 = st.session_state.get('group2', '?')
        st.info(f"Showing results loaded from Job Monitor: {g1} vs {g2}")
        display_visualizations(
            perm_results=st.session_state.perm_results,
            cell_types=st.session_state.get('cell_types', []),
            group1=g1,
            group2=g2,
            significance_threshold=st.session_state.get('significance_threshold', 0.05),
        )
        return

    st.info("Upload a results PKL file, or load results from the Job Monitor tab.")


def render_analysis_tab():
    """Analysis tab - file upload, parameter setup, run analysis."""
    # Main panel
    st.header("Data Settings")

    uploaded_file = st.file_uploader("Upload h5ad file", type=['h5ad'],
                                 help="AnnData file for CellChat permutation analysis")
    if uploaded_file is None:
        _server_file = server_file_tree_browser(
            label="Or select an h5ad file from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix="ccp_h5ad", multiple=False)
        if _server_file:
            uploaded_file = ServerUploadedFile(_server_file)
    if uploaded_file is not None:
        # Handle h5ad file (existing code)
            try:
                if 'adata' not in st.session_state or st.session_state.get('uploaded_file_name') != uploaded_file.name:
                    with st.spinner('Reading AnnData file...'):
                        adata = sc.read_h5ad(uploaded_file)
                    st.session_state.adata = adata
                    st.session_state.uploaded_file_name = uploaded_file.name
                    # Reset analysis state when a new file is uploaded
                    st.session_state.analysis_completed = False
                    st.session_state.current_mode = "setup"
                    st.session_state.analysis_parameters = {}
                    if 'perm_results' in st.session_state:
                        del st.session_state.perm_results
                else:
                    adata = st.session_state.adata
                
                st.success(f"Successfully loaded file: {uploaded_file.name}")


            
                # Display summary info
                st.write(f"Cells: {adata.n_obs}, Genes: {adata.n_vars}")
                
                # Show available categorical variables for cell type
                categorical_cols = [col for col in adata.obs.columns if isinstance(adata.obs[col].dtype, pd.CategoricalDtype)]
                other_cols = [col for col in adata.obs.columns if col not in categorical_cols]
                
                # Select cell type annotation column
                default_celltype_idx = find_first_index_or_default(
                    categorical_cols, 
                    ['cell.ident', 'cell_type', 'celltype', 'seurat_clusters'],
                    0
                )
                celltype_key = st.selectbox(
                    "Select cell type annotation column:",
                    categorical_cols,
                    index=min(default_celltype_idx, len(categorical_cols)-1) if categorical_cols else 0,
                    help="Column to use for cell type annotations"
                )
                cell_list = sorted(adata.obs[celltype_key].cat.categories.to_list() if hasattr(adata.obs[celltype_key], 'cat') else sorted(adata.obs[celltype_key].unique()))
                st.write(", ".join(cell_list))

                # Select group comparison column
                default_group_idx = find_first_index_or_default(
                    categorical_cols, 
                    ['orig.ident', 'stimulus', 'condition', 'treatment', 'sample'],
                    0
                )
                splitby_key = st.selectbox(
                    "Select grouping variable for comparison:",
                    categorical_cols,
                    index=min(default_group_idx, len(categorical_cols)-1) if categorical_cols else 0,
                    help="Column to split the dataset for comparison"
                )

                # Get available groups from the selected grouping variable
                if splitby_key:
                    available_groups = adata.obs[splitby_key].cat.categories.tolist() if hasattr(adata.obs[splitby_key], 'cat') else sorted(adata.obs[splitby_key].unique())
                    
                    # If there are exactly 2 groups, select them by default
                    if len(available_groups) == 2:
                        group1 = available_groups[0]
                        group2 = available_groups[1]
                    else:
                        # Otherwise let the user select
                        group1 = st.selectbox("Select first group", available_groups, index=0)
                        remaining_groups = [g for g in available_groups if g != group1]
                        group2 = st.selectbox("Select second group", remaining_groups, index=0)
                    
                    # Display cell counts for selected groups
                    g1_count = (adata.obs[splitby_key] == group1).sum()
                    g2_count = (adata.obs[splitby_key] == group2).sum()
                    st.write(f"Group 1 ({group1}): {g1_count} cells")
                    st.write(f"Group 2 ({group2}): {g2_count} cells")
                
                # Available data layers
                available_layers = list(adata.layers.keys()) if hasattr(adata, 'layers') else []
                st.write(f"Available data layers: {', '.join(available_layers) if available_layers else 'No additional layers'}")
                
                data_layer = st.selectbox(
                    "Select data layer:",
                    ['X (default)'] + available_layers,
                    index=0,
                    help="Data layer to use for analysis"
                )
                
                # Infer species from gene names
                species = st.radio("Species:", ('mouse', 'human'), 
                                  index=check_species_index(adata.var.index.to_list()[:50]))
                
                # Analysis settings 
                st.header("Analysis Settings")
                
                with st.expander("CellChat Analysis Settings", expanded=True):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        selected_types = st.multiselect(
                            "Signaling types to analyze:",
                            ["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact", "Non-protein Signaling"],
                            default=["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact"],
                            help="Types of cellular communication to include in the analysis"
                        )
                        
                        # expr_prop is unused inside cellchat_minimal_analysis_optimized
                        # (a leftover from an old bug). The necessary expression/DE filters are
                        # applied via thresh.pc / thresh.fc / thresh.p (through deg_params).
                        expr_prop = 0.0
                        
                        thresh_p = st.number_input(
                            'P-value threshold for differential expression:',
                            min_value=0.0, max_value=0.9, step=0.01, value=0.05,
                            help="Threshold for Wilcoxon test for overexpressed genes"
                        )
                        
                        min_cells = st.number_input(
                            'Minimum cells per group:',
                            min_value=5, max_value=50, step=5, value=10,
                            help="Minimum number of cells required in each group"
                        )

                        population_size = st.checkbox("population.size", value=False, help="Communication between clusters with more cells is scored more strongly (higher probability).")

                        st.markdown("---")
                        fun_type = st.radio("Method to calculate average expression per cell group", ['triMean','truncatedMean'], index = 0, help="The number of estimated ligand-receptor pairs depends on how the average gene expression per cell group is computed. Trimean produces fewer interactions than other methods. CellChat has been shown to perform better at predicting stronger interactions, which is very useful for narrowing down interactions for experimental validation. Trimean approximates a 25%-trimmed mean, meaning the average expression is zero if fewer than 25% of cells in a group express the gene. truncatedMean lets you set a 5%, 10%, etc. trimmed mean.")

                        st.markdown("*To reduce stringency for pathway selection, use truncatedMean.*")
                        trim = st.number_input("Trimming for truncated mean:", min_value=0.00, max_value=0.25, value=0.10)

                        st.markdown("---")                    
                        apply_pval_filter = st.checkbox("Filter interaction pathways by P value", value=True)

                        trim_threshold = st.number_input('Filtering P threshold:', 
                                                   min_value=0.01, max_value=0.20, step=0.01, value=0.05)

                       # r_patcher = st.checkbox("Fine-tune to match R calc results", value=False,
                        #    help="Absorbs some of the difference from R's calculation results. Weight is approximated even without checking this.")
                        r_patcher = False


                  
                    with col2:
                        # Permutation settings
                        n_perms = st.radio(
                            "Number of permutations:",
                            [10, 50, 100, 500, 1000],
                            index=2,  # Default to 100
                            help="Number of permutations for statistical testing"
                        )
                        
                        do_every_deg = st.checkbox(
                            "Calc DEG every permutation step?", value=False,
                            help=(
                                "**This setting changes which null hypothesis you are testing. "
                                "The default is off, which follows R CellChat.**\n\n"
                                "**Off (default, recommended)** - the genes and L-R pairs settled by the "
                                "initial DEG analysis are held fixed; each permutation only reshuffles the "
                                "cluster labels of cells and recomputes the communication probability.\n"
                                "- Null hypothesis: for this fixed set of L-R pairs, the association between "
                                "cluster label and expression is random.\n"
                                "- This is the procedure in R CellChat 2.1.2's computeCommunProb: it never "
                                "calls identifyOverExpressedGenes inside the permutation loop, and the L-R set "
                                "(nLR) is settled before it. **Use this if you want to compare against R.**\n\n"
                                "**On** - DEGs are recomputed for every permutation, so the gene set is rebuilt "
                                "each time.\n"
                                "- Null hypothesis: the output of the whole analysis procedure, gene selection "
                                "included, is random.\n"
                                "- Folding the variability of gene selection into the null makes the test more "
                                "conservative (p-values tend to be larger).\n"
                                "- It is **not the published CellChat method, so its p-values are not directly "
                                "comparable with R CellChat's.**\n"
                                "- It also takes considerably longer, since DEGs are computed per permutation.\n\n"
                                "Either way, the permutation DEG thresholds are kept identical to the observed "
                                "run (thresh.pc=0 / thresh.fc=0, the R defaults)."
                            ))

                        if do_every_deg:
                            union_mode  = st.radio(
                                "Use individual overexpressed genes, or union or intersection from both groups",
                                ['individual','union','intersection'],
                                index=0,
                                help="Identifies overexpressed genes individually or from both groups and uses their union/intersect for analysis. In the CellChat tutorial, data filtered individually by DEG etc. is analyzed, and LR analysis is performed on those genes. Consequently, some genes are excluded from consideration on one side. Also, LR pairs that are not significant in an individual analysis get an interaction score of 0."
                            )
                        else:
                            union_mode  = st.radio(
                                "Use individual overexpressed genes, or union or intersection from both groups",
                                ['union','intersection'],
                                index=0,
                                help="Identifies overexpressed genes individually or from both groups and uses their union/intersect for analysis. In the CellChat tutorial, data filtered individually by DEG etc. is analyzed, and LR analysis is performed on those genes. Consequently, some genes are excluded from consideration on one side. Also, LR pairs that are not significant in an individual analysis get an interaction score of 0."
                            )

                        optimal_n_jobs = suggest_optimal_n_jobs()
                     #   st.info(f"For best performance, we recommend using {optimal_n_jobs} CPU cores.")
                        cpu_n = os.cpu_count()
                        
                        n_cpus = st.slider(
                            "Number of CPUs:",
                            min_value=1, max_value=cpu_n, step=1, value=int(cpu_n/8-2),
                            help="Number of CPU cores to use for parallel processing"
                        )

                        use_gpu = False
                        gpu_hybrid = False
                        gpu_precision = False
                     #   gpu_hybrid = st.checkbox("Use GPU?", value=False)
                     #   if gpu_hybrid:  # probably unnecessary, but kept for reference
                     #       use_gpu = True
                     #   else:
                     #       use_gpu = False

                      #  gpu_precision = st.checkbox("float64 calculation?", value=False)

                    
                    # Store current settings
                    current_settings = {
                        'celltype_key': celltype_key,
                        'splitby_key': splitby_key,
                        'group1': group1,
                        'group2': group2,
                        'data_layer': None if data_layer == 'X (default)' else data_layer,
                        'species': species,
                        'selected_types': selected_types,
                        'expr_prop': expr_prop,
                        'thresh_p': thresh_p,
                        'min_cells': min_cells,
                        'n_perms': n_perms,
                        'n_cpus': n_cpus,
                        'cell_list': cell_list
                    }
                    
                    # Add "Run Analysis" button only if needed
                    if not st.session_state.analysis_completed or current_settings != st.session_state.analysis_parameters:
                        # Save current settings for comparison
                        st.session_state.analysis_parameters = current_settings.copy()

                        if st.button("Run Analysis (Background)", key="run_analysis"):
                            # Build config for the background worker
                            job_config = {
                                'celltype_key': celltype_key,
                                'splitby_key': splitby_key,
                                'group1': group1,
                                'group2': group2,
                                'data_layer': None if data_layer == 'X (default)' else data_layer,
                                'species': species,
                                'selected_types': selected_types,
                                'expr_prop': expr_prop,
                                'thresh_p': thresh_p,
                                'min_cells': min_cells,
                                'n_perms': n_perms,
                                'n_cpus': n_cpus,
                                'cell_list': cell_list,
                                'use_gpu': use_gpu,
                                'gpu_precision': gpu_precision,
                                'do_every_deg': do_every_deg,
                                'union_mode': union_mode,
                                'population_size': population_size,
                                'fun_type': fun_type,
                                'trim': trim,
                                'apply_pval_filter': apply_pval_filter,
                                'trim_threshold': trim_threshold,
                                'r_patcher': r_patcher,
                            }
                            with st.spinner("Saving data and submitting job..."):
                                job_id = submit_perm_job(job_config, adata)
                            st.success(f"Job {job_id} submitted! Switch to **Job Monitor** tab to track progress.")
                            st.info("You can close this browser tab - the analysis will continue in the background.")

                # Visualization mode (from session_state or loaded results)
                if st.session_state.current_mode == "visualization" or st.session_state.analysis_completed:

                    
                    # Add a separate button for visualizing results
                    st.markdown("---")
                    if st.button("Show Visualizations", key="show_viz") or 'show_visualization' in st.session_state:

                        # Add visualization controls
                        st.header("Visualization Settings")
                        
                        # Initialize significance threshold in session state if not exists
                        if 'significance_threshold' not in st.session_state:
                            st.session_state.significance_threshold = 0.05
                        
                        # Function to update threshold in session state
                        def update_threshold():
                            st.session_state.significance_threshold = st.session_state.threshold_slider
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            significance_threshold = st.slider(
                                "Default significance threshold:",
                                min_value=0.001,
                                max_value=0.1,
                                value=st.session_state.significance_threshold,
                                step=0.001,
                                key="threshold_slider",
                                on_change=update_threshold
                            )


                        if 'perm_results' in st.session_state:
                            # Display results
                            perm_results = st.session_state.perm_results
                            cell_types = st.session_state.cell_types
                            group1 = st.session_state.group1
                            group2 = st.session_state.group2
                            
                            # Set flag to indicate visualization is shown
                            st.session_state.show_visualization = True
                            
                            # Display visualizations
                            display_visualizations(
                                perm_results=perm_results,
                                cell_types=cell_types,
                                group1=group1,
                                group2=group2,
                                significance_threshold=st.session_state.significance_threshold
                            )
                            
                            # Offer to save the entire permutation results
                            st.markdown("---")
                            st.header("Save Permutation Results")
                            if st.button("Prepare permutation results for download"):

                                try:
                                    # Prepare data for download
                                    result_data = {
                                        'group1': group1,
                                        'group2': group2,
                                        'n_perms': st.session_state.analysis_parameters['n_perms'],
                                        'actual_diff': perm_results['actual_diff'],
                                        'adjusted_p_values': perm_results['adjusted_p_values'],
                                        'parameters': st.session_state.analysis_parameters,  # use analysis_parameters instead of cellchat_params
                                        'timestamp': time.time(),
                                        'file_name': uploaded_file.name
                                    }
                                        # Save the netP portion of result1 and result2 to retain pathway information
                                    if 'result1' in perm_results and 'netP' in perm_results['result1']:
                                        result_data['result1'] = {'netP': perm_results['result1']['netP']}
                                    
                                    if 'result2' in perm_results and 'netP' in perm_results['result2']:
                                        result_data['result2'] = {'netP': perm_results['result2']['netP']}
                                    # Serialize to file
                                    with st.spinner("Serializing permutation results..."):
                                        pickled_data = pickle.dumps(result_data)
                                        
                                        # Offer download
                                        st.download_button(
                                            label="Download permutation analysis results",
                                            data=pickled_data,
                                            file_name=f"cellchat_permutation_{group1}_vs_{group2}_{n_perms}perms.pkl",
                                            mime="application/octet-stream"
                                        )
                                        
                                        st.success("Permutation results prepared for download!")
                                except Exception as e:
                                    st.error(f"Error preparing results for download: {str(e)}")
                                    st.exception(e)                       
                            
                        else:
                            st.error("No results to visualize. Please run the analysis first.")
                    
                    # Add a button to reset and run a new analysis
                    st.markdown("---")
                    if st.button('Reset Analysis'):
                        # Reset all relevant session state variables
                        st.session_state.analysis_completed = False
                        st.session_state.current_mode = "setup"
                        if 'perm_results' in st.session_state:
                            del st.session_state.perm_results
                        if 'show_visualization' in st.session_state:
                            del st.session_state.show_visualization
                        if 'selected_pathway' in st.session_state:
                            del st.session_state.selected_pathway
                        if 'significance_threshold' in st.session_state:
                            del st.session_state.significance_threshold
                        st.rerun()
            
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
                st.exception(e)


# =============================================================================
#  Entry point
# =============================================================================

if __name__ == "__main__":
    # Main title
    st.title("CellChat Permutation Comparison Analysis")

    # Initialize session state variables if they don't exist
    if 'analysis_parameters' not in st.session_state:
        st.session_state.analysis_parameters = {}
    if 'analysis_completed' not in st.session_state:
        st.session_state.analysis_completed = False
    if 'current_mode' not in st.session_state:
        st.session_state.current_mode = "setup"  # "setup", "running", or "visualization"
    if 'cell_type_order' not in st.session_state:
        st.session_state.cell_type_order = None

    # Sidebar
    with st.sidebar:
        st.title("Settings")

        # Cell type order settings (only shown when cell types are available)
        if 'cell_types' in st.session_state:
            st.header("Cell Type Display Settings")
            sort_cell = st.checkbox("Change cell type order?", key="sort_cell_checkbox")

            if sort_cell:
                with st.form("Sorter"):
                    sorted_cell_types = sort_items(sorted(st.session_state.cell_types))
                    submitted_sort = st.form_submit_button("Done sorting")
                st.session_state.cell_type_order = sorted_cell_types
            else:
                st.session_state.cell_type_order = None

    # Tabs
    tab_analysis, tab_monitor, tab_results = st.tabs(["New Analysis", "Job Monitor", "Results"])

    with tab_monitor:
        render_monitor_tab()

    with tab_results:
        render_results_tab()

    with tab_analysis:
        render_analysis_tab()