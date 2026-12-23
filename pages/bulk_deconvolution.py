"""Bulk RNA-seq deconvolution.

Estimate per-sample cell-type proportions from a bulk RNA-seq expression matrix.
Supported methods:
  - MCPcounter / mMCPcounter: marker-based, no reference required, immune-focused
  - BisqueRNA / MuSiC / DWLS / BayesPrism: reference-based, using an scRNA-seq
    reference (h5ad). Covers all cell types, not just immune cells — e.g.
    fibroblasts, cardiomyocytes, and other non-immune populations
  - ImmuCellAI 2.0: built-in reference (human normal/tumor)

Running several methods in sequence accumulates their results in
`st.session_state`; the "cross-method comparison" section at the bottom lets
you compare shared cell types side by side (useful for checking sparse/dense
and algorithm differences).

The slow methods (DWLS / BayesPrism) do not run inside the page: they are
submitted as jobs to a background worker (`bulk_deconv_worker.py`). A job lives
in `temp/bulk_deconv_jobs/<job_id>/` and keeps running after the browser is
closed; load its result from the job monitor when it is done.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helper_func import set_japanese_font
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT
set_japanese_font()   # Enables CJK glyph rendering in figures (harmless no-op if no CJK font is installed)

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

st.set_page_config(page_title="Bulk deconvolution (cell-type proportion)", page_icon="🧪", layout="wide")
st.title("🧪 Bulk deconvolution (cell-type proportion)")
st.caption(
    "Estimate the cell-type composition of each sample from a bulk RNA-seq expression matrix."
    " Supported: MCPcounter / mMCPcounter / BisqueRNA / MuSiC / DWLS / BayesPrism / ImmuCellAI 2.0 / BRETIGEA (brain)."
    " To see immune cells alongside non-immune populations (fibroblasts / cardiomyocytes, etc.) at the same time,"
    " use one of the scRNA reference-based methods (BisqueRNA / MuSiC / DWLS / BayesPrism), and compare results"
    " across methods at the bottom of the page."
)

with st.expander("ℹ️ What is deconvolution / what can it tell you", expanded=False):
    st.markdown("""
**Bulk deconvolution** decomposes the mixed expression profile of a bulk RNA-seq
sample into per-cell-type proportions or relative abundances. For tissue samples,
tumor biopsies, etc., it lets you estimate "which cell types increased or decreased."

### Method overview

| Method | Input | Reference | Species | Output | Scale required |
|---|---|---|---|---|---|
| **MCPcounter** | matrix only | built-in marker (10 cell types) | human | abundance score (≠ proportion) | log2(TPM+1) recommended (linear TPM/RSEM-normalized also works) |
| **mMCPcounter** | matrix only | built-in marker (16) | **mouse** | abundance score | log2(TPM+1) recommended (median aggregation is scale-tolerant) |
| **BisqueRNA** | matrix + scRNA reference (h5ad) | user-provided | **both species** | proportion (sums to 1, **dense**) | linear **raw counts required** (source: internally converts counts→CPM; TPM breaks the per-gene calibration) |
| **MuSiC** | matrix + scRNA reference (h5ad) | user-provided | **both species** | proportion (sums to 1, **sparse**) | linear **raw counts required** (official tutorial: "MuSiC requires raw read counts for both bulk and single-cell") |
| **DWLS** | matrix + scRNA reference (h5ad) | user-provided | **both species** | proportion (sums to 1, dense) | linear **raw counts required** (builds cell-type signatures with MAST, then dampened weighted least squares; robust for rare cell types) |
| **BayesPrism** | matrix + scRNA reference (h5ad) | user-provided | **both species** | proportion (sums to 1, dense) | linear **raw counts required** (Gibbs sampling; robust for tumor / heterogeneous tissue, supports malignant-cell specification. **slow**) |
| **ImmuCellAI 2.0** | matrix only | built-in (51 normal / 53 tumor) | **human** (mouse is a reference value only) | proportion (sums to 1) | linear TPM |
| **BRETIGEA** | matrix only | built-in brain marker (ast/mic/neu/oli/opc/end) | **both species** | **relative abundance score** (≠ absolute proportion) | VST or log2(TPM+1) recommended |
| ~~ImmuCC~~ | matrix only | built-in (mouse tissue-specific) | mouse | (temporarily disabled in the UI, requires subprocess strategy) | - |
| ~~EpiDISH~~ | — | — | — | (removed: a methylation-only tool, not suitable for RNA-seq) | - |

### Main categories

| Category | Methods |
|---|---|
| **Reference-free** (marker-based) | MCPcounter / mMCPcounter / ImmuCellAI 2.0 / BRETIGEA |
| **Brain bulk (6 major cell types incl. EC)** | **BRETIGEA** — built-in brain marker; score can be used as a DESeq2 covariate |
| **Uses an scRNA-seq reference** | BisqueRNA / MuSiC / DWLS / BayesPrism — can use your own scRNA-seq reference |
| **Estimates immune + non-immune (fibroblast / cardiomyocyte / endothelial …) simultaneously** | BisqueRNA / MuSiC / DWLS / BayesPrism — estimates every cell type present in the reference (not possible with marker-based / immune-specific methods) |

### Caveats
- Input scale: **the required log/linear scale differs by method**, so the `apply log2` checkbox in the UI above tracks the selected method (hidden for methods that require linear input)
- Gene ID: HUGO symbol (HGNC) is the standard. For Ensembl IDs, verify species match and the number of shared genes
- **Bulk RNA-seq carries no cell-count information** → the output is a **relative proportion / abundance**, not an absolute cell count
- Output type: **proportion** (sums to 1) vs. **abundance score** (each cell type independent) — interpret accordingly
""")

with st.expander("📊 BisqueRNA vs. MuSiC — when to use which", expanded=False):
    st.markdown("""
Both methods use an scRNA-seq reference plus subject-level information, but they
differ substantially in the **sparsity of their solution**.

### Algorithmic differences

| Property | **BisqueRNA** | **MuSiC** |
|---|---|---|
| Algorithm | reference-based regression (NNLS-like) | **weighted NNLS** |
| Use of subjects | builds a **pseudo-bulk per subject to smooth the reference** | weights each gene by the **inverse of its inter-subject variance** |
| Solution | **dense** (nonzero value for every cell type) | **sparse** (concentrated in a few cell types, others driven to 0) |
| Cell types forced to 0 | almost none | cell types with weak match to the reference are forced to 0 |

### Why the sparsity differs

- **MuSiC**: genes that poorly distinguish cell types (high cross-subject variance) get near-zero weight
  → fewer effective genes remain to support that cell type's signature
  → NNLS tends to select 0 for it
  → **the same tendency as CIBERSORT and granulator SVR** (sparse is the default behavior)
- **BisqueRNA**: smooths the reference via pseudo-bulk, with no weight correction
  → even a weak signal tends to leave a non-zero value

### Choosing between them

| Situation | Recommendation |
|---|---|
| **Tissue with many mixed cell types** (heart, liver, kidney, tumor, etc.) | **BisqueRNA** — reflects even trace amounts of every cell type |
| **Pure / homogeneous culture** (BMDM, cell lines, sorted cells, etc.) | **MuSiC** — cleanly zeroes out cell types that aren't actually present |
| **Detecting rare cell types** | Whatever **MuSiC** retains is likely genuine |
| **Wanting a comprehensive score across all cell types** | **BisqueRNA** (dense) |
| **Publication** | Report **both** (shows readers the sparse-vs-dense trade-off) |

### MuSiC outputs both Est.prop.weighted (sparse) and Est.prop.allgene (non-weighted, more dense)

When MuSiC is selected, the ZIP also includes `music_Est.prop.allgene.tsv`
(non-weighted NNLS) — useful for comparison/verification when the weighted
result turns out extremely sparse.
""")

with st.expander("🫀 Estimating immune + fibroblasts / cardiomyocytes / all cell types (choosing among the 4 reference-based methods)", expanded=False):
    st.markdown("""
Immune-specific methods (MCPcounter / ImmuCellAI, etc.) **cannot estimate
fibroblasts, cardiomyocytes, or endothelial cells** (they are absent from the
signature). To estimate the **full cell-type composition** including these,
you need a reference-based method that uses an **scRNA-seq reference (h5ad)**
of the target tissue. metis offers 4 such methods:

| Method | Algorithm | Subject column | Speed | Features / when to use |
|---|---|---|---|---|
| **BisqueRNA** | pseudo-bulk regression (NNLS-family) | **required** (3+ individuals) | fast | dense. Reflects trace amounts of every cell type in mixed tissue. Corrects for platform bias |
| **MuSiC** | weighted NNLS | **required** (3+ individuals) | fast | sparse. Weights by inter-subject variance. Tends to collapse rare types to 0 |
| **DWLS** | MAST signature + dampened WLS | not required | medium | **Stable estimation of rare cell types** (dampening protects low-abundance cell types). Works even with a single-subject reference |
| **BayesPrism** | Bayesian (Gibbs sampling) | not required | **slow** | Robust for tumor / heterogeneous tissue. **Malignant-cell specification** separates tumor from stroma in mixed tumor/normal samples. Supports cell.state |

### Recommended workflow for heart tissue (immune + cardiomyocyte + fibroblast + endothelial + pericyte …)
1. **Reference**: prepare a cardiac scRNA atlas as h5ad
   (human = Litviňuková 2020 *Nature* "Cells of the adult human heart" / heartcellatlas.org,
   mouse = Tabula Muris Heart, etc.). A layer containing raw counts is required.
2. **Run multiple methods in sequence** → compare the proportions of shared cell types
   side by side in the "cross-method comparison" section at the bottom.
3. **Interpretation**: trust cell types where **direction and ranking agree across
   the 4 methods**. Large disagreement between methods (especially for rare cell
   types) tends to depend on the reference's cell counts and marker separability
   — weigh this alongside per-cell-type cell counts. For publication, reporting
   multiple methods together is the safer approach.

### General notes for reference-based methods
- **Raw counts are required** (for both bulk and scRNA). TPM / log values are not allowed.
- Match the **gene ID type (symbol / Ensembl) and species** between bulk and scRNA data (check the number of shared genes).
- **Cell types absent from the reference cannot be estimated** (this isn't reported as 0 — the method simply never assumes that cell type exists).
  Accuracy hinges on whether the cell types present in the target tissue are all represented in the reference.
- **DWLS / BayesPrism do not require a subject column** — they work even with a
  reference from a single donor (Bisque / MuSiC need 3+ individuals to show their advantage).
""")


# ─── Background jobs (slow methods run in a worker) ─────
_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BDC_JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bulk_deconv_jobs")
BDC_WORKER = os.path.join(_STREAMLIT_DIR, "bulk_deconv_worker.py")
# Methods that run in the worker (short name → required R package)
_WORKER_METHODS = {"DWLS": "DWLS", "BayesPrism": "BayesPrism"}
os.makedirs(BDC_JOBS_DIR, exist_ok=True)

# Jobs are deleted automatically 14 days after their last update
# (*_jobs folders are skipped by the daily temp cleanup, so this is the only GC)
_bdc_gc_now = time.time()
for _bdc_jn in os.listdir(BDC_JOBS_DIR):
    _bdc_jp = os.path.join(BDC_JOBS_DIR, _bdc_jn)
    try:
        if os.path.isdir(_bdc_jp) and \
                os.path.getmtime(_bdc_jp) < _bdc_gc_now - 14 * 86400:
            shutil.rmtree(_bdc_jp, ignore_errors=True)
    except OSError:
        pass


def _bdc_load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _bdc_update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    status = _bdc_load_json(status_path, {})
    status.update(kwargs)
    with open(status_path + ".tmp", "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(status_path + ".tmp", status_path)


def _bdc_worker_alive(pid, job_dir):
    """Is pid alive as the worker of this job? (zombies and reused PIDs count as dead)"""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            cmd = f.read().decode(errors="replace")
        with open(f"/proc/{int(pid)}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except Exception:
        return False
    return state != "Z" and "bulk_deconv_worker.py" in cmd and job_dir in cmd


def _bdc_worker_runtime(r_pkg):
    """Return the (python, env) used to launch the worker, picking an R that has r_pkg.
    If the page's own R has it, use that (env=None = inherit the environment).
    Otherwise use the R of the conda env `shiny` (with that env's python).
    (None, None) if the package is found in neither."""
    try:
        _here = bool(ro.r(f'nzchar(system.file(package="{r_pkg}"))')[0])
    except Exception:
        _here = False
    if _here:
        return sys.executable, None
    _envdir = os.path.join(os.path.expanduser("~"), "anaconda3", "envs", "shiny")
    _py = os.path.join(_envdir, "bin", "python3")
    _rhome = os.path.join(_envdir, "lib", "R")
    if os.path.isfile(_py) and os.path.isdir(os.path.join(_rhome, "library", r_pkg)):
        _env = dict(os.environ)
        _env["R_HOME"] = _rhome
        _env["PATH"] = os.path.join(_envdir, "bin") + os.pathsep + _env.get("PATH", "")
        return _py, _env
    return None, None


def _deconv_job_monitor():
    """List of DWLS / BayesPrism background jobs; finished jobs can be loaded."""
    jobs = []
    for name in sorted(os.listdir(BDC_JOBS_DIR), reverse=True):
        jd = os.path.join(BDC_JOBS_DIR, name)
        if os.path.isdir(jd) and os.path.isfile(os.path.join(jd, "config.json")):
            jobs.append((name, jd))
    st.markdown("#### ⏳ Background jobs (DWLS / BayesPrism)")
    if not jobs:
        st.caption(
            "DWLS / BayesPrism are slow, so they run as background jobs."
            " There are no jobs yet."
        )
        return
    st.caption(
        "Jobs keep running after you close the browser. When one is done, open Details → \"📥 Load result\"."
        " Jobs are **deleted automatically 14 days after their last update** (save the results as TSV / ZIP)."
    )
    _any_active = any(
        _bdc_load_json(os.path.join(jd, "status.json"), {}).get("status")
        in ("queued", "processing") for _, jd in jobs
    )
    _c_auto, _c_ref = st.columns([3, 1])
    with _c_auto:
        # On by default while a job is active (also switched on at submission)
        if "bdc_auto_refresh" not in st.session_state:
            st.session_state["bdc_auto_refresh"] = _any_active
        _auto = st.checkbox("Auto-refresh (10 sec)", key="bdc_auto_refresh")
    with _c_ref:
        if st.button("Refresh", key="bdc_refresh", width='stretch'):
            st.rerun()

    @st.fragment(run_every=10 if _auto else None)
    def _frag():
        _colors = {"queued": "gray", "processing": "orange", "done": "green",
                   "error": "red", "cancelled": "gray"}
        for name, jd in jobs:
            if not os.path.isdir(jd):
                continue
            s = _bdc_load_json(os.path.join(jd, "status.json"),
                               {"status": "unknown", "step": "", "progress_pct": 0})
            c = _bdc_load_json(os.path.join(jd, "config.json"), {})
            status_str = s.get("status", "unknown")
            _active = status_str in ("queued", "processing")
            if _active:
                _pid = s.get("pid")
                _dead = (not _bdc_worker_alive(_pid, jd)) if _pid else \
                    (time.time() - os.path.getmtime(os.path.join(jd, "config.json")) > 120)
                # The job may have finished in the meantime, so read the status again
                if _dead:
                    s = _bdc_load_json(os.path.join(jd, "status.json"), s)
                    status_str = s.get("status", "unknown")
                    _active = status_str in ("queued", "processing")
                    if _active:
                        status_str, _active = "error", False
                        s["error"] = ("The worker process was not found "
                                      "(it may have been interrupted by a server restart or lack of memory)."
                                      " Check the log.")
            col_id, col_st, col_info = st.columns([3, 2, 5])
            with col_id:
                st.markdown(f"**{name}**")
            with col_st:
                st.markdown(f":{_colors.get(status_str, 'gray')}[{status_str.upper()}]")
            with col_info:
                st.markdown(f"{c.get('method', '?')} / ref: {c.get('ref_name', '?')} / "
                            f"bulk: {c.get('bulk_name', '?')} "
                            f"({c.get('n_samples', '?')} samples)")
            st.progress(min(s.get("progress_pct", 0), 100) / 100,
                        text=s.get("step", ""))
            with st.expander("Details", expanded=(status_str == "done" and
                                                   st.session_state.get("bdc_last_job") == name)):
                st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                            f"**Started:** {s.get('started_at') or '-'}  \n"
                            f"**Finished:** {s.get('finished_at') or '-'}")
                if c.get("params_text"):
                    st.code("\n".join(c["params_text"]), language="text")
                if s.get("diagnostics"):
                    st.markdown(f"**{c.get('method', '')} diagnostics**:\n{s['diagnostics']}")
                if s.get("error"):
                    st.error(s["error"])
                _res_path = os.path.join(jd, "result.tsv")
                if status_str == "done" and os.path.isfile(_res_path):
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("📥 Load result (plots, z-score, cross-method comparison)",
                                     key=f"bdc_load_{name}", type="primary",
                                     width='stretch'):
                            _res = pd.read_csv(_res_path, sep="\t", index_col=0,
                                               na_filter=False)
                            _res.index = _res.index.astype(str)
                            _res.index.name = "cell_type"
                            st.session_state["deconv_result"] = {
                                "res_df": _res,
                                "score_label": s.get("score_label", c.get("method", "")),
                                "method": c.get("method_label", c.get("method", "")),
                                "music_allgene": None,
                                "music_r2": None,
                                "params_text": c.get("params_text"),
                            }
                            st.session_state.setdefault("deconv_runs", {})[c.get("method", name)] = {
                                "res_df": _res,
                                "score_label": s.get("score_label", ""),
                            }
                            st.rerun(scope="app")
                    with b2:
                        with open(_res_path, "rb") as f:
                            st.download_button(
                                "📋 Results TSV", data=f.read(),
                                file_name=f"deconv_{str(c.get('method', 'result')).lower()}_{name}.tsv",
                                mime="text/tab-separated-values",
                                key=f"bdc_dl_{name}", width='stretch',
                                on_click="ignore",
                            )
                _log_path = os.path.join(jd, "nohup.out")
                if os.path.exists(_log_path) and \
                        st.checkbox("Show log (R output, last 60 lines)", key=f"bdc_log_{name}"):
                    with open(_log_path, errors="replace") as f:
                        st.code("".join(f.readlines()[-60:]) or "(empty)", language="text")
                if _active:
                    if st.button("⏹ Cancel this job", key=f"bdc_cancel_{name}"):
                        _pid = s.get("pid")
                        if _pid and _bdc_worker_alive(_pid, jd):
                            try:
                                os.killpg(int(_pid), signal.SIGTERM)
                            except OSError:
                                pass
                        _bdc_update_status(jd, status="cancelled", step="Cancelled",
                                           finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
                        st.rerun(scope="app")
                else:
                    if st.button("🗑 Delete this job", key=f"bdc_del_{name}"):
                        st.session_state[f"bdc_del_confirm_{name}"] = True
                    if st.session_state.get(f"bdc_del_confirm_{name}"):
                        st.warning("This permanently deletes the job's result and log. It cannot be undone.")
                        dc1, dc2 = st.columns(2)
                        with dc1:
                            if st.button("⚠️ Delete permanently", key=f"bdc_del2_{name}",
                                         type="primary"):
                                shutil.rmtree(jd, ignore_errors=True)
                                st.session_state.pop(f"bdc_del_confirm_{name}", None)
                                st.rerun(scope="app")
                        with dc2:
                            if st.button("Keep", key=f"bdc_del3_{name}"):
                                st.session_state.pop(f"bdc_del_confirm_{name}", None)
                                st.rerun(scope="app")

    _frag()


# ─── Input ─────────────────────────────────────────────────────
st.markdown("### 1. Input expression matrix")
expr_file = st.file_uploader(
    "Expression matrix (gene × sample, TSV/CSV/Excel)",
    type=["tsv", "csv", "txt", "xlsx", "xls"],
    help=(
        "Rows = genes, columns = samples. "
        "MCPcounter/mMCPcounter recommend log2(TPM+1); "
        "BisqueRNA/MuSiC **require linear raw counts** (TPM is not acceptable); "
        "ImmuCellAI 2.0 recommends linear TPM."
    )
)

if expr_file is None:
    st.info("Please upload an expression matrix.")
    st.markdown("---")
    _deconv_job_monitor()
    if "deconv_result" in st.session_state:
        st.info(
            "A job result is loaded. Upload the expression matrix above to see the plots, "
            "z-score and cross-method comparison (for the table alone, use "
            "\"📋 Results TSV\" in the job)."
        )
    st.stop()

# Parse + cleanup, cached once (including numeric conversion and dropna, to avoid recomputation)
@st.cache_data
def _read_expr(fname: str, raw: bytes) -> pd.DataFrame:
    bio = io.BytesIO(raw)
    if fname.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(bio, index_col=0)
    else:
        try:
            df = pd.read_csv(bio, sep="\t", index_col=0)
            if df.shape[1] == 0:
                raise ValueError
        except Exception:
            bio.seek(0)
            df = pd.read_csv(bio, index_col=0)
    # Numeric conversion + drop all-NaN rows, also included in the cache
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

try:
    expr_df = _read_expr(expr_file.name, expr_file.getvalue())
except Exception as e:
    st.error(f"Failed to load file: {e}")
    st.stop()

st.success(f"✅ {expr_df.shape[0]:,} genes × {expr_df.shape[1]} samples")
with st.expander("preview", expanded=False):
    st.dataframe(expr_df.head(10), width='stretch')


# ─── Automatic species detection ───────────────────────────────────
# Backward-compat alias — implementation moved to helper_func.guess_species_from_genes
# (shared helper, reused by other pages such as volcano/heatmap)
from helper_func import guess_species_from_genes as _guess_species_from_genes


_guessed_species, _guessed_id_type, _species_reason = _guess_species_from_genes(expr_df.index.tolist())
st.info(f"🔍 Auto-detected: **species = {_guessed_species or 'unknown'}**, **ID type = {_guessed_id_type}** ({_species_reason})")


# ─── Species + method selection ───────────────────────────────────
st.markdown("### 2. Species + method selection")
col_sp, col_id = st.columns(2)
with col_sp:
    species = st.selectbox(
        "Species",
        ["human", "mouse"],
        index=0 if (_guessed_species or "human") == "human" else 1,
        help="Defaults to the auto-detected result. Select manually if the expression matrix can't be auto-determined.",
    )
with col_id:
    # Gene ID type default is also auto-detected
    _id_default_map = {"SYMBOL": 0, "ENTREZ": 1, "ENSEMBL": 2}
    gene_id_type = st.selectbox(
        "Gene ID type",
        ["HUGO_symbols" if species == "human" else "Gene.Symbol", "ENTREZ_ID", "ENSEMBL_ID"],
        index=_id_default_map.get(_guessed_id_type, 0),
        help="Gene ID type used in the expression matrix's row index",
    )

# Methods are filtered by species
_methods_human = [
    "MCPcounter (marker-based, immune; human)",
    "BisqueRNA (scRNA reference; species agnostic)",
    "MuSiC (scRNA reference, weighted NNLS; species agnostic)",
    "DWLS (scRNA reference, dampened WLS; all cell types incl. non-immune)",
    "BayesPrism (scRNA reference, Bayesian; heterogeneous/tumor robust, slow)",
    "ImmuCellAI 2.0 (Python; 51 normal / 53 tumor immune cell types)",
    "BRETIGEA (brain marker SVD: ast/mic/neu/oli/opc/end; human)",
]
_methods_mouse = [
    "mMCPcounter (marker-based, immune; mouse)",
    "BisqueRNA (scRNA reference; species agnostic)",
    "MuSiC (scRNA reference, weighted NNLS; species agnostic)",
    "DWLS (scRNA reference, dampened WLS; all cell types incl. non-immune)",
    "BayesPrism (scRNA reference, Bayesian; heterogeneous/tumor robust, slow)",
    "ImmuCellAI 2.0 (Python + v1 mouse reference; ⚠️ reference value only, mouse not officially supported)",
    "BRETIGEA (brain marker SVD: ast/mic/neu/oli/opc/end; mouse)",
]
method_options = _methods_human if species == "human" else _methods_mouse
method = st.selectbox(
    f"Deconvolution method ({species})",
    method_options,
    index=0,
    help=(
        "human: MCPcounter (immune marker-based) / BisqueRNA + MuSiC (scRNA ref) / ImmuCellAI 2.0 (built-in ref) / BRETIGEA (brain, 6 cell types)."
        " mouse: mMCPcounter / BisqueRNA + MuSiC / ImmuCellAI 2.0 (reference value for mouse) / BRETIGEA (brain)."
    ),
)


# ─── Input scale + log-transform option ─────────────────────
_method_short = method.split()[0]

# Method classification
_log_recommended_methods = ("MCPcounter", "mMCPcounter", "BRETIGEA")
_linear_required_methods = ("BisqueRNA", "MuSiC", "DWLS", "BayesPrism", "ImmuCellAI")
_raw_counts_required = ("BisqueRNA", "MuSiC", "DWLS", "BayesPrism")

# Default scale per method (radio index)
#   0 = raw counts, 1 = TPM/FPKM (linear), 2 = log2(TPM+1), 3 = other
_scale_default_by_method = {
    "MCPcounter":  2,   # log2(TPM+1)
    "mMCPcounter": 2,   # log2(TPM+1)
    "BisqueRNA":   0,   # raw counts (required)
    "MuSiC":       0,   # raw counts (required)
    "DWLS":        0,   # raw counts (required)
    "BayesPrism":  0,   # raw counts (required)
    "ImmuCellAI":  1,   # linear TPM
    "BRETIGEA":    2,   # VST / log2(TPM+1) — log scale recommended (the official vignette also uses vst()/log)
}

if _method_short in _raw_counts_required:
    # BisqueRNA / MuSiC: no scale-selection UI shown (raw counts fixed)
    input_scale = "raw counts"
    apply_log2 = False
    st.warning(
        f"🚫 **{_method_short} requires raw counts**. The bulk expression matrix must be "
        f"**linear raw counts** (TPM / FPKM / log values are not acceptable).\n\n"
        f"- **MuSiC** official tutorial: \"MuSiC requires raw read counts for both bulk and single-cell expression\"\n"
        f"- **BisqueRNA** source: \"Expects read counts ... will be converted to CPM\"\n\n"
        f"If bulk TPM is combined with a counts-based scRNA reference, the per-gene scale mismatch caused by gene "
        f"length breaks the calibration parameters of weighted NNLS / CPM correction, biasing the proportions "
        f"(MuSiC becomes overly sparse, BisqueRNA's cell ratios drift substantially)."
    )
    # Auto-detect the bulk matrix scale and warn if needed
    _bulk_vals = expr_df.values
    _bulk_pos = _bulk_vals[_bulk_vals > 0]
    if _bulk_pos.size > 0:
        _bulk_sample = _bulk_pos[:5000] if _bulk_pos.size > 5000 else _bulk_pos
        _bulk_max = float(_bulk_vals.max())
        _bulk_is_int = bool(np.all(np.equal(np.mod(_bulk_sample, 1), 0)))
        # Per-column sum (TPM should converge to ~1e6)
        _colsums = _bulk_vals.sum(axis=0)
        _colsum_median = float(np.median(_colsums))
        _colsum_cv = float(np.std(_colsums) / _colsum_median) if _colsum_median > 0 else 1.0

        if _bulk_max < 30 and not _bulk_is_int:
            _detected = "log scale (e.g. log2(TPM+1))"
            _is_problem = True
        elif not _bulk_is_int and 5e5 < _colsum_median < 5e6 and _colsum_cv < 0.05:
            _detected = "TPM / FPKM (column sums converge to ~1e6)"
            _is_problem = True
        elif _bulk_is_int:
            _detected = "raw counts (integer)"
            _is_problem = False
        else:
            _detected = f"undetermined (max={_bulk_max:.1f}, col sum median={_colsum_median:.1f})"
            _is_problem = False

        if _is_problem:
            st.error(
                f"⛔ **Auto-detected bulk matrix scale: {_detected}** — "
                f"running {_method_short} as-is will produce **heavily biased results**."
                f" Please re-obtain raw counts from the original data (e.g. featureCounts / HTSeq / RSEM's expected_count)."
            )
        else:
            st.caption(f"✅ Estimated bulk matrix scale: **{_detected}**")
else:
    st.markdown("##### Input expression scale")
    st.markdown(
        "**Which type of expression matrix to provide**:\n"
        "- **Raw counts**: **raw integer counts** (genes × samples) from featureCounts / HOMER / Salmon "
        "(`counts_salmon.tsv`), etc. **Required** for `BisqueRNA` / `MuSiC`.\n"
        "- **TPM / FPKM (linear)**: **linear values** with per-sample gene-length normalization "
        "(column sums converge to ~1e6). Recommended for `ImmuCellAI 2.0`.\n"
        "- **Log-scale (log2(TPM+1) / VST / rlog)**: any log-transformed matrix. "
        "log2(TPM+1) is gene-length normalized; VST/rlog come from DESeq2 and are not gene-length normalized "
        "(only library-size adjusted). `MCPcounter` / `mMCPcounter` / **BRETIGEA** all work well in practice "
        "with any log-scale input (SVD / median aggregation is robust to scale shifts). "
        "**If you want to be precise about whether the values originate from TPM, log2(TPM+1) is recommended.**\n"
        "- **Other**: RPKM or any custom normalization. Verify yourself that it matches the method's assumptions.\n\n"
        "**If the chosen scale doesn't match the method's assumptions, the results will be distorted** "
        "(e.g. giving `MuSiC` TPM breaks the per-gene calibration and biases the proportions; "
        "giving `BRETIGEA` raw counts lets the SVD be dominated by library-size differences)."
    )

    _scale_default_idx = _scale_default_by_method.get(_method_short, 1)

    col_sc, col_lg = st.columns([2, 1])
    with col_sc:
        input_scale = st.radio(
            "Expression matrix scale",
            ["raw counts", "TPM / FPKM (linear)", "log-scale (log2(TPM+1) / VST / rlog)", "other"],
            index=_scale_default_idx,
            horizontal=True,
            key=f"input_scale_radio_{_method_short}",  # reflects the default when switching methods
            help=(
                "BRETIGEA / MCPcounter / mMCPcounter recommend log2(TPM+1) "
                "(BRETIGEA also accepts other log-scale values such as VST)."
                " BisqueRNA / MuSiC **require linear raw counts**."
                " ImmuCellAI 2.0 recommends linear TPM."
                " **The default reflects the recommendation for the currently selected method.**"
            ),
        )

    with col_lg:
        if _method_short in _linear_required_methods:
            # Linear required — checkbox hidden, forced OFF
            apply_log2 = False
            st.caption(
                f"🔒 **{_method_short}** requires linear scale — log2 transform disabled"
            )
            if input_scale == "log-scale (log2(TPM+1) / VST / rlog)":
                st.warning(
                    f"⚠️ Input is already log2-transformed, but {_method_short} assumes linear scale."
                    f" Recommend converting back to linear via `2^x - 1` before analysis"
                )
        elif _method_short in _log_recommended_methods:
            # Log recommended — checkbox shown, default depends on input scale
            if input_scale == "log-scale (log2(TPM+1) / VST / rlog)":
                apply_log2 = False
                st.caption(f"🔒 Input is already log2-transformed — no further log2 transform needed")
            else:
                apply_log2 = st.checkbox(
                    "Apply log2(x+1)",
                    value=True,
                    help=f"{_method_short} recommends log2(TPM+1)",
                )
        else:
            # Unknown method — shown, but default OFF
            apply_log2 = st.checkbox(
                "Apply log2(x+1)",
                value=False,
                help="Default OFF since the method's recommendation is unknown",
            )

    # Warning (when OFF for a log-recommended method)
    if _method_short in _log_recommended_methods and not apply_log2 and input_scale != "log-scale (log2(TPM+1) / VST / rlog)":
        st.warning(f"⚠️ {_method_short} recommends **log2(TPM+1)**. Using raw values as-is may distort the score.")


# Method-specific options
sig_choice = None
sig_label = None
sc_ref_file = None
sc_celltype_col = None
sc_sample_col = None
immucc_tissue = None  # ImmuCC tissue selection
# For DWLS / BayesPrism (reference-based, no subject column needed)
dwls_ref_file = None
dwls_celltype_col = None
dwls_layer = "X (default)"
bp_ref_file = None
bp_celltype_col = None
bp_layer = "X (default)"
bp_key = "(none — treat all as normal cell types)"
bp_ncores = 4


@st.cache_resource(show_spinner="Loading scRNA-seq h5ad...")
def _load_h5ad_cached(file_bytes: bytes, file_name: str):
    """Read h5ad bytes once and cache the AnnData object (avoids re-reading on cell_type column changes)."""
    import anndata
    tmp_path = f"/tmp/_cached_h5ad_{hash(file_bytes[:4096])}_{os.getpid()}.h5ad"
    if not os.path.isfile(tmp_path):
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
    return anndata.read_h5ad(tmp_path), tmp_path


def _get_layer_X(ad, layer_name):
    """Return the array for a given layer name (raw.X / X / layers[name])."""
    if layer_name == "X (default)":
        return ad.X
    if layer_name == "raw.X":
        return ad.raw.X
    return ad.layers[layer_name]


@st.cache_data(show_spinner=False)
def _diagnose_layer(file_name: str, layer_name: str, _ad):
    """Cache the scale diagnosis of the selected layer (avoids repeated .toarray() calls on rerun).
    _ad is excluded from caching (underscore prefix); key = (file_name, layer_name).
    Uses sparse .max()/.data so no dense conversion is needed for the check."""
    X = _get_layer_X(_ad, layer_name)
    # max: .max() works for both sparse and dense
    if X.size == 0:
        return 0.0, False, "empty"
    _max = float(X.max())
    # nonzero sample: .data for sparse, direct indexing for dense
    if hasattr(X, "data"):
        _sample = np.asarray(X.data[:2000])
    else:
        _flat = np.asarray(X).ravel()
        _sample = _flat[_flat > 0][:2000]
    if _sample.size == 0:
        _is_int = False
    else:
        _is_int = bool(np.all(np.equal(np.mod(_sample, 1), 0)))
    _scale_hint = "raw counts (integer)" if _is_int else ("log scale" if _max < 30 else "linear (TPM/RPKM)")
    return _max, _is_int, _scale_hint


def _scref_uploader(key_prefix: str, label: str):
    """scRNA-seq reference (h5ad) uploader for DWLS / BayesPrism.
    No subject column is needed (only a cell-type column + a raw-counts layer).
    Returns: (uploaded_file, layer_name, celltype_col) — (None, "X (default)", None) if nothing uploaded.
    Follows the same layer-diagnosis / default (raw.X > counts) logic as the existing Bisque/MuSiC blocks."""
    up = st.file_uploader(
        label,
        type=["h5ad"],
        help=f"An scRNA-seq h5ad for {species}. obs must have a cell_type column (no subject column needed). A layer with raw counts is recommended.",
        key=f"{key_prefix}_ref_uploader",
    )
    if up is None:
        _server_h5ad = server_file_tree_browser(
            label="Or select an h5ad from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix=f"{key_prefix}_srvref", multiple=False)
        if _server_h5ad:
            up = ServerUploadedFile(_server_h5ad)
    layer = "X (default)"
    celltype_col = None
    if up is not None:
        try:
            _ad, _ = _load_h5ad_cached(up.getvalue(), up.name)
            _opts = ["X (default)"] + list(_ad.layers.keys())
            if _ad.raw is not None:
                _opts.append("raw.X")
            _def = 0
            for _p in ("raw.X", "counts", "raw_counts"):
                if _p in _opts:
                    _def = _opts.index(_p)
                    break
            layer = st.selectbox(
                "scRNA layer (raw counts preferred)",
                _opts, index=_def, key=f"{key_prefix}_layer",
                help="DWLS / BayesPrism expect raw counts. In SCALA-derived h5ad files, raw counts live in raw.X (default).",
            )
            _max, _is_int, _hint = _diagnose_layer(up.name, layer, _ad)
            st.caption(f"layer `{layer}` — max={_max:.2f}, estimated: **{_hint}**")
            if _max < 30 and not _is_int:
                st.warning(
                    "⚠️ The selected layer may be log-scale. Please select a raw-counts layer (a different layer / raw.X)."
                )
            celltype_col = st.selectbox(
                "Cell type column (in adata.obs)", list(_ad.obs.columns), index=0,
                key=f"{key_prefix}_ct",
                help="This column must contain every cell type you want to estimate, e.g. cardiomyocytes, fibroblasts, immune cells.",
            )
            if celltype_col:
                _nct = _ad.obs[celltype_col].nunique()
                _ct_counts = _ad.obs[celltype_col].value_counts()
                _rare = int((_ct_counts < 10).sum())
                st.caption(
                    f"reference: {_ad.n_obs:,} cells × {_ad.n_vars:,} genes, "
                    f"{_nct} cell types" + (f" ({_rare} of which have <10 cells)" if _rare else "")
                )
        except Exception as e:
            st.error(f"Failed to load h5ad: {e}")
    return up, layer, celltype_col


def _build_sc_from_h5ad(ad, layer_name, celltype_col):
    """Cached AnnData → (sc_expr: genes×cells DataFrame, celltype_labels: list[str]).
    Common raw-counts extraction shared by DWLS/BayesPrism."""
    _X = _get_layer_X(ad, layer_name)
    _var_idx = ad.var_names if layer_name != "raw.X" else ad.raw.var_names
    arr = _X.toarray() if hasattr(_X, "toarray") else np.asarray(_X)
    sc_expr = pd.DataFrame(arr.T, index=_var_idx, columns=ad.obs_names)   # genes × cells
    labels = ad.obs[celltype_col].astype(str).values
    return sc_expr, labels


if method.startswith("ImmuCellAI"):
    st.caption(
        "**ImmuCellAI 2.0** (Python implementation, no rpy2 needed)."
        " Algorithm: Gibbs MCMC + Dirichlet sampling to estimate proportions. **Requires linear scale (TPM/FPKM)**."
    )
    if species == "human":
        immucellai_ref_type = st.radio(
            "Reference type (human)",
            ["normal", "tumor"],
            index=0,
            horizontal=True,
            help="normal: PBMC reference, 51 cell types. tumor: TME reference, 53 cell types (includes cancer-specific cell types)",
        )
    else:
        immucellai_ref_type = "mouse_v1"
        st.warning(
            "⚠️ **ImmuCellAI 2.0 is officially human-only**. For mouse, this uses the v1 R implementation's reference"
            " (17,502 genes × 36 cell types, log scale), converted to linear (2^x-1) and fed to the v2 algorithm — a **non-standard approximation**."
            " Exact agreement with the official v1 results is not guaranteed for every cell type (the algorithms differ: ssGSEA vs. Gibbs MCMC)."
            " **Treat this as a reference value only, and also report mMCPcounter / BisqueRNA / MuSiC results for publication.**"
        )

elif method.startswith("BRETIGEA"):
    st.caption(
        "**BRETIGEA** (McKenzie 2018, *Sci Rep*): "
        "**marker-based deconvolution** for brain bulk RNA-seq. Estimates **relative abundance "
        "scores** via SVD/PCA for the 6 major brain cell types (ast=astrocyte / "
        "mic=microglia / neu=neuron / oli=oligodendrocyte / opc=OPC / "
        "end=endothelial)."
        " Recommended input: **log-scale expression such as VST or log2(TPM+1)**."
        " The output is a **surrogate score, not an absolute cell proportion** — using it as a"
        " z-scored **covariate** in downstream DESeq2 analysis is the appropriate use."
        " Finer cerebrovascular subtypes (pericyte / VSMC / arterial vs. venous EC, etc.) are"
        " not well covered by the built-in markers — use the Vanlandewijck atlas with"
        " MuSiC/BisqueRNA separately for those."
    )
    bretigea_nmarker = st.slider(
        "nMarker (number of marker genes per cell type)",
        min_value=10, max_value=200, value=50, step=10,
        help=(
            "Trade-off per the official vignette:\n"
            "- **More (e.g. 100+)**: more stable SVD, but averages away cell-type-specific "
            "genes that actually change between groups (signal dilution)\n"
            "- **Fewer (e.g. 20–30)**: keeps only the top, most cell-type-specific "
            "high-quality markers. More susceptible to noise\n"
            "- The default of 50 is a reasonable value from the authors' experience, not a "
            "strict statistical criterion\n"
            "- Built-in marker limits: ast/end/mic/neu/oli=1000, **opc=430**\n"
            "- Lower this value if few genes are shared between the bulk data and the markers"
        ),
    )
    st.caption(
        "👉 Recommended workflow: run a **sensitivity analysis at 30 / 50 / 100**, and check "
        "whether the score's direction and relative ranking stay stable, and whether DEG "
        "ranking after using it as a DESeq2 covariate is preserved. Large changes mean the "
        "result is sensitive to the nMarker choice."
    )

elif method.startswith("MuSiC"):
    st.caption(
        "**MuSiC** (Wang 2019, *Nat Commun*): scRNA-seq reference + weighted NNLS, incorporating "
        "**inter-subject variance within each cell type as weights** for a robust proportion estimate."
        " Species-agnostic — follows the species of the scRNA reference."
    )
    music_ref_file = st.file_uploader(
        "scRNA-seq reference (h5ad)",
        type=["h5ad"],
        help=f"An scRNA-seq h5ad for {species}. obs needs a cell_type column and a subject column",
        key="music_ref_uploader",
    )
    if music_ref_file is None:
        _server_h5ad = server_file_tree_browser(
            label="Or select an h5ad from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix="bdc_music", multiple=False)
        if _server_h5ad:
            music_ref_file = ServerUploadedFile(_server_h5ad)
    music_celltype_col = None
    music_sample_col = None
    music_layer = "X (default)"
    if music_ref_file is not None:
        try:
            _music_ad, _music_tmp_path = _load_h5ad_cached(
                music_ref_file.getvalue(), music_ref_file.name
            )
            _music_obs_cols = list(_music_ad.obs.columns)
            # Layer selection (X / a counts layer / raw.X)
            _music_layer_opts = ["X (default)"] + list(_music_ad.layers.keys())
            if _music_ad.raw is not None:
                _music_layer_opts.append("raw.X")
            # Default preference order: raw.X (where SCALA-derived data keeps raw counts) > counts > raw_counts > X
            _layer_default_idx = 0
            for _p in ("raw.X", "counts", "raw_counts"):
                if _p in _music_layer_opts:
                    _layer_default_idx = _music_layer_opts.index(_p)
                    break
            music_layer = st.selectbox(
                "scRNA layer (raw counts or linear preferred)",
                _music_layer_opts,
                index=_layer_default_idx,
                key="music_layer",
                help=(
                    "MuSiC expects raw counts or linear TPM. Log-normalized values are not suitable."
                    " In SCALA-derived h5ad files, raw counts live in **raw.X** (selected by default)."
                ),
            )
            # Diagnose the scale of the selected layer (cached — not recomputed on rerun)
            _max, _is_int, _scale_hint = _diagnose_layer(
                music_ref_file.name, music_layer, _music_ad
            )
            st.caption(f"layer `{music_layer}` — max={_max:.2f}, estimated: **{_scale_hint}**")
            if _max < 30 and not _is_int:
                st.warning(
                    "⚠️ The selected layer may be log-scale. MuSiC requires linear (counts/TPM)."
                    " Check the selectbox above for another layer (counts / raw.X, etc.)."
                )
            music_celltype_col = st.selectbox(
                "Cell type column", _music_obs_cols, index=0, key="music_ct"
            )
            _music_subj_idx = next(
                (i for i, c in enumerate(_music_obs_cols)
                 if c.lower() in ("subject", "sample", "donor", "patient", "orig.ident")),
                min(1, len(_music_obs_cols)-1),
            )
            music_sample_col = st.selectbox(
                "Subject (individual ID) column",
                _music_obs_cols, index=_music_subj_idx,
                key="music_subj",
                help="Individual ID. 3+ subjects recommended (MuSiC leverages subject-level variance)",
            )
            if music_sample_col:
                _n_subj = _music_ad.obs[music_sample_col].nunique()
                if _n_subj < 3:
                    st.warning(f"⚠️ Number of subjects = {_n_subj}. MuSiC performs best with **3 or more individuals**")
                else:
                    st.caption(f"Number of subjects: {_n_subj}")
            st.caption(f"reference: {_music_ad.n_obs:,} cells × {_music_ad.n_vars:,} genes")
        except Exception as e:
            st.error(f"Failed to load h5ad: {e}")

elif method.startswith("DWLS"):
    st.caption(
        "**DWLS** (Tsoucas et al. 2019, *Nat Commun*): selects cell-type signature genes from an "
        "scRNA-seq reference using MAST, then estimates proportions via **dampened weighted least "
        "squares**. Dampening protects the contribution of low-expression cell types, so "
        "**estimation of rare cell types (e.g. minor immune subsets) is more stable than NNLS-family methods**."
        " Can estimate all cell types, including immune, fibroblast, and cardiomyocyte populations. **No subject column needed**"
        " (works even with a single-donor reference). **Requires raw counts**."
    )
    dwls_ref_file, dwls_layer, dwls_celltype_col = _scref_uploader(
        "dwls", "scRNA-seq reference (h5ad)"
    )
    with st.expander("DWLS signature-construction parameters (defaults are usually fine)", expanded=False):
        dwls_diff_cutoff = st.number_input(
            "diff.cutoff (log2FC threshold)", min_value=0.0, max_value=5.0,
            value=0.5, step=0.1,
            help="Minimum log2 fold change from MAST DE to be considered a cell-type marker. Default 0.5 (official).",
        )
        dwls_pval_cutoff = st.number_input(
            "pval.cutoff (FDR threshold)", min_value=1e-6, max_value=0.5,
            value=0.01, step=0.01, format="%.4f",
            help="FDR threshold for markers. Default 0.01 (official).",
        )
    st.info(
        "⏳ DWLS runs MAST DE for each cell type, which takes time (over ten minutes even "
        "for a few hundred cells × 10 cell types, and much longer for tens of thousands of cells)."
        " It **runs as a background job**, so it keeps going after you close the browser."
        " For huge atlases, subsampling the reference per cell type "
        "(e.g. 200–500 cells each) gives fast results with sufficient accuracy."
    )

elif method.startswith("BayesPrism"):
    st.caption(
        "**BayesPrism** (Chu et al. 2022, *Nat Cancer*): decomposes bulk data using an scRNA-seq "
        "reference as a prior via **Bayesian (Gibbs sampling)** inference. Robust for tumor / "
        "heterogeneous tissue — **specifying a malignant cell type** allows tumor cells to be "
        "separated from normal stroma (fibroblast, immune, endothelial)."
        " Can estimate all cell types, including immune, fibroblast, and cardiomyocyte populations. **No subject column needed**. **Requires raw counts**."
        " ⚠️ **Slow due to Gibbs sampling** (minutes to tens of minutes depending on reference/sample size)."
    )
    bp_ref_file, bp_layer, bp_celltype_col = _scref_uploader(
        "bp", "scRNA-seq reference (h5ad)"
    )
    if bp_ref_file is not None and bp_celltype_col is not None:
        try:
            _bp_ad, _ = _load_h5ad_cached(bp_ref_file.getvalue(), bp_ref_file.name)
            _bp_ct_opts = ["(none — treat all as normal cell types)"] + sorted(
                _bp_ad.obs[bp_celltype_col].astype(str).unique().tolist()
            )
            bp_key = st.selectbox(
                "Malignant (tumor) cell type — optional",
                _bp_ct_opts, index=0,
                help=(
                    "For tumor samples, specifying the **cell type corresponding to cancer cells** lets "
                    "BayesPrism re-estimate the malignant profile per sample and separate it from the stroma."
                    " For normal tissue such as heart, leave this at **(none)**."
                ),
            )
        except Exception as e:
            st.error(f"Failed to load cell types: {e}")
    import multiprocessing as _mp
    _cpu = _mp.cpu_count()
    bp_ncores = st.slider(
        "n.cores (parallelism for Gibbs sampling)",
        min_value=1, max_value=max(1, _cpu), value=min(4, max(1, _cpu)),
        help=f"CPU count on this environment = {_cpu}. Higher is faster but competes with other processes.",
    )
    st.info(
        "⏳ BayesPrism is **slow**. It **runs as a background job**, so it keeps going after "
        "you close the browser. It's recommended to first subsample the reference per "
        "cell type (200–500 cells each) and try a small number of samples."
    )

elif method.startswith("ImmuCC"):
    st.caption(
        "**ImmuCC** (Chen 2017): a mouse-specific CIBERSORT-compatible signature matrix, "
        "deconvolved via granulator (SVR). Requires **mouse gene symbols** "
        "(e.g. Adgre1, Cd3e) — does not work with Ensembl IDs, so convert if needed."
        " Output is a proportion summing to 1. Tissue-specific signatures are recommended "
        "(improves accuracy via tissue-relevant markers)."
    )
    immucc_dir = "db/ImmuCC"
    if os.path.isdir(immucc_dir):
        # Tissue-specific files only (the main `SignatureMatrix.rnaseq.csv` mixes in Ensembl IDs and is excluded)
        tissue_files = sorted(
            f for f in os.listdir(immucc_dir)
            if f.endswith(".csv") and not f.startswith("SignatureMatrix")
        )
        default_idx = next(
            (i for i, f in enumerate(tissue_files) if f.lower().startswith("peripheralblood")),
            0
        )
        immucc_tissue = st.selectbox(
            "Tissue signature",
            tissue_files,
            index=default_idx,
            help=(
                "Select a tissue-specific signature (defined with mouse gene symbols)."
                " PeripheralBlood is closest to systemic immune composition and is the recommended default."
                " Others: BoneMarrow / Kidney / Liver / Lung / MammaryGland.Pregnancy / Muscle / SmallIntestine / Spleen"
            ),
        )
        # Warn if gene_id_type is not symbol-based
        if gene_id_type and "symbol" not in gene_id_type.lower() and "Gene.Symbol" not in gene_id_type:
            st.warning(
                f"⚠️ ImmuCC requires **mouse gene symbols**. Current gene_id_type = '{gene_id_type}'."
                f" With Ensembl/Entrez IDs the number of shared genes will be 0 and it will fail."
            )
    else:
        st.error(f"`{immucc_dir}` not found")
        st.stop()

elif method.startswith("MCPcounter"):
    st.caption(
        "MCPcounter: internally aggregates signature-gene expression to compute an abundance score."
        " No reference needed. 10 cell types (T cells, CD8 T, cytotoxic lymphocytes, NK, B, monocyte, myeloid DC, neutrophil, endothelial, fibroblast)."
    )

elif method.startswith("BisqueRNA"):
    with st.expander("ℹ️ BisqueRNA assumptions and why a subject column is needed", expanded=False):
        st.markdown("""
**BisqueRNA** (Jew et al. *Nat Commun* 2020) is a deconvolution method that uses an scRNA-seq
reference. Unlike other methods (NNLS / CIBERSORT-family), it uses **subject-level pseudo-bulk**
data to correct for **platform differences between bulk and scRNA-seq**.

### Core of the algorithm
1. Build a **pseudo-bulk profile per subject (individual) × cell type** from the scRNA-seq reference
2. Decompose each cell type's expression into two variance components:
   - **Inter-subject variance**: biological differences between individuals (also observable in bulk RNA-seq)
   - **Intra-subject variance**: mostly technical noise (platform differences between scRNA and bulk)
3. This decomposition "converts the scRNA reference to the bulk scale," after which NNLS estimates proportions

### Why a subject column is needed
- **Required** — without individual IDs, inter-subject variance can't be estimated, and platform-bias correction is impossible
- **3–5 or more individuals** is recommended. With only 1–2, results won't differ meaningfully from plain NNLS
- Appropriate column names: `subject` / `donor` / `patient` / `orig.ident` (if 1 individual = 1 sample)
- ❌ NOT `batch` / `library` / `well` (these are technical batches, not biological subjects)
""")
    sc_ref_file = st.file_uploader(
        "scRNA-seq reference (h5ad)",
        type=["h5ad"],
        help="An scRNA-seq h5ad from the same tissue. obs must have a cell_type column and a subject (individual ID) column",
    )
    if sc_ref_file is None:
        _server_h5ad = server_file_tree_browser(
            label="Or select an h5ad from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix="bdc_bisque", multiple=False)
        if _server_h5ad:
            sc_ref_file = ServerUploadedFile(_server_h5ad)
    bisque_layer = "X (default)"
    if sc_ref_file is not None:
        try:
            ad, tmp_path = _load_h5ad_cached(sc_ref_file.getvalue(), sc_ref_file.name)
            obs_cols = list(ad.obs.columns)
            # Layer selection (BisqueRNA also prefers raw counts or linear)
            _bisq_layer_opts = ["X (default)"] + list(ad.layers.keys())
            if ad.raw is not None:
                _bisq_layer_opts.append("raw.X")
            _bisq_default_idx = 0
            for _p in ("raw.X", "counts", "raw_counts"):
                if _p in _bisq_layer_opts:
                    _bisq_default_idx = _bisq_layer_opts.index(_p)
                    break
            bisque_layer = st.selectbox(
                "scRNA layer (BisqueRNA prefers raw counts or linear)",
                _bisq_layer_opts,
                index=_bisq_default_idx,
                key="bisque_layer",
                help=(
                    "BisqueRNA is designed to internally normalize raw counts or linear-scale data."
                    " In SCALA-derived h5ad files, raw counts live in **raw.X** (selected by default)."
                ),
            )
            # Diagnose the scale of the selected layer (cached)
            _b_max, _b_is_int, _b_hint = _diagnose_layer(sc_ref_file.name, bisque_layer, ad)
            st.caption(f"layer `{bisque_layer}` — max={_b_max:.2f}, estimated: **{_b_hint}**")
            if _b_max < 30 and not _b_is_int:
                st.warning(
                    "⚠️ The selected layer may be log-scale. BisqueRNA expects linear (counts/TPM)."
                    " Check the selectbox above for another layer (counts / raw.X, etc.)."
                )
            sc_celltype_col = st.selectbox("Cell type column (in adata.obs)", obs_cols, index=0)
            default_sample_idx = next(
                (i for i, c in enumerate(obs_cols)
                 if c.lower() in ("subject", "sample", "donor", "patient", "orig.ident")),
                min(1, len(obs_cols)-1),
            )
            sc_sample_col = st.selectbox(
                "Subject column (in adata.obs) — **biological individual ID**",
                obs_cols,
                index=default_sample_idx,
                help=(
                    "Required for building a pseudo-bulk profile per individual."
                    " subject / donor / patient / orig.ident are typical choices."
                    " batch / library / well are technical batches and NOT recommended."
                    " Bisque's advantage shows with 3 or more individuals."
                ),
            )
            # Check the subject count and warn
            if sc_sample_col:
                n_subjects = ad.obs[sc_sample_col].nunique()
                if n_subjects < 3:
                    st.warning(
                        f"⚠️ Number of subjects = {n_subjects}. Bisque's variance decomposition needs **3 or more individuals** to be effective."
                        f" Below that, results may end up equivalent to plain NNLS."
                    )
                else:
                    st.caption(f"Number of subjects: {n_subjects}")
            st.caption(f"reference: {ad.n_obs:,} cells × {ad.n_vars:,} genes")
        except Exception as e:
            st.error(f"Failed to load h5ad: {e}")


# ─── Output options (z-score is specified here. Toggling this after Run would
#     hit st.stop() on the Streamlit rerun, since results wouldn't persist) ──
st.markdown("##### Output options — z-score version for use as a DESeq2 covariate (optional)")
_is_proportion = _method_short in _linear_required_methods   # whether the output is a 0-1 proportion
do_zscore = st.checkbox(
    "Also output a z-scored version (per cell-type row, `(x-mean)/sd` across samples)",
    value=False,
    help=(
        "When included as a continuous covariate in a DESeq2 design, a raw-scale value gives"
        " an uninterpretable 'log2FC per 1 unit (=100%)'."
        " Z-scoring converts it to 'log2FC per 1 SD', which reads better in a manuscript."
        " The fit itself is unaffected (an NB-GLM is invariant to linear transforms of a covariate on the link scale)."
    ),
)
zscore_mode = None
if do_zscore:
    if _is_proportion:
        zscore_mode = st.radio(
            "Preprocessing",
            ("logit → z-score (recommended for proportions)", "direct z-score"),
            index=0, horizontal=True,
            help=(
                "For proportions (0-1), broadcasting through logit `log(p/(1-p))` before "
                "z-scoring is ideal, as it mitigates floor/ceiling effects near 0/1."
                " With a large n and no boundary clumping, direct z-scoring is practically equivalent."
            ),
        )
    else:
        zscore_mode = "direct z-score (abundance / SVD score)"
        st.caption(
            "BRETIGEA / MCPcounter-family outputs have no 0-1 constraint, so **direct z-scoring** is sufficient."
        )


# ─── Run ─────────────────────────────────────────────────────
run_clicked = st.button(
    "🚀 Run deconvolution (background job)" if _method_short in _WORKER_METHODS
    else "🚀 Run deconvolution",
    width='stretch',
)

if run_clicked and _method_short in _WORKER_METHODS:
    # Slow methods are submitted to the worker as a job (nothing is computed in the page)
    if _method_short == "DWLS":
        _job_ref, _job_layer, _job_ct = dwls_ref_file, dwls_layer, dwls_celltype_col
    else:
        _job_ref, _job_layer, _job_ct = bp_ref_file, bp_layer, bp_celltype_col
    _worker_py, _worker_env = _bdc_worker_runtime(_WORKER_METHODS[_method_short])
    if _job_ref is None or _job_ct is None:
        st.error(f"{_method_short}: an scRNA-seq reference h5ad plus a cell_type column selection are required")
    elif not os.path.isfile(BDC_WORKER):
        st.error(f"Worker script not found: {BDC_WORKER}")
    elif _worker_py is None:
        st.error(
            f"R package `{_WORKER_METHODS[_method_short]}` was not found "
            "(installed neither in the page's R nor in the R of the conda env `shiny`)."
        )
    else:
        with st.spinner("Preparing the job (writing the inputs)..."):
            _job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{_method_short}_{uuid.uuid4().hex[:4]}"
            _job_dir = os.path.join(BDC_JOBS_DIR, _job_id)
            os.makedirs(_job_dir)
            _job_bulk = os.path.join(_job_dir, "bulk_expr.tsv")
            expr_df.to_csv(_job_bulk, sep="\t")
            if isinstance(_job_ref, ServerUploadedFile):
                # A file on the server is read in place, not copied
                _job_h5ad, _job_h5ad_copy = _job_ref.path, False
            else:
                _job_h5ad, _job_h5ad_copy = os.path.join(_job_dir, "reference.h5ad"), True
                with open(_job_h5ad, "wb") as f:
                    f.write(_job_ref.getvalue())
            _job_cfg = {
                "method": _method_short,
                "method_label": method,
                "bulk_expr": _job_bulk,
                "h5ad": _job_h5ad,
                "h5ad_is_copy": _job_h5ad_copy,
                "layer": _job_layer,
                "celltype_col": _job_ct,
                "ref_name": _job_ref.name,
                "bulk_name": expr_file.name,
                "n_genes": int(expr_df.shape[0]),
                "n_samples": int(expr_df.shape[1]),
                "job_id": _job_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _job_params = [
                f"method: {method}",
                f"job id: {_job_id}",
                f"gene_id_type: {gene_id_type}",
                f"bulk matrix: {expr_file.name}",
                f"{_method_short} scRNA reference: {_job_ref.name}",
                f"scRNA layer: {_job_layer}",
                f"cell type column: {_job_ct}",
            ]
            if _method_short == "DWLS":
                _job_cfg.update(diff_cutoff=float(dwls_diff_cutoff),
                                pval_cutoff=float(dwls_pval_cutoff))
                _job_params += [f"DWLS diff.cutoff: {float(dwls_diff_cutoff)}",
                                f"DWLS pval.cutoff: {float(dwls_pval_cutoff)}"]
            else:
                _job_malignant = "" if bp_key.startswith("(none") else str(bp_key)
                _job_cfg.update(key=_job_malignant, ncores=int(bp_ncores))
                _job_params += [f"BayesPrism malignant key: {bp_key}",
                                f"BayesPrism n.cores: {int(bp_ncores)}"]
            _job_params += [f"n genes: {expr_df.shape[0]}",
                            f"n samples: {expr_df.shape[1]}"]
            _job_cfg["params_text"] = _job_params
            with open(os.path.join(_job_dir, "config.json"), "w") as f:
                json.dump(_job_cfg, f, indent=2, ensure_ascii=False)
            with open(os.path.join(_job_dir, "status.json"), "w") as f:
                json.dump({"status": "queued", "step": "Waiting to start",
                           "progress_pct": 0, "started_at": None,
                           "finished_at": None, "error": None}, f, indent=2)
            _job_log = open(os.path.join(_job_dir, "nohup.out"), "w")
            subprocess.Popen([_worker_py, BDC_WORKER, _job_dir],
                             stdout=_job_log, stderr=subprocess.STDOUT,
                             start_new_session=True, env=_worker_env,
                             cwd=_STREAMLIT_DIR)
        st.session_state["bdc_auto_refresh"] = True
        st.session_state["bdc_last_job"] = _job_id
        st.success(
            f"✅ {_method_short} job submitted (ID: {_job_id})."
            " When it is done, press \"📥 Load result\" under Background jobs below."
            " The job keeps running after you close the browser."
        )

elif run_clicked:

    # log2(x+1) transform (based on UI selection / method recommendation)
    expr_for_run = expr_df.copy()
    if apply_log2:
        # Clip negative values to 0 (shouldn't occur for raw counts; fine for TPM)
        expr_for_run = expr_for_run.where(expr_for_run >= 0, 0)
        expr_for_run = np.log2(expr_for_run + 1)
        st.caption(f"✅ Applied log2(x+1) transform — input scale was '{input_scale}'")

    # Pass matrix to R
    with st.spinner(f"Running {method.split('(')[0].strip()}..."):
        try:
            # write expr matrix to temp file (TSV) — large matrices avoid rpy2 conversion overhead
            tmp_expr = f"/tmp/_bulkdeconv_expr_{os.getpid()}.tsv"
            expr_for_run.to_csv(tmp_expr, sep="\t")
            ro.r.assign("expr_file", tmp_expr)
            ro.r('expr_mat <- as.matrix(read.table(expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))')

            if method.startswith("MCPcounter"):
                # human MCPcounter
                ro.r.assign("ft", gene_id_type)
                ro.r('''
                suppressMessages(library(MCPcounter))
                res_mat <- MCPcounter.estimate(expr_mat, featuresType = ft)
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
                res_df.index.name = "cell_type"
                score_label = "MCPcounter score (human, relative abundance)"

            elif method.startswith("mMCPcounter"):
                # mouse version — features are "Gene.Symbol" or "ENSEMBL.ID"
                mft = "Gene.Symbol" if "symbol" in gene_id_type.lower() else (
                    "ENSEMBL.ID" if "ensembl" in gene_id_type.lower() else "Gene.Symbol"
                )
                # genomeVersion: mm10 → GCRm38, mm39 → GCRm39 (no genome selector in the UI yet, so use the default)
                ro.r.assign("mft", mft)
                ro.r.assign("genome_v", "GCRm39")  # default to the latest
                ro.r('''
                suppressMessages(library(mMCPcounter))
                res_mat <- mMCPcounter.estimate(expr_mat, features=mft, genomeVersion=genome_v)
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
                res_df.index.name = "cell_type"
                score_label = "mMCPcounter score (mouse, relative abundance)"

            elif method.startswith("BRETIGEA"):
                # Brain bulk RNA-seq cell-type proportion surrogate via SVD on
                # built-in marker genes (McKenzie 2018, Sci Rep). Output is a
                # **relative abundance score**, not absolute proportion — use
                # z-scored as a covariate in downstream DEG analysis.
                ro.r.assign("br_species", "mouse" if species == "mouse" else "human")
                ro.r.assign("br_nmarker", int(bretigea_nmarker))
                ro.r('''
                suppressMessages(library(BRETIGEA))
                # brainCells returns sample x celltype; transpose to celltype x sample
                bc <- brainCells(
                  inputMat  = as.matrix(expr_mat),
                  nMarker   = br_nmarker,
                  species   = br_species,
                  celltypes = c("ast", "mic", "neu", "oli", "opc", "end"),
                  method    = "SVD"
                )
                res_mat <- t(bc)
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
                _bretigea_rename = {
                    "ast": "Astrocyte (BRETIGEA)",
                    "mic": "Microglia (BRETIGEA)",
                    "neu": "Neuron (BRETIGEA)",
                    "oli": "Oligodendrocyte (BRETIGEA)",
                    "opc": "OPC (BRETIGEA)",
                    "end": "Endothelial cell (BRETIGEA)",
                }
                res_df.index = [_bretigea_rename.get(i, i) for i in res_df.index]
                res_df.index.name = "cell_type"
                score_label = (
                    f"BRETIGEA SVD score ({species} brain, "
                    f"relative abundance — NOT absolute proportion; use as covariate)"
                )

            elif method.startswith("ImmuCellAI 2.0"):
                # Python implementation (immucellai2) — no R needed
                # Per the PyPI README example: reference / sample are passed directly as DataFrames (internally calls .shape etc.)
                import immucellai2
                tmp_out = f"/tmp/_immuc_out_{os.getpid()}.xlsx"
                # Switch reference by species/type
                if species == "human":
                    if immucellai_ref_type == "tumor":
                        ref_df = immucellai2.load_tumor_reference_data()
                    else:
                        ref_df = immucellai2.load_normal_reference_data()
                    ref_label = f"human {immucellai_ref_type}"
                else:
                    # mouse: uses the v1 reference converted to linear scale (v2 algorithm assumes linear)
                    ref_df = pd.read_csv(
                        "db/ImmuCellAI/ImmuCellAI_v1_mouse_reference_linear.tsv",
                        sep="\t", index_col=0
                    )
                    ref_label = "mouse v1 linear-converted (36 cell types, reference value)"
                # Check shared genes
                _common = set(expr_for_run.index) & set(ref_df.index)
                st.caption(f"ImmuCellAI 2.0 — ref: {ref_label}, common genes: {len(_common):,}")
                if len(_common) < 50:
                    st.warning(
                        f"⚠️ Only {len(_common)} genes are shared with the reference."
                        f" Check the gene ID type ({species} symbols required)"
                    )
                tmp_sample = f"/tmp/_immuc_sample_{os.getpid()}.tsv"
                expr_for_run.to_csv(tmp_sample, sep="\t")
                try:
                    # Per the official README example: reference is a DataFrame, sample is a file path, output is .xlsx
                    immucellai2.run_ImmuCellAI2(
                        reference_file=ref_df,
                        sample_file=tmp_sample,
                        output_file=tmp_out,
                        thread_num=4,
                    )
                    # Output is .xlsx (via openpyxl)
                    res_df = pd.read_excel(tmp_out, index_col=0)
                    # Output is normally sample × cell_type; reorient to cell_type × sample
                    if res_df.shape[1] == expr_for_run.shape[1] and res_df.shape[0] != expr_for_run.shape[1]:
                        pass  # already cell_type × sample
                    elif res_df.shape[0] == expr_for_run.shape[1]:
                        res_df = res_df.T
                finally:
                    try: os.remove(tmp_out)
                    except Exception: pass
                res_df.index.name = "cell_type"
                score_label = f"ImmuCellAI 2.0 ratio ({ref_label})"

            elif method.startswith("ImmuCC"):
                if not immucc_tissue:
                    st.error("ImmuCC: no tissue signature selected")
                    st.stop()
                immucc_path = os.path.abspath(os.path.join("db/ImmuCC", immucc_tissue))
                ro.r.assign("sig_path", immucc_path)
                ro.r('''
                suppressMessages(library(granulator))
                sig_mat <- as.matrix(read.csv(sig_path, row.names=1, check.names=FALSE))
                common <- intersect(rownames(expr_mat), rownames(sig_mat))
                cat("ImmuCC common genes:", length(common), "/", nrow(sig_mat), "(signature)\\n")
                if (length(common) < 20) {
                    stop(paste0("ImmuCC: too few genes shared with the signature (", length(common), ").",
                                " Check the expression matrix's gene ID type (mouse gene symbol required)."))
                }
                res <- deconvolute(m = as.matrix(expr_mat),
                                   sigMatrix = list(ImmuCC = sig_mat),
                                   methods = "svr")
                prop <- res$proportions$svr_ImmuCC
                if (is.null(prop)) prop <- res$proportions[[1]]
                res_mat <- t(as.matrix(prop))  # cell_type × sample
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
                res_df.index.name = "cell_type"
                score_label = f"ImmuCC proportion via granulator SVR ({immucc_tissue.replace('.csv','')})"

            elif method.startswith("BisqueRNA"):
                if sc_ref_file is None or sc_celltype_col is None or sc_sample_col is None:
                    st.error("BisqueRNA: an scRNA-seq reference h5ad plus cell_type / subject column selections are required")
                    st.stop()
                # Reuse the cached AnnData (avoids re-reading)
                ad, _ = _load_h5ad_cached(sc_ref_file.getvalue(), sc_ref_file.name)
                # Use the selected layer
                _X = (
                    ad.X if bisque_layer == "X (default)"
                    else ad.raw.X if bisque_layer == "raw.X"
                    else ad.layers[bisque_layer]
                )
                _var_idx = ad.var_names if bisque_layer != "raw.X" else ad.raw.var_names
                sc_expr = _X.toarray() if hasattr(_X, "toarray") else np.asarray(_X)
                sc_expr = pd.DataFrame(sc_expr.T, index=_var_idx, columns=ad.obs_names)
                sc_meta = pd.DataFrame({
                    "cellType": ad.obs[sc_celltype_col].astype(str).values,
                    "SubjectName": ad.obs[sc_sample_col].astype(str).values,
                }, index=ad.obs_names)

                tmp_sc_expr = f"/tmp/_bulkdeconv_scexpr_{os.getpid()}.tsv"
                tmp_sc_meta = f"/tmp/_bulkdeconv_scmeta_{os.getpid()}.tsv"
                sc_expr.to_csv(tmp_sc_expr, sep="\t")
                sc_meta.to_csv(tmp_sc_meta, sep="\t")

                ro.r.assign("sc_expr_file", tmp_sc_expr)
                ro.r.assign("sc_meta_file", tmp_sc_meta)
                ro.r('''
                suppressMessages({ library(BisqueRNA); library(Biobase) })
                sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
                sc_meta_df <- read.table(sc_meta_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, stringsAsFactors=FALSE, quote="", comment.char="")

                # Build ExpressionSet objects
                bulk_eset <- ExpressionSet(assayData = expr_mat)

                sc_pheno <- AnnotatedDataFrame(sc_meta_df)
                sc_eset <- ExpressionSet(assayData = sc_expr_mat, phenoData = sc_pheno)

                res <- ReferenceBasedDecomposition(
                    bulk.eset = bulk_eset,
                    sc.eset = sc_eset,
                    markers = NULL,
                    use.overlap = FALSE
                )
                res_mat <- res$bulk.props  # cell types x samples
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
                res_df.index.name = "cell_type"
                score_label = "BisqueRNA proportion (sum to 1)"

            elif method.startswith("MuSiC"):
                if music_ref_file is None or music_celltype_col is None or music_sample_col is None:
                    st.error("MuSiC: an scRNA-seq reference h5ad plus cell_type / subject column selections are required")
                    st.stop()
                # Reuse the cached AnnData (avoids re-reading)
                ad, _ = _load_h5ad_cached(music_ref_file.getvalue(), music_ref_file.name)
                # Use the selected layer
                _X = (
                    ad.X if music_layer == "X (default)"
                    else ad.raw.X if music_layer == "raw.X"
                    else ad.layers[music_layer]
                )
                _var_idx = ad.var_names if music_layer != "raw.X" else ad.raw.var_names
                sc_expr = _X.toarray() if hasattr(_X, "toarray") else np.asarray(_X)
                sc_expr = pd.DataFrame(sc_expr.T, index=_var_idx, columns=ad.obs_names)
                sc_meta = pd.DataFrame({
                    "cellType": ad.obs[music_celltype_col].astype(str).values,
                    "SubjectName": ad.obs[music_sample_col].astype(str).values,
                }, index=ad.obs_names)
                # Diagnostics: scale / shared genes / cell counts
                _sc_max = float(sc_expr.values.max())
                _sc_median = float(np.median(sc_expr.values[sc_expr.values > 0])) if (sc_expr.values > 0).any() else 0
                _common_g = set(sc_expr.index) & set(expr_for_run.index)
                _ct_counts = sc_meta["cellType"].value_counts()
                _n_subj = sc_meta["SubjectName"].nunique()
                st.info(
                    f"**MuSiC diagnostics**:\n"
                    f"- scRNA scale: max={_sc_max:.2f}, median(>0)={_sc_median:.2f}"
                    f" → {'log scale (needs linearization)' if _sc_max < 30 else 'linear (raw counts or TPM)'}\n"
                    f"- shared genes: {len(_common_g):,} / scRNA {len(sc_expr.index):,} / bulk {len(expr_for_run.index):,}\n"
                    f"- number of subjects: {_n_subj}\n"
                    f"- cells per cell type (min/median/max): "
                    f"{_ct_counts.min()}/{int(_ct_counts.median())}/{_ct_counts.max()}"
                    f" ({len(_ct_counts)} cell types)\n"
                    f"- {sum(_ct_counts < 10)} cell types have < 10 cells (unstable variance estimate)"
                )
                if _sc_max < 30:
                    st.warning(
                        "⚠️ The scRNA reference may be log-scale. MuSiC expects **raw counts or linear** data."
                        " Passing log-normalized data breaks the weighted NNLS and biases results toward 0."
                        " Either convert the input back to linear via `2^x - 1`, or provide an h5ad with raw counts."
                    )
                if len(_common_g) < 500:
                    st.warning(
                        f"⚠️ Only {len(_common_g)} genes are shared."
                        " Check that the gene ID type (symbol / Ensembl) and species match between scRNA and bulk."
                    )
                tmp_sc_expr = f"/tmp/_music_scexpr_{os.getpid()}.tsv"
                tmp_sc_meta = f"/tmp/_music_scmeta_{os.getpid()}.tsv"
                sc_expr.to_csv(tmp_sc_expr, sep="\t")
                sc_meta.to_csv(tmp_sc_meta, sep="\t")
                ro.r.assign("sc_expr_file", tmp_sc_expr)
                ro.r.assign("sc_meta_file", tmp_sc_meta)
                ro.r('''
                suppressMessages({
                    library(MuSiC); library(Biobase); library(SingleCellExperiment)
                })
                sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
                sc_meta_df <- read.table(sc_meta_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, stringsAsFactors=FALSE, quote="", comment.char="")
                sce <- SingleCellExperiment(
                    assays = list(counts = sc_expr_mat),
                    colData = DataFrame(cellType=sc_meta_df$cellType,
                                        SubjectName=sc_meta_df$SubjectName,
                                        row.names = rownames(sc_meta_df))
                )
                bulk_eset <- ExpressionSet(assayData = expr_mat)
                res <- music_prop(
                    bulk.mtx = exprs(bulk_eset), sc.sce = sce,
                    clusters = "cellType", samples = "SubjectName", verbose = FALSE
                )
                # both weighted (recommended) and allgene (simple NNLS without cross-subject variance)
                res_w <- t(res$Est.prop.weighted)    # cell_type × sample
                res_a <- t(res$Est.prop.allgene)
                r2 <- res$r.squared.full              # per-sample model fit
                ''')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_w)"))
                    res_allgene = ro.conversion.rpy2py(ro.r("as.data.frame(res_a)"))
                    r2_vec = ro.conversion.rpy2py(ro.r("as.data.frame(r2)"))
                res_df.index.name = "cell_type"
                score_label = "MuSiC weighted proportion (sum to 1)"
                # Diagnostics: also show r-squared + allgene results
                with st.expander("MuSiC detailed results (r-squared / allgene NNLS)", expanded=False):
                    st.markdown("##### model fit (r² per sample) — near 0 means low confidence")
                    st.dataframe(r2_vec, width='stretch')
                    st.markdown("##### Est.prop.allgene (non-weighted simple NNLS, for comparison)")
                    st.dataframe(res_allgene, width='stretch')

        except Exception as e:
            st.error(f"Execution error: {type(e).__name__}: {e}")
            import traceback
            with st.expander("Details"):
                st.code(traceback.format_exc())
            st.stop()



    # Persist results in session_state (download_button triggers a rerun, so
    # results must be persisted or the script falls back to the Run guard and the ZIP can't be produced)
    st.session_state["deconv_result"] = {
        "res_df": res_df,
        "score_label": score_label,
        "method": method,
        "music_allgene": res_allgene if method.startswith("MuSiC") else None,
        "music_r2": r2_vec if method.startswith("MuSiC") else None,
    }
    # Accumulate for cross-method comparison (keyed by method name — re-running the same method updates it with the latest result)
    _runs = st.session_state.setdefault("deconv_runs", {})
    _runs[_method_short] = {"res_df": res_df, "score_label": score_label}

# Background jobs (DWLS / BayesPrism): list and result loading
st.markdown("---")
_deconv_job_monitor()

# Restore the completed run's results (handles both the first Run and reruns triggered by download)
if "deconv_result" not in st.session_state:
    st.stop()
_R = st.session_state["deconv_result"]
res_df = _R["res_df"]
score_label = _R["score_label"]
method = _R["method"]
res_allgene = _R.get("music_allgene")
r2_vec = _R.get("music_r2")

# ─── Display ──────────────────────────────────────────────────
st.markdown(f"### 3. Results — {score_label}")
st.dataframe(res_df, width='stretch', height=300)

# ─── Optional: z-score covariate (UI selection was made before Run) ────────
z_df = None
if do_zscore:
    st.markdown(f"#### 3b. z-score version ({zscore_mode})")
    if zscore_mode.startswith("logit"):
        _eps = 1e-4
        _p = res_df.clip(lower=_eps, upper=1 - _eps)
        _prep = np.log(_p / (1 - _p))    # logit
    else:
        _prep = res_df.astype(float)
    _row_sd = _prep.std(axis=1, ddof=1)
    _row_sd = _row_sd.where(_row_sd > 0, 1.0)   # avoid division by zero for constant rows
    z_df = _prep.sub(_prep.mean(axis=1), axis=0).div(_row_sd, axis=0)
    z_df = z_df.fillna(0)
    st.dataframe(z_df, width='stretch', height=300)
    st.caption(
        "**Usage**: feed each row (cell type) above into the Additional covariates field of "
        "`6_Calc_DESeq2.py`, **in the same sample order** "
        "(values are already z-scored — mean 0 / SD 1). Design example: `~ astro_z + condition`."
        " Always check the correlation between the covariate and condition in the pre-analysis "
        "diagnostics (complete confounding makes DEG estimation impossible)."
    )

# Stacked bar plot
st.markdown("#### Stacked bar plot (per sample)")
fig, ax = plt.subplots(figsize=(max(8, 0.5 * res_df.shape[1]), 6))
res_df.T.plot(kind="bar", stacked=True, ax=ax,
              colormap="tab20", width=0.85)
ax.set_xlabel("Sample")
ax.set_ylabel("Proportion / score")
ax.set_title(f"{method.split('(')[0].strip()} deconvolution")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=1)
plt.tight_layout()
st.pyplot(fig)

# Heatmap
st.markdown("#### Heatmap (cell type × sample)")
import seaborn as sns
fig2, ax2 = plt.subplots(figsize=(max(6, 0.4 * res_df.shape[1]),
                                    max(4, 0.4 * res_df.shape[0])))
sns.heatmap(res_df, annot=False, cmap="viridis",
            cbar_kws={"label": "score / proportion"}, ax=ax2)
ax2.set_title(f"{method.split('(')[0].strip()} — cell-type abundance")
plt.tight_layout()
st.pyplot(fig2)


# ─── Download ─────────────────────────────────────────────────
st.markdown("### 4. Download")
csv_bytes = res_df.to_csv(sep="\t").encode("utf-8")
zscore_bytes = z_df.to_csv(sep="\t").encode("utf-8") if z_df is not None else b""

png1_buf = io.BytesIO()
fig.savefig(png1_buf, format="png", dpi=150, bbox_inches="tight")
png2_buf = io.BytesIO()
fig2.savefig(png2_buf, format="png", dpi=150, bbox_inches="tight")

# MuSiC-only extras (allgene + r-squared) — empty for other methods
_music_allgene_tsv = b""
_music_r2_tsv = b""
if method.startswith("MuSiC"):
    try:
        _music_allgene_tsv = res_allgene.to_csv(sep="\t").encode("utf-8")
        _music_r2_tsv = r2_vec.to_csv(sep="\t").encode("utf-8")
    except Exception:
        pass

@st.cache_data
def _make_zip(csv: bytes, p1: bytes, p2: bytes, params: str,
              music_allgene: bytes = b"", music_r2: bytes = b"",
              zscore_tsv: bytes = b"") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("deconv_results.tsv", csv)
        z.writestr("stacked_bar.png", p1)
        z.writestr("heatmap.png", p2)
        z.writestr("parameters.txt", params)
        if music_allgene:
            z.writestr("music_Est.prop.allgene.tsv", music_allgene)
        if music_r2:
            z.writestr("music_r_squared.tsv", music_r2)
        if zscore_tsv:
            z.writestr("deconv_results_zscore.tsv", zscore_tsv)
    return buf.getvalue()

params = "\n".join([
    f"method: {method}",
    f"gene_id_type: {gene_id_type}",
    f"BisqueRNA scRNA reference: {sc_ref_file.name if sc_ref_file else 'n/a'}",
    f"MuSiC scRNA reference: {music_ref_file.name if (method.startswith('MuSiC') and music_ref_file) else 'n/a'}",
    f"DWLS scRNA reference: {dwls_ref_file.name if dwls_ref_file else 'n/a'}",
    f"BayesPrism scRNA reference: {bp_ref_file.name if bp_ref_file else 'n/a'}",
    f"BayesPrism malignant key: {bp_key if method.startswith('BayesPrism') else 'n/a'}",
    f"n genes: {expr_df.shape[0]}",
    f"n samples: {expr_df.shape[1]}",
    f"n cell types output: {res_df.shape[0]}",
    f"z-score output: {zscore_mode if do_zscore else 'no'}",
])
# A result loaded from a background job reports the settings recorded at submission
# (the current selections on screen may differ from them)
if _R.get("params_text"):
    params = "\n".join(list(_R["params_text"]) + [
        f"n cell types output: {res_df.shape[0]}",
        f"z-score output: {zscore_mode if do_zscore else 'no'}",
    ])

col_dl1, col_dl2, col_dl3 = st.columns(3)
with col_dl1:
    st.download_button(
        "📋 Results TSV",
        data=csv_bytes,
        file_name=f"deconv_{method.split('(')[0].strip().lower()}.tsv",
        mime="text/tab-separated-values",
        width='stretch',
    )
with col_dl2:
    st.download_button(
        "📊 z-score TSV (for use as a DESeq2 covariate)",
        data=zscore_bytes,
        file_name=f"deconv_{method.split('(')[0].strip().lower()}_zscore.tsv",
        mime="text/tab-separated-values",
        width='stretch',
        disabled=(z_df is None),
        help=("Check '3b. z-score version' above to enable this"
              if z_df is None else
              "Can be used directly as a covariate column in the DESeq2 sample table"),
    )
with col_dl3:
    st.download_button(
        "📦 All (TSV + plots + params) ZIP",
        data=_make_zip(csv_bytes, png1_buf.getvalue(), png2_buf.getvalue(), params,
                       _music_allgene_tsv, _music_r2_tsv, zscore_bytes),
        file_name=f"deconv_{method.split('(')[0].strip().lower()}.zip",
        mime="application/zip",
        width='stretch',
    )


# ─── 5. Cross-method comparison ─────────────────────────────────────────
# Running multiple methods in sequence accumulates them in deconv_runs. Shared
# cell types are compared side by side to check sparse/dense and algorithm differences.
_runs = st.session_state.get("deconv_runs", {})
st.markdown("---")
st.markdown("### 5. Cross-method comparison")
if len(_runs) < 2:
    st.info(
        f"Currently accumulated results from **{len(_runs)} method(s)**: "
        f"{', '.join(_runs.keys()) if _runs else '(none)'}.\n\n"
        "Select a different method and **run again** to compare results side by side here "
        "(e.g. for heart tissue, run BisqueRNA → MuSiC → DWLS → BayesPrism in sequence)."
    )
else:
    _cols_h = st.columns([4, 1])
    with _cols_h[0]:
        st.caption(
            f"Accumulated methods: **{', '.join(_runs.keys())}** "
            "(re-running the same method updates it with the latest result)"
        )
    with _cols_h[1]:
        if st.button("🗑 Clear comparison", width='stretch'):
            st.session_state["deconv_runs"] = {}
            st.rerun()

    # Union of samples across runs, then pick one sample to compare
    _all_samples = []
    for _m, _r in _runs.items():
        for _s in _r["res_df"].columns:
            if _s not in _all_samples:
                _all_samples.append(_s)
    sel_sample = st.selectbox(
        "Sample to compare", _all_samples, index=0,
        help="For the selected sample, shows the cell-type proportions estimated by each method side by side.",
    )

    # cell_type × method comparison table (for the selected sample)
    _cmp = {}
    for _m, _r in _runs.items():
        _df = _r["res_df"]
        if sel_sample in _df.columns:
            _cmp[_m] = _df[sel_sample]
    cmp_df = pd.DataFrame(_cmp)   # index = cell type (union), columns = method
    cmp_df.index.name = "cell_type"
    cmp_df = cmp_df.sort_index()

    # Highlight cell types shared across all methods
    _shared = [ct for ct in cmp_df.index if cmp_df.loc[ct].notna().all()]
    st.markdown(f"#### 5a. cell type × method (sample: `{sel_sample}`)")
    st.caption(
        "Blank = that method doesn't estimate that cell type (marker-based methods cover "
        "immune cells only / reference-based methods depend on the reference's cell-type labels)."
        " **Only rows where the cell-type label matches exactly across methods are directly comparable** — "
        f"cell types shared by all methods: **{len(_shared)}**."
    )
    st.dataframe(
        cmp_df.round(4),
        width='stretch', height=min(560, 40 + 28 * len(cmp_df)),
    )

    # Grouped bar (shared cell types only, to check agreement in direction/ranking)
    if _shared:
        st.markdown("#### 5b. Cross-method comparison of shared cell types (grouped bar)")
        _plot_df = cmp_df.loc[_shared]
        figc, axc = plt.subplots(figsize=(max(7, 0.8 * len(_shared)), 4.5))
        _plot_df.plot(kind="bar", ax=axc, width=0.8, colormap="tab10")
        axc.set_xlabel("Cell type (shared across methods)")
        axc.set_ylabel(f"Proportion (sample: {sel_sample})")
        axc.set_title(f"Cross-method comparison — {sel_sample}")
        axc.legend(title="method", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(figc)

        # For proportion-type methods, compute method×method correlation on shared cell-type vectors
        _prop_methods = [m for m in _plot_df.columns
                         if m in ("BisqueRNA", "MuSiC", "DWLS", "BayesPrism", "ImmuCellAI")]
        if len(_prop_methods) >= 2:
            _corr = _plot_df[_prop_methods].corr(method="pearson")
            st.markdown("##### Pearson correlation between methods (proportion vectors over shared cell types)")
            st.caption(
                "How similarly each method estimated the cell-type composition of the same sample."
                " Restricted to proportion-type methods only (score-type methods use a different scale and are excluded)."
            )
            st.dataframe(_corr.round(3), width='stretch')
    else:
        st.warning(
            "No cell types are shared across all methods."
            " Between reference-based methods, aligning the reference's cell-type column labels "
            "makes comparison possible "
            "(e.g. 'Fibroblast' vs. 'fibroblast' are treated as distinct)."
        )

    # Download the comparison table
    st.download_button(
        "📋 Comparison table TSV (cell type × method, selected sample)",
        data=cmp_df.to_csv(sep="\t").encode("utf-8"),
        file_name=f"deconv_method_comparison_{sel_sample}.tsv",
        mime="text/tab-separated-values",
    )
