"""
CellOracle — GRN-based in silico TF perturbation
=================================================

Predicts how knocking out (or over-expressing) a transcription factor reshapes
cell identity, by (1) inferring cluster-specific gene regulatory networks (GRNs)
from a built-in base GRN and (2) propagating the TF perturbation through the GRN
and projecting the resulting expression shift as a vector field on the embedding.

Unlike **Dynamo perturbation** (RNA-velocity based) this is **GRN based** — a
methodologically independent second opinion, and it works on **mouse natively**
(no ortholog conversion), among other species with a built-in base GRN.

Runs CellOracle in a dedicated `celloracle_env` conda environment via subprocess.

Reference: Kamimoto et al., *Nature* 2023 (CellOracle).
"""
import streamlit as st
import scanpy as sc
import os
import json
import subprocess
import tempfile
import time
import shutil
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT

st.set_page_config(page_title="CellOracle Perturbation", page_icon="🔮", layout="wide")
st.title("🔮 CellOracle — GRN-based in silico TF Perturbation")

st.markdown("""
Simulates how a TF **knock-out / over-expression** changes cell identity via the
gene regulatory network (GRN), displayed as a vector field on the embedding.

- **A GRN-based method independent of Dynamo perturbation (RNA-velocity based)** — a complementary second opinion
- **Mouse is supported natively** (no ortholog conversion). Human and other species work via built-in base GRNs
- **Required input**: h5ad containing raw counts, a cluster column, and an embedding (e.g. UMAP)
""")

# Default celloracle_env python — override with CELLORACLE_PYTHON if set
CO_PY_DEFAULT = os.environ.get(
    "CELLORACLE_PYTHON",
    os.path.join(os.path.expanduser("~"), "anaconda3", "envs",
                 "celloracle_env", "bin", "python"))
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "scripts", "run_celloracle.py")

# --- background job constants ---
_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CO_JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "celloracle_jobs")
CO_WORKER = os.path.join(_STREAMLIT_DIR, "celloracle_worker.py")
CO_WORKER_PYTHON = os.path.join(os.path.expanduser("~"), "anaconda3", "envs",
                                "shiny", "bin", "python3")
os.makedirs(CO_JOBS_DIR, exist_ok=True)

with st.sidebar:
    st.header("Environment")
    co_py = st.text_input("celloracle_env Python", value=CO_PY_DEFAULT)
    if os.path.exists(co_py):
        st.success("Python path exists")
    else:
        st.warning("Python path not found")
    st.markdown("---")
    st.caption("CellOracle runs via subprocess in a dedicated conda env "
               "(celloracle_env), so the shared app environment is not affected.")

if not os.path.exists(SCRIPT):
    st.error(f"Worker script not found: {SCRIPT}")
    st.stop()


def run_subprocess(cmd, log_title="Log"):
    """Run a subprocess, stream filtered output to an expander, return returncode."""
    log_lines = []
    with st.expander(log_title, expanded=True):
        ph = st.empty()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in iter(proc.stdout.readline, ""):
            s = line.rstrip()
            if not s or "it/s]" in s or "cell/s]" in s or "%|" in s:
                continue
            if ("pkg_resources" in s or "UserWarning" in s or "DeprecationWarning" in s
                    or "get_distribution" in s):
                continue
            log_lines.append(s)
            ph.code("\n".join(log_lines[-40:]))
        proc.wait()
    return proc.returncode


# ---------------------------------------------------------------------------
# Job Monitor (GRN build jobs)
# ---------------------------------------------------------------------------
st.markdown("#### GRN build jobs")
_co_auto = st.checkbox("Auto-refresh (10 sec)", value=False, key="co_auto_refresh")
if st.button("Refresh", key="co_refresh"):
    st.rerun()


def _co_load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


@st.fragment(run_every=10 if _co_auto else None)
def _co_monitor():
    jobs = []
    if os.path.isdir(CO_JOBS_DIR):
        for name in sorted(os.listdir(CO_JOBS_DIR), reverse=True):
            jd = os.path.join(CO_JOBS_DIR, name)
            if os.path.isdir(jd):
                jobs.append((name, jd,
                             _co_load_json(os.path.join(jd, "status.json"),
                                           {"status": "unknown", "step": "",
                                            "progress_pct": 0}),
                             _co_load_json(os.path.join(jd, "config.json"), {})))
    if not jobs:
        st.info("No GRN build jobs yet.")
    _colors = {"queued": "gray", "processing": "orange",
               "done": "green", "error": "red"}
    for name, jd, s, c in jobs:
        status_str = s.get("status", "unknown")
        col_id, col_st, col_info = st.columns([2, 2, 5])
        with col_id:
            st.markdown(f"**Job {name}**")
        with col_st:
            st.markdown(f":{_colors.get(status_str, 'gray')}[{status_str.upper()}]")
        with col_info:
            st.markdown(f"{c.get('species', '?')} / {c.get('base_grn', '?')} / "
                        f"cluster={c.get('cluster_col', '?')} / "
                        f"emb={c.get('embedding', '?')}")
        st.progress(min(s.get("progress_pct", 0), 100) / 100,
                    text=s.get("step", ""))
        with st.expander("Details"):
            st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                        f"**Started:** {s.get('started_at', '-')}  \n"
                        f"**Finished:** {s.get('finished_at', '-')}")
            if s.get("error"):
                st.error(s["error"])
            if status_str == "done" and s.get("build_json"):
                if st.button("📥 Load GRN (proceed to perturbation in Step 3)",
                             key=f"co_load_{name}", type="primary"):
                    with open(s["build_json"]) as f:
                        st.session_state.co_build = json.load(f)
                    # Switch the Step 3 output dir / input to this job's dir
                    st.session_state.co_work = jd
                    if os.path.isfile(c.get("adata", "")):
                        st.session_state.co_adata_path = c["adata"]
                    st.rerun(scope="app")
            log_path = os.path.join(jd, "build_stdout.log")
            if os.path.exists(log_path) and \
                    st.button("Show build log", key=f"co_log_{name}"):
                with open(log_path) as f:
                    lines = f.readlines()
                st.code("".join(lines[-60:]), language="text")
        st.markdown("---")


_co_monitor()

# ---------------------------------------------------------------------------
# Step 1: Upload
# ---------------------------------------------------------------------------
st.header("Step 1: Upload h5ad")
up = st.file_uploader("AnnData h5ad (raw counts + clusters + embedding)", type=["h5ad"])
if up is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="co_h5ad", multiple=False)
    if _server_h5ad and \
            st.session_state.get("co_upload_id") != f"server:{_server_h5ad}":
        # Bring in server-side files via hardlink (fall back to copy) instead of loading into memory
        work = tempfile.mkdtemp(prefix="celloracle_")
        apath = os.path.join(work, "input.h5ad")
        try:
            os.link(_server_h5ad, apath)
        except OSError:
            shutil.copy2(_server_h5ad, apath)
        st.session_state.co_upload_id = f"server:{_server_h5ad}"
        st.session_state.co_work = work
        st.session_state.co_adata_path = apath
        st.session_state.pop("co_build", None)
if up is None and not st.session_state.get("co_adata_path"):
    st.info("Upload an h5ad containing raw counts, a cluster column, and an "
            "embedding (obsm), or Load a previous GRN build from the Job Monitor above.")
    st.stop()

# Persist upload to a stable temp dir across reruns
if up is not None and st.session_state.get("co_upload_id") != up.file_id:
    work = tempfile.mkdtemp(prefix="celloracle_")
    apath = os.path.join(work, "input.h5ad")
    with open(apath, "wb") as f:
        f.write(up.getvalue())
    st.session_state.co_upload_id = up.file_id
    st.session_state.co_work = work
    st.session_state.co_adata_path = apath
    st.session_state.pop("co_build", None)

work = st.session_state.co_work
adata_path = st.session_state.co_adata_path


@st.cache_resource(show_spinner="Reading h5ad…")
def _load_h5ad_cached(path, _sig):
    # Cached so the (potentially large) h5ad is read once, not on every rerun.
    return sc.read_h5ad(path)


adata = _load_h5ad_cached(adata_path, os.path.getmtime(adata_path))
st.success(f"Loaded: {adata.n_obs} cells × {adata.n_vars} genes")

obs_cat = [c for c in adata.obs.columns
           if str(adata.obs[c].dtype) in ("category", "object") or adata.obs[c].nunique() < 100]
obsm_keys = list(adata.obsm.keys())
layer_opts = ["adata.X"] + [f"layer:{k}" for k in adata.layers.keys()]
if adata.raw is not None:
    layer_opts.append("raw.X")

if not obs_cat:
    st.error("No categorical obs column found for clusters.")
    st.stop()
if not obsm_keys:
    st.error("No embedding found in adata.obsm (need e.g. X_umap).")
    st.stop()

# ---------------------------------------------------------------------------
# Step 2: Build GRN
# ---------------------------------------------------------------------------
st.header("Step 2: Build cluster-specific GRN")
st.caption("GRN inference (get_links) is a heavy computation (minutes or more). "
           "Once done, the Step 3 perturbation is fast.")

c1, c2, c3 = st.columns(3)
with c1:
    priority = ["cell_type", "celltype", "louvain_annot", "clusters", "leiden", "louvain"]
    di = next((obs_cat.index(p) for p in priority if p in obs_cat), 0)
    cluster_col = st.selectbox("Cluster column", obs_cat, index=di)
with c2:
    # Prefer continuity-preserving embeddings. Classify each key by its trailing
    # token (after the last '.' / '_') so both bare scanpy names (X_draw_graph_fa,
    # X_umap) and basis-prefixed names (X_rna.pca.fa, X_rna.mnn.umap) are matched.
    _emb_priority = [
        {"fa", "fa2"},        # force-directed (best for trajectory)
        {"diffmap", "dfm"},   # diffusion map
        {"phate"},
        {"fr"},               # Fruchterman-Reingold
        {"umap"},
        {"pacmap"},
        {"trimap"},
        {"tsne"},
        {"pca"},
    ]

    def _emb_kind(key):
        # X_rna.pca.fa -> 'fa'; X_fa2 -> 'fa2'; X_draw_graph_fa -> 'fa';
        # X_diffmap -> 'diffmap'; X_rna.pca -> 'pca'
        return key.lower().rsplit('.', 1)[-1].rsplit('_', 1)[-1]

    def _pick_embedding(keys):
        for kinds in _emb_priority:
            for k in keys:
                if _emb_kind(k) in kinds:
                    return keys.index(k)
        return 0

    ei = _pick_embedding(obsm_keys)
    embedding = st.selectbox(
        "Embedding (obsm)", obsm_keys, index=ei,
        help="2D embedding onto which the perturbation shift is projected. "
             "Continuity-preserving embeddings work best. "
             "Recommended: force-directed graph (X_draw_graph_fa/X_fa2) / diffusion map / PHATE. "
             "UMAP etc. also work; t-SNE and PCA are discouraged. See details below.")
with c3:
    # Prefer raw.X, then a counts-like layer, else adata.X
    _raw_pri = ["raw.X", "layer:counts", "layer:raw_count", "layer:raw_counts"]
    _raw_idx = next((layer_opts.index(p) for p in _raw_pri if p in layer_opts), 0)
    raw_layer = st.selectbox("Raw counts source", layer_opts, index=_raw_idx,
                             help="CellOracle uses raw counts. raw.X is selected by default when available")

with st.expander("ℹ️ Which embedding should I use?"):
    st.markdown("""
CellOracle projects the perturbation shift onto the embedding as a **vector field**. The vector
field is only meaningful when the embedding **faithfully reproduces cell transitions
(differentiation continuity) and global topology**.
→ **The more continuity-preserving the embedding, the better.**

| Embedding | Suitability | Comment |
|---|---|---|
| **force-directed graph** (`X_draw_graph_fa` / `X_fa2`) | 🟢 **Recommended** | Used in the tutorial. Preserves differentiation/trajectory continuity, giving smooth arrows |
| **Diffusion map** (`X_diffmap` / `X_dfm`) | 🟢 **Recommended** | Listed by CellOracle officially. Strongly preserves continuity, trajectory-friendly |
| **PHATE** (`X_phate`) | 🟢 Recommended | Specialized in preserving continuous transitions in 2D (ideal for developmental/continuous processes). Not in the official list but methodologically well suited |
| **UMAP** (`X_umap`) | 🟡 OK | Common choice, but cluster separation can make arrows look awkward |
| **PaCMAP / TRIMAP** (`X_pacmap` / `X_trimap`) | 🟡 OK | Preserve global structure better than UMAP → vector fields tend to look cleaner |
| **t-SNE** (`X_tsne`) | 🟠 Not recommended | Does not preserve global structure → vector fields can be misleading |
| PCA (`X_pca`) | 🟠 Not recommended (display) | Linear; poor for 2D display of nonlinear trajectories |

**Principle**: choose an embedding that represents the biological transition of interest
**continuously**. For trajectory analysis, **force-directed graph / diffusion map / PHATE**
are the first choices.

**The rigorous force-directed graph (tutorial, PAGA initialization)** — ideally precomputed in the h5ad:
```python
sc.tl.paga(adata, groups='louvain')
sc.tl.draw_graph(adata, init_pos='paga', random_state=123)  # -> obsm['X_draw_graph_fa']
```
PAGA initialization fixes the global topology, improving reproducibility and lineage fidelity
(more stable than plain fa2 with random initialization).

**SCALA integration**: compute with SCALA's "Run ForceAtlas2 / Diffusion map / PHATE" → they
appear in this Embedding selector as the h5ad's `obsm['X_fa2']` / `X_dfm` / `X_phate` etc.
Note: SCALA's fa2 uses the SNN graph without PAGA initialization, so it is not identical to the
tutorial, but works fine in practice.

It also works if UMAP is all you have. If the arrows are hard to see, lower *Grid arrow scale*
(default 0.5) in Step 3.
    """)

c4, c5 = st.columns(2)
with c4:
    species = st.selectbox("Species", ["mouse", "human", "zebrafish", "rat", "drosophila",
                                        "chicken", "celegans", "arabidopsis", "yeast", "pig",
                                        "xenopus_tropicalis", "xenopus_laevis"], index=0)
with c5:
    base_grn = st.selectbox("Base GRN", ["scatac", "promoter"], index=0,
                            help="mouse: scATAC atlas (recommended) / promoter. Other species: promoter only")

st.markdown("**Gene selection** — CellOracle is designed for roughly 1000-3000 genes (per the tutorial)")
has_existing_hvg = "highly_variable" in adata.var.columns
hvg_choices = ["dispersion (tutorial: cell_ranger)", "all genes"]
if has_existing_hvg:
    n_exist = int(adata.var["highly_variable"].sum())
    hvg_choices.insert(1, f"use existing highly_variable ({n_exist} genes)")
g1, g2 = st.columns([2, 1])
with g1:
    hvg_choice = st.radio("HVG selection", hvg_choices, index=0, horizontal=False,
                          help="dispersion: the tutorial's filter_genes_dispersion(cell_ranger). "
                               "existing: use adata.var['highly_variable']. all: no filtering (not recommended)")
with g2:
    n_top = st.number_input("n_top_genes (dispersion)", 1500, 8000, 2000, step=500,
                            help="CellOracle needs >1000 genes (2000-3000 recommended)")
if hvg_choice.startswith("dispersion"):
    hvg_mode = "dispersion"
elif hvg_choice.startswith("use existing"):
    hvg_mode = "existing"
else:
    hvg_mode = "all"
if hvg_mode == "dispersion" and adata.n_vars > n_top:
    st.caption(f"⚠️ Input has {adata.n_vars} genes → will be reduced to the top {n_top} HVGs (cell_ranger dispersion).")

force_genes_raw = st.text_area(
    "Genes to always include (force-include, case-insensitive)",
    value="",
    help="Keeps these genes in the gene set even if dropped by HVG selection "
         "(comma/space/newline separated). To be perturbable a gene must be a TF "
         "(non-TF genes are kept as targets).")
force_genes = [g.strip() for g in force_genes_raw.replace(",", "\n").replace("\t", "\n").split("\n") if g.strip()]
if force_genes:
    st.caption(f"force-include: {len(force_genes)} genes")

with st.expander("Advanced (GRN inference)"):
    a1, a2, a3 = st.columns(3)
    with a1:
        n_pcs = st.number_input("n PCs", 10, 100, 50)
        alpha = st.number_input("Ridge alpha", 1, 100, 10)
    with a2:
        knn_frac = st.number_input("kNN fraction", 0.005, 0.1, 0.025, step=0.005, format="%.3f")
        p_thr = st.number_input("Edge p-value", 0.0001, 0.05, 0.001, step=0.0001, format="%.4f")
    with a3:
        top_edges = st.number_input("Max edges/cluster", 500, 20000, 2000, step=500)
        n_jobs = st.number_input("n jobs (CPU cores)", 1, 64, 8,
                                 help="Number of CPU workers for get_links. BLAS threads are pinned to 1, "
                                      "so n_jobs maps almost one-to-one onto cores. On shared machines, "
                                      "stay within the physical core count.")

if base_grn == "scatac" and species != "mouse":
    st.warning("The scATAC base GRN is mouse only. For other species, select promoter.")

if st.button("🧬 Build GRN (background job)", type="primary"):
    if not os.path.exists(co_py):
        st.error("celloracle_env Python not found (sidebar).")
        st.stop()
    rl = "" if raw_layer == "adata.X" else ("raw.X" if raw_layer == "raw.X" else raw_layer.split("layer:")[1])
    from datetime import datetime as _dt
    job_id = str(int(time.time()))
    job_dir = os.path.join(CO_JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    # Move the input h5ad into the job dir (temp dirs under /tmp can vanish;
    # hardlink when on the same filesystem)
    job_adata = os.path.join(job_dir, "input.h5ad")
    try:
        os.link(adata_path, job_adata)
    except OSError:
        shutil.copy2(adata_path, job_adata)
    config = {
        "co_py": co_py, "script": SCRIPT, "adata": job_adata,
        "cluster_col": cluster_col, "embedding": embedding, "raw_layer": rl,
        "species": species, "base_grn": base_grn,
        "hvg_mode": hvg_mode, "n_top_genes": int(n_top),
        "n_pcs": int(n_pcs), "knn_frac": float(knn_frac),
        "alpha": int(alpha), "p": float(p_thr),
        "top_edges": int(top_edges), "n_jobs": int(n_jobs),
        "force_genes": force_genes,
        "job_id": job_id,
        "created_at": _dt.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({"status": "queued", "step": "Waiting to start",
                   "progress_pct": 0, "started_at": None,
                   "finished_at": None, "error": None}, f, indent=2)
    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    subprocess.Popen([CO_WORKER_PYTHON, CO_WORKER, job_dir],
                     stdout=log_file, stderr=subprocess.STDOUT,
                     start_new_session=True)
    st.success(f"✅ GRN build job submitted (ID: {job_id}). "
               "Press \"Load GRN\" in the Job Monitor below once it finishes.")
    st.info("The computation continues even if you close the browser.")


build = st.session_state.get("co_build")
if not build:
    st.info("Run \"Build GRN\" first.")
    st.stop()

st.success(f"GRN ready: {build['n_tfs']} perturbable TFs across {len(build['clusters'])} "
           f"clusters, {build['n_genes']} genes ({build['n_cells']} cells)")

# Report force-include results
if build.get("force_missing"):
    st.warning(f"⚠️ force-include genes not found: {', '.join(build['force_missing'])}")
if build.get("force_not_tf"):
    st.info(f"ℹ️ force-included but **not TFs**, so not perturbable (kept as targets): "
            f"{', '.join(build['force_not_tf'])}")
if build.get("force_found"):
    _perturbable_forced = [g for g in build["force_found"] if g in build["tfs"]]
    if _perturbable_forced:
        st.success(f"✓ force-included and perturbable (TF): {', '.join(_perturbable_forced)}")

# ---------------------------------------------------------------------------
# Step 3: Perturb  (st.fragment: reruns independently, does NOT re-run Step 1/2)
# ---------------------------------------------------------------------------
@st.fragment
def perturbation_step():
    build = st.session_state.co_build
    work = st.session_state.co_work

    st.header("Step 3: In silico TF perturbation")
    st.caption("Only **TFs (regulators)** in the GRN can be perturbed. If you want to target "
               "a TF dropped by HVG selection, add it to force-include in Step 2.")

    c1, c2 = st.columns(2)
    with c1:
        tf = st.selectbox("Transcription factor", build["tfs"], key="co_tf")
    with c2:
        mode = st.radio("Mode", ["ko", "oe"], horizontal=True, key="co_mode",
                        format_func=lambda m: "Knock-out" if m == "ko" else "Over-express")

    # Independent, visible display controls. Changing any only re-draws
    # (no re-simulation) via the cached simulated oracle.
    d1, d2, d3 = st.columns(3)
    with d1:
        grid_scale = st.slider("Grid arrow scale (smaller = longer arrows)", 0.1, 10.0, 0.5, step=0.1,
                               key="co_grid_scale",
                               help="Arrow length of the two grid vector-field plots (simulated / vs random). Tutorial default = 0.5")
    with d2:
        quiver_scale = st.slider("Per-cell quiver scale (larger = shorter arrows)", 0.5, 30.0, 3.0, step=0.5,
                                 key="co_quiver_scale",
                                 help="Arrow length of the per-cell quiver plot")
    with d3:
        palette = st.selectbox(
            "Cluster color map",
            ["default", "tab10", "tab20", "Set1", "Set2", "Set3", "Paired", "Dark2",
             "Accent", "Pastel1", "Pastel2", "rainbow", "hsv", "viridis", "plasma"],
            index=0, key="co_palette",
            help="Cluster colors (applied to the reference UMAP-style plot and per-cell quiver arrows). "
                 "With many clusters, tab20/Set3 tend to be easier to read")
        dpi = st.selectbox("Figure DPI (resolution)", [110, 150, 200, 300], index=1,
                           key="co_dpi",
                           help="Figure resolution. Higher is sharper but files are larger and rendering slower (default 150)")

    with st.expander("Advanced (simulation)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            n_prop = st.number_input("n propagation", 1, 6, 3, key="co_nprop")
            min_mass = st.number_input("min mass (grid)", 0.0, 0.2, 0.01, step=0.005,
                                       format="%.3f", key="co_minmass")
        with a2:
            n_neighbors = st.number_input("n neighbors", 50, 500, 200, step=50, key="co_nn")
            n_grid = st.number_input("n grid", 20, 80, 40, step=5, key="co_ngrid")
        with a3:
            sigma_corr = st.number_input("sigma corr", 0.01, 0.5, 0.05, step=0.01,
                                         format="%.2f", key="co_sigma")

    # Signatures: simulation vs display-only params
    sim_sig = [build["oracle_path"], tf, mode, int(n_prop), int(n_neighbors), float(sigma_corr)]
    disp_sig = [float(grid_scale), float(quiver_scale), float(min_mass), int(n_grid), str(palette), int(dpi)]

    def _show(res):
        st.subheader("Simulated shift (grid vector field)")
        st.image(res["flow_png"], use_container_width=True)
        st.caption("Arrows show where each grid point moves after the perturbation. "
                   "Flow away from a lineage = that TF is required to maintain that lineage.")
        st.subheader("Simulated vs randomized background")
        st.image(res["rand_png"], use_container_width=True)
        if res.get("quiver_png") and os.path.exists(res["quiver_png"]):
            st.subheader("Per-cell quiver (cross-check)")
            st.image(res["quiver_png"], use_container_width=True)
        st.caption("Changing a scale **re-draws immediately without re-simulating** "
                   "(Grid arrow scale → grid plots / Per-cell quiver scale → quiver plot).")

    run = st.button(f"🔮 Run {mode.upper()} of {tf}", type="primary", key="co_run")
    state = st.session_state.get("co_perturb")

    if run:
        outdir = os.path.join(work, f"perturb_{mode}_{tf}")
        cmd = [co_py, SCRIPT, "perturb", "--oracle", build["oracle_path"],
               "--tf", tf, "--mode", mode,
               "--n-propagation", str(n_prop), "--n-neighbors", str(n_neighbors),
               "--sigma-corr", str(sigma_corr), "--min-mass", str(min_mass),
               "--n-grid", str(n_grid), "--scale", str(quiver_scale),
               "--grid-scale", str(grid_scale), "--palette", palette, "--dpi", str(dpi), "--outdir", outdir]
        rc = run_subprocess(cmd, "Perturbation log (simulate)")
        pj = os.path.join(outdir, "perturb.json")
        if rc == 0 and os.path.exists(pj):
            res = json.load(open(pj))
            st.session_state.co_perturb = {"sim_sig": sim_sig, "disp_sig": disp_sig,
                                           "res": res, "outdir": outdir}
            st.success(f"{mode.upper()} of {tf} complete!")
            _show(res)
        else:
            st.error("Perturbation failed — check the log.")

    elif state and state["sim_sig"] == sim_sig:
        # Same simulation cached. If only display params changed → cheap replot.
        if state["disp_sig"] != disp_sig and state["res"].get("sim_oracle_path"):
            outdir = state["outdir"]
            cmd = [co_py, SCRIPT, "replot", "--oracle", state["res"]["sim_oracle_path"],
                   "--tf", state["res"]["tf"], "--mode", state["res"]["mode"],
                   "--n-grid", str(n_grid), "--n-neighbors", str(n_neighbors),
                   "--min-mass", str(min_mass), "--scale", str(quiver_scale),
                   "--grid-scale", str(grid_scale), "--palette", palette, "--dpi", str(dpi), "--outdir", outdir]
            with st.spinner("Re-drawing with new scale / color (no re-simulation)..."):
                rc = run_subprocess(cmd, "Redraw log")
            pj = os.path.join(outdir, "perturb.json")
            if rc == 0 and os.path.exists(pj):
                res = json.load(open(pj))
                st.session_state.co_perturb = {"sim_sig": sim_sig, "disp_sig": disp_sig,
                                               "res": res, "outdir": outdir}
                _show(res)
            else:
                st.warning("Re-draw failed; showing previous figures.")
                _show(state["res"])
        else:
            _show(state["res"])
    else:
        if state:
            st.info("Simulation parameters (TF / mode / n propagation / n neighbors / sigma) "
                    "have changed. Press **Run** to recompute (scale-only changes do not require it).")
        else:
            st.info("Press \"Run\" to execute the perturbation.")


perturbation_step()

st.markdown("---")
st.caption("GRN-based in silico perturbation (CellOracle, Kamimoto et al. Nature 2023). "
           "Runs in a separate conda env via subprocess.")
