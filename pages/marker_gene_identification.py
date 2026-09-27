"""
Marker Gene Identification App
Integrated app for identifying and comparing cell-type marker genes with multiple methods (h5ad / AnnData)

Supported methods (each is enabled only if its package can be imported):
- COSG       : Cosine-similarity-based fast marker identification (per-cluster ranking)
- NS-Forest  : Minimal, sufficient marker panel via Random Forest + BinaryFirst
               (per-cluster panel + F-beta / binary score / On-Target evaluation)
- scGeneFit  : Global marker selection that optimizes recovery of the label hierarchy (one set overall)

Rather than "merging rankings," the comparison places the overlap of gene sets
selected by each method (UpSet / Venn) side by side with each method's native output.
(Because the meaning of the output differs by method —
 COSG = per-cluster ranking, NS-Forest = minimal panel, scGeneFit = global set)
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import time
import tempfile
from scipy.sparse import issparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import load_h5ad_hybrid, share_adata

st.set_page_config(page_title="Marker Gene Identification", page_icon="🧬",
                   layout="wide")

st.title("🧬 Marker Gene Identification")

st.markdown("""
Identify and compare cell-type **marker genes** from scRNA-seq data (h5ad) using multiple methods.

| Method | Approach | Output unit |
|---|---|---|
| **COSG** | Cosine-similarity-based specificity (fast) | Per-cluster ranking |
| **NS-Forest** v4 | Minimal, sufficient panel via RF + BinaryFirst | Per-cluster panel + F-beta evaluation |
| **scGeneFit** | Optimizes recovery of the label hierarchy | One gene set overall |

> ⚠️ Because each method's output has a different meaning, the comparison places the
> **overlap of the selected gene sets** (UpSet / Venn) side by side with each method's
> native output (rankings are not merged).
""")


# ============================================================
# Package availability check (slot approach)
# ============================================================
def check_packages():
    available = {}
    try:
        import cosg  # noqa
        available["COSG"] = True
    except Exception:
        available["COSG"] = False
    try:
        import nsforest  # noqa
        available["NS-Forest"] = True
    except Exception:
        available["NS-Forest"] = False
    try:
        import scGeneFit  # noqa
        available["scGeneFit"] = True
    except Exception:
        available["scGeneFit"] = False
    return available


AVAILABLE = check_packages()

with st.expander("ℹ️ Available methods / installation status", expanded=False):
    for name, ok in AVAILABLE.items():
        st.write(f"{'✅' if ok else '❌'} **{name}** "
                 f"{'(available)' if ok else '(not installed)'}")
    if not AVAILABLE.get("scGeneFit"):
        st.caption("scGeneFit: `SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True "
                   "pip install --no-deps scGeneFit`")
    st.caption("COMET (CometSC) does not run on Python 3.10+, so it is currently unsupported "
               "(can be revived via a patched fork if needed).")


# ============================================================
# session state
# ============================================================
if "marker_temp_dir" not in st.session_state:
    temp_dir = os.path.join("temp", f"marker_{round(time.time())}")
    os.makedirs(temp_dir, exist_ok=True)
    st.session_state.marker_temp_dir = temp_dir
if "marker_results" not in st.session_state:
    st.session_state.marker_results = None


# ============================================================
# Step 1: Load file
# ============================================================
st.header("Step 1: Load h5ad file")

adata, source_name = load_h5ad_hybrid(prefix="marker")

if adata is None:
    st.info("Please load an h5ad file.")
    st.stop()

if source_name and source_name.endswith('.h5ad'):
    base_filename = source_name[:-5]
else:
    base_filename = source_name or 'result'

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")


# ============================================================
# Step 2: Select cell-type label column
# ============================================================
st.header("Step 2: Select cell-type label (cluster) column")

# Candidate categorical obs columns
cat_candidates = []
for c in adata.obs.columns:
    s = adata.obs[c]
    n_uni = s.nunique(dropna=True)
    if (s.dtype.name in ("category", "object", "bool")
            or (np.issubdtype(s.dtype, np.integer) and n_uni <= 100)):
        if 2 <= n_uni <= max(2, adata.n_obs // 2):
            cat_candidates.append(c)

if not cat_candidates:
    st.error("No categorical obs column (cell type / cluster) was found.")
    st.stop()

# Default: a column that looks like cell_type / leiden / louvain
default_idx = 0
for i, c in enumerate(cat_candidates):
    if any(k in c.lower() for k in ("cell_type", "celltype", "annotation",
                                    "leiden", "louvain", "cluster")):
        default_idx = i
        break

cluster_col = st.selectbox("Label column", cat_candidates, index=default_idx)
n_clusters = adata.obs[cluster_col].nunique()
counts = adata.obs[cluster_col].value_counts()
st.write(f"**{n_clusters}** groups. Smallest group = {counts.min()} cells "
         f"(`{counts.idxmin()}`)")
if counts.min() < 5:
    st.warning("⚠️ There are groups with fewer than 5 cells. "
               "NS-Forest / scGeneFit may become unstable in this case.")


# ============================================================
# Step 3: Select expression data slot and check its state
#   (follows the slot selection + scale-diagnosis pattern from bulk_deconvolution.py)
# ============================================================
st.header("Step 3: Select expression data slot")


def _get_slot_X(ad, slot):
    """Given a slot name, return the corresponding array (X / layers[name] / raw.X)."""
    if slot == "X (default)":
        return ad.X
    if slot == "raw.X":
        return ad.raw.X
    return ad.layers[slot]


@st.cache_data(show_spinner=False)
def _diagnose_slot(file_name: str, slot: str, _ad):
    """Diagnose the scale of the selected slot (cached to avoid densifying on every rerun).
    _ad is excluded from the cache key = (file_name, slot). Evaluated while still sparse."""
    X = _get_slot_X(_ad, slot)
    if X.size == 0:
        return 0.0, False, "empty"
    _max = float(X.max())
    if hasattr(X, "data"):  # sparse
        _sample = np.asarray(X.data[:2000])
    else:
        _flat = np.asarray(X).ravel()
        _sample = _flat[_flat > 0][:2000]
    _is_int = bool(_sample.size and np.all(np.equal(np.mod(_sample, 1), 0)))
    _hint = ("raw counts (integer)" if _is_int
             else ("log scale" if _max < 30 else "linear (TPM/CPM)"))
    return _max, _is_int, _hint


# Slot candidates: X (default) + layers + raw.X
slot_opts = ["X (default)"] + list(adata.layers.keys())
if adata.raw is not None:
    slot_opts.append("raw.X")

# Marker identification prefers log-normalized data, so log-like slots are preferred as default
# (Seurat-derived h5ad files often carry normalized data in the `data` layer)
slot_default_idx = 0
for _p in ("lognorm", "log1p", "logcounts", "data", "normalized", "norm"):
    _hit = [o for o in slot_opts if _p in o.lower()]
    if _hit:
        slot_default_idx = slot_opts.index(_hit[0])
        break

data_slot = st.selectbox(
    "Expression slot to use", slot_opts, index=slot_default_idx,
    help="COSG / NS-Forest assume log-normalized data. In Seurat-derived h5ad files, "
         "normalized data is often in the `data` layer, and raw counts are often in "
         "the `counts` layer or `raw.X`.",
)
if len(slot_opts) == 1:
    st.caption("Only the `X` slot is available (no layers / raw).")

_max, _is_int, _hint = _diagnose_slot(source_name or "adata", data_slot, adata)
st.caption(f"slot `{data_slot}` — max={_max:.2f}, estimated scale: **{_hint}**")

looks_raw = bool(_is_int or _max > 30)
st.caption("COSG / NS-Forest assume **log-normalized** data.")
data_state = st.radio(
    "State of the selected slot and preprocessing",
    ["Already log-normalized (use as-is)",
     "Raw counts / linear (apply normalize_total + log1p)"],
    index=1 if looks_raw else 0,
    help="For raw counts / linear data, normalize_total(1e4) + log1p is applied before analysis.",
)
if looks_raw and data_state.startswith("Already"):
    st.warning(f"⚠️ Slot `{data_slot}` looks like raw counts / linear data "
               f"(max={_max:.1f}). Normalization may be required.")
elif (not looks_raw) and data_state.startswith("Raw"):
    st.warning(f"⚠️ Slot `{data_slot}` already looks like it is on a log scale "
               f"(max={_max:.1f}). Be careful of **double normalization**.")


# ============================================================
# Step 4: Methods and parameters
# ============================================================
st.header("Step 4: Methods and parameters")

usable = [m for m in ("COSG", "NS-Forest", "scGeneFit") if AVAILABLE.get(m)]
if not usable:
    st.error("No marker identification package is available.")
    st.stop()

methods = st.multiselect("Methods to run", usable, default=usable)

n_markers = st.slider("Number of marker genes per cluster (approximate)", 2, 30, 10,
                      help="COSG: top N / NS-Forest: number of candidates / scGeneFit: N x number of groups")

params = {}

if "COSG" in methods:
    with st.expander("COSG parameters", expanded=False):
        params["cosg_mu"] = st.slider("mu (penalty strength)", 0.1, 100.0, 1.0,
                                       key="cosg_mu")
        params["cosg_expressed_pct"] = st.slider(
            "expressed_pct (threshold for fraction of expressing cells)", 0.0, 1.0, 0.1, key="cosg_pct")
        params["cosg_remove_low"] = st.checkbox(
            "Exclude lowly expressed genes", value=True, key="cosg_rl")

if "NS-Forest" in methods:
    with st.expander("NS-Forest parameters", expanded=False):
        st.caption("⏳ Slowest method (trains an RF per cluster). Large datasets can take a while.")
        params["nsf_n_trees"] = st.slider("n_trees", 100, 1000, 300, step=100,
                                          key="nsf_trees")
        params["nsf_beta"] = st.slider(
            "beta (F-beta's β: <1 favors precision)", 0.1, 2.0, 0.5,
            key="nsf_beta")
        params["nsf_gene_selection"] = st.selectbox(
            "gene_selection (BinaryFirst strength)",
            ["BinaryFirst_high", "BinaryFirst_moderate", "BinaryFirst_mild",
             "None"], index=0, key="nsf_gs")

if "scGeneFit" in methods:
    with st.expander("scGeneFit parameters", expanded=False):
        st.caption("⏳ Slow when using all cells. For large datasets, subsampling below is recommended.")
        params["scg_method"] = st.selectbox(
            "method", ["centers", "pairwise_centers"], index=0, key="scg_m")
        params["scg_redundancy"] = st.slider(
            "redundancy (tolerance for redundancy; larger allows more correlated genes)", 0.0, 1.0, 0.25,
            key="scg_red")
        params["scg_subsample"] = st.number_input(
            "Number of subsampled cells (0 = all cells)", min_value=0,
            max_value=int(adata.n_obs), value=int(min(5000, adata.n_obs)),
            step=500, key="scg_sub")


# ============================================================
# Execution helpers
# ============================================================
def _prep_adata(adata, slot, normalize):
    """Expand the selected slot into X and normalize if needed (does not mutate the original data)."""
    if slot == "raw.X":
        # raw may have a different var set, so expand raw into the main AnnData
        ad2 = adata.raw.to_adata()
        ad2.obs = adata.obs.copy()
    else:
        ad2 = adata.copy()
        if slot != "X (default)":
            ad2.X = ad2.layers[slot].copy()
    ad2.var_names_make_unique()
    if normalize:
        sc.pp.normalize_total(ad2, target_sum=1e4)
        sc.pp.log1p(ad2)
    return ad2


def run_cosg(adata, cluster_col, n_markers, p):
    import cosg
    key = "cosg_markers"
    cosg.cosg(adata, groupby=cluster_col, key_added=key,
              n_genes_user=int(n_markers), mu=float(p["cosg_mu"]),
              expressed_pct=float(p["cosg_expressed_pct"]),
              remove_lowly_expressed=bool(p["cosg_remove_low"]),
              calculate_logfoldchanges=False)
    names = pd.DataFrame(adata.uns[key]["names"])
    scores = pd.DataFrame(adata.uns[key]["scores"])
    per_cluster = {c: [g for g in names[c].tolist() if g is not None]
                   for c in names.columns}
    # tidy table
    rows = []
    for c in names.columns:
        for rank, (g, s) in enumerate(zip(names[c], scores[c]), 1):
            if g is not None:
                rows.append({"cluster": c, "rank": rank, "gene": g,
                             "cosg_score": s})
    table = pd.DataFrame(rows)
    return {"per_cluster": per_cluster, "table": table}


def run_nsforest(adata, cluster_col, n_markers, p, outdir):
    import nsforest
    from nsforest import pp, nsforesting
    # cluster_header must be a category dtype
    adata.obs[cluster_col] = adata.obs[cluster_col].astype("category")
    pp.prep_medians(adata, cluster_col)
    pp.prep_binary_scores(adata, cluster_col)
    res = nsforesting.NSForest(
        adata, cluster_col,
        n_trees=int(p["nsf_n_trees"]),
        beta=float(p["nsf_beta"]),
        gene_selection=p["nsf_gene_selection"],
        n_top_genes=int(max(n_markers, 5)),
        n_binary_genes=int(max(n_markers, 5)),
        n_genes_eval=int(min(6, max(2, n_markers // 2))),
        save=True, output_folder=outdir.rstrip("/") + "/",
        outputfilename_prefix="nsf",
    )
    per_cluster = {}
    for _, r in res.iterrows():
        m = r["NSForest_markers"]
        if isinstance(m, str):
            m = [x.strip() for x in m.strip("[]").replace("'", "").split(",")
                 if x.strip()]
        per_cluster[str(r["clusterName"])] = list(m) if m is not None else []
    return {"per_cluster": per_cluster, "table": res.reset_index(drop=True)}


def run_scgenefit(adata, cluster_col, n_markers, p):
    from scGeneFit.functions import get_markers
    ad2 = adata
    sub = int(p["scg_subsample"])
    if sub and sub < ad2.n_obs:
        rng = np.random.default_rng(0)
        idx = rng.choice(ad2.n_obs, size=sub, replace=False)
        ad2 = ad2[idx].copy()
    X = ad2.X.toarray() if issparse(ad2.X) else np.asarray(ad2.X)
    X = np.asarray(X, dtype=float)
    labels = ad2.obs[cluster_col].astype("category")
    codes = labels.cat.codes.values
    num_markers = int(min(n_markers * adata.obs[cluster_col].nunique(),
                          adata.n_vars))
    sel = get_markers(X, codes, num_markers=num_markers,
                      method=p["scg_method"],
                      redundancy=float(p["scg_redundancy"]), verbose=False)
    genes = [adata.var_names[i] for i in sel]
    table = pd.DataFrame({"gene": genes, "marker_index": list(sel)})
    # scGeneFit is global. For convenience, treat it as a single "global" group
    return {"per_cluster": {"__global__": genes}, "table": table,
            "global": True}


# ============================================================
# Run
# ============================================================
st.header("Step 5: Run")

if st.button("🚀 Run marker identification", type="primary", disabled=not methods):
    normalize = data_state.startswith("Raw")
    outdir = st.session_state.marker_temp_dir
    results = {}
    prog = st.progress(0.0)
    base = _prep_adata(adata, data_slot, normalize)
    for i, m in enumerate(methods):
        st.write(f"▶ Running **{m}**...")
        t0 = time.time()
        try:
            work = base.copy()
            if m == "COSG":
                results[m] = run_cosg(work, cluster_col, n_markers, params)
            elif m == "NS-Forest":
                results[m] = run_nsforest(work, cluster_col, n_markers,
                                          params, outdir)
            elif m == "scGeneFit":
                results[m] = run_scgenefit(work, cluster_col, n_markers,
                                           params)
            results[m]["elapsed"] = time.time() - t0
            st.success(f"✅ {m} complete ({results[m]['elapsed']:.1f}s)")
        except Exception as e:
            st.error(f"❌ {m} failed: {e}")
            import traceback
            st.code(traceback.format_exc())
        prog.progress((i + 1) / len(methods))
    st.session_state.marker_results = {
        "results": results, "cluster_col": cluster_col,
        "base_filename": base_filename,
    }


# ============================================================
# Display results
#   Wrapped in st.fragment: clicking a download button (= rerun) only
#   re-executes this fragment, without rerunning the top of the script
#   (file loading / Steps 1-5). Marker computation is not re-run.
# ============================================================
@st.fragment
def render_results():
    state = st.session_state.marker_results
    if not (state and state["results"]):
        return
    st.header("Results")
    results = state["results"]
    base_filename = state["base_filename"]

    tab_labels = list(results.keys()) + ["📊 Comparison (overlap)"]
    tabs = st.tabs(tab_labels)

    # --- Native output for each method ---
    for tab, m in zip(tabs[:-1], results.keys()):
        with tab:
            res = results[m]
            st.caption(f"Elapsed time: {res.get('elapsed', 0):.1f}s")
            if res.get("global"):
                st.info("scGeneFit returns **a single gene set overall**, "
                        "not per-cluster sets.")
            st.dataframe(res["table"], use_container_width=True, height=400)
            st.download_button(
                f"⬇️ {m} results CSV",
                res["table"].to_csv(index=False).encode("utf-8"),
                file_name=f"{base_filename}_{m.replace('-', '')}_markers.csv",
                mime="text/csv", key=f"dl_{m}")

    # --- Comparison tab ---
    with tabs[-1]:
        st.subheader("Gene set overlap across methods")

        # Union of genes selected by each method
        method_sets = {}
        for m, res in results.items():
            genes = set()
            for v in res["per_cluster"].values():
                genes.update(v)
            method_sets[m] = genes

        summary = pd.DataFrame({
            "method": list(method_sets.keys()),
            "n_genes": [len(s) for s in method_sets.values()],
        })
        st.write("**Number of genes selected by each method (union across all clusters)**")
        st.dataframe(summary, use_container_width=True)

        sets_nonempty = {k: v for k, v in method_sets.items() if v}
        if len(sets_nonempty) >= 2:
            # UpSet (useful with 3+ methods) or Venn
            try:
                if len(sets_nonempty) <= 3:
                    from matplotlib_venn import venn2, venn3
                    fig, ax = plt.subplots(figsize=(6, 5))
                    labels = list(sets_nonempty.keys())
                    if len(sets_nonempty) == 2:
                        venn2([sets_nonempty[labels[0]],
                               sets_nonempty[labels[1]]],
                              set_labels=labels, ax=ax)
                    else:
                        venn3([sets_nonempty[labels[0]],
                               sets_nonempty[labels[1]],
                               sets_nonempty[labels[2]]],
                              set_labels=labels, ax=ax)
                    st.pyplot(fig)
                else:
                    from upsetplot import UpSet
                    all_genes = sorted(set().union(*sets_nonempty.values()))
                    membership = pd.DataFrame(
                        {m: [g in s for g in all_genes]
                         for m, s in sets_nonempty.items()}, index=all_genes)
                    upset_data = membership.groupby(
                        list(sets_nonempty.keys())).size()
                    fig = plt.figure(figsize=(8, 5))
                    UpSet(upset_data, show_counts=True).plot(fig=fig)
                    st.pyplot(fig)
            except Exception as e:
                st.warning(f"Failed to draw overlap figure: {e}")

            # Table of genes common to all methods
            common = set.intersection(*sets_nonempty.values())
            st.write(f"**Genes selected in common by all methods: {len(common)}**")
            if common:
                st.write(", ".join(sorted(common)))

            # Gene x method membership table
            all_genes = sorted(set().union(*sets_nonempty.values()))
            membership = pd.DataFrame(
                {m: [("✓" if g in s else "") for g in all_genes]
                 for m, s in sets_nonempty.items()}, index=all_genes)
            membership.index.name = "gene"
            st.write("**Gene x method membership**")
            st.dataframe(membership, use_container_width=True, height=350)
            st.download_button(
                "⬇️ Membership table CSV",
                membership.to_csv().encode("utf-8"),
                file_name=f"{base_filename}_marker_overlap.csv",
                mime="text/csv", key="dl_overlap")
        else:
            st.info("Overlap comparison requires results from 2 or more methods.")

        # Per-cluster comparison (per-cluster methods only)
        per_cluster_methods = {m: r["per_cluster"] for m, r in results.items()
                               if not r.get("global")}
        if len(per_cluster_methods) >= 1:
            st.subheader("Markers by cluster (per-cluster methods)")
            clusters = sorted(set().union(
                *[set(d.keys()) for d in per_cluster_methods.values()]))
            rows = []
            for c in clusters:
                row = {"cluster": c}
                for m, d in per_cluster_methods.items():
                    row[m] = ", ".join(d.get(c, []))
                rows.append(row)
            cmp_df = pd.DataFrame(rows)
            st.dataframe(cmp_df, use_container_width=True, height=400)
            st.download_button(
                "⬇️ Per-cluster comparison CSV",
                cmp_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{base_filename}_marker_per_cluster.csv",
                mime="text/csv", key="dl_percluster")


render_results()
