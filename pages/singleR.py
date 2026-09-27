import scanpy as sc
import streamlit as st
import pandas as pd
import numpy as np
import scipy.sparse as sp
import os
import json
import hashlib
import tempfile
import matplotlib.pyplot as plt

from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT, server_save_file

st.set_page_config(page_title="SingleR", page_icon="🔬")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # app root directory

st.markdown("## SingleR - Reference-Based Cell Type Annotation")
st.markdown("""
[SingleR](https://github.com/SingleR-inc/SingleR) annotates cells by Spearman correlation
with labelled reference expression profiles (Aran et al. 2019, Nat Immunol).
This page uses the Python bindings ([singler](https://github.com/BiocPy/singler)) to the same
C++ implementation (singlepp) as the R/Bioconductor package, with
[celldex](https://github.com/BiocPy/celldex) built-in references.
""")

CELLDEX_VERSION = "2024-02-26"

# Built-in celldex references (name -> species, description)
CELLDEX_REFS = {
    "immgen": ("Mouse", "ImmGen: mouse immune cells (microarray, 830 samples)"),
    "mouse_rnaseq": ("Mouse", "Mouse bulk RNA-seq, various tissues (358 samples)"),
    "hpca": ("Human", "Human Primary Cell Atlas (microarray, 713 samples)"),
    "blueprint_encode": ("Human", "Blueprint/ENCODE: immune + stromal (259 samples)"),
    "dice": ("Human", "DICE: immune cells, bulk RNA-seq (1561 samples)"),
    "monaco_immune": ("Human", "Monaco: PBMC immune cells, bulk RNA-seq (114 samples)"),
    "novershtern_hematopoietic": ("Human", "Novershtern: hematopoietic cells (211 samples)"),
}


def get_file_hash(file_bytes):
    """Get MD5 hash of file content"""
    return hashlib.md5(file_bytes).hexdigest()


@st.cache_data
def read_h5ad_cached(_file_bytes, file_hash):
    """Read h5ad file from bytes with caching based on content hash"""
    with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp_file:
        tmp_file.write(_file_bytes)
        tmp_path = tmp_file.name
    adata = sc.read_h5ad(tmp_path)
    os.unlink(tmp_path)
    return adata


def run_singler_worker(mat, features, ref_name, label_level, quantile, fine_tune,
                       num_threads, timeout=3600):
    """Run SingleR annotation in a separate worker process.

    The singlepp C++ classification deadlocks when called inside the streamlit
    process (all threads futex-wait, 0% CPU) while completing in seconds in a
    fresh process, so the computation is delegated to singler_worker.py. This
    also bounds the runtime: a hung worker is killed at the timeout instead of
    freezing the app forever.

    Returns (labels, delta, scores_df_columns, elapsed).
    """
    import subprocess
    import sys
    workdir = tempfile.mkdtemp(prefix="singler_")
    try:
        if sp.issparse(mat):
            matrix_path = os.path.join(workdir, "matrix.npz")
            sp.save_npz(matrix_path, mat.tocsc())
            is_sparse = True
        else:
            matrix_path = os.path.join(workdir, "matrix.npy")
            np.save(matrix_path, np.asarray(mat))
            is_sparse = False
        features_path = os.path.join(workdir, "features.json")
        with open(features_path, "w") as f:
            json.dump(list(features), f)
        out_prefix = os.path.join(workdir, "out")
        cfg = {
            "matrix_path": matrix_path, "sparse": is_sparse,
            "features_path": features_path,
            "ref_name": ref_name, "celldex_version": CELLDEX_VERSION,
            "label_level": label_level, "quantile": quantile,
            "fine_tune": fine_tune, "num_threads": int(num_threads),
            "out_prefix": out_prefix,
        }
        cfg_path = os.path.join(workdir, "config.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)

        worker = os.path.join(BASE_DIR, "singler_worker.py")
        try:
            proc = subprocess.run([sys.executable, worker, cfg_path],
                                  timeout=timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"SingleR worker timed out after {timeout // 60} minutes and was killed. "
                "Try cluster-level annotation or label.main for large datasets."
            )
        if proc.returncode != 0:
            raise RuntimeError(f"SingleR worker failed: {(proc.stderr or '')[-800:]}")

        with open(out_prefix + "_result.json") as f:
            result = json.load(f)
        npz = np.load(out_prefix + "_scores.npz", allow_pickle=True)
        scores_cols = {str(n): npz["scores"][:, i]
                       for i, n in enumerate(npz["label_names"])}
        return result["labels"], np.array(result["delta"]), scores_cols, result["elapsed"]
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


def detect_species_from_genes(adata):
    """Detect species by checking gene name patterns"""
    genes = adata.var_names[:100].tolist()
    mouse_markers = ['Gapdh', 'Actb', 'Ptprc', 'Cd3e', 'Cd4', 'Cd8a']
    human_markers = ['GAPDH', 'ACTB', 'PTPRC', 'CD3E', 'CD4', 'CD8A']
    mouse_count = sum(1 for g in mouse_markers if g in genes)
    human_count = sum(1 for g in human_markers if g in genes)
    if mouse_count > human_count:
        return 'Mouse'
    elif human_count > mouse_count:
        return 'Human'
    else:
        upper_count = sum(1 for g in genes if g.isupper())
        return 'Human' if upper_count > len(genes) / 2 else 'Mouse'


def aggregate_by_cluster(mat, clusters):
    """Sum expression across cells per cluster (genes x clusters).

    Mirrors R SingleR's clusters= mode, which classifies per-cluster profiles
    aggregated with scrapper::aggregateAcrossCells (sums). Ranking within a
    profile is identical for sums and means, so results match R.
    """
    cats = pd.Categorical(clusters)
    indicator = sp.csr_matrix(
        (np.ones(len(cats)), (np.arange(len(cats)), cats.codes)),
        shape=(len(cats), len(cats.categories))
    )
    agg = mat @ indicator
    if sp.issparse(agg):
        agg = agg.tocsc()
        agg.sort_indices()
    else:
        agg = np.asarray(agg)
    return agg, [str(c) for c in cats.categories]


def get_expression_matrix(adata, source):
    """Return (genes x cells matrix, feature names) for the selected data source"""
    if source == 'X':
        mat, features = adata.X, adata.var_names
    elif source == 'raw.X':
        mat, features = adata.raw.X, adata.raw.var_names
    else:  # layer
        layer_name = source.replace('layers/', '')
        mat, features = adata.layers[layer_name], adata.var_names
    mat = mat.T  # AnnData is cells x genes; singler expects genes x cells
    if sp.issparse(mat):
        mat = mat.tocsc()
    else:
        mat = np.asarray(mat)
    return mat, list(features)


# Main content
st.markdown("### Upload Data")

uploaded_file = st.file_uploader(
    "Upload h5ad file (AnnData format)",
    type=['h5ad'],
    help="Upload a single-cell RNA-seq dataset in h5ad format. "
         "SingleR ranks genes within each cell, so raw or log-normalized counts both work."
)

if uploaded_file is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="sr_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_file = ServerUploadedFile(_server_h5ad)

if uploaded_file is not None:
    with st.spinner("Loading data..."):
        file_bytes = uploaded_file.getvalue()
        file_hash = get_file_hash(file_bytes)
        adata = read_h5ad_cached(file_bytes, file_hash)

    st.success(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

    detected_species = detect_species_from_genes(adata)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Cell metadata columns:**")
        st.write(list(adata.obs.columns))
    with col2:
        st.markdown("**Available embeddings:**")
        st.write(list(adata.obsm.keys()) if adata.obsm else "None")

    st.info(f"**Detected species from gene names:** {detected_species}")

    # Reference selection — filtered by the detected species (override possible)
    st.markdown("### Reference Selection")

    col1, col2 = st.columns([2, 1])
    with col2:
        species_filter = st.multiselect(
            "Filter by species",
            options=['Human', 'Mouse'],
            default=[detected_species],
            key=f"species_filter_{file_hash}",
            help="Auto-set from the detected species. Add the other species to override."
        )

    ref_options = [name for name, (sp_name, _) in CELLDEX_REFS.items() if sp_name in species_filter]

    if not ref_options:
        st.warning("No reference matches the species filter.")
        st.stop()

    with col1:
        selected_ref = st.selectbox(
            "Select reference",
            options=ref_options,
            format_func=lambda x: f"{x} ({CELLDEX_REFS[x][0]})"
        )
        st.caption(CELLDEX_REFS[selected_ref][1])

    with st.expander("📖 How to choose a reference"):
        st.markdown("""
SingleR is a reference-based method: each cell is assigned the label of the most
correlated profile in the selected reference, so **the choice of reference determines
the label vocabulary and the quality of the annotation**.

| Reference | Species | Best for |
|---|---|---|
| **immgen** | Mouse | Immune cells — finest immune subset labels |
| **mouse_rnaseq** | Mouse | General mouse tissues (brain, stroma, mixed organs) |
| **hpca** (Human Primary Cell Atlas) | Human | General human tissues — good first choice |
| **blueprint_encode** | Human | Immune + stromal cells, clean broad labels |
| **dice** | Human | Immune cells (largest sample count) |
| **monaco_immune** | Human | PBMC / blood |
| **novershtern_hematopoietic** | Human | Hematopoietic / bone marrow |

Guidelines:
- **Match the species** of your data — with a mismatched species, gene symbols do not
  intersect and results are meaningless (the page warns if a mismatch is detected).
- **Match the tissue**: mouse immune → immgen; mouse other/mixed tissue → mouse_rnaseq;
  human general → hpca; human blood/immune → monaco_immune or dice.
- When in doubt, **run two references and compare** the agreement — consistent labels
  across references are more trustworthy.
- Label granularity: start with **label.main** (broad types), then use label.fine
  for subtypes of interest. label.ont gives Cell Ontology IDs for programmatic use.
""")

    ref_species = CELLDEX_REFS[selected_ref][0]
    if detected_species != ref_species:
        st.warning(
            f"⚠️ Species mismatch: data looks like **{detected_species}** but the selected "
            f"reference ({selected_ref}) is **{ref_species}**. Gene symbols will not match."
        )

    label_level = st.selectbox(
        "Label granularity",
        options=['label.main', 'label.fine', 'label.ont'],
        index=0,
        help="'label.main': broad cell types. 'label.fine': fine-grained subtypes. 'label.ont': Cell Ontology IDs. "
             "label.fine/ont are ~20-30x slower than label.main in per-cell mode "
             "(fine-tuning iterates over many more labels) — use cluster mode or label.main first."
    )

    with st.expander("Advanced parameters"):
        quantile = st.slider(
            "Correlation quantile", min_value=0.5, max_value=1.0, value=0.8, step=0.05,
            help="Per-label score = this quantile of correlations to that label's reference samples (SingleR default: 0.8)"
        )
        fine_tune = st.checkbox(
            "Fine-tuning", value=True,
            help="Iteratively re-score cells among top labels using their marker genes (SingleR default: on)"
        )
        num_threads = st.number_input("Threads", min_value=1, max_value=32, value=8)

    # Data source selection
    st.markdown("### Annotation Settings")
    source_options = ['X']
    if adata.raw is not None:
        source_options.append('raw.X')
    source_options += [f'layers/{k}' for k in adata.layers.keys()]
    data_source = st.selectbox(
        "Expression matrix to use",
        options=source_options,
        help="Log-normalized data is the first choice. SingleR uses within-cell gene ranks, "
             "so raw counts give nearly identical results — but never use scaled (z-scored) data. "
             "Use the matrix covering the most genes (often raw.X if X is subset to HVGs)."
    )

    # Annotation level: per cell, or one label per cluster
    level = st.radio(
        "Annotation level",
        options=["Each cell", "Each cluster"],
        horizontal=True,
        help="'Each cluster' sums expression per cluster and assigns one label per cluster "
             "(same as R SingleR's clusters= mode). Faster and less noisy; per-cell mode "
             "can reveal heterogeneity within clusters."
    )
    cluster_col = None
    if level == "Each cluster":
        cat_cols = [c for c in adata.obs.columns
                    if adata.obs[c].dtype.name in ('category', 'object')
                    or adata.obs[c].dtype.kind in 'iu']
        if not cat_cols:
            st.error("No categorical metadata column found for clusters.")
            st.stop()
        default_col = next((c for c in ['leiden', 'louvain', 'seurat_clusters'] if c in cat_cols), cat_cols[0])
        cluster_col = st.selectbox(
            "Cluster column",
            options=cat_cols,
            index=cat_cols.index(default_col)
        )

    analysis_key = f"{file_hash}_{selected_ref}_{label_level}_{quantile}_{fine_tune}_{data_source}_{level}_{cluster_col}"

    if st.button("Run SingleR", type="primary"):
        try:
            with st.spinner("Running SingleR annotation (in worker process)..."):
                mat, features = get_expression_matrix(adata, data_source)
                if level == "Each cluster":
                    cluster_values = adata.obs[cluster_col].astype(str)
                    mat, profile_names = aggregate_by_cluster(mat, cluster_values)
                else:
                    profile_names = list(adata.obs_names)
                profile_labels, profile_delta, scores_cols, elapsed = run_singler_worker(
                    mat, features, selected_ref, label_level,
                    quantile, fine_tune, num_threads
                )

            scores_df = pd.DataFrame(scores_cols, index=profile_names)

            if level == "Each cluster":
                label_map = dict(zip(profile_names, profile_labels))
                delta_map = dict(zip(profile_names, profile_delta))
                labels = [label_map[c] for c in cluster_values]
                delta = np.array([delta_map[c] for c in cluster_values])
                cluster_table = pd.DataFrame({
                    'Cluster': profile_names,
                    'SingleR label': profile_labels,
                    'Delta': np.round(profile_delta, 3),
                    'Cells': [int((cluster_values == c).sum()) for c in profile_names],
                })
            else:
                labels = profile_labels
                delta = profile_delta
                cluster_table = None

            st.session_state['singler_key'] = analysis_key
            st.session_state['singler_labels'] = labels
            st.session_state['singler_delta'] = delta
            st.session_state['singler_scores'] = scores_df
            st.session_state['singler_cluster_table'] = cluster_table
            st.session_state['singler_elapsed'] = elapsed

        except Exception as e:
            st.error(f"Error during annotation: {str(e)}")
            st.exception(e)

    # Display results
    if ('singler_key' in st.session_state and
        st.session_state.get('singler_key') == analysis_key and
        'singler_labels' in st.session_state):

        labels = st.session_state['singler_labels']
        delta = st.session_state['singler_delta']
        scores_df = st.session_state['singler_scores']
        cluster_table = st.session_state.get('singler_cluster_table')
        elapsed = st.session_state.get('singler_elapsed', 0)

        adata.obs['singler_labels'] = pd.Categorical(labels)
        adata.obs['singler_delta'] = delta

        st.success(f"Annotation completed in {elapsed:.1f} seconds")

        st.markdown("### Results Summary")

        if cluster_table is not None:
            st.markdown("**Cluster assignments:**")
            st.dataframe(cluster_table, hide_index=True)
        cell_counts = adata.obs['singler_labels'].value_counts()

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("**Cell type counts:**")
            st.dataframe(
                cell_counts.rename_axis('Cell Type').reset_index(name='Count')
            )
        with col2:
            fig, ax = plt.subplots(figsize=(10, max(4, len(cell_counts) * 0.3)))
            cell_counts.sort_values().plot(kind='barh', ax=ax)
            ax.set_xlabel('Number of cells')
            ax.set_ylabel('Cell type')
            ax.set_title('Cell Type Distribution')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Delta distribution (annotation confidence)
        with st.expander("Delta score distribution (low delta = ambiguous assignment)"):
            fig, ax = plt.subplots(figsize=(10, max(3, len(cell_counts) * 0.25)))
            order = cell_counts.index.tolist()
            data = [adata.obs.loc[adata.obs['singler_labels'] == lbl, 'singler_delta'] for lbl in order]
            ax.boxplot(data, labels=order, vert=False)
            ax.set_xlabel('Delta (best score - median score)')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # UMAP visualization
        st.markdown("### UMAP Visualization")
        umap_keys = [k for k in adata.obsm.keys() if 'umap' in k.lower()]

        if len(umap_keys) > 0:
            selected_umap = st.selectbox(
                "Select UMAP embedding",
                options=umap_keys,
                index=0 if 'X_umap' not in umap_keys else umap_keys.index('X_umap')
            )
            if selected_umap != 'X_umap':
                adata.obsm['X_umap'] = adata.obsm[selected_umap].copy()

            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            cluster_col = next((c for c in ['leiden', 'louvain', 'seurat_clusters'] if c in adata.obs), None)
            if cluster_col:
                sc.pl.umap(adata, color=cluster_col, ax=axes[0], show=False, title='Original Clusters')
            else:
                axes[0].text(0.5, 0.5, 'No cluster info', ha='center', va='center', transform=axes[0].transAxes)
                axes[0].set_title('Original Clusters')
            sc.pl.umap(adata, color='singler_labels', ax=axes[1], show=False,
                       title=f'SingleR ({selected_ref}, {label_level})',
                       legend_loc='on data', legend_fontsize=6)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("No UMAP embedding found. Run sc.tl.umap() first for visualization.")

        # Comparison with CellTypist results if present
        celltypist_cols = [c for c in ['majority_voting', 'predicted_labels'] if c in adata.obs.columns]
        if celltypist_cols:
            st.markdown("### Comparison with CellTypist")
            ct_col = celltypist_cols[0]
            crosstab = pd.crosstab(adata.obs['singler_labels'], adata.obs[ct_col])
            st.caption(f"SingleR (rows) vs CellTypist '{ct_col}' (columns), cell counts")
            st.dataframe(crosstab)

        # Downloads
        st.markdown("### Download Results")
        col1, col2, col3 = st.columns(3)

        with col1:
            pred_df = adata.obs[['singler_labels', 'singler_delta']]
            pred_df.index.name = 'cell_barcode'  # SCALA compatibility
            tsv = pred_df.to_csv(sep='\t').encode('utf-8')
            st.download_button(
                label="Download predictions (TSV)",
                data=tsv,
                file_name="singler_predictions.tsv",
                mime="text/tab-separated-values"
            )

        with col2:
            scores_tsv = scores_df.to_csv(sep='\t').encode('utf-8')
            st.download_button(
                label="Download scores (TSV)",
                data=scores_tsv,
                file_name="singler_scores.tsv",
                mime="text/tab-separated-values"
            )

        with col3:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp_out:
                adata.write_h5ad(tmp_out.name)
                with open(tmp_out.name, 'rb') as f:
                    h5ad_data = f.read()
                os.unlink(tmp_out.name)
            st.download_button(
                label="Download annotated h5ad",
                data=h5ad_data,
                file_name="singler_annotated.h5ad",
                mime="application/octet-stream"
            )
            server_save_file(
                default_name="singler_annotated.h5ad",
                key_prefix="sr_save",
                write_fn=lambda p: open(p, "wb").write(h5ad_data),
                last_dir_key="last_scrna_save",
            )

else:
    st.info("Please upload an h5ad file to begin annotation.")

    st.markdown("### Available References (celldex)")
    for name, (sp_name, desc) in CELLDEX_REFS.items():
        st.markdown(f"- **{name}** ({sp_name}): {desc}")
    st.caption("References are downloaded on first use and cached locally (~/.cache/gypsum).")

# Footer
st.markdown("---")
st.markdown("""
**Reference:** Aran, D., et al. (2019). Reference-based analysis of lung single-cell sequencing
reveals a transitional profibrotic macrophage. Nature Immunology, 20(2), 163-172.
""")
