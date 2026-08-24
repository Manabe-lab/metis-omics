import scanpy as sc
import streamlit as st
import pandas as pd
import numpy as np
import scipy.sparse as sp
import os
import hashlib
import tempfile
import time
import matplotlib.pyplot as plt

import singler
import celldex

st.set_page_config(page_title="SingleR", page_icon="🔬")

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


@st.cache_resource
def fetch_reference_cached(ref_name):
    """Fetch a celldex reference (downloaded once, then cached on disk and in memory).

    The download runs in a throwaway subprocess with a timeout so that a stalled
    download fails visibly instead of deadlocking the streamlit process; the
    in-process fetch afterwards is a pure disk-cache hit.
    """
    import subprocess
    import sys
    code = (
        "import celldex; "
        f"celldex.fetch_reference({ref_name!r}, {CELLDEX_VERSION!r}, realize_assays=False)"
    )
    try:
        subprocess.run([sys.executable, "-c", code], timeout=600, check=True,
                       capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Downloading reference '{ref_name}' timed out after 10 minutes. "
            "Check the network connection and try again."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Reference download failed: {(e.stderr or '')[-500:]}"
        )
    return celldex.fetch_reference(ref_name, CELLDEX_VERSION, realize_assays=True)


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


# Sidebar: reference selection
st.sidebar.header("Reference Selection")

species_filter = st.sidebar.multiselect(
    "Filter by species",
    options=['Human', 'Mouse'],
    default=['Human', 'Mouse']
)

ref_options = [name for name, (sp_name, _) in CELLDEX_REFS.items() if sp_name in species_filter]

if not ref_options:
    st.warning("No reference matches the species filter.")
    st.stop()

selected_ref = st.sidebar.selectbox(
    "Select reference",
    options=ref_options,
    format_func=lambda x: f"{x} ({CELLDEX_REFS[x][0]})"
)
st.sidebar.caption(CELLDEX_REFS[selected_ref][1])

label_level = st.sidebar.selectbox(
    "Label granularity",
    options=['label.main', 'label.fine', 'label.ont'],
    index=0,
    help="'label.main': broad cell types. 'label.fine': fine-grained subtypes. 'label.ont': Cell Ontology IDs."
)

st.sidebar.markdown("---")
st.sidebar.header("Parameters")

quantile = st.sidebar.slider(
    "Correlation quantile", min_value=0.5, max_value=1.0, value=0.8, step=0.05,
    help="Per-label score = this quantile of correlations to that label's reference samples (SingleR default: 0.8)"
)
fine_tune = st.sidebar.checkbox(
    "Fine-tuning", value=True,
    help="Iteratively re-score cells among top labels using their marker genes (SingleR default: on)"
)
num_threads = st.sidebar.number_input("Threads", min_value=1, max_value=16, value=4)

# Main content
st.markdown("### Upload Data")

uploaded_file = st.file_uploader(
    "Upload h5ad file (AnnData format)",
    type=['h5ad'],
    help="Upload a single-cell RNA-seq dataset in h5ad format. "
         "SingleR ranks genes within each cell, so raw or log-normalized counts both work."
)

if uploaded_file is not None:
    with st.spinner("Loading data..."):
        file_bytes = uploaded_file.getvalue()
        file_hash = get_file_hash(file_bytes)
        adata = read_h5ad_cached(file_bytes, file_hash)

    st.success(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

    detected_species = detect_species_from_genes(adata)
    ref_species = CELLDEX_REFS[selected_ref][0]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Cell metadata columns:**")
        st.write(list(adata.obs.columns))
    with col2:
        st.markdown("**Available embeddings:**")
        st.write(list(adata.obsm.keys()) if adata.obsm else "None")

    st.info(f"**Detected species from gene names:** {detected_species}")
    if detected_species != ref_species:
        st.warning(
            f"⚠️ Species mismatch: data looks like **{detected_species}** but the selected "
            f"reference ({selected_ref}) is **{ref_species}**. Gene symbols will not match — "
            f"select a {detected_species} reference in the sidebar."
        )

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
            with st.spinner(f"Fetching reference {selected_ref} (cached after first download)..."):
                ref = fetch_reference_cached(selected_ref)

            with st.spinner("Running SingleR annotation..."):
                start_time = time.time()
                mat, features = get_expression_matrix(adata, data_source)
                if level == "Each cluster":
                    cluster_values = adata.obs[cluster_col].astype(str)
                    mat, profile_names = aggregate_by_cluster(mat, cluster_values)
                else:
                    profile_names = list(adata.obs_names)
                results = singler.annotate_single(
                    test_data=mat,
                    test_features=features,
                    ref_data=ref,
                    ref_labels=label_level,
                    classify_args={'quantile': quantile, 'use_fine_tune': fine_tune},
                    num_threads=int(num_threads),
                )
                elapsed = time.time() - start_time

            profile_labels = list(results.get_column("best"))
            profile_delta = np.asarray(results.get_column("delta"))
            scores_bf = results.get_column("scores")
            scores_df = pd.DataFrame(
                {name: scores_bf.get_column(name) for name in scores_bf.get_column_names()},
                index=profile_names
            )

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
