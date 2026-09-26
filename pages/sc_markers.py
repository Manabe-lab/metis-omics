"""
Marker Gene Analysis
scanpy rank_genes_groups for scRNA-seq data (h5ad)
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import load_h5ad_hybrid

st.set_page_config(page_title="Marker Genes", page_icon="🎯", layout="wide")
st.title("Marker Gene Analysis")
st.caption("Detect marker genes between clusters (scanpy rank_genes_groups).")


# --- Session state ---
if 'markers_completed' not in st.session_state:
    st.session_state.markers_completed = False

# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="markers")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

st.divider()

# ========================================
# Parameters
# ========================================
st.subheader("Parameters")

col1, col2 = st.columns(2)

with col1:
    # Groupby
    cat_cols = [c for c in adata.obs.columns
                if adata.obs[c].dtype.name == 'category'
                or adata.obs[c].nunique() < 100]
    if not cat_cols:
        st.error("No categorical columns found. Please run clustering first.")
        st.stop()

    groupby = st.selectbox(
        "Groupby column",
        cat_cols,
        key='markers_groupby',
    )

    n_groups = adata.obs[groupby].nunique()
    st.write(f"Number of groups: {n_groups}")

    # Reference
    groups = adata.obs[groupby].dropna().unique().tolist()
    if hasattr(adata.obs[groupby], 'cat'):
        groups = adata.obs[groupby].cat.categories.tolist()
    reference = st.selectbox(
        "Reference (comparison target)",
        ["rest (all others)"] + groups,
        key='markers_ref',
    )

with col2:
    # Method
    method = st.selectbox(
        "Statistical test",
        ["wilcoxon", "t-test", "t-test_overestim_var", "logreg"],
        help="wilcoxon: non-parametric (recommended), t-test: parametric, "
             "logreg: logistic regression",
    )

    n_genes = st.slider(
        "Number of genes to display (per group)",
        5, 100, 25,
        key='markers_ngenes',
    )

    min_fold_change = st.slider(
        "Minimum log fold change",
        0.0, 3.0, 0.25, step=0.25,
        key='markers_min_fc',
    )

    min_in_group_fraction = st.slider(
        "Minimum expression fraction (within group)",
        0.0, 1.0, 0.1, step=0.05,
        key='markers_min_frac',
    )


# ========================================
# Run analysis
# ========================================
st.divider()

if st.button("Run Marker Gene Analysis", type="primary"):
    adata_result = adata.copy()
    t_start = time.time()

    with st.spinner("Running analysis..."):
        ref = 'rest' if reference.startswith("rest") else reference

        sc.tl.rank_genes_groups(
            adata_result,
            groupby=groupby,
            method=method,
            reference=ref,
            n_genes=n_genes,
            pts=True,
        )

        # Manual filtering (avoids scanpy filter_rank_genes_groups
        # which has pandas/scipy .nonzero() compatibility bug)
        result = adata_result.uns['rank_genes_groups']
        groups_found = result['names'].dtype.names
        filtered = {k: result[k].copy() for k in result if k != 'params'}
        filtered['params'] = result['params']

        for group in groups_found:
            for i in range(len(result['names'][group])):
                name = result['names'][group][i]
                if name is None or (isinstance(name, float)
                                    and np.isnan(name)):
                    continue
                lfc = (abs(float(result['logfoldchanges'][group][i]))
                       if 'logfoldchanges' in result else float('inf'))
                pts_val = (float(result['pts'][group][i])
                           if 'pts' in result else 1.0)
                if lfc < min_fold_change or pts_val < min_in_group_fraction:
                    for k in filtered:
                        if k == 'params':
                            continue
                        obj = filtered[k]
                        if isinstance(obj, pd.DataFrame):
                            obj.iloc[i, obj.columns.get_loc(group)] = np.nan
                        elif hasattr(obj, 'dtype') and obj.dtype.kind in ('U', 'O'):
                            obj[group][i] = None
                        else:
                            obj[group][i] = np.nan

        adata_result.uns['rank_genes_groups_filtered'] = filtered

    elapsed = time.time() - t_start
    st.session_state.markers_adata = adata_result
    st.session_state.markers_completed = True
    st.session_state.markers_groupby_val = groupby
    st.success(f"Marker gene analysis complete ({elapsed:.1f}s)")

# ========================================
# Sidebar: plot options
# ========================================
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis',
         'YlOrRd', 'YlGnBu', 'RdBu_r', 'coolwarm', 'Spectral_r',
         'Blues', 'Reds', 'Greens']

with st.sidebar:
    st.header("Plot Options")
    cmap_dot = st.selectbox("Dot Plot colormap", CMAPS,
                            index=0, key='markers_cmap_dot')
    cmap_heatmap = st.selectbox("Heatmap colormap", CMAPS,
                                index=0, key='markers_cmap_hm')

    # Category order
    st.subheader("Category Order")
    markers_cat_order = None

# ========================================
# Results
# ========================================
if st.session_state.markers_completed and 'markers_adata' in st.session_state:
    adata_result = st.session_state.markers_adata
    groupby_val = st.session_state.get('markers_groupby_val', groupby)

    # Build category order in sidebar
    if hasattr(adata_result.obs[groupby_val], 'cat'):
        default_cats = adata_result.obs[groupby_val].cat.categories.tolist()
    else:
        default_cats = sorted(adata_result.obs[groupby_val].unique().tolist(),
                              key=str)
    with st.sidebar:
        try:
            from streamlit_sortables import sort_items
            sorted_order = sort_items(
                default_cats,
                direction='vertical',
                key='markers_cat_sort',
            )
            if sorted_order and sorted_order != default_cats:
                markers_cat_order = sorted_order
        except ImportError:
            reordered = st.multiselect(
                "Group order (reorder by selection)",
                default_cats,
                default=default_cats,
                key='markers_cat_reorder',
            )
            if reordered and reordered != default_cats:
                remaining = [c for c in default_cats if c not in reordered]
                markers_cat_order = reordered + remaining

    st.divider()
    st.subheader("Results")

    # --- Result tabs ---
    res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs([
        "Gene Table", "Dot Plot", "Heatmap", "Ranking Plot",
    ])

    # Tab 1: Gene table
    with res_tab1:
        st.subheader("Marker Gene Table")

        try:
            result = adata_result.uns['rank_genes_groups']
            groups_found = result['names'].dtype.names

            all_markers = []
            for group in groups_found:
                n_avail = len(result['names'][group])
                for i in range(n_avail):
                    name = result['names'][group][i]
                    if name is None or (isinstance(name, float) and np.isnan(name)):
                        continue
                    row = {
                        'group': group,
                        'gene': name,
                        'score': float(result['scores'][group][i]),
                    }
                    if 'logfoldchanges' in result:
                        row['logfoldchange'] = float(
                            result['logfoldchanges'][group][i])
                    if 'pvals' in result:
                        row['pval'] = float(result['pvals'][group][i])
                    if 'pvals_adj' in result:
                        row['pval_adj'] = float(
                            result['pvals_adj'][group][i])
                    all_markers.append(row)

            markers_df = pd.DataFrame(all_markers)
            if not markers_df.empty:
                # Filter by group
                show_groups = st.multiselect(
                    "Groups to display",
                    groups_found,
                    default=list(groups_found),
                    key='markers_show_groups',
                )
                filtered_df = markers_df[markers_df['group'].isin(show_groups)]
                st.dataframe(filtered_df, use_container_width=True, hide_index=True)

                # Download
                tsv_data = markers_df.to_csv(sep='\t', index=False)
                st.download_button(
                    "Marker gene table (TSV)",
                    tsv_data,
                    "marker_genes.tsv",
                    "text/tab-separated-values",
                )
            else:
                st.warning("No marker genes found.")
        except Exception as e:
            st.error(f"Table generation error: {e}")

    # Tab 2: Dot plot
    with res_tab2:
        st.subheader("Dot Plot")
        n_dot_genes = st.slider("Number of genes (per group)", 3, 20, 5,
                                 key='dot_n_genes')
        dot_standard = st.selectbox(
            "Scaling",
            ["z-score (per gene, Seurat default)",
             "min-max var (0-1 per gene)",
             "min-max group (0-1 per group)",
             "None"],
            key='dot_std_markers')

        if st.button("Draw Dot Plot", type="primary", key="draw_dot_markers"):
            try:
                if dot_standard.startswith("z-score"):
                    adata_scaled = adata_result.copy()
                    sc.pp.scale(adata_scaled, max_value=10)
                    adata_scaled.raw = None
                    std = None
                else:
                    adata_scaled = adata_result
                    if dot_standard.startswith("min-max var"):
                        std = 'var'
                    elif dot_standard.startswith("min-max group"):
                        std = 'group'
                    else:
                        std = None
                dot_kw = {}
                if markers_cat_order and not dot_standard.startswith("z-score"):
                    dot_kw['categories_order'] = markers_cat_order
                dp = sc.pl.rank_genes_groups_dotplot(
                    adata_scaled, n_genes=n_dot_genes,
                    show=False, return_fig=True,
                    standard_scale=std, cmap=cmap_dot,
                    **dot_kw,
                )
                fig = dp.get_axes()['mainplot_ax'].get_figure()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.error(f"Error: {e}")

    # Tab 3: Heatmap
    with res_tab3:
        st.subheader("Heatmap")
        n_hm_genes = st.slider("Number of genes (per group)", 3, 20, 5,
                                key='hm_n_genes')
        hm_standard = st.selectbox(
            "Scaling",
            ["z-score (per gene, Seurat default)",
             "min-max var (0-1 per gene)",
             "min-max group (0-1 per group)",
             "None"],
            key='hm_std_markers')
        hm_dendro = st.checkbox(
            "Cluster groups (dendrogram)",
            value=True,
            key='hm_dendro_markers',
        )

        if st.button("Draw Heatmap", type="primary", key="draw_hm_markers"):
            try:
                if hm_standard.startswith("z-score"):
                    adata_scaled = adata_result.copy()
                    sc.pp.scale(adata_scaled, max_value=10)
                    adata_scaled.raw = None
                    std = None
                else:
                    adata_scaled = adata_result
                    if hm_standard.startswith("min-max var"):
                        std = 'var'
                    elif hm_standard.startswith("min-max group"):
                        std = 'group'
                    else:
                        std = None
                hm_kw = {}
                if markers_cat_order and not hm_dendro:
                    hm_kw['categories_order'] = markers_cat_order
                if hm_dendro:
                    sc.tl.dendrogram(adata_scaled, groupby=groupby_val)
                fig_dict = sc.pl.rank_genes_groups_heatmap(
                    adata_scaled, n_genes=n_hm_genes,
                    show=False, show_gene_labels=True,
                    standard_scale=std, swap_axes=True,
                    cmap=cmap_heatmap, dendrogram=hm_dendro,
                    **hm_kw,
                )
                fig = fig_dict['heatmap_ax'].get_figure()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.error(f"Error: {e}")

    # Tab 4: Ranking plot
    with res_tab4:
        st.subheader("Ranking Plot")
        n_rank_genes = st.slider("Number of genes to display", 5, 30, 10,
                                  key='rank_n_genes')

        if st.button("Draw Ranking Plot", type="primary", key="draw_rank"):
            try:
                fig = sc.pl.rank_genes_groups(
                    adata_result, n_genes=n_rank_genes,
                    show=False,
                )
                st.pyplot(plt.gcf())
                plt.close()
            except Exception as e:
                st.error(f"Error: {e}")
