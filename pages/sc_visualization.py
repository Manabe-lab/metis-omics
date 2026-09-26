"""
scRNA-seq Visualization App
Feature Plot, Violin Plot, Dot Plot, Heatmap for h5ad data
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import issparse
from io import BytesIO
import re
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import load_h5ad_hybrid

st.set_page_config(page_title="scRNA Visualization", page_icon="📊", layout="wide")
st.title("scRNA-seq Visualization")
st.caption("Create Feature Plot, Violin Plot, Dot Plot, and Heatmap.")

# Check streamlit_sortables
try:
    from streamlit_sortables import sort_items
    SORTABLE_AVAILABLE = True
except ImportError:
    SORTABLE_AVAILABLE = False




def resolve_gene_name(query, all_genes, gene_lower_map):
    """Case-insensitive gene name resolution"""
    if query in all_genes:
        return query
    q_lower = query.lower()
    if q_lower in gene_lower_map:
        return gene_lower_map[q_lower]
    return None


def make_adata_with_obs_as_var(adata, gene_list, obs_cols, layer=None,
                               groupby=None):
    """Create temporary adata with obs columns added as pseudo-genes.
    groupby column is preserved; all other obs/var conflicts are renamed."""
    if not obs_cols:
        # Even without obs_cols, need to clean conflicts for gene plotting
        adata_tmp = adata.copy()
        var_set = set(adata_tmp.var_names)
        for col in list(adata_tmp.obs.columns):
            if col in var_set and col != groupby:
                adata_tmp.obs.rename(columns={col: f"__obs_{col}"},
                                    inplace=True)
        return adata_tmp, gene_list

    adata_tmp = adata.copy()
    if layer and layer in adata_tmp.layers:
        src = adata_tmp.layers[layer]
    else:
        src = adata_tmp.X
    X = src.toarray() if issparse(src) else np.array(src)

    obs_values = []
    existing_vars = set(adata_tmp.var_names)
    new_var_names = list(adata_tmp.var_names)
    mapped_names = []
    for col in obs_cols:
        vals = adata_tmp.obs[col].values.astype(float)
        obs_values.append(vals.reshape(-1, 1))
        name = f"{col} (obs)" if col in existing_vars else col
        new_var_names.append(name)
        mapped_names.append(name)

    X_ext = np.column_stack([X] + obs_values)
    adata_tmp = sc.AnnData(
        X=X_ext,
        obs=adata_tmp.obs.copy(),
        var=pd.DataFrame(index=new_var_names),
    )
    for k, v in adata.obsm.items():
        adata_tmp.obsm[k] = v

    # Remove ALL obs columns that conflict with var_names (except groupby)
    var_set = set(adata_tmp.var_names)
    for col in list(adata_tmp.obs.columns):
        if col in var_set and col != groupby:
            adata_tmp.obs.rename(columns={col: f"__obs_{col}"},
                                inplace=True)

    return adata_tmp, gene_list + mapped_names


def hide_gene_obs_conflicts(adata, genes):
    """Temporarily rename obs columns that conflict with selected genes.
    Returns dict of {original_name: backup_name} for restoration."""
    renamed = {}
    var_set = set(adata.var_names)
    for g in genes:
        if g in adata.obs.columns and g in var_set:
            bak = f"__bak_{g}"
            adata.obs.rename(columns={g: bak}, inplace=True)
            renamed[g] = bak
    return renamed


def restore_gene_obs_conflicts(adata, renamed):
    """Restore obs columns renamed by hide_gene_obs_conflicts."""
    for orig, bak in renamed.items():
        if bak in adata.obs.columns:
            adata.obs.rename(columns={bak: orig}, inplace=True)


def plot_download_buttons(fig, prefix, dpi):
    """Add PNG and PDF download buttons for a figure"""
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
        st.download_button(
            "Download PNG", buf.getvalue(),
            f"{prefix}.png", "image/png",
            key=f"dl_png_{prefix}",
        )
    with col_d2:
        buf = BytesIO()
        fig.savefig(buf, format='pdf', bbox_inches='tight')
        st.download_button(
            "Download PDF", buf.getvalue(),
            f"{prefix}.pdf", "application/pdf",
            key=f"dl_pdf_{prefix}",
        )


def get_expression_values(adata, gene, layer=None):
    """Extract expression values for a gene, handling sparse matrices."""
    x = (adata[:, gene].layers[layer]
         if layer and layer in adata.layers
         else adata[:, gene].X)
    return x.toarray().flatten() if issparse(x) else np.array(x).flatten()


def get_cat_palette(adata, col):
    """Get color palette for a categorical obs column."""
    if hasattr(adata.obs[col], 'cat'):
        cats = adata.obs[col].cat.categories.tolist()
    else:
        cats = sorted(adata.obs[col].dropna().unique(), key=str)
    pal_key = f'{col}_colors'
    if pal_key in adata.uns:
        palette = list(adata.uns[pal_key])
    else:
        p = (sc.pl.palettes.default_20 if len(cats) <= 20
             else sc.pl.palettes.default_102)
        palette = list(p[:len(cats)])
    return cats, {cat: palette[i % len(palette)]
                  for i, cat in enumerate(cats)}


# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="scvis")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# Prepare gene lookup (case-insensitive)
all_genes = adata.var_names.tolist()
gene_lower_map = {}
for g in all_genes:
    gl = g.lower()
    if gl not in gene_lower_map:
        gene_lower_map[gl] = g

# Metadata columns
cat_cols = [c for c in adata.obs.columns
            if adata.obs[c].dtype.name == 'category'
            or adata.obs[c].nunique() < 100]
num_cols = [c for c in adata.obs.columns
            if pd.api.types.is_numeric_dtype(adata.obs[c])]

# Embeddings
embedding_keys = [k for k in adata.obsm.keys()
                  if k.startswith('X_') and adata.obsm[k].shape[1] >= 2]

st.divider()

# ========================================
# Data selection (main area)
# ========================================
st.subheader("Select Data to Display")

col_sel1, col_sel2 = st.columns(2)

with col_sel1:
    st.markdown("**Gene Selection**")

    gene_select_mode = st.radio(
        "Gene input method",
        ["Select from list", "Text input", "Both"],
        horizontal=True,
        key='scvis_gene_mode',
    )

    genes_from_select = []
    genes_from_text = []

    if gene_select_mode in ["Select from list", "Both"]:
        genes_from_select = st.multiselect(
            "Select genes",
            all_genes,
            default=[],
            key='scvis_gene_select',
        )

    if gene_select_mode in ["Text input", "Both"]:
        gene_input = st.text_area(
            "Enter gene names (comma/space/tab/newline separated)",
            value="",
            height=80,
            key='scvis_gene_text',
            help="Case-insensitive. Separate with commas, spaces, tabs, or newlines.",
        )
        if gene_input.strip():
            raw = re.split(r'[,\s]+', gene_input.strip())
            not_found = []
            for g in raw:
                g = g.strip()
                if not g:
                    continue
                resolved = resolve_gene_name(g, all_genes, gene_lower_map)
                if resolved:
                    genes_from_text.append(resolved)
                else:
                    not_found.append(g)
            if not_found:
                st.warning(f"Genes not found: {', '.join(not_found)}")

    # Combine and deduplicate
    genes = list(dict.fromkeys(genes_from_select + genes_from_text))

    if genes:
        st.write(f"**Selected genes ({len(genes)}):** {', '.join(genes)}")

with col_sel2:
    st.markdown("**Metadata Columns**")

    meta_cols_selected = st.multiselect(
        "Metadata columns to display",
        cat_cols + [c for c in num_cols if c not in cat_cols],
        default=[],
        key='scvis_meta_select',
    )

    st.markdown("**Grouping**")
    groupby = st.selectbox(
        "Groupby column",
        ["(None)"] + cat_cols,
        key='scvis_groupby',
    )

    st.markdown("**Data Layer**")
    available_layers = ["X (default)"] + list(adata.layers.keys())
    selected_layer = st.selectbox(
        "Layer to use",
        available_layers,
        key='scvis_layer',
        help="Select from adata.X or adata.layers",
    )
    use_layer = None if selected_layer == "X (default)" else selected_layer

    if embedding_keys:
        basis_key = st.selectbox(
            "Embedding (for Feature Plot)",
            embedding_keys,
            index=embedding_keys.index('X_umap') if 'X_umap' in embedding_keys else 0,
            key='scvis_embedding',
        )
    else:
        basis_key = None

# Combined items
all_color_items = genes + meta_cols_selected
meta_numeric = [c for c in meta_cols_selected
                if pd.api.types.is_numeric_dtype(adata.obs[c])]
all_plot_items = genes + meta_numeric

if not all_color_items and not genes:
    st.info("Please select genes or metadata columns.")

# ========================================
# Sidebar: Visualization options
# ========================================
with st.sidebar:
    st.header("Plot Options")

    fig_dpi = st.slider("DPI", 72, 300, 100, key='scvis_dpi')
    point_size = st.slider("Point size (Feature Plot)", 1, 50, 10,
                           key='scvis_ptsize')

    st.divider()
    st.subheader("Figure Size")
    sub_w = st.slider("Subplot width", 2, 12, 5, key='scvis_sub_w')
    sub_h = st.slider("Subplot height", 2, 12, 4, key='scvis_sub_h')

    st.divider()
    st.subheader("Colormap")

    cmap_feature = st.selectbox(
        "Feature Plot (continuous)",
        ["viridis", "plasma", "inferno", "magma",
         "Reds", "Blues", "YlOrRd", "YlGnBu", "RdBu_r", "coolwarm"],
        key='scvis_cmap_feature',
    )

    cmap_dot = st.selectbox(
        "Dot Plot",
        ["viridis", "Reds", "Blues", "YlOrRd", "RdBu_r"],
        key='scvis_cmap_dot',
    )

    cmap_heatmap = st.selectbox(
        "Heatmap",
        ["viridis", "RdBu_r", "YlOrRd", "Blues", "coolwarm"],
        key='scvis_cmap_heatmap',
    )

    palette_violin = st.selectbox(
        "Violin (group colors)",
        ["tab10", "tab20", "Set1", "Set2", "Set3",
         "Paired", "Dark2", "Pastel1", "Pastel2"],
        key='scvis_palette_violin',
    )

    # Category order reordering
    sorted_order = None
    if groupby != "(None)":
        st.divider()
        st.subheader("Category Order")

        if hasattr(adata.obs[groupby], 'cat'):
            default_cats = adata.obs[groupby].cat.categories.tolist()
        else:
            default_cats = sorted(
                adata.obs[groupby].dropna().unique().tolist(), key=str)

        reorder_cats = st.checkbox("Reorder categories", key='scvis_reorder')

        if reorder_cats:
            if SORTABLE_AVAILABLE:
                with st.form("scvis_sort_form"):
                    sorted_order = sort_items(
                        st.session_state.get(
                            'scvis_sorted_order', default_cats).copy()
                    )
                    st.form_submit_button("Confirm")
                st.session_state.scvis_sorted_order = sorted_order
            else:
                st.caption("Categories will be ordered by selection order.")
                sorted_order = st.multiselect(
                    "Specify order",
                    default_cats,
                    default=default_cats,
                    key='scvis_order_select',
                )
                if sorted_order:
                    missing = [c for c in default_cats
                               if c not in sorted_order]
                    sorted_order = sorted_order + missing

# Compute effective category order for plotting
categories_order = None
if sorted_order and groupby != "(None)":
    if hasattr(adata.obs[groupby], 'cat'):
        existing = set(adata.obs[groupby].cat.categories)
    else:
        existing = set(adata.obs[groupby].dropna().unique())
    valid = [c for c in sorted_order if c in existing]
    remaining = [c for c in existing if c not in valid]
    categories_order = valid + remaining

st.divider()

# --- Tabs ---
tab_feature, tab_violin, tab_dot, tab_heatmap = st.tabs([
    "Feature Plot",
    "Violin Plot",
    "Dot Plot",
    "Heatmap",
])

# ============================================================
# Tab 1: Feature Plot
# ============================================================
with tab_feature:
    st.subheader("Feature Plot")
    st.caption("Plot gene expression and metadata on the embedding.")

    if basis_key is None:
        st.error("No embedding found. Please run dimension reduction first.")
    elif not all_color_items:
        st.info("Please select genes or metadata columns.")
    else:
        basis = basis_key.replace('X_', '')

        # Split by group option
        split_by_group = False
        if groupby != "(None)":
            split_by_group = st.checkbox(
                "Split by group", value=False, key='feature_split')

        if not split_by_group:
            ncols = st.slider("Number of columns", 1, 4,
                              min(3, len(all_color_items)),
                              key='feature_ncols')

        if st.button("Draw Feature Plot", type="primary", key="draw_feature"):
            if split_by_group:
                # --- Faceted view: rows=items, cols=groups ---
                groups = (categories_order
                          if categories_order
                          else (adata.obs[groupby].cat.categories.tolist()
                                if hasattr(adata.obs[groupby], 'cat')
                                else sorted(adata.obs[groupby].unique(),
                                            key=str)))
                n_groups = len(groups)
                n_items = len(all_color_items)

                coords = adata.obsm[basis_key]
                x_margin = (coords[:, 0].max() - coords[:, 0].min()) * 0.05
                y_margin = (coords[:, 1].max() - coords[:, 1].min()) * 0.05
                xlim = (coords[:, 0].min() - x_margin,
                        coords[:, 0].max() + x_margin)
                ylim = (coords[:, 1].min() - y_margin,
                        coords[:, 1].max() + y_margin)

                fig, axes = plt.subplots(
                    n_items, n_groups,
                    figsize=(sub_w * n_groups, sub_h * n_items),
                    dpi=fig_dpi, squeeze=False,
                )

                for i, color_key in enumerate(all_color_items):
                    is_gene = color_key in genes
                    in_var = color_key in adata.var_names
                    in_obs = color_key in adata.obs.columns

                    # Determine data type and extract values
                    is_continuous = False
                    vals_all = None
                    cats = None
                    color_dict = None

                    if is_gene or (in_var and not in_obs):
                        vals_all = get_expression_values(
                            adata, color_key, use_layer)
                        is_continuous = True
                    elif in_obs and in_var and not is_gene:
                        # Metadata that conflicts with var - use obs
                        if pd.api.types.is_numeric_dtype(
                                adata.obs[color_key]):
                            vals_all = adata.obs[color_key].values.astype(
                                float)
                            is_continuous = True
                        else:
                            cats, color_dict = get_cat_palette(
                                adata, color_key)
                    elif in_obs:
                        if pd.api.types.is_numeric_dtype(
                                adata.obs[color_key]):
                            vals_all = adata.obs[color_key].values.astype(
                                float)
                            is_continuous = True
                        else:
                            cats, color_dict = get_cat_palette(
                                adata, color_key)

                    if is_continuous and vals_all is not None:
                        vmin = np.nanmin(vals_all)
                        vmax = np.nanmax(vals_all)

                    for j, grp in enumerate(groups):
                        ax = axes[i, j]
                        mask = (adata.obs[groupby] == grp).values

                        # Background: all cells in light gray
                        ax.scatter(
                            coords[:, 0], coords[:, 1],
                            c='#eeeeee', s=max(1, point_size * 0.3),
                            alpha=0.2, rasterized=True)

                        # Foreground: group cells colored
                        if is_continuous and vals_all is not None:
                            sc_plot = ax.scatter(
                                coords[mask, 0], coords[mask, 1],
                                c=vals_all[mask], s=point_size,
                                cmap=cmap_feature, alpha=0.8,
                                vmin=vmin, vmax=vmax, rasterized=True)
                            if j == n_groups - 1:
                                plt.colorbar(sc_plot, ax=ax,
                                             shrink=0.6, pad=0.02)
                        elif color_dict:
                            obs_vals = adata.obs[color_key].values
                            for cat in cats:
                                cat_mask = mask & (obs_vals == cat)
                                if cat_mask.sum() > 0:
                                    ax.scatter(
                                        coords[cat_mask, 0],
                                        coords[cat_mask, 1],
                                        c=[color_dict[cat]], s=point_size,
                                        alpha=0.8, label=cat,
                                        rasterized=True)
                            if j == n_groups - 1 and i == 0:
                                ax.legend(
                                    bbox_to_anchor=(1.05, 1),
                                    loc='upper left', fontsize=6,
                                    markerscale=0.8)

                        ax.set_xlim(xlim)
                        ax.set_ylim(ylim)
                        if i == 0:
                            ax.set_title(str(grp), fontsize=10)
                        if j == 0:
                            ax.set_ylabel(color_key, fontsize=10)
                        ax.set_xticks([])
                        ax.set_yticks([])

                plt.tight_layout()
                st.pyplot(fig)
                plot_download_buttons(fig, "feature_plot", fig_dpi)
                plt.close()

            else:
                # --- Standard (non-split) view ---
                nrows = int(np.ceil(len(all_color_items) / ncols))
                fig, axes = plt.subplots(
                    nrows, ncols,
                    figsize=(sub_w * ncols, sub_h * nrows),
                    dpi=fig_dpi,
                )
                if nrows * ncols == 1:
                    axes = np.array([axes])
                axes = axes.flatten()

                # Hide conflicting obs columns for gene plotting
                renamed = hide_gene_obs_conflicts(adata, genes)
                try:
                    for i, color_key in enumerate(all_color_items):
                        ax = axes[i]
                        try:
                            is_gene = color_key in genes
                            in_obs = color_key in adata.obs.columns
                            in_var = color_key in adata.var_names

                            plot_key = color_key
                            plot_layer = use_layer

                            # Handle metadata that conflicts with var
                            if in_obs and in_var and not is_gene:
                                plot_key = f"_meta_{color_key}"
                                adata.obs[plot_key] = \
                                    adata.obs[color_key].copy()

                            if plot_key in adata.obs.columns:
                                is_cat = (adata.obs[plot_key].dtype.name
                                          == 'category')
                                legend = ('right margin'
                                          if is_cat else 'none')
                            else:
                                legend = 'none'

                            sc.pl.embedding(
                                adata, basis=basis, color=plot_key,
                                ax=ax, show=False, size=point_size,
                                title=color_key, legend_loc=legend,
                                layer=plot_layer, cmap=cmap_feature,
                            )

                            # Cleanup temp meta column
                            if plot_key.startswith('_meta_'):
                                del adata.obs[plot_key]
                        except Exception as e:
                            ax.set_title(f"{color_key}\n(Error: {e})")
                finally:
                    restore_gene_obs_conflicts(adata, renamed)

                for j in range(len(all_color_items), len(axes)):
                    axes[j].set_visible(False)

                plt.tight_layout()
                st.pyplot(fig)
                plot_download_buttons(fig, "feature_plot", fig_dpi)
                plt.close()

# ============================================================
# Tab 2: Violin Plot
# ============================================================
with tab_violin:
    st.subheader("Violin Plot")
    st.caption("Display distribution of gene expression and metadata by group.")

    if not all_plot_items:
        st.info("Please select genes or metadata columns.")
    elif groupby == "(None)":
        st.warning("Please select a groupby column.")
    else:
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            strip_plot = st.checkbox("Stripplot (show individual points)", value=False,
                                     key='vln_strip')
            multi_panel = st.checkbox("Individual panel view", value=True,
                                      key='vln_multi')
        with col_v2:
            log_scale = st.checkbox("Log scale", value=False, key='vln_log')
            rotation = st.slider("X-axis label rotation", 0, 90, 45, key='vln_rot')

        if st.button("Draw Violin Plot", type="primary", key="draw_violin"):
            try:
                # Apply category order (temporarily reorder)
                orig_cats = None
                if categories_order and hasattr(adata.obs[groupby], 'cat'):
                    orig_cats = adata.obs[groupby].cat.categories.tolist()
                    adata.obs[groupby] = \
                        adata.obs[groupby].cat.reorder_categories(
                            categories_order)

                # Hide gene-obs conflicts globally
                renamed = hide_gene_obs_conflicts(adata, genes)
                try:
                    if multi_panel:
                        ncols_vln = min(len(all_plot_items), 4)
                        nrows_vln = int(
                            np.ceil(len(all_plot_items) / ncols_vln))
                        fig, axes = plt.subplots(
                            nrows_vln, ncols_vln,
                            figsize=(sub_w * ncols_vln,
                                     sub_h * nrows_vln),
                            dpi=fig_dpi,
                        )
                        if nrows_vln * ncols_vln == 1:
                            axes = np.array([axes])
                        axes_flat = np.array(axes).flatten()

                        for i, item in enumerate(all_plot_items):
                            plot_item = item
                            temp_key = None
                            vln_layer = use_layer

                            # Handle metadata-var conflict
                            in_obs = item in adata.obs.columns
                            in_var = item in adata.var_names
                            if in_obs and in_var and item not in genes:
                                temp_key = f"_vln_m_{item}"
                                adata.obs[temp_key] = \
                                    adata.obs[item].copy()
                                plot_item = temp_key
                                vln_layer = None

                            sc.pl.violin(
                                adata, keys=plot_item, groupby=groupby,
                                ax=axes_flat[i], show=False,
                                stripplot=strip_plot, log=log_scale,
                                rotation=rotation, layer=vln_layer,
                                palette=palette_violin,
                            )
                            ax_v = axes_flat[i]
                            ax_v.spines['top'].set_visible(False)
                            ax_v.spines['right'].set_visible(False)
                            ax_v.tick_params(axis='y', left=True,
                                            length=4, width=0.8)
                            ax_v.tick_params(axis='x', length=0)
                            if temp_key:
                                ax_v.set_ylabel(item)
                                ax_v.set_title(item)
                                del adata.obs[temp_key]

                        for j in range(len(all_plot_items),
                                       len(axes_flat)):
                            axes_flat[j].set_visible(False)
                        plt.tight_layout()
                    else:
                        # Stacked violin (vertically stacked)
                        sv_items = all_plot_items
                        n_grp = adata.obs[groupby].nunique()
                        sv_w = max(sub_w * 1.5, n_grp * 0.6 + 2)
                        sv_h = max(3, len(sv_items) * 1.2 + 0.5)

                        fig, axes_sv = plt.subplots(
                            len(sv_items), 1,
                            figsize=(sv_w, sv_h),
                            dpi=fig_dpi,
                            sharex=True,
                            gridspec_kw={'hspace': 0.1},
                        )
                        if len(sv_items) == 1:
                            axes_sv = [axes_sv]

                        for i, item in enumerate(sv_items):
                            plot_item = item
                            temp_key = None
                            vln_layer = use_layer

                            # Handle metadata-var conflict
                            in_obs = item in adata.obs.columns
                            in_var = item in adata.var_names
                            if in_obs and in_var and item not in genes:
                                temp_key = f"_sv_m_{item}"
                                adata.obs[temp_key] = \
                                    adata.obs[item].copy()
                                plot_item = temp_key
                                vln_layer = None

                            sc.pl.violin(
                                adata, keys=plot_item,
                                groupby=groupby,
                                ax=axes_sv[i], show=False,
                                stripplot=strip_plot,
                                log=log_scale,
                                rotation=(rotation
                                          if i == len(sv_items) - 1
                                          else 0),
                                layer=vln_layer,
                                palette=palette_violin,
                            )
                            axes_sv[i].set_title('')
                            axes_sv[i].set_ylabel(item, fontsize=9)
                            axes_sv[i].spines['top'].set_visible(False)
                            axes_sv[i].spines['right'].set_visible(False)
                            axes_sv[i].tick_params(axis='y', left=True,
                                                   length=4, width=0.8)
                            axes_sv[i].tick_params(axis='x', length=0)
                            if i < len(sv_items) - 1:
                                axes_sv[i].set_xlabel('')
                                axes_sv[i].tick_params(
                                    axis='x', labelbottom=False)

                            if (temp_key
                                    and temp_key in adata.obs.columns):
                                del adata.obs[temp_key]

                        plt.tight_layout()

                    st.pyplot(fig)
                    plot_download_buttons(fig, "violin_plot", fig_dpi)
                    plt.close()
                finally:
                    restore_gene_obs_conflicts(adata, renamed)
                    if orig_cats:
                        adata.obs[groupby] = \
                            adata.obs[groupby].cat.reorder_categories(
                                orig_cats)
            except Exception as e:
                st.error(f"Error: {e}")

# ============================================================
# Tab 3: Dot Plot
# ============================================================
with tab_dot:
    st.subheader("Dot Plot")
    st.caption("Display fraction of expressing cells and mean expression. Numeric metadata columns can also be shown.")

    if not all_plot_items:
        st.info("Please select genes or metadata columns.")
    elif groupby == "(None)":
        st.warning("Please select a groupby column.")
    else:
        standard_scale = st.selectbox(
            "Scaling",
            ["z-score (per gene, Seurat default)",
             "min-max var (0-1 per gene)",
             "min-max group (0-1 per group)",
             "None"],
            key='dot_scale',
        )

        if st.button("Draw Dot Plot", type="primary", key="draw_dot"):
            try:
                adata_plot, var_names_plot = make_adata_with_obs_as_var(
                    adata, genes, meta_numeric, layer=use_layer,
                    groupby=groupby,
                )
                if standard_scale.startswith("z-score"):
                    sc.pp.scale(adata_plot, max_value=10)
                    adata_plot.raw = None
                    std_scale = None
                elif standard_scale.startswith("min-max var"):
                    std_scale = 'var'
                elif standard_scale.startswith("min-max group"):
                    std_scale = 'group'
                else:
                    std_scale = None

                kwargs = {}
                if categories_order:
                    kwargs['categories_order'] = categories_order

                dp = sc.pl.dotplot(
                    adata_plot, var_names=var_names_plot, groupby=groupby,
                    standard_scale=std_scale, show=False,
                    return_fig=True, cmap=cmap_dot,
                    figsize=(sub_w, sub_h),
                    **kwargs,
                )
                fig = dp.get_axes()['mainplot_ax'].get_figure()
                st.pyplot(fig)
                plot_download_buttons(fig, "dot_plot", fig_dpi)
                plt.close()
            except Exception as e:
                st.error(f"Error: {e}")

# ============================================================
# Tab 4: Heatmap (matrixplot)
# ============================================================
with tab_heatmap:
    st.subheader("Heatmap")
    st.caption("Display gene expression patterns as a heatmap. Numeric metadata columns can also be shown.")

    if not all_plot_items:
        st.info("Please select genes or metadata columns.")
    elif groupby == "(None)":
        st.warning("Please select a groupby column.")
    else:
        heatmap_type = st.selectbox(
            "Heatmap type",
            ["matrixplot (mean)", "heatmap (all cells)"],
            key='hm_type',
        )
        hm_standard_scale = st.selectbox(
            "Scaling",
            ["z-score (per gene, Seurat default)",
             "min-max var (0-1 per gene)",
             "min-max group (0-1 per group)",
             "None"],
            key='hm_scale',
        )
        hm_swap_axes = st.checkbox(
            "Show genes as rows (Seurat style)",
            value=True,
            key='hm_swap',
        )
        hm_dendrogram = st.checkbox(
            "Cluster groups (dendrogram)",
            value=not bool(categories_order),
            key='hm_dendro',
            help="Enable to show dendrogram. Recommended OFF when custom category order is set",
        )

        if st.button("Draw Heatmap", type="primary", key="draw_heatmap"):
            try:
                adata_plot, var_names_plot = make_adata_with_obs_as_var(
                    adata, genes, meta_numeric, layer=use_layer,
                    groupby=groupby,
                )
                if hm_standard_scale.startswith("z-score"):
                    sc.pp.scale(adata_plot, max_value=10)
                    adata_plot.raw = None
                    std_scale = None
                elif hm_standard_scale.startswith("min-max var"):
                    std_scale = 'var'
                elif hm_standard_scale.startswith("min-max group"):
                    std_scale = 'group'
                else:
                    std_scale = None
                kwargs = {}
                if categories_order and not hm_dendrogram:
                    kwargs['categories_order'] = categories_order

                if hm_dendrogram:
                    sc.tl.dendrogram(adata_plot, groupby=groupby)

                if heatmap_type.startswith("matrixplot"):
                    mp = sc.pl.matrixplot(
                        adata_plot, var_names=var_names_plot,
                        groupby=groupby,
                        standard_scale=std_scale, show=False,
                        return_fig=True, cmap=cmap_heatmap,
                        dendrogram=hm_dendrogram,
                        figsize=(sub_w, sub_h),
                        **kwargs,
                    )
                    fig = mp.get_axes()['mainplot_ax'].get_figure()
                else:
                    fig_dict = sc.pl.heatmap(
                        adata_plot, var_names=var_names_plot,
                        groupby=groupby,
                        standard_scale=std_scale, show=False,
                        show_gene_labels=True, cmap=cmap_heatmap,
                        swap_axes=hm_swap_axes,
                        dendrogram=hm_dendrogram,
                        figsize=(sub_w, sub_h),
                        **kwargs,
                    )
                    fig = fig_dict['heatmap_ax'].get_figure()

                st.pyplot(fig)
                plot_download_buttons(fig, "heatmap", fig_dpi)
                plt.close()
            except Exception as e:
                st.error(f"Error: {e}")
