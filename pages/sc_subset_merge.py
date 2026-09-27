"""
Subset and Merge h5ad Files
Extract specific clusters/conditions and merge multiple h5ad files
"""

import streamlit as st
import scanpy as sc
import anndata
import numpy as np
import pandas as pd
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import (load_h5ad_hybrid, share_adata, server_h5ad_saver,
                         server_file_tree_browser, ServerUploadedFile,
                         SCALA_PF_ROOT)

st.set_page_config(page_title="Subset / Merge h5ad", page_icon="✂", layout="wide")
st.title("Subset / Merge h5ad")
st.caption("Subset cells from h5ad files and merge multiple h5ad files.")


def load_h5ad_nocache(file_obj):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5ad") as tmp:
        tmp.write(file_obj.getvalue())
        tmp_path = tmp.name
    try:
        adata = sc.read_h5ad(tmp_path)
    finally:
        os.unlink(tmp_path)
    return adata


# --- Tabs ---
tab_subset, tab_merge = st.tabs(["Subset", "Merge"])

# ============================================================
# Tab 1: Subset
# ============================================================
with tab_subset:
    st.subheader("Subset (Extract Cells)")
    st.caption("Extract cells based on metadata conditions. Gene filtering is also available.")

    adata, subset_source_name = load_h5ad_hybrid(prefix="subset")

    if adata is None:
        st.info("Please select an h5ad file.")
    else:
        st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

        # Show metadata
        with st.expander("Metadata (first 10 rows)", expanded=False):
            st.dataframe(adata.obs.head(10), use_container_width=True)

        st.markdown("#### Cell Filter")

        # Filter by obs column
        filter_col = st.selectbox(
            "Filter column",
            adata.obs.columns.tolist(),
            key='subset_filter_col',
        )

        col_data = adata.obs[filter_col]

        if col_data.dtype.name == 'category' or col_data.nunique() < 100:
            # Categorical filter
            unique_vals = col_data.dropna().unique().tolist()
            if hasattr(col_data, 'cat'):
                unique_vals = col_data.cat.categories.tolist()

            selected_vals = st.multiselect(
                "Select categories to keep",
                unique_vals,
                default=unique_vals,
                key='subset_vals',
            )
            cell_mask = col_data.isin(selected_vals)
        else:
            # Numeric filter
            min_val = float(col_data.min())
            max_val = float(col_data.max())
            range_val = st.slider(
                f"Range of {filter_col}",
                min_val, max_val, (min_val, max_val),
                key='subset_range',
            )
            cell_mask = (col_data >= range_val[0]) & (col_data <= range_val[1])

        n_selected = int(cell_mask.sum())
        st.write(f"Selected cells: **{n_selected}** / {adata.n_obs}")

        # Gene filter (optional)
        st.markdown("#### Gene Filter (Optional)")
        gene_filter_mode = st.radio(
            "Gene filter method",
            ["Keep all", "Specify gene list", "Expressed genes only"],
            key='subset_gene_mode',
            horizontal=True,
        )

        gene_mask = np.ones(adata.n_vars, dtype=bool)

        if gene_filter_mode == "Specify gene list":
            gene_input = st.text_area(
                "Gene list (one gene per line)",
                height=100,
                key='subset_gene_list',
            )
            if gene_input.strip():
                gene_list = [g.strip() for g in gene_input.strip().split('\n') if g.strip()]
                gene_mask = adata.var_names.isin(gene_list)
                st.write(f"Specified genes: {len(gene_list)}, Matched: {int(gene_mask.sum())}")

        elif gene_filter_mode == "Expressed genes only":
            min_cells = st.number_input(
                "Minimum number of expressing cells",
                min_value=1, max_value=adata.n_obs, value=3,
                key='subset_min_cells',
            )
            # Will be applied after cell subsetting

        # Execute subset
        if st.button("Run Subset", type="primary", key="run_subset"):
            adata_sub = adata[cell_mask].copy()

            if gene_filter_mode == "Specify gene list":
                adata_sub = adata_sub[:, gene_mask].copy()
            elif gene_filter_mode == "Expressed genes only":
                sc.pp.filter_genes(adata_sub, min_cells=min_cells)

            st.session_state['subset_result'] = adata_sub
            share_adata(adata_sub, subset_source_name, "Subset")
            st.success(f"Subset complete: {adata_sub.n_obs} cells, {adata_sub.n_vars} genes")

        # Download / Save
        if 'subset_result' in st.session_state:
            adata_sub = st.session_state['subset_result']
            st.write(f"**Result:** {adata_sub.n_obs} cells, {adata_sub.n_vars} genes")
            st.info("This result can be used in other apps via 'Use result from previous app'.")

            dl_s1, dl_s2 = st.tabs(["Download to browser", "Save to server"])

            with dl_s1:
                if st.button("Prepare h5ad file", type="primary", key="subset_prep"):
                    with st.spinner("Saving..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                            adata_sub.write_h5ad(tmp.name)
                            tmp_path = tmp.name
                        with open(tmp_path, 'rb') as f:
                            st.session_state['subset_h5ad_bytes'] = f.read()
                        os.unlink(tmp_path)

                if 'subset_h5ad_bytes' in st.session_state:
                    base = subset_source_name.replace('.h5ad', '') if subset_source_name else 'adata'
                    st.download_button(
                        label="Download h5ad",
                        data=st.session_state['subset_h5ad_bytes'],
                        file_name=f"{base}.subset.h5ad",
                        mime="application/octet-stream",
                    )

            with dl_s2:
                base = subset_source_name.replace('.h5ad', '') if subset_source_name else 'adata'
                server_h5ad_saver(adata_sub, f"{base}.subset.h5ad",
                                  prefix="subset")

# ============================================================
# Tab 2: Merge
# ============================================================
with tab_merge:
    st.subheader("Merge (Combine Multiple h5ad Files)")
    st.caption("Merge multiple h5ad files using anndata.concat. "
               "A batch key will be added automatically.")

    uploaded_merge = st.file_uploader(
        "Upload h5ad files (multiple selection)",
        type=['h5ad'],
        key="merge_upload",
        accept_multiple_files=True,
    )

    if not uploaded_merge:
        _server_h5ads = server_file_tree_browser(
            label="Or select h5ad files from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix="ssm_merge", multiple=True)
        if _server_h5ads:
            uploaded_merge = [ServerUploadedFile(p) for p in _server_h5ads]

    if not uploaded_merge:
        st.info("Please upload h5ad files to merge (select multiple).")
    elif len(uploaded_merge) < 2:
        st.warning("Please upload 2 or more files.")
    else:
        st.write(f"**Uploaded files:** {len(uploaded_merge)}")

        # Load all files
        adatas = {}
        for f in uploaded_merge:
            with st.spinner(f"Loading {f.name}..."):
                adata_i = load_h5ad_nocache(f)
                label = f.name.replace('.h5ad', '')
                adatas[label] = adata_i
                st.write(f"  {f.name}: {adata_i.n_obs} cells, {adata_i.n_vars} genes")

        # Auto-derive the "main part" of each filename by stripping the
        # longest common prefix and suffix shared by all uploaded names.
        # E.g., ['Seurat-all-for-CellChat.WT', 'Seurat-all-for-CellChat.KO']
        #   → common prefix 'Seurat-all-for-CellChat.', main parts ['WT', 'KO'].
        # If the prefix/suffix strip leaves an empty string, fall back to
        # the original label.
        from os.path import commonprefix
        labels_list = list(adatas.keys())
        common_pre = commonprefix(labels_list)
        common_suf = commonprefix([s[::-1] for s in labels_list])[::-1]

        def main_part(lbl: str) -> str:
            stripped = lbl
            if common_pre and stripped.startswith(common_pre):
                stripped = stripped[len(common_pre):]
            if common_suf and stripped.endswith(common_suf) and len(common_suf) < len(stripped):
                stripped = stripped[:-len(common_suf)]
            stripped = stripped.strip('._- ')
            return stripped if stripped else lbl

        suggested_labels = {lbl: main_part(lbl) for lbl in labels_list}

        # Options
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            batch_col_name = st.text_input(
                "Batch column name",
                value="batch",
                key='merge_batch_col',
            )
        with col_m2:
            join_mode = st.selectbox(
                "Gene join method",
                ["inner (common genes only)", "outer (all genes)"],
                key='merge_join',
            )

        # Sample-name form — full width, immediately above "Run Merge"
        st.write("**Sample names (auto-extracted from filenames, editable):**")
        if common_pre or common_suf:
            st.caption(
                f"Common prefix: `{common_pre or '(none)'}` / "
                f"Common suffix: `{common_suf or '(none)'}`"
            )
        with st.form(key='merge_sample_names_form'):
            batch_labels = {}
            for orig_label in labels_list:
                new_label = st.text_input(
                    f"{orig_label}.h5ad",
                    value=suggested_labels[orig_label],
                    key=f'merge_label_{orig_label}',
                    help=f"Batch label for this sample (default: filename difference `{suggested_labels[orig_label]}`)",
                )
                batch_labels[orig_label] = new_label
            names_committed = st.form_submit_button("Confirm sample names", type="secondary")
        if names_committed:
            st.success(f"Confirmed {len(batch_labels)} sample names")

        # Execute merge
        if st.button("Run Merge", type="primary", key="run_merge"):
            with st.spinner("Merging..."):
                adata_list = []
                keys = []
                # Track original file name → batch label mapping so users can
                # always trace each cell back to its source file even if they
                # edited the batch label.
                source_file_map = {}
                for orig_label, adata_i in adatas.items():
                    new_label = batch_labels[orig_label]
                    # Original filename (with .h5ad) preserved separately
                    source_filename = f"{orig_label}.h5ad"
                    adata_i.obs['source_file'] = source_filename
                    adata_i.obs['source_label'] = orig_label  # filename without .h5ad
                    adata_i.obs[batch_col_name] = new_label    # user-editable batch label
                    adata_list.append(adata_i)
                    keys.append(new_label)
                    source_file_map[new_label] = source_filename

                join = "inner" if join_mode.startswith("inner") else "outer"
                adata_merged = anndata.concat(
                    adata_list,
                    join=join,
                    label=batch_col_name,
                    keys=keys,
                    index_unique='-',
                )
                # Make all source/batch columns categorical for efficient storage
                for col in (batch_col_name, 'source_file', 'source_label'):
                    if col in adata_merged.obs.columns:
                        adata_merged.obs[col] = pd.Categorical(adata_merged.obs[col])

            st.session_state['merge_result'] = adata_merged
            share_adata(adata_merged, "merged", "Merge")
            st.success(f"Merge complete: {adata_merged.n_obs} cells, {adata_merged.n_vars} genes")

            # Show stats with both source filename and editable batch label
            merge_stats = adata_merged.obs[batch_col_name].value_counts()
            stats_df = pd.DataFrame({
                'Batch': merge_stats.index,
                'Cells': merge_stats.values,
                'Source file': [source_file_map.get(b, '?') for b in merge_stats.index],
            })
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

        # Download / Save
        if 'merge_result' in st.session_state:
            adata_merged = st.session_state['merge_result']
            st.info("This result can be used in other apps via 'Use result from previous app'.")

            dl_m1, dl_m2 = st.tabs(["Download to browser", "Save to server"])

            with dl_m1:
                if st.button("Prepare h5ad file", type="primary", key="merge_prep"):
                    with st.spinner("Saving..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                            adata_merged.write_h5ad(tmp.name)
                            tmp_path = tmp.name
                        with open(tmp_path, 'rb') as f:
                            st.session_state['merge_h5ad_bytes'] = f.read()
                        os.unlink(tmp_path)

                if 'merge_h5ad_bytes' in st.session_state:
                    st.download_button(
                        label="Download h5ad",
                        data=st.session_state['merge_h5ad_bytes'],
                        file_name="merged.h5ad",
                        mime="application/octet-stream",
                    )

            with dl_m2:
                server_h5ad_saver(adata_merged, "merged.h5ad",
                                  prefix="merge")
