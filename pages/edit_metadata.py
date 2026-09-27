"""
Edit Metadata (h5ad / TSV / CSV)
Metadata editing: add external data, copy columns, rename categories, combine columns, delete columns
"""

import streamlit as st
import scanpy as sc
import pandas as pd
import numpy as np
import os
import tempfile

from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT, server_save_file

st.set_page_config(page_title="Edit Metadata", page_icon="📝", layout="wide")
st.title("Edit Metadata")

# --- Session state initialization ---
if 'edit_adata' not in st.session_state:
    st.session_state['edit_adata'] = None
if 'edit_meta_df' not in st.session_state:
    st.session_state['edit_meta_df'] = None
if 'edit_filename' not in st.session_state:
    st.session_state['edit_filename'] = None
if 'edit_source_mode' not in st.session_state:
    st.session_state['edit_source_mode'] = None


def get_adata():
    return st.session_state.get('edit_adata')


def set_adata(adata):
    st.session_state['edit_adata'] = adata
    # In h5ad mode, meta_df is a live reference to adata.obs
    if adata is not None:
        st.session_state['edit_meta_df'] = adata.obs


def get_meta_df():
    return st.session_state.get('edit_meta_df')


def set_meta_df(df):
    """For TSV/CSV mode: update meta_df directly"""
    st.session_state['edit_meta_df'] = df


def sync_meta_df():
    """Call after editing. Updates adata.obs in h5ad mode; no-op in TSV/CSV mode (live ref)."""
    adata = get_adata()
    if adata is not None:
        adata.obs = st.session_state['edit_meta_df']
        st.session_state['edit_adata'] = adata


def _load_metadata_table(file_obj):
    """Load a TSV/CSV file into a DataFrame (auto-detect the delimiter)"""
    file_content = file_obj.read().decode('utf-8')
    file_obj.seek(0)
    first_line = file_content.split('\n')[0]
    sep = '\t' if '\t' in first_line else ','
    return pd.read_csv(file_obj, sep=sep, index_col=0)


# --- Data source mode selector ---
data_source_mode = st.radio(
    "Data source",
    ["h5ad file", "TSV/CSV file (metadata only)"],
    horizontal=True,
    key='data_source_mode_radio',
    help="h5ad: edit the full AnnData object. TSV/CSV: edit only the metadata table (no genes/expression).",
)

# Clear state when the mode changes
if st.session_state['edit_source_mode'] != data_source_mode:
    st.session_state['edit_adata'] = None
    st.session_state['edit_meta_df'] = None
    st.session_state['edit_filename'] = None
    st.session_state['edit_source_mode'] = data_source_mode
    if 'h5ad_download_data' in st.session_state:
        del st.session_state['h5ad_download_data']

# --- File upload ---
if data_source_mode == "h5ad file":
    uploaded_file = st.file_uploader(
        "Upload h5ad file", type=['h5ad'], key='edit_meta_upload')

    if uploaded_file is None:
        _server_h5ad = server_file_tree_browser(
            label="Or select an h5ad from the server (SCALA Personal Folders)",
            root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
            key_prefix="em_h5ad", multiple=False)
        if _server_h5ad:
            uploaded_file = ServerUploadedFile(_server_h5ad)

    if uploaded_file is not None:
        if (st.session_state['edit_filename'] != uploaded_file.name
                or get_adata() is None):
            with st.spinner("Loading h5ad file..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                try:
                    adata = sc.read_h5ad(tmp_path)
                finally:
                    os.unlink(tmp_path)
                set_adata(adata)
                st.session_state['edit_filename'] = uploaded_file.name
else:
    uploaded_file = st.file_uploader(
        "Upload TSV/CSV file (1st column is the cell barcode/index)",
        type=['tsv', 'csv', 'txt'],
        key='edit_meta_table_upload',
    )

    if uploaded_file is not None:
        if (st.session_state['edit_filename'] != uploaded_file.name
                or get_meta_df() is None):
            with st.spinner("Loading metadata table..."):
                try:
                    df = _load_metadata_table(uploaded_file)
                    set_meta_df(df)
                    st.session_state['edit_filename'] = uploaded_file.name
                except Exception as e:
                    st.error(f"Error loading file: {e}")

adata = get_adata()
meta_df = get_meta_df()

if meta_df is None:
    if data_source_mode == "h5ad file":
        st.info("Please upload an h5ad file.")
    else:
        st.info("Please upload a TSV/CSV file.")
    st.stop()

n_cells = len(meta_df)
n_cols = len(meta_df.columns)
if adata is not None:
    st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes, "
               f"{n_cols} metadata columns")
else:
    st.success(f"Loaded: {n_cells} cells, {n_cols} metadata columns "
               f"(TSV/CSV mode — genes/expression not included)")

# --- Current metadata overview ---
with st.expander("Current metadata", expanded=True):
    st.dataframe(meta_df.head(20), use_container_width=True)
    st.caption(f"Showing: first 20 rows / total {n_cells} cells, {n_cols} columns")

st.divider()

# --- Operation tabs ---
tab_add, tab_copy, tab_rename, tab_combine, tab_delete = st.tabs([
    "Add External Data",
    "Copy Column",
    "Rename Categories",
    "Combine Columns",
    "Delete Columns",
])

# ============================================================
# Tab 1: Add external metadata
# ============================================================
with tab_add:
    st.subheader("Add External Data")
    st.caption("Add metadata from another h5ad file or TSV file. "
               "Columns are added by matching cell barcodes.")

    # Metadata source upload
    metadata_source_type = st.radio(
        "Metadata source type",
        ["h5ad file", "TSV file"],
        key='add_meta_source_type',
        horizontal=True,
    )

    metadata_df = None

    if metadata_source_type == "h5ad file":
        meta_file = st.file_uploader(
            "Metadata source (h5ad)",
            type=['h5ad'],
            key='add_meta_h5ad',
        )
        if meta_file is None:
            _server_meta_h5ad = server_file_tree_browser(
                label="Or select an h5ad from the server (SCALA Personal Folders)",
                root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                key_prefix="em_meta", multiple=False)
            if _server_meta_h5ad:
                meta_file = ServerUploadedFile(_server_meta_h5ad)
        if meta_file is not None:
            with st.spinner("Loading metadata h5ad..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    tmp.write(meta_file.getvalue())
                    tmp_path = tmp.name
                try:
                    adata_meta = sc.read_h5ad(tmp_path)
                finally:
                    os.unlink(tmp_path)
                metadata_df = adata_meta.obs.copy()
                st.success(f"Loaded: {len(metadata_df)} cells, "
                           f"{len(metadata_df.columns)} columns")
    else:
        meta_file = st.file_uploader(
            "Metadata source (TSV/CSV)",
            type=['tsv', 'txt', 'csv'],
            key='add_meta_tsv',
        )
        if meta_file is not None:
            with st.spinner("Loading TSV file..."):
                file_content = meta_file.read().decode('utf-8')
                meta_file.seek(0)
                first_line = file_content.split('\n')[0]
                sep = '\t' if '\t' in first_line else ','
                metadata_df = pd.read_csv(meta_file, sep=sep, index_col=0)
                st.success(f"Loaded: {len(metadata_df)} cells, "
                           f"{len(metadata_df.columns)} columns")

    if metadata_df is not None:
        with st.expander("Source metadata (first 5 rows)", expanded=False):
            st.dataframe(metadata_df.head(), use_container_width=True)

        # --- Barcode preprocessing ---
        st.markdown("#### Cell Barcode Preprocessing")
        col_main, col_meta = st.columns(2)

        with col_main:
            st.write("**Main h5ad**")
            remove_main_prefix = st.checkbox(
                "Remove prefix (main)",
                value=False,
                key='add_rm_main_prefix',
            )
            main_prefix_delimiter = "_"
            main_remove_parts = 1
            if remove_main_prefix:
                main_prefix_delimiter = st.text_input(
                    "Delimiter (prefix, main)", value="_", key='add_main_pre_delim')
                main_remove_parts = st.number_input(
                    "Number of parts to remove (main)", min_value=1, max_value=5,
                    value=1, key='add_main_pre_parts')

            remove_main_suffix = st.checkbox(
                "Remove suffix (main)",
                value=False,
                key='add_rm_main_suffix',
            )
            main_suffix_delimiter = "-"
            if remove_main_suffix:
                main_suffix_delimiter = st.text_input(
                    "Delimiter (suffix, main)", value="-", key='add_main_suf_delim')

        with col_meta:
            st.write("**Metadata source**")
            remove_meta_prefix = st.checkbox(
                "Remove prefix (source)",
                value=False,
                key='add_rm_meta_prefix',
            )
            meta_prefix_delimiter = "_"
            meta_remove_parts = 1
            if remove_meta_prefix:
                meta_prefix_delimiter = st.text_input(
                    "Delimiter (prefix, source)", value="_", key='add_meta_pre_delim')
                meta_remove_parts = st.number_input(
                    "Number of parts to remove (source)", min_value=1, max_value=5,
                    value=3, key='add_meta_pre_parts')

            remove_meta_suffix = st.checkbox(
                "Remove suffix (source)",
                value=False,
                key='add_rm_meta_suffix',
            )
            meta_suffix_delimiter = "-"
            if remove_meta_suffix:
                meta_suffix_delimiter = st.text_input(
                    "Delimiter (suffix, source)", value="-", key='add_meta_suf_delim')

        # Apply preprocessing
        main_index_processed = meta_df.index.copy()
        meta_index_processed = metadata_df.index.copy()

        if remove_main_prefix:
            main_index_processed = pd.Index([
                main_prefix_delimiter.join(
                    cell.split(main_prefix_delimiter)[main_remove_parts:])
                for cell in main_index_processed
            ])
        if remove_main_suffix:
            main_index_processed = pd.Index([
                cell.split(main_suffix_delimiter)[0]
                if main_suffix_delimiter in cell else cell
                for cell in main_index_processed
            ])
        if remove_meta_prefix:
            meta_index_processed = pd.Index([
                meta_prefix_delimiter.join(
                    cell.split(meta_prefix_delimiter)[meta_remove_parts:])
                for cell in meta_index_processed
            ])
        if remove_meta_suffix:
            meta_index_processed = pd.Index([
                cell.split(meta_suffix_delimiter)[0]
                if meta_suffix_delimiter in cell else cell
                for cell in meta_index_processed
            ])

        # Preview processed barcodes
        with st.expander("Preprocessed barcodes (first 5)", expanded=False):
            pc1, pc2 = st.columns(2)
            with pc1:
                st.write("**Main**")
                st.write("Original:", meta_df.index[:5].tolist())
                if remove_main_prefix or remove_main_suffix:
                    st.write("Processed:", main_index_processed[:5].tolist())
            with pc2:
                st.write("**Source**")
                st.write("Original:", metadata_df.index[:5].tolist())
                if remove_meta_prefix or remove_meta_suffix:
                    st.write("Processed:", meta_index_processed[:5].tolist())

        # --- Column selection and merge ---
        common_cells = list(set(main_index_processed) & set(meta_index_processed))
        st.info(f"Matching cells: {len(common_cells)} / {n_cells}")

        if len(common_cells) == 0:
            st.error("No matching cell barcodes. Please check the preprocessing options.")
        else:
            available_columns = metadata_df.columns.tolist()
            selected_columns = st.multiselect(
                "Select columns to add",
                available_columns,
                default=available_columns,
                key='add_meta_cols',
            )

            if selected_columns:
                # Check conflicts
                existing_columns = meta_df.columns.tolist()
                conflicts = [c for c in selected_columns if c in existing_columns]

                overwrite_mode = None
                if conflicts:
                    st.warning(f"Overlaps with existing columns: {conflicts}")
                    overwrite_mode = st.radio(
                        "How to handle conflicting columns",
                        ["Overwrite", "Skip", "Append suffix _new"],
                        key='add_meta_conflict',
                    )

                with st.form("add_metadata_form"):
                    st.caption(f"Selected columns: {len(selected_columns)}")
                    merge_btn = st.form_submit_button("Add Metadata", type="primary")

                if merge_btn:
                    # Create mapping
                    metadata_df_proc = metadata_df.copy()
                    metadata_df_proc.index = meta_index_processed

                    temp_main = pd.DataFrame(index=main_index_processed)
                    temp_main['_original_index'] = meta_df.index

                    n_added = 0
                    for col in selected_columns:
                        if overwrite_mode == "Skip" and col in conflicts:
                            continue
                        elif overwrite_mode == "Append suffix _new" and col in conflicts:
                            new_col = f"{col}_new"
                            temp_main[new_col] = metadata_df_proc[col]
                            reindexed = temp_main.set_index('_original_index')
                            meta_df[new_col] = reindexed[new_col]
                            n_added += 1
                        else:
                            temp_main[col] = metadata_df_proc[col]
                            reindexed = temp_main.set_index('_original_index')
                            meta_df[col] = reindexed[col]
                            n_added += 1

                    sync_meta_df()
                    st.success(f"Added {n_added} column(s).")
                    st.rerun()

# ============================================================
# Tab 2: Copy column
# ============================================================
with tab_copy:
    st.subheader("Copy Column")
    st.caption("Copy an existing metadata column under a new name.")

    with st.form("copy_column_form"):
        source_col = st.selectbox(
            "Source column",
            options=meta_df.columns.tolist(),
            key='copy_source',
        )
        new_col_name = st.text_input(
            "New column name",
            value="",
            key='copy_new_name',
        )
        submitted = st.form_submit_button("Copy", type="primary")

    if submitted:
        if not new_col_name:
            st.error("Please enter a new column name.")
        elif new_col_name in meta_df.columns:
            st.error(f"Column '{new_col_name}' already exists. Please choose a different name.")
        else:
            meta_df[new_col_name] = meta_df[source_col].copy()
            sync_meta_df()
            st.success(f"Copied '{source_col}' → '{new_col_name}'.")
            st.rerun()

# ============================================================
# Tab 3: Rename categories (table-based editing)
# ============================================================
with tab_rename:
    st.subheader("Rename Categories")
    st.caption("Bulk-edit category names within a column using a table. Supports SCALA's Rename feature.")

    target_col = st.selectbox(
        "Select column to edit",
        options=meta_df.columns.tolist(),
        key='rename_target',
    )

    if target_col:
        col_data = meta_df[target_col]

        # Get unique values
        if hasattr(col_data, 'cat') and col_data.cat.categories is not None:
            unique_vals = col_data.cat.categories.tolist()
        else:
            unique_vals = sorted(col_data.dropna().unique().tolist(), key=str)

        n_unique = len(unique_vals)
        st.info(f"Unique values: {n_unique}")

        if n_unique > 500:
            st.warning("More than 500 unique values. This may be a numeric column.")
        else:
            # Create rename table
            rename_df = pd.DataFrame({
                'original': unique_vals,
                'new_name': unique_vals,
                'count': [int((col_data == v).sum()) for v in unique_vals],
            })

            # Check for NaN
            n_nan = int(col_data.isna().sum())
            if n_nan > 0:
                nan_row = pd.DataFrame({
                    'original': ['<NaN>'],
                    'new_name': ['<NaN>'],
                    'count': [n_nan],
                })
                rename_df = pd.concat([rename_df, nan_row], ignore_index=True)

            with st.form("rename_form"):
                st.caption("Edit the 'new_name' column, then click Commit.")
                edited_df = st.data_editor(
                    rename_df,
                    disabled=['original', 'count'],
                    use_container_width=True,
                    num_rows='fixed',
                    key='rename_editor',
                )
                commit_rename = st.form_submit_button("Commit rename", type="primary")

            if commit_rename:
                # Build rename mapping
                changed = 0
                rename_map = {}
                nan_new_name = None

                for _, row in edited_df.iterrows():
                    orig = row['original']
                    new = row['new_name']
                    if orig == '<NaN>':
                        if new != '<NaN>':
                            nan_new_name = new
                            changed += 1
                    elif str(orig) != str(new):
                        rename_map[orig] = new
                        changed += 1

                if changed == 0:
                    st.info("No changes.")
                else:
                    # Apply rename
                    if hasattr(col_data, 'cat'):
                        # Categorical column
                        new_categories = [rename_map.get(c, c) for c in col_data.cat.categories]
                        # Check for duplicates after rename
                        if len(set(new_categories)) != len(new_categories):
                            st.error("Renaming would create duplicate category names. Please use different names.")
                        else:
                            meta_df[target_col] = col_data.cat.rename_categories(
                                rename_map
                            )
                            if nan_new_name is not None:
                                meta_df[target_col] = meta_df[target_col].fillna(nan_new_name)
                                # Add new category if needed
                                if nan_new_name not in meta_df[target_col].cat.categories:
                                    meta_df[target_col] = meta_df[target_col].cat.add_categories(nan_new_name)
                                meta_df[target_col] = meta_df[target_col].fillna(nan_new_name)
                            sync_meta_df()
                            st.success(f"Renamed {changed} category value(s).")
                            st.rerun()
                    else:
                        # Non-categorical column
                        meta_df[target_col] = col_data.replace(rename_map)
                        if nan_new_name is not None:
                            meta_df[target_col] = meta_df[target_col].fillna(nan_new_name)
                        sync_meta_df()
                        st.success(f"Changed {changed} value(s).")
                        st.rerun()

# ============================================================
# Tab 4: Combine columns
# ============================================================
with tab_combine:
    st.subheader("Combine Columns")
    st.caption("Combine the values of two columns into a new column.")

    with st.form("combine_columns_form"):
        col_options = meta_df.columns.tolist()

        col1_combine = st.selectbox(
            "Column 1",
            options=col_options,
            key='combine_col1',
        )
        col2_combine = st.selectbox(
            "Column 2",
            options=col_options,
            index=min(1, len(col_options) - 1),
            key='combine_col2',
        )
        separator = st.text_input(
            "Separator",
            value="_",
            key='combine_sep',
        )
        combined_name = st.text_input(
            "New column name",
            value="",
            key='combine_name',
        )
        submitted_combine = st.form_submit_button("Combine", type="primary")

    if submitted_combine:
        if not combined_name:
            st.error("Please enter a new column name.")
        elif combined_name in meta_df.columns:
            st.error(f"Column '{combined_name}' already exists.")
        elif col1_combine == col2_combine:
            st.error("Please select two different columns.")
        else:
            meta_df[combined_name] = (
                meta_df[col1_combine].astype(str)
                + separator
                + meta_df[col2_combine].astype(str)
            )
            sync_meta_df()
            st.success(f"Created '{col1_combine}' + '{col2_combine}' → '{combined_name}'.")

            # Show preview
            preview_cols = [col1_combine, col2_combine, combined_name]
            st.dataframe(meta_df[preview_cols].head(10), use_container_width=True)
            st.rerun()

# ============================================================
# Tab 5: Delete columns
# ============================================================
with tab_delete:
    st.subheader("Delete Columns")
    st.caption("Delete metadata columns that are no longer needed.")

    with st.form("delete_columns_form"):
        cols_to_delete = st.multiselect(
            "Select columns to delete",
            options=meta_df.columns.tolist(),
            key='delete_cols',
        )
        submitted_delete = st.form_submit_button("Delete", type="primary")

    if submitted_delete:
        if not cols_to_delete:
            st.warning("Please select columns to delete.")
        else:
            meta_df.drop(columns=cols_to_delete, inplace=True)
            sync_meta_df()
            st.success(f"Deleted {len(cols_to_delete)} column(s): {cols_to_delete}")
            st.rerun()

# ============================================================
# Download section
# ============================================================
st.divider()
st.subheader("Download")

col_dl1, col_dl2, col_dl3 = st.columns(3)

with col_dl1:
    # h5ad download (h5ad mode only)
    if adata is not None:
        if st.button("Prepare h5ad file", type="primary"):
            with st.spinner("Saving h5ad..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    adata.write_h5ad(tmp.name)
                    tmp_path = tmp.name
                with open(tmp_path, 'rb') as f:
                    h5ad_bytes = f.read()
                os.unlink(tmp_path)
                st.session_state['h5ad_download_data'] = h5ad_bytes

        if 'h5ad_download_data' in st.session_state:
            orig_name = st.session_state.get('edit_filename', 'output.h5ad')
            out_name = orig_name.replace('.h5ad', '.edited.h5ad') if orig_name.endswith('.h5ad') else f"{orig_name}.edited.h5ad"
            st.download_button(
                label="Download h5ad",
                data=st.session_state['h5ad_download_data'],
                file_name=out_name,
                mime="application/octet-stream",
            )
            server_save_file(
                default_name=out_name,
                key_prefix="em_save",
                write_fn=lambda p: open(p, "wb").write(
                    st.session_state['h5ad_download_data']),
                last_dir_key="last_scrna_save",
            )
    else:
        st.caption("h5ad output is only available in h5ad mode")

with col_dl2:
    orig_name = st.session_state.get('edit_filename', 'metadata')
    base_name = os.path.splitext(orig_name)[0]
    tsv_data = meta_df.to_csv(sep='\t')
    st.download_button(
        label="Download metadata (TSV)",
        data=tsv_data,
        file_name=f"{base_name}.edited.tsv",
        mime="text/tab-separated-values",
    )

with col_dl3:
    csv_data = meta_df.to_csv(sep=',')
    st.download_button(
        label="Download metadata (CSV)",
        data=csv_data,
        file_name=f"{base_name}.edited.csv",
        mime="text/csv",
    )
