"""
Peak file filter — Filter BED, MACS, and Homer peak files
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import zipfile
import re
import sys
import os
import subprocess
import tempfile
import matplotlib.pyplot as plt
from helper_func import server_file_browser


def determine_file_type(filename):
    if filename.endswith('.bed'):
        return 'bed'
    elif 'narrowPeak' in filename:
        return 'narrowPeak'
    elif 'broadPeak' in filename:
        return 'broadPeak'
    elif filename.endswith('.txt'):
        return 'homer'
    return 'unknown'


def get_column_names(file_type):
    if file_type == 'bed':
        return ['chrom', 'start', 'end', 'name', 'score', 'strand']
    elif file_type == 'narrowPeak':
        return ['chrom', 'start', 'end', 'name', 'score', 'strand',
                'FC', '-log10p', '-log10q', 'summit_pos']
    elif file_type == 'broadPeak':
        return ['chrom', 'start', 'end', 'name', 'score', 'strand',
                'FC', '-log10p', '-log10q']
    return None


def has_header(first_line, file_type):
    """Determine if the first line is a header. If column 2 (start) is not an integer, it is a header."""
    if file_type == 'homer':
        return True
    fields = first_line.split('\t')
    if len(fields) >= 2:
        try:
            int(fields[1])
            return False  # Integer -> data row -> no header
        except ValueError:
            return True   # Non-integer -> header row
    return False


def identify_columns(df):
    numeric_columns = df.select_dtypes(include=[int, float]).columns
    if len(numeric_columns) >= 2:
        return numeric_columns[0], numeric_columns[1]
    raise ValueError("Unable to identify numeric columns")


def calculate_fragment_length(row, start_col, end_col):
    return int(row[end_col]) - int(row[start_col])


def process_file(file_path, file_name, file_type,
                 use_fragment_filter, fragment_min, fragment_max,
                 use_value_filter, value_column, value_min, value_max,
                 use_top_n=False, top_n_column=None, top_n=None):
    """Process a file from its path"""
    file_type = determine_file_type(file_name)

    # Homer pos -> BED conversion
    if file_type == 'homer':
        bed_path = file_path + '.bed'
        subprocess.run(f"pos2bed.pl {file_path} > {bed_path}",
                       shell=True, check=True)
        file_path = bed_path
        file_type = 'bed'

    # Separate and preserve comment lines (#)
    comment_lines = []
    first_data_line = ''
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                comment_lines.append(line)
            else:
                first_data_line = line.strip()
                break

    columns = get_column_names(file_type)
    skip_header = has_header(first_data_line, file_type)
    n_skip = len(comment_lines) + (1 if skip_header else 0)
    # Detect actual column count and adjust names/usecols
    actual_ncols = len(first_data_line.split('\t')) if first_data_line else None
    if columns and actual_ncols:
        n_cols = min(len(columns), actual_ncols)
        columns = columns[:n_cols]
    else:
        n_cols = None
    df = pd.read_csv(file_path, sep='\t', comment='#',
                     header=None, skiprows=n_skip,
                     usecols=range(n_cols) if n_cols else None,
                     names=columns)
    st.write(df.head(3))

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='ignore')

    start_col, end_col = 'start', 'end'
    df['fragment_length'] = df.apply(
        lambda row: calculate_fragment_length(row, start_col, end_col), axis=1)

    if use_fragment_filter:
        initial_rows = len(df)
        df = df[(df['fragment_length'] >= fragment_min) &
                (df['fragment_length'] <= fragment_max)]
        st.write(f"Rows after fragment filter: {len(df)} "
                 f"(removed {initial_rows - len(df)} rows)")

    if use_value_filter and value_column in df.columns:
        initial_rows = len(df)
        df[value_column] = pd.to_numeric(df[value_column], errors='coerce')
        if value_min is not None:
            df = df[df[value_column] >= value_min]
        if value_max is not None:
            df = df[df[value_column] <= value_max]
        st.write(f"Rows after value filter: {len(df)} "
                 f"(removed {initial_rows - len(df)} rows)")
    elif use_value_filter:
        st.write(f"Column '{value_column}' not found.")

    if use_top_n and top_n_column and top_n and top_n_column in df.columns:
        initial_rows = len(df)
        df[top_n_column] = pd.to_numeric(df[top_n_column], errors='coerce')
        df = df.nlargest(min(top_n, len(df)), top_n_column)
        st.write(f"Top {top_n} by {top_n_column}: {len(df)} rows "
                 f"(removed {initial_rows - len(df)} rows)")

    return df, file_type, comment_lines


def get_common_columns(dataframes):
    if not dataframes:
        return []
    common = set(dataframes[0].columns)
    for df in dataframes[1:]:
        common = common.intersection(set(df.columns))
    return list(common)


def get_filterable_columns(dataframes):
    common = get_common_columns(dataframes)
    numeric = [c for c in common
               if all(pd.api.types.is_numeric_dtype(df[c]) for df in dataframes)]
    return [c for c in numeric
            if c.lower() not in ['chrom', 'start', 'end', 'strand']]


def calculate_initial_values(dataframes, column):
    all_values = pd.concat([df[column] for df in dataframes])
    q1 = all_values.quantile(0.25)
    q3 = all_values.quantile(0.75)
    iqr = q3 - q1
    return max(all_values.min(), q1 - 1.5 * iqr), min(all_values.max(), q3 + 1.5 * iqr)


def plot_histogram_multiple(dataframes, column, title, file_names):
    fig, ax = plt.subplots(figsize=(10, 6))
    # Collect non-empty data
    data = [df[column].dropna().values for df in dataframes]
    labels = [name for name, d in zip(file_names, data) if len(d) > 0]
    data = [d for d in data if len(d) > 0]
    if data:
        ax.hist(data, bins=50, alpha=0.7, label=labels)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel('Frequency')
    ax.legend()
    return fig


st.title('Bed, macs and Homer peak file filter')

# --- Input ---
uploaded_files = st.file_uploader(
    "Upload your files", accept_multiple_files=True,
    type=['bed', 'txt', 'narrowPeak', 'broadPeak'],
    key="pf_upload")

if uploaded_files:
    input_mode = "upload"
    file_names = [f.name for f in uploaded_files]
else:
    st.markdown("---")
    selected_files = server_file_browser(
        label="Or select from server",
        file_extensions=('.bed', '.txt', '.narrowPeak', '.broadPeak'),
        key_prefix="peak_filter",
        multiple=True,
    )
    input_mode = "server" if selected_files else None
    if selected_files:
        file_names = [os.path.basename(f) for f in selected_files]

if input_mode:
    st.header("Filtering Options")

    # Prepare file paths
    if input_mode == "upload":
        tmp_dir_obj = tempfile.TemporaryDirectory()
        tmp_dir = tmp_dir_obj.name
        file_paths = []
        for uf in uploaded_files:
            p = os.path.join(tmp_dir, uf.name)
            with open(p, 'wb') as f:
                f.write(uf.getvalue())
            file_paths.append(p)
    else:
        tmp_dir_obj = None
        file_paths = selected_files

    # Process without filters first
    processed_dfs = []
    file_types = []
    all_comment_lines = []
    for fp, fn in zip(file_paths, file_names):
        df, ft, comments = process_file(fp, fn, None, False, 0, sys.maxsize,
                                        False, None, None, None)
        processed_dfs.append(df)
        file_types.append(ft)
        all_comment_lines.append(comments)

    filterable_columns = get_filterable_columns(processed_dfs)

    use_fragment_filter = st.checkbox('Apply peak length filter')
    if use_fragment_filter:
        fmin, fmax = calculate_initial_values(processed_dfs, 'fragment_length')
        col1, col2 = st.columns(2)
        with col1:
            fragment_min = st.number_input('Min fragment length (bp)',
                                           value=int(fmin), step=1)
        with col2:
            fragment_max = st.number_input('Max fragment length (bp)',
                                           value=int(fmax), step=1)
    else:
        fragment_min, fragment_max = 0, sys.maxsize

    use_value_filter = st.checkbox('Apply additional filter')
    if use_value_filter and filterable_columns:
        value_column = st.selectbox('Value column', filterable_columns)
        vmin, vmax = calculate_initial_values(processed_dfs, value_column)
        col1, col2 = st.columns(2)
        with col1:
            value_min = st.number_input('Min value', value=float(vmin),
                                        format="%.2f")
        with col2:
            value_max = st.number_input('Max value', value=float(vmax),
                                        format="%.2f")
    else:
        value_column, value_min, value_max = None, None, None

    use_top_n = st.checkbox('Select Top N peaks')
    if use_top_n and filterable_columns:
        # Default to qValue (for broadPeak/narrowPeak)
        default_col = 'qValue' if 'qValue' in filterable_columns else filterable_columns[0]
        default_idx = filterable_columns.index(default_col) if default_col in filterable_columns else 0
        top_n_column = st.selectbox('Sort by (descending)', filterable_columns,
                                    index=default_idx, key="top_n_col")
        total_rows = sum(len(df) for df in processed_dfs)
        top_n = st.number_input('Number of top peaks per file', value=min(5000, total_rows),
                                min_value=1, step=100, key="top_n_val")
    else:
        top_n_column, top_n = None, None

    # Re-process with filters
    filtered_dfs = []
    filtered_comments = []
    for fp, fn, ft in zip(file_paths, file_names, file_types):
        df, _, comments = process_file(fp, fn, ft,
                                       use_fragment_filter, fragment_min,
                                       fragment_max,
                                       use_value_filter, value_column,
                                       value_min, value_max,
                                       use_top_n, top_n_column, top_n)
        filtered_dfs.append(df)
        filtered_comments.append(comments)

    # Summary
    st.header("Summary")
    summary_data = []
    for fn, df in zip(file_names, filtered_dfs):
        summary_data.append({
            "File Name": fn,
            "File Type": determine_file_type(fn),
            "Rows": len(df),
            "Columns": len(df.columns)
        })
    st.table(pd.DataFrame(summary_data))

    # Histograms
    if use_fragment_filter:
        st.subheader("Fragment Length Distribution")
        fig = plot_histogram_multiple(filtered_dfs, 'fragment_length',
                                      'Fragment Length Distribution', file_names)
        st.pyplot(fig)

    if use_value_filter and value_column:
        st.subheader(f"{value_column} Distribution")
        fig = plot_histogram_multiple(filtered_dfs, value_column,
                                      f'{value_column} Distribution', file_names)
        st.pyplot(fig)

    # Download
    st.markdown("---")
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as zf:
        for fn, df, comments in zip(file_names, filtered_dfs,
                                    filtered_comments):
            base, ext = os.path.splitext(fn)
            out_name = f"{base}_filtered{ext}"
            csv_buf = io.StringIO()
            # Restore comment lines at the top
            for cl in comments:
                csv_buf.write(cl)
            df.to_csv(csv_buf, sep='\t', index=False, header=True)
            zf.writestr(out_name, csv_buf.getvalue())
    output.seek(0)

    base_zip = os.path.splitext(file_names[0])[0] if file_names else "peaks"
    st.download_button(
        label="Download filtered results",
        data=output,
        file_name=f"{base_zip}_filtered.zip",
        mime="application/zip",
        type="primary",
    )

    # Cleanup
    if tmp_dir_obj:
        tmp_dir_obj.cleanup()

else:
    st.write("Please upload or select files to begin.")
