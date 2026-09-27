"""
Blacklist Filter App — Remove blacklist regions from BED/peak files
"""

import streamlit as st
import pandas as pd
import os
import subprocess
import tempfile
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from helper_func import server_file_tree_browser


def sort_bed(input_file, output_file):
    command = f'sort -k1,1 -k2,2n {input_file} > {output_file}'
    subprocess.run(command, shell=True, check=True)


def remove_blacklist(input_file, blacklist_file, output_file):
    command = f'bedtools intersect -v -a {input_file} -b {blacklist_file} > {output_file}'
    subprocess.run(command, shell=True, check=True)


def process_file_from_path(file_path, genome, blacklist_type):
    """Process a file directly from its path"""
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            fname = os.path.basename(file_path)
            root, ext = os.path.splitext(fname)
            bed_filename = f"{root}.filtered.bed"
            peak_filename = f"{root}.filtered.txt"

            if ext == '.txt':
                df = pd.read_csv(file_path, sep='\t', comment='#', header=None)
                if len(df.columns) >= 7:
                    bed_df = pd.DataFrame({
                        'chr': df[1], 'start': df[2].astype(int) - 1,
                        'end': df[3], 'name': df[0], 'score': df[7],
                        'strand': df[4], 'tag_count': df[5]
                    })
                else:
                    bed_df = pd.DataFrame({
                        'chr': df[1], 'start': df[2].astype(int) - 1,
                        'end': df[3], 'name': df[0], 'score': df[5],
                        'strand': df[4]
                    })
                bed_path = os.path.join(tmpdir, f"{root}.bed")
                bed_df.to_csv(bed_path, sep='\t', header=False, index=False)
            else:
                bed_path = file_path

            sorted_bed_path = os.path.join(tmpdir, f"{root}.sorted.bed")
            sort_bed(bed_path, sorted_bed_path)

            bl_file = _resolve_blacklist(genome, blacklist_type)
            bl_path = f"./db/blacklist/{bl_file}"
            filtered_bed_path = os.path.join(tmpdir, bed_filename)
            remove_blacklist(sorted_bed_path, bl_path, filtered_bed_path)

            if ext == '.txt':
                filtered_df = pd.read_csv(filtered_bed_path, sep='\t', header=None)
                peak_df = pd.DataFrame({
                    'PeakID': filtered_df[3], 'chr': filtered_df[0],
                    'start': filtered_df[1].astype(int) + 1,
                    'end': filtered_df[2], 'strand': filtered_df[5],
                    'findPeaks Score': filtered_df[4]
                })
                if len(filtered_df.columns) > 6:
                    peak_df['Normalized Tag Count'] = filtered_df[6]
                output_path = os.path.join(tmpdir, peak_filename)
                peak_df.to_csv(output_path, sep='\t', index=False)
            else:
                output_path = filtered_bed_path

            # Read result into memory
            with open(output_path, 'rb') as f:
                content = f.read()
            out_name = os.path.basename(output_path)
            return out_name, content
        except Exception as e:
            st.error(f"Error processing {os.path.basename(file_path)}: {e}")
            return None, None


def _resolve_blacklist(genome, blacklist_type):
    if blacklist_type == 'ATAC':
        return f"{genome}_peaks.narrowPeak"
    elif blacklist_type == 'CUT&RUN':
        return f"{genome}_CUTnRUN_blacklist.v1.bed"
    elif blacklist_type == 'ENCODEv1':
        return f"{genome}-blacklist.v1.bed"
    elif blacklist_type == 'ENCODEv2':
        return f"{genome}-blacklist.v2.bed"
    elif blacklist_type == 'Kundaje Unified (hg38)':
        return f"{genome}-Kundaje-Unified.bed"
    elif blacklist_type == 'ATAC+ENCODEv2':
        return f"{genome}.ENCODE.ATAC.bed"
    return f"{genome}-blacklist.v2.bed"


st.title('Blacklist Filter App')
st.write("ChIP-seq: ENCODE")
st.write("ATAC: https://github.com/buenrostrolab/mitoblacklist/tree/master/peaks")
st.write('CUT&RUN: CUT&RUN blacklist (Nordin et al. Bioinformatics 2023;39:bbad538)')
st.write('Kundaje Unified (hg38 only): manually curated ENCFF356LFX. '
         'Designed to avoid overlap with genes and cancer drivers; '
         'recommended when using a fixed list '
         '(Wall et al. Bioinformatics 2026;42:btag110)')

genome = st.radio('Select genome', ['hg38', 'mm10', 'mm39'], index=1)
blacklist_type = st.radio('Select blacklist',
                          ['CUT&RUN', 'ENCODEv1', 'ENCODEv2',
                           'Kundaje Unified (hg38)', 'ATAC', 'ATAC+ENCODEv2'],
                          index=0)
if blacklist_type == 'Kundaje Unified (hg38)' and genome != 'hg38':
    st.warning('Kundaje Unified is hg38-only (no mouse version exists). '
               'Please select hg38 as the genome.')

# --- Input ---
uploaded_files = st.file_uploader("Upload peak/bed files",
                                  accept_multiple_files=True,
                                  type=['txt', 'bed', 'narrowPeak', 'broadPeak'],
                                  key="bl_upload")

if uploaded_files:
    input_mode = "upload"
    st.info(f"{len(uploaded_files)} files uploaded")
    selected_files = None
else:
    st.markdown("---")
    selected_files = server_file_tree_browser(
        label="Or select from server",
        file_extensions=('.txt', '.bed', '.narrowPeak', '.broadPeak'),
        key_prefix="bl_filter",
    )
    input_mode = "server" if selected_files else None

if input_mode:
    st.markdown("---")
    if input_mode == "server":
        default_parent = os.path.dirname(selected_files[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "blacklist_filtered"),
            key="bl_save_dir")
    else:
        output_method = st.radio("Output method",
                                 ["Download ZIP", "Save to folder"],
                                 key="bl_output", horizontal=True)
        if output_method == "Save to folder":
            upload_save_dir = st.text_input(
                "Save to", value="",
                key="bl_upload_save_dir")

    if st.button('Process Files', type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        results = []  # list of (filename, content_bytes)

        if input_mode == "server":
            for i, fp in enumerate(selected_files):
                status_text.text(f'Processing {i+1}/{len(selected_files)}')
                fname, content = process_file_from_path(fp, genome, blacklist_type)
                if fname:
                    results.append((fname, content))
                progress_bar.progress((i + 1) / len(selected_files))
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                for i, uf in enumerate(uploaded_files):
                    status_text.text(f'Processing {i+1}/{len(uploaded_files)}')
                    tmp_path = os.path.join(tmpdir, uf.name)
                    with open(tmp_path, 'wb') as f:
                        f.write(uf.getvalue())
                    fname, content = process_file_from_path(
                        tmp_path, genome, blacklist_type)
                    if fname:
                        results.append((fname, content))
                    progress_bar.progress((i + 1) / len(uploaded_files))

        status_text.text('Complete.')

        if results:
            if input_mode == "server":
                os.makedirs(save_dir, exist_ok=True)
                for fname, content in results:
                    with open(os.path.join(save_dir, fname), 'wb') as f:
                        f.write(content)
                st.success(f"Saved {len(results)} files to `{save_dir}`")
            elif output_method == "Download ZIP":
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for fname, content in results:
                        zf.writestr(fname, content)
                st.download_button(
                    label="Download processed files (ZIP)",
                    data=zip_buffer.getvalue(),
                    file_name="filtered_files.zip",
                    mime="application/zip",
                )
            else:
                os.makedirs(upload_save_dir, exist_ok=True)
                for fname, content in results:
                    with open(os.path.join(upload_save_dir, fname), 'wb') as f:
                        f.write(content)
                st.success(f"Saved {len(results)} files to `{upload_save_dir}`")
        else:
            st.error("No files were successfully processed.")
