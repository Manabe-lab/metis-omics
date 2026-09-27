"""
BED to FASTA Converter — convert BED files to FASTA
"""

import streamlit as st
import pandas as pd
import os
from pybedtools import BedTool
import tempfile
import shutil
import io
from zipfile import ZipFile
from helper_func import server_file_tree_browser, NGS_ROOT_DIR


@st.cache_data
def detect_bed_format(file_path):
    with open(file_path, 'r') as f:
        line = f.readline()
        while line.startswith('#') or is_header_line(line):
            line = f.readline()
        fields = line.strip().split('\t')
        if len(fields) >= 4:
            try:
                if (fields[0].startswith('chr') and fields[1].isdigit()
                        and fields[2].isdigit()):
                    return 'standard'
                elif (fields[1].startswith('chr') and fields[2].isdigit()
                      and fields[3].isdigit()):
                    return 'macs'
            except Exception:
                pass
    return 'unknown'


@st.cache_data
def convert_to_standard_bed(input_path, output_path, format_type):
    if format_type == 'macs':
        with open(input_path, 'r') as fin, open(output_path, 'w') as fout:
            for line in fin:
                if line.startswith('#') or is_header_line(line):
                    continue
                fields = line.strip().split('\t')
                if len(fields) >= 4:
                    fout.write(f"{fields[1]}\t{fields[2]}\t{fields[3]}\n")
        return True
    elif format_type == 'standard':
        shutil.copy(input_path, output_path)
        return True
    return False


@st.cache_data
def is_header_line(line):
    fields = line.strip().split('\t')
    if len(fields) >= 3:
        common = ['chr', 'chrom', 'chromosome', 'start', 'end',
                  'begin', 'stop', 'name', 'peak']
        first_lower = [f.lower() for f in fields[:3]]
        return any(h in first_lower for h in common)
    return False


@st.cache_data
def convert_bed_to_fasta(bed_file, genome, output_file):
    bed = BedTool(bed_file)
    bed.sequence(fi=f'db/genome/{genome}.fa', fo=output_file)


def main():
    st.title('BED to FASTA Converter')

    genome = st.selectbox('Genome:', ('mm10', 'mm39', 'hg38'))

    # --- Input ---
    uploaded_files = st.file_uploader(
        "Upload bed files", type=['bed', 'broadPeak', 'narrowPeak'],
        accept_multiple_files=True, key="bed2fa_upload")
    st.write("can handle MACS outputs")

    if uploaded_files:
        input_mode = "upload"
        st.info(f"{len(uploaded_files)} files uploaded")
        selected_files = None
    else:
        st.markdown("---")
        selected_files = server_file_tree_browser(
            label="Or select from server",
            file_extensions=('.bed', '.broadPeak', '.narrowPeak'),
            key_prefix="bed2fa",
        )
        input_mode = "server" if selected_files else None

    if not input_mode:
        return

    st.markdown("---")
    if input_mode == "server":
        default_parent = os.path.dirname(selected_files[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "fasta"),
            key="bed2fa_save_dir")
    else:
        output_method = st.radio("Output method",
                                 ["Download ZIP", "Save to folder"],
                                 key="bed2fa_output", horizontal=True)
        if output_method == "Save to folder":
            upload_save_dir = st.text_input(
                "Save to", value=NGS_ROOT_DIR,
                key="bed2fa_upload_save_dir")

    if st.button("Convert to FASTA", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        results = []  # (filename, content_bytes)

        with tempfile.TemporaryDirectory() as temp_dir:
            if input_mode == "upload":
                file_list = []
                for uf in uploaded_files:
                    p = os.path.join(temp_dir, uf.name)
                    with open(p, 'wb') as f:
                        f.write(uf.getbuffer())
                    file_list.append((uf.name, p))
            else:
                file_list = [(os.path.basename(fp), fp) for fp in selected_files]

            for i, (fname, input_path) in enumerate(file_list):
                status_text.text(f'Processing: {fname}')
                progress_bar.progress((i + 1) / len(file_list))

                try:
                    format_type = detect_bed_format(input_path)
                    st.info(f"Format: {fname} → {format_type}")

                    standard_bed = os.path.join(temp_dir, f"std_{fname}")
                    if not convert_to_standard_bed(input_path, standard_bed,
                                                   format_type):
                        st.error(f"{fname}: unsupported format")
                        continue

                    out_name = os.path.splitext(fname)[0] + '.fa'
                    out_path = os.path.join(temp_dir, out_name)
                    convert_bed_to_fasta(standard_bed, genome, out_path)

                    with open(out_path, 'rb') as f:
                        results.append((out_name, f.read()))
                except Exception as e:
                    st.error(f"Error: {fname}: {e}")

        status_text.text('Done!')

        if results:
            if input_mode == "server":
                os.makedirs(save_dir, exist_ok=True)
                for fname, content in results:
                    with open(os.path.join(save_dir, fname), 'wb') as f:
                        f.write(content)
                st.success(f"Saved {len(results)} files to `{save_dir}`")
            elif output_method == "Download ZIP":
                zip_buffer = io.BytesIO()
                with ZipFile(zip_buffer, 'w') as zf:
                    for fname, content in results:
                        zf.writestr(fname, content)
                zip_buffer.seek(0)
                st.download_button(
                    label="Download FASTA files (ZIP)",
                    data=zip_buffer,
                    file_name="converted_fasta_files.zip",
                    mime="application/zip",
                )
            else:
                os.makedirs(upload_save_dir, exist_ok=True)
                for fname, content in results:
                    with open(os.path.join(upload_save_dir, fname), 'wb') as f:
                        f.write(content)
                st.success(f"Saved {len(results)} files to `{upload_save_dir}`")

            st.write("### Results")
            for fname, _ in results:
                st.write(f"- {fname}")


if __name__ == '__main__':
    main()
