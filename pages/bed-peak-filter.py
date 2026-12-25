"""
Bed/Peak file annotator and filter —
Tab 1: Annotation (background job)
Tab 2: Job Monitor
Tab 3: Filtering (blacklist + annotation-based)
"""

import streamlit as st
import pandas as pd
import subprocess
from metis_detach import detached_prefix
import os
import zipfile
import io
import json
import csv
import shutil
import time
from typing import List
from pathlib import Path
from helper_func import server_file_tree_browser

_HOME = str(Path.home())
_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXTRA_PATHS = [
    os.path.join(_HOME, "Programs", "homer", "bin"),
    os.path.join(_HOME, "Programs", "NGStools"),
    os.path.join(_HOME, "Programs", "scripts"),
    os.path.join(_HOME, "bin"),
]
_ENV = os.environ.copy()
_ENV["PATH"] = os.pathsep.join(_EXTRA_PATHS) + os.pathsep + _ENV.get("PATH", "")

# /dev/shm temp directory
shm_dir = '/dev/shm'
streamlit_temp_dir = os.path.join(shm_dir, 'streamlit_temp')
if not os.path.exists(streamlit_temp_dir):
    try:
        os.makedirs(streamlit_temp_dir)
    except OSError:
        pass
TMPFS_MOUNT = streamlit_temp_dir

# Job infrastructure
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bed_peak_filter_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "bed_peak_filter_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

BLACKLIST_FILES = {
    'mm10': {
        'ChIP-seq': 'db/blacklist/mm10-blacklist.v2.bed',
        'CUT&RUN-seq': 'db/blacklist/mm10_CUTnRUN_blacklist.v1.bed',
        'ATAC-seq': 'db/blacklist/mm10_peaks.narrowPeak'
    },
    'mm39': {
        'ChIP-seq': 'db/blacklist/mm39-blacklist.v2.bed',
        'CUT&RUN-seq': 'db/blacklist/mm39_CUTnRUN_blacklist.v1.bed',
        'ATAC-seq': 'db/blacklist/mm39_peaks.narrowPeak'
    },
    'hg38': {
        'ChIP-seq': 'db/blacklist/hg38-blacklist.v2.bed',
        'CUT&RUN-seq': 'db/blacklist/hg38_CUTnRUN_blacklist.v1.bed',
        'ATAC-seq': 'db/blacklist/hg38_peaks.narrowPeak'
    }
}

_GTF_DIR = os.path.expanduser('~/Programs/indexes/gtf')
GENCODE_GTF = {
    'mm10': os.path.join(_GTF_DIR, 'gencode.vM25.annotation.gtf'),
    'mm39': os.path.join(_GTF_DIR, 'gencode.vM35.annotation.gtf'),
    'hg38': os.path.join(_GTF_DIR, 'gencode.v47.annotation.gtf'),
}

_BED_PEAK_EXTS = ('.bed', '.txt', '.narrowPeak', '.broadPeak')


# =============================================================================
#  Job management (following bam-merge.py pattern)
# =============================================================================

def load_job_status(job_dir):
    status_path = os.path.join(job_dir, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as f:
            return json.load(f)
    return {"status": "unknown", "step": "", "progress_pct": 0}


def load_job_config(job_dir):
    config_path = os.path.join(job_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {}


def get_all_jobs():
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        job_dir = os.path.join(JOBS_DIR, name)
        if os.path.isdir(job_dir):
            status = load_job_status(job_dir)
            config = load_job_config(job_dir)
            jobs.append({"name": name, "dir": job_dir,
                         "status": status, "config": config})
    jobs.sort(key=lambda x: x["name"], reverse=True)
    return jobs


def get_completed_jobs():
    return [j for j in get_all_jobs()
            if j["status"].get("status") == "done"]


def submit_annotation_job(config):
    from datetime import datetime
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    output_dir = os.path.join(job_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    config["job_id"] = job_id
    config["output_dir"] = output_dir
    config["created_at"] = datetime.now().isoformat(timespec='seconds')
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({
            "status": "queued", "step": "Waiting to start",
            "progress_pct": 0, "started_at": None,
            "finished_at": None, "error": None,
        }, f, indent=2)

    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    env["PATH"] = (os.pathsep.join(_EXTRA_PATHS) + os.pathsep
                   + env.get("PATH", ""))
    subprocess.Popen(
        detached_prefix("bed-peak-filter") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Filter utilities (synchronous — used in Tab 3)
# =============================================================================

def run_command(command: str) -> None:
    st.text(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=True,
                                capture_output=True, text=True, env=_ENV)
        if result.stderr:
            st.warning(f"stderr: {result.stderr[:4000]}")
    except subprocess.CalledProcessError as e:
        st.error(f"Command failed: {e.stderr[:1000]}")
        raise


def filter_blacklist(file_path: str, genome: str, seq_type: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    output_file = os.path.join(TMPFS_MOUNT,
                               os.path.basename(file_path).replace(
                                   '.bed', '.blacklist-filtered.bed'))
    sorted_bed = os.path.join(TMPFS_MOUNT,
                              f"sorted_{os.path.basename(file_path)}")
    run_command(f"sort -k1,1 -k2,2n {file_path} > {sorted_bed}")

    blacklist_file = BLACKLIST_FILES[genome][seq_type]
    if not os.path.exists(blacklist_file):
        raise FileNotFoundError(f"Blacklist not found: {blacklist_file}")

    run_command(f"bedtools intersect -v -a {sorted_bed} "
                f"-b {blacklist_file} > {output_file}")

    with open(output_file, 'r') as f:
        content = f.read()
    if not content:
        st.warning("Filtered file empty. Using original.")
        shutil.copy(file_path, output_file)
    else:
        st.success(f"Blacklist filtered: {os.path.basename(output_file)}")

    return output_file


def filter_annotate_file(file_path: str, search_column: str,
                         search_words: List[str]) -> str:
    output_file = os.path.join(
        TMPFS_MOUNT,
        os.path.basename(file_path).replace('.annotated.bed',
                                            '.filtered.annotated.bed'))
    try:
        with open(file_path, 'r') as infile, open(output_file, 'w') as outfile:
            reader = csv.reader(infile, delimiter='\t')
            writer = csv.writer(outfile, delimiter='\t',
                                quoting=csv.QUOTE_NONE)
            header = next(reader)
            writer.writerow(header)
            if search_column not in header:
                st.error(f"Column '{search_column}' not found.")
                return file_path
            lookup_index = header.index(search_column)
            for row in reader:
                if len(row) > lookup_index:
                    annotation = str(row[lookup_index])
                    if not any(w.lower() in annotation.lower()
                               for w in search_words):
                        writer.writerow(row)
    except Exception as e:
        st.error(f"Error filtering {file_path}: {e}")
        return file_path
    return output_file


def bed_to_pos(bed_file: str) -> str:
    pos_file = bed_file.replace('.bed', '.txt')
    run_command(f"bed2pos.pl {bed_file} > {pos_file}")
    return pos_file


@st.cache_data
def get_column_names(file_path: str) -> List[str]:
    """Return column names from an annotated BED file."""
    df = pd.read_csv(file_path, sep='\t', nrows=0)
    return list(df.columns)


def _is_annotation_column(column: str) -> bool:
    """Check whether a column is a Homer annotatePeaks.pl annotation column."""
    lc = column.lower()
    return lc.startswith("annotation") or lc.startswith("detailed annotation")


def _clean_annotation_value(ann: str) -> str:
    """Extract the category from a Homer annotation value (strip gene names etc.).

    Examples:
      'LINE|L1|L1Md_T'             → 'L1'        (repeat family)
      'exon (NM_001234, exon 3/10)' → 'exon'
      'Intergenic (gene1, gene2)'   → 'Intergenic'
      'CpG-Island'                  → 'CpG'
    """
    if '|' in ann:
        parts = ann.split('|')
        if len(parts) >= 3:
            return parts[1]
    elif '(' in ann:
        return ann.split(' (')[0]
    elif ann.startswith('CpG-'):
        return 'CpG'
    return ann


@st.cache_data
def get_unique_values(file_path: str, column: str) -> List[str]:
    """Return sorted unique values for *column* in an annotated BED file.

    For annotation columns (Annotation, Detailed Annotation, and their
    (RefSeq) variants) the raw values are cleaned to collapse
    sub-categories (e.g. repeat family only, gene names removed).
    For other columns the raw unique values are returned.
    """
    df = pd.read_csv(file_path, sep='\t', usecols=[column])
    raw = df[column].dropna().astype(str).unique().tolist()

    if _is_annotation_column(column):
        return sorted({_clean_annotation_value(v) for v in raw})

    return sorted(set(raw))


def is_index_row(row: List[str]) -> bool:
    if len(row) < 4:
        return False
    return row[0].startswith('PeakID')


def remove_index_from_bed(file_path: str) -> str:
    output_file = os.path.join(TMPFS_MOUNT,
                               f"no_header.{os.path.basename(file_path)}")
    with open(file_path, 'r') as infile, open(output_file, 'w') as outfile:
        reader = csv.reader(infile, delimiter='\t')
        writer = csv.writer(outfile, delimiter='\t',
                            quoting=csv.QUOTE_MINIMAL)
        first_row = next(reader, None)
        if first_row and not is_index_row(first_row):
            writer.writerow(first_row)
        for row in reader:
            if not is_index_row(row):
                writer.writerow(row)
    return output_file


def create_zip(files: List[str],
               include_no_header: bool = False) -> io.BytesIO:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zf:
        for f in files:
            if not os.path.isfile(f):
                continue
            zf.write(f, os.path.basename(f))
            if include_no_header and f.endswith('.bed'):
                no_idx = remove_index_from_bed(f)
                zf.write(no_idx, os.path.basename(no_idx))
                os.remove(no_idx)
    return zip_buffer


# =============================================================================
#  Streamlit UI
# =============================================================================

def main():
    st.title('Bed/Peak file annotator and filter')
    st.markdown('#### peak annotation, blacklist filtering, '
                'annotation-based filtering')

    tab_annotate, tab_monitor, tab_filter = st.tabs(
        ["Annotate", "Job Monitor", "Filter"])

    # =================================================================
    #  Tab 1: Annotate — submit background annotation job
    # =================================================================
    with tab_annotate:
        st.subheader("Peak Annotation")
        st.caption("Runs annotatePeaks.pl in the background. "
                   "When finished, you can filter in the Filter tab.")

        # --- Input ---
        uploaded_files = st.file_uploader(
            "Upload bed, Peak, or Homer peak txt files",
            accept_multiple_files=True,
            type=['bed', 'txt', 'narrowPeak', 'broadPeak'],
            key="bpf_upload")
        st.write("Homer peak file must be .txt")

        if uploaded_files:
            input_mode = "upload"
            selected_files = None
        else:
            st.markdown("---")
            selected_files = server_file_tree_browser(
                label="Or select from server",
                file_extensions=_BED_PEAK_EXTS,
                key_prefix="bpf",
            )
            input_mode = "server" if selected_files else None

        if not input_mode:
            st.info("Upload or select files to annotate.")
            return_from_tab1 = True
        else:
            return_from_tab1 = False

        if not return_from_tab1:
            if input_mode == "upload":
                file_names = [f.name for f in uploaded_files]
                st.write(f"Uploaded: {file_names}")
            else:
                file_names = [os.path.basename(f) for f in selected_files]
                st.write(f"Selected: {file_names}")

            # --- Settings ---
            genome = st.selectbox('Select Genome', ['mm10', 'mm39', 'hg38'],
                                  key="bpf_genome")

            annot_source = st.radio(
                "Annotation source",
                ["Both (GENCODE + RefSeq)", "GENCODE only",
                 "Homer built-in (RefSeq)"],
                index=0, horizontal=True, key="bpf_annot_source",
                help="Both: adds Homer built-in (RefSeq) information "
                     "(repeat/TE, RefSeq gene IDs, etc.) to the GENCODE "
                     "annotation.\n\n"
                     "If you used a GENCODE GTF with STAR, choose one of "
                     "the GENCODE options.")

            # Resolve GTF
            if (annot_source.startswith("Both")
                    or annot_source.startswith("GENCODE")):
                gtf_path = GENCODE_GTF.get(genome)
                if gtf_path and not os.path.isfile(gtf_path):
                    st.warning(f"GTF not found: {gtf_path}. "
                               "Falling back to Homer built-in.")
                    gtf_path = None
                    annot_source_key = "refseq"
                else:
                    gtf_name = os.path.basename(gtf_path) if gtf_path else ""
                    st.caption(f"GTF: {gtf_name}")
                    annot_source_key = ("both" if annot_source.startswith("Both")
                                        else "gencode")
            else:
                gtf_path = None
                annot_source_key = "refseq"

            # --- Submit ---
            if st.button("Submit Annotation Job", type="primary"):
                # Prepare file paths
                if input_mode == "upload":
                    file_paths = []
                    for uf in uploaded_files:
                        p = os.path.join(TMPFS_MOUNT, uf.name)
                        with open(p, "wb") as f:
                            f.write(uf.getbuffer())
                        file_paths.append(p)
                else:
                    file_paths = selected_files

                config = {
                    "input_mode": input_mode,
                    "input_files": file_paths,
                    "file_names": file_names,
                    "genome": genome,
                    "annot_source": annot_source_key,
                    "gtf_path": gtf_path,
                }
                job_id = submit_annotation_job(config)
                st.success(f"Job submitted (ID: {job_id}). "
                           "Check progress in the Job Monitor tab.")
                st.info("Processing continues even if you close the browser.")

    # =================================================================
    #  Tab 2: Job Monitor
    # =================================================================
    with tab_monitor:
        st.subheader("Job Monitor")

        # Clean old jobs (7 days)
        _now = time.time()
        _old_dt = _now - 7 * 86400
        if os.path.isdir(JOBS_DIR):
            for _jname in os.listdir(JOBS_DIR):
                _jdir = os.path.join(JOBS_DIR, _jname)
                if not os.path.isdir(_jdir):
                    continue
                if os.path.getmtime(_jdir) >= _old_dt:
                    continue
                shutil.rmtree(_jdir, ignore_errors=True)

        auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                                   key="bpf_auto_refresh")
        if st.button("Refresh", key="bpf_refresh"):
            st.rerun()

        @st.fragment(run_every=10 if auto_refresh else None)
        def _monitor_fragment():
            jobs = get_all_jobs()
            if not jobs:
                st.info("No jobs found.")
                return

            for job in jobs:
                s = job["status"]
                c = job["config"]
                status_str = s.get("status", "unknown")
                color = STATUS_COLORS.get(status_str, "gray")

                col_id, col_status, col_info = st.columns([2, 2, 4])
                with col_id:
                    st.markdown(f"**Job {job['name']}**")
                with col_status:
                    st.markdown(f":{color}[{status_str.upper()}]")
                with col_info:
                    n = len(c.get("file_names", []))
                    src = c.get("annot_source", "?")
                    st.markdown(f"{n} file(s) / {src}")

                progress = s.get("progress_pct", 0) / 100
                st.progress(progress, text=s.get("step", ""))

                with st.expander("Details"):
                    st.markdown(f"**Created:** {c.get('created_at', '?')}")
                    st.markdown(f"**Started:** "
                                f"{s.get('started_at', 'Not yet')}")
                    st.markdown(f"**Finished:** "
                                f"{s.get('finished_at', 'Not yet')}")
                    st.markdown(f"**Genome:** {c.get('genome', '?')}")
                    st.markdown(f"**Input mode:** "
                                f"{c.get('input_mode', '?')}")

                    # Show input file names
                    fnames = c.get("file_names", [])
                    if fnames:
                        st.markdown("**Files:** " + ", ".join(fnames))

                    if s.get("error"):
                        st.error(f"Error: {s['error']}")

                    if status_str == "done":
                        out_files = s.get("output_files", [])
                        existing = [f for f in out_files
                                    if os.path.isfile(f)]
                        if existing:
                            st.success(
                                f"{len(existing)} output file(s) ready")
                            zip_buf = create_zip(existing)
                            st.download_button(
                                "Download annotated files (ZIP)",
                                data=zip_buf.getvalue(),
                                file_name=f"annotated_{job['name']}.zip",
                                mime="application/zip",
                                key=f"bpf_dl_{job['name']}",
                            )

                    log_path = os.path.join(job["dir"], "pipeline.log")
                    if os.path.exists(log_path):
                        if st.button("Show log",
                                     key=f"bpf_log_{job['name']}"):
                            with open(log_path) as f:
                                lines = f.readlines()
                                tail = (lines[-80:]
                                        if len(lines) > 80 else lines)
                                st.code("".join(tail), language="text")

                st.markdown("---")

        _monitor_fragment()

    # =================================================================
    #  Tab 3: Filter — blacklist + annotation-based filtering
    # =================================================================
    with tab_filter:
        st.subheader("Filter Annotated Files")
        st.caption("Applies the blacklist filter and/or the annotation-based "
                   "filter (synchronous — fast).")

        # --- Input source selection ---
        filter_source = st.radio(
            "Input source",
            ["Completed job", "Server file", "Upload"],
            horizontal=True, key="bpf_filter_source")

        filter_files = []  # list of absolute paths to annotated .bed files

        if filter_source == "Completed job":
            completed = get_completed_jobs()
            if not completed:
                st.info("No completed annotation jobs found.")
            else:
                job_options = {
                    f"Job {j['name']} — "
                    f"{', '.join(j['config'].get('file_names', []))}": j
                    for j in completed
                }
                selected_job_label = st.selectbox(
                    "Select completed job", list(job_options.keys()),
                    key="bpf_filter_job")
                if selected_job_label:
                    job = job_options[selected_job_label]
                    out_files = job["status"].get("output_files", [])
                    filter_files = [f for f in out_files
                                    if os.path.isfile(f)
                                    and f.endswith('.bed')]
                    if filter_files:
                        st.write(f"**{len(filter_files)} file(s) available:**")
                        for fp in filter_files:
                            st.text(f"  {os.path.basename(fp)}")

        elif filter_source == "Server file":
            server_selected = server_file_tree_browser(
                label="Select annotated BED files",
                file_extensions=('.bed', '.annotated.bed'),
                key_prefix="bpf_filter",
            )
            if server_selected:
                filter_files = server_selected
                st.write(f"Selected {len(filter_files)} file(s)")

        else:  # Upload
            filter_uploads = st.file_uploader(
                "Upload annotated BED files",
                accept_multiple_files=True,
                type=['bed'],
                key="bpf_filter_upload")
            if filter_uploads:
                for uf in filter_uploads:
                    p = os.path.join(TMPFS_MOUNT, uf.name)
                    with open(p, "wb") as fh:
                        fh.write(uf.getbuffer())
                    filter_files.append(p)
                st.write(f"Uploaded {len(filter_files)} file(s)")

        if not filter_files:
            return

        st.markdown("---")

        # --- Filter settings ---

        # Blacklist filter
        apply_blacklist = st.checkbox("Apply blacklist filter",
                                      value=False, key="bpf_apply_bl")
        if apply_blacklist:
            bl_col1, bl_col2 = st.columns(2)
            with bl_col1:
                bl_genome = st.selectbox(
                    'Genome (for blacklist)',
                    ['mm10', 'mm39', 'hg38'], key="bpf_bl_genome")
            with bl_col2:
                bl_seq_type = st.radio(
                    "Sequencing type",
                    ('CUT&RUN-seq', 'ChIP-seq', 'ATAC-seq'),
                    index=0, key="bpf_bl_seq")

        # Annotation filter
        apply_ann_filter = st.checkbox(
            "Apply annotation filter", value=False,
            key="bpf_apply_ann")
        filter_column = "Detailed Annotation"
        annotations_to_remove = []
        if apply_ann_filter:
            # Get column list from first annotated file
            annotated_beds = [f for f in filter_files
                              if 'annotated' in os.path.basename(f)]
            ref_file = (annotated_beds[0] if annotated_beds
                        else filter_files[0])
            columns = get_column_names(ref_file)
            # Default to Detailed Annotation if present
            default_idx = (columns.index("Detailed Annotation")
                           if "Detailed Annotation" in columns else 0)
            filter_column = st.selectbox(
                "Filter column", columns, index=default_idx,
                key="bpf_filter_col",
                help="Select the column to filter on. "
                     "Annotation columns are automatically collapsed into "
                     "categories (gene names and repeat details removed).")
            ann_options = get_unique_values(ref_file, filter_column)
            if ann_options:
                annotations_to_remove = st.multiselect(
                    'Select values to filter out:',
                    ann_options, key='bpf_filter_anns')
            else:
                st.warning(f"No values found in '{filter_column}'.")

        include_no_header = st.checkbox(
            "Include no-header version (.bed) in ZIP",
            value=False, key="bpf_filter_no_header",
            help="Not needed if downstream apps already handle the "
                 "Homer format.")

        # --- Execute filters ---
        if st.button("Run Filters", type="primary", key="bpf_run_filter"):
            result_files = []

            try:
                with st.spinner("Applying filters..."):
                    for fp in filter_files:
                        current = fp

                        # 1. Blacklist filter
                        if apply_blacklist:
                            # Need a plain BED (not annotated) for bedtools
                            # If file is annotated, extract chr/start/end
                            # Actually, blacklist is applied to the BED,
                            # not annotated file. Need the original BED.
                            # For annotated files, we filter rows instead.
                            bl_result = filter_blacklist(
                                current, bl_genome, bl_seq_type)
                            result_files.append(bl_result)
                            current = bl_result

                        # 2. Annotation filter
                        if (apply_ann_filter and annotations_to_remove
                                and 'annotated' in os.path.basename(current)):
                            ann_result = filter_annotate_file(
                                current, filter_column,
                                annotations_to_remove)
                            result_files.append(ann_result)

                        # If no filter applied, include original
                        if not apply_blacklist and not apply_ann_filter:
                            result_files.append(current)

                if result_files:
                    st.success(
                        f"Filtering complete! "
                        f"{len(result_files)} file(s) generated.")

                    # Generate zip
                    if filter_files:
                        base = os.path.splitext(
                            os.path.basename(filter_files[0]))[0]
                        zip_name = f"{base}_filtered.zip"
                    else:
                        zip_name = "filtered_results.zip"
                    zip_buf = create_zip(result_files, include_no_header)
                    st.download_button(
                        "Download filtered files (ZIP)",
                        data=zip_buf.getvalue(),
                        file_name=zip_name,
                        mime="application/zip",
                        key="bpf_dl_filtered")
                else:
                    st.warning("No output files generated.")

            except Exception as e:
                st.error(f"Error during filtering: {e}")


main()
