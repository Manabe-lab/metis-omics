"""
Peak Counts — featureCounts peak region read counting + DESeq2 size factors

CUT&RUN: size factor calculation via greenlist normalization
ChIP-seq: size factor calculation from peak counts (DESeq2 median-of-ratios)
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
import zipfile
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser, server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "peak_counts_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "peak_counts_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}


# =============================================================================
#  Job management
# =============================================================================

def load_job_status(job_dir):
    p = os.path.join(job_dir, "status.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"status": "unknown", "step": "", "progress_pct": 0}


def load_job_config(job_dir):
    p = os.path.join(job_dir, "config.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def get_all_jobs():
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        jd = os.path.join(JOBS_DIR, name)
        if os.path.isdir(jd):
            jobs.append({"name": name, "dir": jd,
                         "status": load_job_status(jd),
                         "config": load_job_config(jd)})
    jobs.sort(key=lambda x: x["name"], reverse=True)
    return jobs


def submit_job(config):
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    config["job_id"] = job_id
    config["created_at"] = datetime.now().isoformat(timespec='seconds')
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({"status": "queued", "step": "Waiting to start",
                    "progress_pct": 0, "started_at": None,
                    "finished_at": None, "error": None}, f, indent=2)

    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    extra_paths = [os.path.join(_HOME, "bin"),
                   os.path.join(_HOME, "Programs", "NGStools"),
                   os.path.join(_HOME, "Programs", "scripts"),
                   os.path.join(_HOME, "Programs", "subread", "bin"),
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("peak-counts") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("Peak Counts")
st.markdown(
    "Peak region read counting with featureCounts and DESeq2 size factor calculation\n\n"
    "- **CUT&RUN**: calculate size factors from greenlist regions (greenlist normalization)\n"
    "- **ChIP-seq**: calculate size factors from peak counts (DESeq2 median-of-ratios)"
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Assay type ---
    assay_type = st.radio(
        "Assay type",
        ["CUT&RUN", "ChIP-seq"],
        horizontal=True,
        key="pc_assay_type",
    )
    is_cutnrun = assay_type == "CUT&RUN"

    st.markdown("---")

    # --- Peak file (shared) ---
    st.markdown("#### Peak file (shared across all BAMs)")
    peak_server = server_file_browser(
        label="Select peak file from server",
        file_extensions=('.bed', '.broadPeak', '.narrowPeak'),
        key_prefix="pc_peak",
        multiple=False,
    )
    peak_uploaded = None
    with st.expander("Or upload peak file"):
        peak_uploaded = st.file_uploader(
            "Upload peak file (BED/broadPeak/narrowPeak)",
            type=["bed", "broadPeak", "narrowPeak"],
            key="pc_peak_upload")

    if peak_server:
        peak_mode = "server"
    elif peak_uploaded:
        peak_mode = "upload"
    else:
        peak_mode = None

    st.markdown("---")

    # --- BAM files ---
    st.markdown("#### BAM files")
    bam_server = server_file_tree_browser(
        label="Select BAM files from server",
        file_extensions=('.bam',),
        key_prefix="pc_bam",
    )

    bam_files_up = []
    bai_files_up = []
    with st.expander("Or upload BAM files"):
        bam_uploaded = st.file_uploader(
            "Upload BAM files (and indices .bai optional)",
            type=["bam", "bai"], accept_multiple_files=True,
            key="pc_bam_upload")
        bam_files_up = [f for f in (bam_uploaded or [])
                        if f.name.endswith('.bam')]
        bai_files_up = [f for f in (bam_uploaded or [])
                        if f.name.endswith('.bai')]
        if bam_files_up:
            st.info(f"{len(bam_files_up)} BAM files uploaded")

    if bam_server:
        bam_mode = "server"
    elif bam_files_up:
        bam_mode = "upload"
    else:
        bam_mode = None

    st.markdown("---")

    # --- Genome (CUT&RUN only, for greenlist) ---
    if is_cutnrun:
        genome = st.selectbox("Select genome (for greenlist)",
                              ["mm10", "mm39", "hg38"],
                              key="pc_genome")
    else:
        genome = None

    # --- featureCounts options ---
    with st.expander("featureCounts options"):
        st.caption("PE/SE is auto-detected from BAM files")
        fc_col1, fc_col2 = st.columns(2)
        with fc_col1:
            allow_multi_overlap = st.checkbox(
                "Allow multi-overlap (-O)",
                value=True,
                key="pc_fc_multi",
                help="Count fragments overlapping multiple peaks "
                     "for all overlapping peaks")
            count_read_pairs = st.checkbox(
                "Count read pairs (--countReadPairs)",
                value=True,
                key="pc_fc_pairs",
                help="Count fragments instead of reads (PE only)")
        with fc_col2:
            frac_overlap = st.number_input(
                "Min fraction overlap (--fracOverlap)",
                min_value=0.0, max_value=1.0, value=0.2, step=0.05,
                key="pc_fc_frac",
                help="Minimum fraction of fragment overlapping the peak")
            fc_threads = st.number_input(
                "Threads (-T)", min_value=1, max_value=32, value=16,
                key="pc_fc_threads")
        extra_args = st.text_input(
            "Extra arguments",
            value="",
            key="pc_fc_extra",
            help="Additional featureCounts arguments (e.g. --minOverlap 5)")

    # --- Output dir ---
    save_dir = None
    if bam_mode == "server":
        default_parent = os.path.dirname(bam_server[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "peak_counts_output"),
            key="pc_save_dir")

    # --- Submit ---
    if st.button("Run Analysis", type="primary", key="pc_run"):
        if not bam_mode:
            st.error("Please select BAM files.")
        elif not peak_mode:
            st.error("Please select a peak file.")
        else:
            upload_dir = None
            if bam_mode == "upload" or peak_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR,
                                          f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # BAM files
            if bam_mode == "upload":
                bam_paths = []
                for uf in bam_files_up:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    bam_paths.append(p)
                # BAI files
                for uf in bai_files_up:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
            else:
                bam_paths = bam_server

            # Peak file
            if peak_mode == "upload":
                pk_path = os.path.join(upload_dir, peak_uploaded.name)
                with open(pk_path, "wb") as f:
                    f.write(peak_uploaded.getvalue())
            else:
                pk_path = peak_server

            if not save_dir:
                save_dir = os.path.join(
                    upload_dir or JOBS_DIR, "peak_counts_output")

            config = {
                "assay_type": "cutnrun" if is_cutnrun else "chipseq",
                "input_mode": bam_mode,
                "bam_files": bam_paths,
                "peak_file": pk_path,
                "save_dir": save_dir,
                "featurecounts_opts": {
                    "allow_multi_overlap": allow_multi_overlap,
                    "frac_overlap": frac_overlap,
                    "count_read_pairs": count_read_pairs,
                    "threads": fc_threads,
                    "extra_args": extra_args,
                },
            }
            if is_cutnrun:
                config["genome"] = genome
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")

    if is_cutnrun:
        st.info("CUT&RUN: Use SF column of size_factors.tsv as "
                "DESeq2 Size Factors (greenlist normalization).")
    else:
        st.info("ChIP-seq: Use SF column of size_factors.tsv as "
                "DESeq2 Size Factors (median-of-ratios from peak counts).")


with tab_monitor:
    st.subheader("Job Monitor")

    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="pc_auto_refresh")
    if st.button("Refresh", key="pc_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _monitor():
        jobs = get_all_jobs()
        if not jobs:
            st.info("No jobs found.")

        for job in jobs:
            s = job["status"]
            c = job["config"]
            status_str = s.get("status", "unknown")
            color = STATUS_COLORS.get(status_str, "gray")

            col_id, col_st, col_info = st.columns([2, 2, 4])
            with col_id:
                st.markdown(f"**Job {job['name']}**")
            with col_st:
                st.markdown(f":{color}[{status_str.upper()}]")
            with col_info:
                n = len(c.get("bam_files", []))
                assay = c.get("assay_type", "cutnrun").upper()
                st.markdown(f"{assay} / {n} BAMs")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="peak_counts_results.zip",
                                mime="application/zip",
                                key=f"dl_pc_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"pc_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
