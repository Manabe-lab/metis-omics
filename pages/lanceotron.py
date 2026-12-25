"""
Lanceotron Peak Calling -- Deep learning-based peak caller for bigWig files
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "lanceotron_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "lanceotron_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

MODE_LABELS = {
    "Call Peaks with Input": "callPeaksInput",
    "Call Peaks": "callPeaks",
    "Score BED": "scoreBed",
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
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("lanceotron") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("Lanceotron Peak Calling")
st.markdown(
    "Deep learning-based peak caller for bigWig files.\n\n"
    "- **Call Peaks**: Peak calling without control\n"
    "- **Call Peaks with Input**: With control bigWig (recommended)\n"
    "- **Score BED**: Score existing peaks"
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Mode selection ---
    mode_label = st.radio(
        "##### Mode",
        list(MODE_LABELS.keys()),
        help="callPeaks: without control / "
             "callPeaksInput: with control (recommended) / "
             "scoreBed: score existing peaks")
    mode = MODE_LABELS[mode_label]

    st.markdown("---")

    # --- bigWig / BAM files ---
    st.markdown("##### bigWig / BAM file(s)")
    st.caption("BAM files are automatically converted to bigWig")
    bw_uploaded = st.file_uploader(
        "Upload bigWig/BAM files", type=["bw", "bigwig", "bam"],
        accept_multiple_files=True, key="lt_bw_upload")

    if bw_uploaded:
        bw_mode = "upload"
        st.info(f"{len(bw_uploaded)} files uploaded")
        bw_server = None
    else:
        bw_server = server_file_browser(
            label="Or select bigWig/BAM files from server",
            file_extensions=('.bw', '.bigwig', '.bam'),
            key_prefix="lt_bw",
            multiple=True,
        )
        if not bw_server:
            bw_server = []
        bw_mode = "server" if bw_server else None

    # Detect BAM files -> show genome selector
    _has_bam = False
    if bw_mode == "upload" and bw_uploaded:
        _has_bam = any(f.name.endswith('.bam') for f in bw_uploaded)
    elif bw_mode == "server" and bw_server:
        _has_bam = any(f.endswith('.bam') for f in bw_server)

    st.markdown("---")

    # --- Control bigWig/BAM (for callPeaksInput) ---
    ctrl_info = None
    ctrl_mode = None
    if mode == "callPeaksInput":
        st.markdown("##### Control (Input) bigWig / BAM")
        ctrl_uploaded = st.file_uploader(
            "Upload control bigWig/BAM", type=["bw", "bigwig", "bam"],
            key="lt_ctrl_upload")

        if ctrl_uploaded:
            ctrl_mode = "upload"
            ctrl_server = None
            if ctrl_uploaded.name.endswith('.bam'):
                _has_bam = True
        else:
            ctrl_server = server_file_browser(
                label="Or select control bigWig/BAM from server",
                file_extensions=('.bw', '.bigwig', '.bam'),
                key_prefix="lt_ctrl",
                multiple=False,
            )
            ctrl_mode = "server" if ctrl_server else None
            if ctrl_server and ctrl_server.endswith('.bam'):
                _has_bam = True

        st.markdown("---")

    # --- Genome ---
    _GENOME_FILES = {
        "mm10": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "mm10.chrom.sizes"),
        "mm39": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "mm39.chrom.sizes"),
        "hg38": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "hg38.chrom.sizes"),
    }
    _genome_label = ("Genome (required for BAM to bigWig conversion)"
                     if _has_bam else "Genome")
    genome_option = st.selectbox(
        _genome_label, list(_GENOME_FILES.keys()), key="lt_genome")
    genome_file = _GENOME_FILES[genome_option] if _has_bam else None

    # --- BED file (for scoreBed) ---
    bed_info = None
    bed_mode = None
    if mode == "scoreBed":
        st.markdown("##### BED file")
        bed_uploaded = st.file_uploader(
            "Upload BED file", type=["bed", "narrowpeak", "broadpeak"],
            key="lt_bed_upload")

        if bed_uploaded:
            bed_mode = "upload"
            bed_server = None
        else:
            bed_server = server_file_browser(
                label="Or select BED file from server",
                file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
                key_prefix="lt_bed",
                multiple=False,
            )
            bed_mode = "server" if bed_server else None

        st.markdown("---")

    # --- Options ---
    st.markdown("##### Options")
    col1, col2 = st.columns(2)
    with col1:
        threshold = st.number_input(
            "Threshold", min_value=0.0, max_value=100.0,
            value=4.0, step=0.5, key="lt_threshold",
            help="Initial threshold for candidate peak selection (default: 4)")
    with col2:
        window = st.number_input(
            "Window size (bp)", min_value=50, max_value=10000,
            value=400, step=50, key="lt_window",
            help="Rolling mean window size (default: 400 bp)")

    skipheader = st.checkbox("Skip header in output", value=False,
                             key="lt_skipheader")

    # --- Blacklist ---
    st.markdown("##### Blacklist")
    st.caption("Peaks overlapping blacklist regions are removed after peak calling.")
    _BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
    _BL_TYPES = ["CUT&RUN", "ENCODEv2", "ATAC+ENCODEv2", "ENCODEv1",
                 "ATAC (mitoblacklist)", "None"]
    _BL_FILES = {
        "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
        "ENCODEv2": "{genome}-blacklist.v2.bed",
        "ATAC+ENCODEv2": "{genome}.ENCODE.ATAC.bed",
        "ENCODEv1": "{genome}-blacklist.v1.bed",
        "ATAC (mitoblacklist)": "{genome}_peaks.narrowPeak",
        "None": None,
    }
    bl_choice = st.selectbox("Blacklist type", _BL_TYPES, index=0,
                             key="lt_blacklist")
    blacklist_path = None
    if bl_choice != "None":
        bl_template = _BL_FILES[bl_choice]
        bl_file = os.path.join(_BL_DIR,
                               bl_template.format(genome=genome_option))
        if os.path.isfile(bl_file):
            blacklist_path = bl_file
            st.caption(f"Using: `{os.path.basename(bl_file)}`")
        else:
            st.warning(f"Blacklist file not found: "
                       f"{os.path.basename(bl_file)}")

    # --- Output dir ---
    save_dir = None
    if bw_mode == "server" and bw_server:
        st.markdown("---")
        default_parent = os.path.dirname(bw_server[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "lanceotron_output"),
            key="lt_save_dir")

    # --- Submit ---
    st.markdown("---")
    if st.button("Run Lanceotron", type="primary"):
        if not bw_mode:
            st.error("Please select bigWig files.")
        elif mode == "callPeaksInput" and not ctrl_mode:
            st.error("Please select a control bigWig file.")
        elif mode == "scoreBed" and not bed_mode:
            st.error("Please select a BED file.")
        else:
            # Prepare file paths
            upload_dir = None
            needs_upload = (bw_mode == "upload"
                            or ctrl_mode == "upload"
                            or bed_mode == "upload")
            if needs_upload:
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # bigWig files
            if bw_mode == "upload":
                bw_list = []
                for uf in bw_uploaded:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    bw_list.append({"name": uf.name, "path": p})
            else:
                bw_list = [{"name": os.path.basename(p), "path": p}
                           for p in bw_server]

            # Control bigWig
            ctrl_info = None
            if mode == "callPeaksInput":
                if ctrl_mode == "upload":
                    cp = os.path.join(upload_dir, ctrl_uploaded.name)
                    with open(cp, "wb") as f:
                        f.write(ctrl_uploaded.getvalue())
                    ctrl_info = {"name": ctrl_uploaded.name, "path": cp}
                elif ctrl_mode == "server":
                    ctrl_info = {"name": os.path.basename(ctrl_server),
                                 "path": ctrl_server}

            # BED file
            bed_info = None
            if mode == "scoreBed":
                if bed_mode == "upload":
                    bp = os.path.join(upload_dir, bed_uploaded.name)
                    with open(bp, "wb") as f:
                        f.write(bed_uploaded.getvalue())
                    bed_info = {"name": bed_uploaded.name, "path": bp}
                elif bed_mode == "server":
                    bed_info = {"name": os.path.basename(bed_server),
                                "path": bed_server}

            if not save_dir:
                save_dir = os.path.join(
                    upload_dir or JOBS_DIR, "lanceotron_output")

            config = {
                "input_mode": bw_mode,
                "mode": mode,
                "bigwig_files": bw_list,
                "control_bigwig": ctrl_info,
                "bed_file": bed_info,
                "genome_file": genome_file,
                "blacklist_path": blacklist_path,
                "options": {
                    "threshold": threshold,
                    "window": window,
                    "skipheader": skipheader,
                },
                "save_dir": save_dir,
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")

    st.markdown("""
---
**Lanceotron** uses a deep learning model to identify enriched regions in
bigWig coverage tracks.

- Output: BED format peak file with classification scores
- Columns: chr, start, end, score (overall), L_peak, L_background, L_noise

Hentges et al. (2022). *Bioinformatics* **38**(18):4255-4263.
""")


# =============================================================================
#  Job Monitor
# =============================================================================

with tab_monitor:
    st.subheader("Job Monitor")

    # Clean old jobs (7 days)
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="lt_auto_refresh")
    if st.button("Refresh", key="lt_refresh"):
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
                n = len(c.get("bigwig_files", []))
                m = c.get("mode", "?")
                st.markdown(f"{m} / {n} bigWig files")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                opts = c.get("options", {})
                st.markdown(f"**Threshold:** {opts.get('threshold', '?')} "
                            f"| **Window:** {opts.get('window', '?')} bp")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")
                if s.get("errors"):
                    for err in s["errors"]:
                        st.warning(err)

                if status_str == "done":
                    out_files = s.get("output_files", [])
                    st.success(f"Output: {len(out_files)} peak files")

                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="lanceotron_results.zip",
                                mime="application/zip",
                                key=f"dl_lt_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"lt_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
