"""
SEACR v1.4 Peak Calling for CUT&RUN — runs as a background job
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
import zipfile
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser, server_folder_saver

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "seacr_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "seacr_worker.py")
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
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("Peak calling with SEACR v1.4 for CUT&RUN")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Target data ---
    st.markdown("##### Target data file(s)")
    st.caption("BAM files are automatically converted to bedgraph")
    target_uploaded = st.file_uploader(
        "Upload target files", type=["bedgraph", "gz", "bam"],
        accept_multiple_files=True, key="seacr_target_upload")

    if target_uploaded:
        target_mode = "upload"
        st.info(f"{len(target_uploaded)} target files uploaded")
        target_server = None
    else:
        target_server = server_file_browser(
            label="Or select target files from server",
            file_extensions=('.bedgraph', '.bg', '.gz', '.bam'),
            key_prefix="seacr_target",
            multiple=True,
        )
        target_mode = "server" if target_server else None

    st.markdown("---")

    # --- Control data ---
    st.markdown("##### Control (IgG) data file")
    control_uploaded = st.file_uploader(
        "Upload control file", type=["bedgraph", "gz", "bam"],
        key="seacr_control_upload")

    if control_uploaded:
        control_mode = "upload"
        control_server = None
    else:
        control_server = server_file_browser(
            label="Or select control file from server",
            file_extensions=('.bedgraph', '.bg', '.gz', '.bam'),
            key_prefix="seacr_control",
            multiple=False,
            default_pattern=["IgG", "input"],
        )
        control_mode = "server" if control_server else None

    st.markdown("***Or***")
    numeric_threshold = st.number_input(
        "Numeric threshold (alternative to control file)",
        min_value=0.0, max_value=1.0, value=0.01, step=0.01,
        help="Top n fraction of peaks based on total signal within peaks. "
             "Ignored when a control file is used.")
    st.caption("**Recommended thresholds** (without control): "
               "narrow marks (e.g. H3K27ac) → **0.01**, "
               "broad marks (e.g. H3K27me3) → **0.1** "
               "(Abbasova et al., *Nat Commun* 2025; stringent mode)")
    st.markdown("---")

    # --- Genome ---
    # Detect if BAM files are selected
    _has_bam = False
    if target_mode == "upload" and target_uploaded:
        _has_bam = any(f.name.endswith('.bam') for f in target_uploaded)
    elif target_mode == "server" and target_server:
        _has_bam = any(f.endswith('.bam') for f in target_server)
    if not _has_bam:
        if control_mode == "upload" and control_uploaded:
            _has_bam = control_uploaded.name.endswith('.bam')
        elif control_mode == "server" and control_server:
            _has_bam = control_server.endswith('.bam')

    _GENOME_FILES = {
        "mm10": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "mm10.chrom.sizes"),
        "mm39": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "mm39.chrom.sizes"),
        "hg38": os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                             "hg38.chrom.sizes"),
    }
    _genome_label = ("Genome (required for BAM → bedgraph conversion)"
                     if _has_bam else "Genome")
    genome_option = st.selectbox(
        _genome_label, list(_GENOME_FILES.keys()), key="seacr_genome")
    genome_file = _GENOME_FILES[genome_option] if _has_bam else None

    # --- Normalization (Additional options) ---
    with st.expander("Additional options"):
        normalization_method = st.radio(
            "Normalization of bedgraphs",
            ["None", "To mean signal", "To number of reads"],
            help='Normalize bedgraphs. May modestly affect peak calling.')

        norm_params = {}
        if normalization_method == "To mean signal":
            norm_params["target_value"] = st.number_input(
                "Target mean signal", min_value=0.0, value=1.0, step=0.1)
        elif normalization_method == "To number of reads":
            norm_params["target_value"] = st.number_input(
                "Target number of reads", min_value=1, value=10000000, step=1000000)
            norm_params["read_length"] = st.number_input(
                "Read length", min_value=1, value=100, step=1)

        seacr_normalization = st.radio(
            "SEACR Normalization", ["norm", "non"],
            help=("**norm** (recommended): Scales the control (IgG) background "
                  "to the target. Default recommended by the SEACR README and "
                  "its authors. Correct choice for raw (non-normalized) "
                  "bedgraphs + IgG."
                  "  \n**non**: Use only when target and IgG are already "
                  "normalized to each other, e.g. via spike-in (including when "
                  "'Normalization of bedgraphs' above was applied to both). "
                  "Using non with raw bedgraphs + sparse IgG can cause "
                  "over-calling (documented in SEACR issue #2)."))

    mode = st.radio("Mode", ["stringent", "relaxed"],
                    help=("**stringent** (recommended): Best for CUT&Tag data; "
                          "maintains high precision (>75%). Systematically "
                          "validated in Abbasova et al. (Nat Commun 2025)."
                          "  \n**relaxed**: For exploratory analysis or "
                          "recovering weak candidate peaks. Precision drops, so "
                          "not recommended for final peak sets."))

    peak_extension = st.number_input(
        "Peak extension constant", min_value=0.0, max_value=1.0,
        value=0.1, step=0.1)

    remove_overlapping = st.radio(
        "Remove peaks overlapping IgG peaks", ["yes", "no"])

    # --- Blacklist ---
    st.markdown("##### Blacklist")
    st.caption("Peaks overlapping blacklist regions are removed after "
               "peak calling.")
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
                             key="seacr_blacklist")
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
    if target_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(target_server[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "seacr_output"),
            key="seacr_save_dir")

    # --- Submit ---
    if st.button("Run SEACR", type="primary"):
        if not target_mode:
            st.error("Please select target bedgraph files.")
        else:
            # Prepare file paths
            upload_dir = None
            if target_mode == "upload" or control_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Target files
            if target_mode == "upload":
                target_list = []
                for uf in target_uploaded:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    target_list.append({"name": uf.name, "path": p})
            else:
                target_list = [{"name": os.path.basename(p), "path": p}
                               for p in target_server]

            # Control file
            ctrl_info = None
            if control_mode == "upload":
                cp = os.path.join(upload_dir, control_uploaded.name)
                with open(cp, "wb") as f:
                    f.write(control_uploaded.getvalue())
                ctrl_info = {"name": control_uploaded.name, "path": cp}
            elif control_mode == "server":
                ctrl_info = {"name": os.path.basename(control_server),
                             "path": control_server}

            if not save_dir:
                save_dir = os.path.join(
                    upload_dir or JOBS_DIR, "seacr_output")

            config = {
                "input_mode": target_mode,
                "target_files": target_list,
                "control_file": ctrl_info,
                "numeric_threshold": numeric_threshold,
                "normalization_method": normalization_method,
                "norm_params": norm_params,
                "seacr_normalization": seacr_normalization,
                "mode": mode,
                "peak_extension": peak_extension,
                "remove_overlapping": remove_overlapping,
                "genome_file": genome_file,
                "blacklist_path": blacklist_path,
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
Output bed file:

Field 1: Chromosome | Field 2: Start | Field 3: End | Field 4: Total signal |
Field 5: Maximum signal | Field 6: Max signal region

Meers, MP, Tenenbaum, D and Henikoff S (2019). *Epigenetics & Chromatin* **12:42**.
""")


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
                               key="seacr_auto_refresh")
    if st.button("Refresh", key="seacr_refresh"):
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
                n = len(c.get("target_files", []))
                st.markdown(f"{c.get('mode', '?')} / {n} targets")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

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
                                file_name="seacr_results.zip",
                                mime="application/zip",
                                key=f"dl_seacr_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"seacr_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
