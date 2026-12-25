"""
BAM QC Dashboard -- BAM file quality control using deepTools / samtools
"""

import streamlit as st
import subprocess
from metis_detach import detached_prefix
import os
import json
import time
import shutil
import zipfile
import io
import sys
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser, server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bam_qc_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "bam_qc_worker.py")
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
        detached_prefix("bam-qc-dashboard") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("BAM QC Dashboard")
st.caption("BAM file quality control metrics using deepTools / samtools")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    # --- Species / Genome ---
    species = st.selectbox("Select species", ["Mouse", "Human"],
                           key="bqc_species")
    _genomes = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
    genome = st.selectbox("Genome", _genomes, key="bqc_genome")

    # --- BAM files ---
    st.markdown("#### BAM Files")
    bam_uploaded = st.file_uploader(
        "Upload BAM file(s)", type="bam",
        accept_multiple_files=True, key="bqc_bam_upload")

    if bam_uploaded:
        bam_mode = "upload"
        st.info(f"{len(bam_uploaded)} files uploaded")
        bam_paths = None
    else:
        bam_paths = server_file_tree_browser(
            label="Or select BAM from server",
            file_extensions=('.bam',),
            key_prefix="bqc_bam",
        )
        bam_mode = "server" if bam_paths else None

    # --- Peak file (optional, for FRiP) ---
    st.markdown("---")
    st.markdown("#### Peak File (optional -- for FRiP calculation)")
    peak_uploaded = st.file_uploader(
        "Upload peak file", type=["bed", "narrowPeak", "broadPeak"],
        key="bqc_peak_upload")

    if peak_uploaded:
        peak_mode = "upload"
    else:
        peak_path = server_file_browser(
            label="Or select peak file from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
            key_prefix="bqc_peak",
            multiple=False,
        )
        peak_mode = "server" if peak_path else None

    # --- QC Modules ---
    st.markdown("---")
    st.markdown("#### QC Modules")
    mod_flagstat = st.checkbox("BAM statistics (samtools flagstat)", value=True,
                               key="bqc_mod_flagstat")
    mod_fragment = st.checkbox("Fragment size distribution (bamPEFragmentSize)",
                               value=True, key="bqc_mod_fragment",
                               help="Calculates and plots fragment size distribution for paired-end BAM files.")
    mod_fingerprint = st.checkbox("Fingerprint plot (plotFingerprint)",
                                  value=True, key="bqc_mod_fingerprint",
                                  help="Draws fingerprint plots to evaluate IP efficiency.")
    mod_frip = st.checkbox("FRiP score", value=True, key="bqc_mod_frip",
                           help="Fraction of Reads in Peaks -- proportion of reads within peak regions. "
                                "Requires a peak file.")

    # --- Output dir ---
    save_dir = None
    if bam_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(bam_paths[0]) if bam_paths else JOBS_DIR
        save_dir = st.text_input("Save to",
                                 value=os.path.join(default_parent, "bam_qc_output"),
                                 key="bqc_save_dir")

    # --- Submit ---
    if st.button("Run BAM QC", type="primary"):
        if not bam_mode:
            st.error("Please select BAM files.")
        else:
            # Prepare upload dir if needed
            upload_dir = None
            if bam_mode == "upload" or peak_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Handle BAM files
            if bam_mode == "upload":
                b_paths = []
                for uf in bam_uploaded:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    b_paths.append(p)
            else:
                b_paths = bam_paths

            # Handle peak file
            p_path = None
            if peak_mode == "upload":
                p_path = os.path.join(upload_dir, peak_uploaded.name)
                with open(p_path, "wb") as f:
                    f.write(peak_uploaded.getvalue())
            elif peak_mode == "server":
                p_path = peak_path

            if not save_dir:
                save_dir = os.path.join(upload_dir or JOBS_DIR, "bam_qc_output")

            # Build modules list
            modules = []
            if mod_flagstat:
                modules.append("flagstat")
            if mod_fragment:
                modules.append("fragment_size")
            if mod_fingerprint:
                modules.append("fingerprint")
            if mod_frip:
                modules.append("frip")

            if mod_frip and not p_path:
                st.warning("A peak file is required to calculate FRiP. "
                           "Continuing without peak file.")

            config = {
                "input_mode": bam_mode,
                "bam_files": b_paths,
                "peak_file": p_path,
                "save_dir": save_dir,
                "genome": genome,
                "modules": modules,
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}, "
                       f"{len(b_paths)} BAM files). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")


# =====================================================================
#  Tab 2: Job Monitor
# =====================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Cleanup jobs older than 7 days
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="bqc_auto_refresh")
    if st.button("Refresh", key="bqc_refresh"):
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
                n_bams = len(c.get("bam_files", []))
                mods = ", ".join(c.get("modules", []))
                st.markdown(f"{n_bams} BAMs [{mods}]")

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
                    per_sample = s.get("per_sample", [])
                    if per_sample:
                        # Display as table
                        import pandas as pd
                        df = pd.DataFrame(per_sample)
                        st.dataframe(df, use_container_width=True)

                    # Show QC images
                    qc = s.get("qc_summary", {})
                    frag = qc.get("fragment_size", {})
                    if frag.get("png") and os.path.isfile(frag["png"]):
                        st.image(frag["png"], caption="Fragment Size Distribution")
                    fp = qc.get("fingerprint", {})
                    if fp.get("png") and os.path.isfile(fp["png"]):
                        st.image(fp["png"], caption="Fingerprint Plot")

                    # Download ZIP
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_bqc_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"bqc_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
