"""
ChIP-Atlas Enrichment — occupancy enrichment from public ChIP-seq data

Overlaps input peaks (foreground) with every TF ChIP-seq experiment in
ChIP-Atlas and ranks TFs by Fisher's exact test — i.e. "which TFs are
actually bound in these regions". This gives occupancy evidence that is
independent of motif enrichment (sequence-based evidence).
"""

import streamlit as st
import os
import sys
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
from pathlib import Path
from datetime import datetime

import pandas as pd

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _STREAMLIT_DIR)

from helper_func import server_file_browser
from motif_lib.chipatlas import db_available

_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "chipatlas_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "chipatlas_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin",
                           "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {"queued": "gray", "processing": "orange",
                 "done": "green", "error": "red"}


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
        if os.path.isdir(jd) and os.path.isfile(
                os.path.join(jd, "config.json")):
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
    env["PATH"] = os.pathsep.join(
        [os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    ) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(detached_prefix("chipatlas-enrichment") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
                     stdout=log_file, stderr=subprocess.STDOUT,
                     start_new_session=True, env=env)
    return job_id


def _save_uploaded(uploaded, updir):
    fp = os.path.join(updir, uploaded.name)
    with open(fp, "wb") as f:
        f.write(uploaded.getvalue())
    return fp


# =============================================================================
#  Main
# =============================================================================

st.title("ChIP-Atlas Enrichment")
st.markdown(
    "Overlaps input peaks with **public TF ChIP-seq experiments from ChIP-Atlas** (per SRX) and "
    "ranks TFs by \"which TFs are actually bound in these regions\" using a one-sided "
    "Fisher's exact test + BH correction. This gives **occupancy evidence** that is independent "
    "of motif enrichment (e.g. HOMER; sequence-based evidence).\n\n"
    "**For the background, use all peaks that entered the differential analysis "
    "(or peaks that did not change).** Using a random genome background will always rank "
    "TFs that are generally abundant in open chromatin (PU.1, CTCF, AP-1, etc.) at the top."
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    genome = st.selectbox("Genome", ["mm10", "hg38"], key="ca_genome")
    if not db_available(genome):
        st.error(
            f"The ChIP-Atlas peak DB for {genome} is not set up. "
            f"Admins: run `python3 -c \"from motif_lib.chipatlas import "
            f"preprocess_allpeaks; preprocess_allpeaks('{genome}')\"` "
            f"(requires the allPeaks_light download).")

    st.markdown("#### Foreground peaks (peaks to analyze)")
    st.caption("e.g. peaks that became differentially open, condition-specific peaks")
    fg_uploaded = st.file_uploader(
        "Upload foreground BED",
        type=["bed", "narrowPeak", "broadPeak", "txt"], key="ca_fg_up")
    fg_server = None
    if not fg_uploaded:
        fg_server = server_file_browser(
            label="Or select foreground from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
            key_prefix="ca_fg", multiple=False)

    st.markdown("#### Background peaks (comparison set)")
    st.caption("e.g. all peaks that entered the differential analysis. Peaks overlapping the foreground are excluded automatically")
    bg_uploaded = st.file_uploader(
        "Upload background BED",
        type=["bed", "narrowPeak", "broadPeak", "txt"], key="ca_bg_up")
    bg_server = None
    if not bg_uploaded:
        bg_server = server_file_browser(
            label="Or select background from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
            key_prefix="ca_bg", multiple=False)

    save_dir = None
    if fg_server:
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(os.path.dirname(fg_server),
                               "chipatlas_output"),
            key="ca_save_dir")

    if st.button("Run Enrichment", type="primary", key="ca_run"):
        has_fg = fg_uploaded is not None or fg_server
        has_bg = bg_uploaded is not None or bg_server
        if not has_fg or not has_bg:
            st.error("Please specify both a foreground and a background.")
        elif not db_available(genome):
            st.error("Cannot run — the peak DB is not set up.")
        else:
            updir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
            os.makedirs(updir, exist_ok=True)
            fg_path = (_save_uploaded(fg_uploaded, updir)
                       if fg_uploaded else fg_server)
            bg_path = (_save_uploaded(bg_uploaded, updir)
                       if bg_uploaded else bg_server)
            if not save_dir:
                save_dir = os.path.join(updir, "chipatlas_output")
            config = {"fg_bed": fg_path, "bg_bed": bg_path,
                      "genome": genome, "save_dir": save_dir,
                      "exclude_fg_from_bg": True,
                      "input_mode": "server" if fg_server else "upload"}
            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress and results in the Job Monitor tab.")


with tab_monitor:
    st.subheader("Job Monitor")

    _now = time.time()
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _now - 7 * 86400:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="ca_auto_refresh")
    if st.button("Refresh", key="ca_refresh"):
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
                st.markdown(f"{c.get('genome', '?')} / "
                            f"{os.path.basename(c.get('fg_bed', '?'))}")
            st.progress(s.get("progress_pct", 0) / 100, text=s.get("step", ""))

            with st.expander("Details",
                             expanded=(status_str == "done")):
                st.markdown(f"**Foreground:** "
                            f"`{c.get('fg_bed', '?')}`  \n"
                            f"**Background:** `{c.get('bg_bed', '?')}`  \n"
                            f"**Save dir:** `{c.get('save_dir', '?')}`")
                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    stats = s.get("stats", {})
                    if stats:
                        st.caption(
                            f"fg={stats.get('n_fg')} peaks, "
                            f"control={stats.get('n_ctrl')} peaks, "
                            f"SRX tested={stats.get('n_srx_tested')}")
                    tf_path = s.get("tf_results")
                    if tf_path and os.path.isfile(tf_path):
                        tf_df = pd.read_csv(tf_path, sep="\t")
                        st.markdown("**TF-level ranking** "
                                    "(best SRX per TF, q = BH-FDR)")
                        st.dataframe(tf_df.head(50),
                                     use_container_width=True)
                    srx_path = s.get("srx_results")
                    if srx_path and os.path.isfile(srx_path):
                        with st.expander("SRX-level results (top 100)"):
                            srx_df = pd.read_csv(srx_path, sep="\t")
                            st.dataframe(srx_df.head(100),
                                         use_container_width=True)
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)", data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_ca_{job['name']}")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"ca_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            st.code("".join(lines[-80:]), language="text")
            st.markdown("---")

    _monitor()
