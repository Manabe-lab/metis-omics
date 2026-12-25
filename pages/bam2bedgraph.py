"""
BAM to bigWig/bedgraph Converter — Smoothing and normalization via deepTools bamCoverage

- bamCoverage --smoothLength for smoothing
- CPM / RPGC / Greenlist normalization
- Blacklist exclusion
- bigWig output (+ optional bedgraph)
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
from helper_func import server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bam2bedgraph_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "bam2bedgraph_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

GENOME_OPTIONS = ["mm10", "mm39", "hg38"]


# =============================================================================
#  Job Management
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
    config["save_dir"] = os.path.join(job_dir, "output")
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
    extra_paths = [
        os.path.join(_HOME, "bin"),
        os.path.join(_HOME, "Programs", "NGStools"),
        os.path.join(_HOME, "Programs", "scripts"),
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("bam2bedgraph") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("BAM to bigWig / bedgraph")
st.markdown(
    "BAM to bigWig / bedgraph conversion using deepTools `bamCoverage`\n\n"
    "- **bigWig** -- Lanceotron peak calling, IGV visualization (smoothed)\n"
    "- **bedgraph** -- SEACR peak calling"
)

tab_run, tab_monitor = st.tabs(["Convert", "Job Monitor"])

with tab_run:
    # --- BAM files ---
    st.markdown("#### BAM files")
    bam_files = server_file_tree_browser(
        label="Select BAM files",
        file_extensions=('.bam',),
        key_prefix="b2bw",
    )
    if not bam_files:
        bam_files = []

    st.markdown("---")

    # --- Genome ---
    genome = st.selectbox("Genome", GENOME_OPTIONS, index=0, key="b2bw_genome")

    # --- Options ---
    st.markdown("#### Options")

    col1, col2 = st.columns(2)

    with col1:
        bin_size = st.number_input(
            "Bin size (bp)", min_value=1, max_value=500,
            value=25, step=5, key="b2bw_bin",
            help="Resolution for coverage calculation")

        frag_auto = st.checkbox("Auto fragment length", value=True,
                                key="b2bw_frag_auto",
                                help="PE: uses actual fragment size. "
                                     "SE: uses read length as-is")
        if frag_auto:
            extend_reads = None
        else:
            extend_reads = st.number_input(
                "Fragment length",
                min_value=0, max_value=1000, value=150, step=10,
                key="b2bw_fraglen",
                help="0 = no extension (ATAC-seq)")

    with col2:
        output_bedgraph = st.checkbox("Output bedgraph.gz (for SEACR)",
                                      value=True, key="b2bw_bedgraph")
        use_blacklist = st.checkbox("Exclude blacklist regions",
                                    value=True, key="b2bw_blacklist")

    # --- Smoothing ---
    st.markdown("---")
    use_smoothing = st.checkbox(
        "Enable smoothing / normalization",
        value=False, key="b2bw_use_smoothing",
        help="Recommended for visualization bigWig. Turn OFF for peak calling input")

    if use_smoothing:
        sm_col1, sm_col2 = st.columns(2)
        with sm_col1:
            smooth_length = st.number_input(
                "Smooth length (bp)", min_value=0, max_value=1000,
                value=75, step=25, key="b2bw_smooth",
                help="Smoothing window. 3-5x the bin size is recommended")
        with sm_col2:
            normalize = st.selectbox(
                "Normalization",
                ["CPM", "RPGC", "Greenlist", "None (raw)"],
                index=0, key="b2bw_norm",
                help="CPM: Counts Per Million, "
                     "RPGC: 1x genome coverage, "
                     "Greenlist: Normalize by CUT&RUN greenlist regions "
                     "(Reske et al. 2024)")

            if normalize == "Greenlist":
                st.info("Greenlist normalization: calculates scale factors based on "
                        "read counts in greenlist regions for between-sample normalization. "
                        "Recommended for CUT&RUN (no spike-in required)")
    else:
        smooth_length = 0
        normalize = "None (raw)"

    # Advanced
    with st.expander("Advanced options"):
        threads = st.number_input(
            "Threads", min_value=1, max_value=32,
            value=4, step=1, key="b2bw_threads")

    # --- Submit ---
    if st.button("Convert", type="primary", key="b2bw_run"):
        if not bam_files:
            st.error("Please select BAM files.")
        else:
            norm_val = normalize.lower()
            if norm_val.startswith("none"):
                norm_val = "none"
            elif norm_val == "greenlist":
                norm_val = "greenlist"

            config = {
                "input_files": bam_files,
                "genome": genome,
                "options": {
                    "bin_size": bin_size,
                    "smooth_length": smooth_length if smooth_length > 0 else None,
                    "normalize": norm_val,
                    "extend_reads": extend_reads,
                    "blacklist": use_blacklist,
                    "output_bedgraph": output_bedgraph,
                    "threads": threads,
                },
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing will continue even if you close the browser.")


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
                               key="b2bw_auto_refresh")
    if st.button("Refresh", key="b2bw_refresh"):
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
                n = len(c.get("input_files", []))
                norm = c.get("options", {}).get("normalize", "?")
                st.markdown(f"{n} files / {norm}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")

                opts = c.get("options", {})
                st.markdown(f"**Bin size:** {opts.get('bin_size', '?')} bp "
                            f"| **Smooth:** {opts.get('smooth_length', 'off')} bp "
                            f"| **Norm:** {opts.get('normalize', '?')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")
                if s.get("errors"):
                    for err in s["errors"]:
                        st.warning(err)

                if status_str == "done":
                    out_files = s.get("output_files", [])
                    if out_files:
                        st.markdown("**Output files:**")
                        for fp in out_files:
                            st.markdown(f"- `{os.path.basename(fp)}`")

                        # Download individual files
                        for fp in out_files:
                            if os.path.isfile(fp):
                                fname = os.path.basename(fp)
                                with open(fp, "rb") as fh:
                                    st.download_button(
                                        f"Download {fname}",
                                        data=fh,
                                        file_name=fname,
                                        key=f"dl_{job['name']}_{fname}",
                                    )

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"b2bw_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
