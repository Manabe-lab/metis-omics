"""
IDR Analysis -- Irreproducible Discovery Rate for evaluating peak reproducibility between replicates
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
from helper_func import server_file_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "idr_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "idr_worker.py")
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
    extra_paths = [os.path.join(_HOME, "anaconda3", "envs", "idr", "bin"),
                   os.path.join(_HOME, "bin"),
                   os.path.join(_HOME, "Programs", "NGStools"),
                   os.path.join(_HOME, "Programs", "scripts"),
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("idr-analysis") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("IDR Analysis")
st.caption("Irreproducible Discovery Rate -- evaluate peak reproducibility between replicates")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    st.markdown(
        "Input peak files from 2 replicates to calculate IDR. "
        "Peaks below the IDR threshold are high-confidence reproducible peaks."
    )

    with st.expander("About supported peak callers"):
        st.markdown("""
IDR requires **ranking by signal intensity or score** of peaks.
Output from peak callers without score columns cannot be used directly.

| Peak caller | Output format | IDR compatible | Notes |
|---|---|---|---|
| **MACS3** | narrowPeak / broadPeak | Yes | Has signalValue, pValue, qValue. **Recommended** |
| **Homer** | BED (with score) | Yes | findPeaks peak score (column 5) can be used |
| **SEACR** | BED6 | Yes | Total signal (column 5) can be used |
| **LanceOtron** | BED (with score) | Yes | ML probability score can be used |
| **Omnipeak** | narrowPeak | Yes | Has signalValue |
| **Summit** | BED7 | Yes | Has signal(max), pval(min). Use `--rank score` |
| **GoPeaks** | BED (4 columns) | No | No score column. Cannot rank |

**Workaround for GoPeaks:**
- Run MACS3 or Summit on the same BAM to get score-containing peaks, and use those for IDR
- Use GoPeaks output as `--peak-list` (coordinate reference), with scores from another tool
""")

    # --- Replicate 1 ---
    st.markdown("#### Replicate 1")
    rep1_uploaded = st.file_uploader(
        "Upload replicate 1 peak file",
        type=["narrowPeak", "broadPeak", "bed"],
        key="idr_rep1_upload")

    if rep1_uploaded:
        rep1_mode = "upload"
    else:
        rep1_path = server_file_browser(
            label="Or select from server",
            file_extensions=('.narrowPeak', '.broadPeak', '.bed'),
            key_prefix="idr_rep1",
            multiple=False,
        )
        rep1_mode = "server" if rep1_path else None

    # --- Replicate 2 ---
    st.markdown("#### Replicate 2")
    rep2_uploaded = st.file_uploader(
        "Upload replicate 2 peak file",
        type=["narrowPeak", "broadPeak", "bed"],
        key="idr_rep2_upload")

    if rep2_uploaded:
        rep2_mode = "upload"
    else:
        rep2_path = server_file_browser(
            label="Or select from server",
            file_extensions=('.narrowPeak', '.broadPeak', '.bed'),
            key_prefix="idr_rep2",
            multiple=False,
        )
        rep2_mode = "server" if rep2_path else None

    # --- Peak list (optional) ---
    st.markdown("---")
    st.markdown("#### Peak List (optional)")
    with st.expander("What is Peak List?"):
        st.markdown("""
When **`--peak-list`** is specified, IDR evaluates replicate signals based on
**the coordinates in the specified peak list** instead of merging replicate peaks.

**Usage example:**
1. Create a consensus / HMM / CCF universe using metis **Peak Merger**
2. Specify that output BED as the `Peak List`
3. IDR evaluates reproducibility between replicates at those coordinates

**Benefits:**
- Combine Peak Merger's precise boundary estimation (HMM, CCF) with IDR
- Use a consensus built from 3+ replicates as the reference
- Unified coordinates simplify downstream analysis

**When not specified:** IDR automatically merges using overlap between replicates (default behavior)
""")
    peak_list_uploaded = st.file_uploader(
        "Upload peak list file",
        type=["narrowPeak", "broadPeak", "bed"],
        key="idr_peaklist_upload")

    if peak_list_uploaded:
        peak_list_mode = "upload"
    else:
        peak_list_path = server_file_browser(
            label="Or select peak list from server",
            file_extensions=('.narrowPeak', '.broadPeak', '.bed'),
            key_prefix="idr_peaklist",
            multiple=False,
        )
        peak_list_mode = "server" if peak_list_path else None

    # --- Parameters ---
    st.markdown("---")
    st.markdown("#### Parameters")

    col1, col2 = st.columns(2)
    with col1:
        idr_thresh = st.number_input("IDR threshold", value=0.05,
                                     min_value=0.001, max_value=1.0,
                                     step=0.01, format="%.3f",
                                     key="idr_thresh",
                                     help="Report peaks with IDR < threshold. ENCODE recommends 0.05.")
        rank_method = st.selectbox("Rank method", ["signal.value", "p.value", "q.value"],
                                   key="idr_rank",
                                   help="Column used for ranking peaks.")
    with col2:
        peak_merge = st.selectbox("Peak merge method", ["sum", "avg", "min", "max"],
                                  key="idr_merge",
                                  help="Method for merging overlapping peaks. "
                                       "Ignored when Peak List is specified.")
        input_file_type = st.selectbox("Input file type",
                                       ["auto-detect", "narrowPeak", "broadPeak", "bed"],
                                       key="idr_filetype",
                                       help="Auto-detect determines type from file extension.")
    do_plot = st.checkbox("Generate IDR plot", value=True, key="idr_plot")

    # --- Output dir ---
    save_dir = None
    if rep1_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(rep1_path) if rep1_path else JOBS_DIR
        save_dir = st.text_input("Save to",
                                 value=os.path.join(default_parent, "idr_output"),
                                 key="idr_save_dir")

    # --- Submit ---
    if st.button("Run IDR", type="primary"):
        if not rep1_mode or not rep2_mode:
            st.error("Please select peak files for both replicates.")
        else:
            upload_dir = None
            needs_upload = (rep1_mode == "upload" or rep2_mode == "upload"
                            or peak_list_mode == "upload")
            if needs_upload:
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Handle rep1
            if rep1_mode == "upload":
                r1_path = os.path.join(upload_dir, rep1_uploaded.name)
                with open(r1_path, "wb") as f:
                    f.write(rep1_uploaded.getvalue())
            else:
                r1_path = rep1_path

            # Handle rep2
            if rep2_mode == "upload":
                r2_path = os.path.join(upload_dir, rep2_uploaded.name)
                with open(r2_path, "wb") as f:
                    f.write(rep2_uploaded.getvalue())
            else:
                r2_path = rep2_path

            # Handle peak list
            pl_path = None
            if peak_list_mode == "upload":
                pl_path = os.path.join(upload_dir, peak_list_uploaded.name)
                with open(pl_path, "wb") as f:
                    f.write(peak_list_uploaded.getvalue())
            elif peak_list_mode == "server":
                pl_path = peak_list_path

            if not save_dir:
                save_dir = os.path.join(upload_dir or JOBS_DIR, "idr_output")

            # Auto-detect file type
            ft = input_file_type
            if ft == "auto-detect":
                ft = None  # Worker will auto-detect

            config = {
                "input_mode": rep1_mode,
                "rep1_file": r1_path,
                "rep2_file": r2_path,
                "peak_list_file": pl_path,
                "save_dir": save_dir,
                "idr_opts": {
                    "idr_thresh": idr_thresh,
                    "rank": rank_method,
                    "peak_merge_method": peak_merge,
                    "input_file_type": ft,
                    "plot": do_plot,
                },
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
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
                               key="idr_auto_refresh")
    if st.button("Refresh", key="idr_refresh"):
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
                r1 = os.path.basename(c.get("rep1_file", "?"))
                r2 = os.path.basename(c.get("rep2_file", "?"))
                st.markdown(f"{r1} vs {r2}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                opts = c.get("idr_opts", {})
                st.markdown(f"**IDR threshold:** {opts.get('idr_thresh', '?')}")
                st.markdown(f"**Rank:** {opts.get('rank', '?')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if s.get("idr_stderr"):
                    with st.expander("IDR Log"):
                        st.code(s["idr_stderr"], language="text")

                if status_str == "done":
                    rep1_pk = s.get("rep1_peaks", "?")
                    rep2_pk = s.get("rep2_peaks", "?")
                    passed = s.get("passed_peaks", 0)
                    thresh = s.get("idr_threshold", 0.05)
                    st.success(
                        f"Rep1: {rep1_pk} peaks, Rep2: {rep2_pk} peaks  \n"
                        f"**Peaks passing IDR < {thresh}: {passed}**"
                    )

                    # Show IDR plot
                    plot_file = s.get("plot_file")
                    if plot_file and os.path.isfile(plot_file):
                        st.image(plot_file, caption="IDR Plot")

                    # Download ZIP
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_idr_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"idr_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
