"""
BAM File Sorter — runs sambamba sort as a background job

Input:  upload or server browse
Output: server mode → written directly to save_dir
        upload mode → Download ZIP or Save to folder
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
import multiprocessing
import zipfile
import tempfile
from pathlib import Path
from datetime import datetime
from helper_func import server_file_tree_browser, server_folder_saver

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bamsort_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "bamsort_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "sorting": "orange",
    "done": "green",
    "error": "red",
}


# =============================================================================
#  Job management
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


def submit_job(config):
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    config["job_id"] = job_id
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
    extra_paths = [
        os.path.join(_HOME, "bin"),
        os.path.join(_HOME, "Programs", "NGStools"),
        os.path.join(_HOME, "Programs", "scripts"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("bam-sorter") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

def main():
    st.title("BAM File Sorter")

    tab_sort, tab_monitor = st.tabs(["Sort", "Job Monitor"])

    # =====================================================================
    #  Tab 1: Sort
    # =====================================================================
    with tab_sort:
        # --- Input: Upload or Server browse ---
        uploaded_files = st.file_uploader(
            "Upload BAM files", type="bam", accept_multiple_files=True,
            key="bam_sort_upload",
        )

        if uploaded_files:
            input_mode = "upload"
            st.info(f"{len(uploaded_files)} files uploaded")
        else:
            st.markdown("---")
            selected_files = server_file_tree_browser(
                label="Or select from server",
                file_extensions=('.bam',),
                key_prefix="bam_sort",
            )
            input_mode = "server" if selected_files else None

        if not input_mode:
            return

        # --- Output destination (server mode) ---
        save_dir = None
        if input_mode == "server":
            st.markdown("---")
            default_parent = os.path.dirname(selected_files[0])
            save_dir = st.text_input(
                "Save to",
                value=os.path.join(default_parent, "sorted_bam"),
                key="bam_sort_save_dir",
            )

        # --- Settings ---
        max_threads = multiprocessing.cpu_count()
        threads = st.slider("Number of threads", min_value=1,
                            max_value=max_threads, value=max_threads // 2)

        # --- Submit ---
        if st.button("Sort BAM files", type="primary"):
            if input_mode == "server":
                config = {
                    "input_mode": "server",
                    "input_files": selected_files,
                    "save_dir": save_dir,
                    "threads": threads,
                }
                job_id = submit_job(config)
                st.success(f"Job submitted (ID: {job_id}). "
                           "Check progress in the Job Monitor tab.")
                st.info("Processing continues even if you close the browser.")

            else:
                # Save uploaded files to temp before submitting the job
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)
                input_paths = []
                for uf in uploaded_files:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    input_paths.append(p)

                # Upload mode: write sorted files inside upload_dir too
                out_dir = os.path.join(upload_dir, "sorted")
                config = {
                    "input_mode": "upload",
                    "input_files": input_paths,
                    "save_dir": out_dir,
                    "threads": threads,
                    "upload_dir": upload_dir,
                }
                job_id = submit_job(config)
                st.success(f"Job submitted (ID: {job_id}). "
                           "Check progress in the Job Monitor tab.")
                st.info("Processing continues even if you close the browser.")

    # =====================================================================
    #  Tab 2: Job Monitor
    # =====================================================================
    with tab_monitor:
        st.subheader("Job Monitor")

        # Delete jobs older than 7 days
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
                                   key="bamsort_auto_refresh")

        if st.button("Refresh", key="bamsort_refresh"):
            st.rerun()

        @st.fragment(run_every=10 if auto_refresh else None)
        def _bamsort_monitor_fragment():
            jobs = get_all_jobs()

            if not jobs:
                st.info("No jobs found.")

            for job in jobs:
                s = job["status"]
                c = job["config"]
                status_str = s.get("status", "unknown")
                color = STATUS_COLORS.get(status_str, "gray")

                col_id, col_status, col_info = st.columns([2, 2, 4])
                with col_id:
                    mode = c.get("input_mode", "?")
                    n_files = len(c.get("input_files", []))
                    st.markdown(f"**Job {job['name']}**")
                with col_status:
                    st.markdown(f":{color}[{status_str.upper()}]")
                with col_info:
                    st.markdown(f"{mode} / {n_files} files")

                progress = s.get("progress_pct", 0) / 100
                st.progress(progress, text=s.get("step", ""))

                with st.expander("Details"):
                    st.markdown(f"**Created:** {c.get('created_at', '?')}")
                    st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                    st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                    st.markdown(f"**Threads:** {c.get('threads', '?')}")
                    st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                    # Input file list
                    files = c.get("input_files", [])
                    if files:
                        st.markdown("**Input files:**")
                        for fp in files:
                            st.markdown(f"- `{os.path.basename(fp)}`")

                    if s.get("error"):
                        st.error(f"Error: {s['error']}")

                    if s.get("errors"):
                        for err in s["errors"]:
                            st.warning(err)

                    # On completion: offer download for upload mode
                    if status_str == "done":
                        sorted_files = s.get("sorted_files", [])
                        if sorted_files:
                            st.success(f"Sorted {len(sorted_files)} files → "
                                       f"`{c.get('save_dir', '')}`")

                        if c.get("input_mode") == "upload" and sorted_files:
                            existing = [f for f in sorted_files
                                        if os.path.isfile(f)]
                            if existing:
                                st.markdown("---")
                                output_method = st.radio(
                                    "Output method",
                                    ["Download ZIP", "Save to folder"],
                                    key=f"bamsort_out_{job['name']}",
                                    horizontal=True,
                                )
                                if output_method == "Download ZIP":
                                    zip_path = os.path.join(
                                        c.get("upload_dir", "/tmp"),
                                        "sorted_bam_files.zip")
                                    with zipfile.ZipFile(zip_path, 'w',
                                                         zipfile.ZIP_DEFLATED) as zf:
                                        for fp in existing:
                                            zf.write(fp, os.path.basename(fp))
                                    with open(zip_path, "rb") as fh:
                                        st.download_button(
                                            label="Download sorted BAM files (ZIP)",
                                            data=fh,
                                            file_name="sorted_bam_files.zip",
                                            mime="application/zip",
                                            key=f"dl_zip_{job['name']}",
                                        )
                                else:
                                    server_folder_saver(
                                        [(os.path.basename(fp), fp)
                                         for fp in existing],
                                        key_prefix=f"bamsort_sv_{job['name']}",
                                    )

                    # Log display
                    log_path = os.path.join(job["dir"], "pipeline.log")
                    if os.path.exists(log_path):
                        if st.button("Show log",
                                     key=f"bamsort_log_{job['name']}"):
                            with open(log_path) as f:
                                lines = f.readlines()
                                tail = lines[-80:] if len(lines) > 80 else lines
                                st.code("".join(tail), language="text")

                st.markdown("---")

        _bamsort_monitor_fragment()


if __name__ == "__main__":
    main()
