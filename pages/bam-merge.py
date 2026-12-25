"""
BAM File Merger — runs sambamba merge + sort + index as a background job
"""

import streamlit as st
import os
import json
import time
import re
import shutil
import subprocess
from metis_detach import detached_prefix
import multiprocessing
import zipfile
from pathlib import Path
from datetime import datetime
from helper_func import server_file_tree_browser, server_folder_saver

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "bammerge_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "bammerge_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}


# =============================================================================
#  Utilities
# =============================================================================

def generate_output_filename(input_filenames):
    """Generate an output filename automatically from the input filenames."""
    basenames = [os.path.splitext(os.path.basename(f))[0] for f in input_filenames]
    common_prefix = os.path.commonprefix(basenames)
    common_suffix = os.path.commonprefix([n[::-1] for n in basenames])[::-1]

    different_parts = []
    for bn in basenames:
        dp = bn[len(common_prefix):len(bn) - len(common_suffix) if common_suffix else None]
        dp = re.sub(r'[^\w\-]', '_', dp)
        if dp:
            different_parts.append(dp)

    if different_parts:
        result = f"{common_prefix}{'_'.join(different_parts)}{common_suffix}_merged.bam"
    else:
        result = f"{common_prefix}{common_suffix}_merged.bam"
    return re.sub(r'_{2,}', '_', result)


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
        detached_prefix("bam-merge") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

def main():
    st.title("BAM File Merger and Sorter")

    tab_merge, tab_monitor = st.tabs(["Merge", "Job Monitor"])

    # =====================================================================
    #  Tab 1: Merge
    #  Wrapped in a fragment: reruns caused by checking/expanding the tree
    #  are confined to this block
    # =====================================================================
    @st.fragment
    def _merge_fragment():
        # --- Input ---
        uploaded_files = st.file_uploader(
            "Upload BAM files", type="bam", accept_multiple_files=True,
            key="bam_merge_upload",
        )

        selected_files = []
        if uploaded_files:
            input_mode = "upload"
            st.info(f"{len(uploaded_files)} files uploaded")
        else:
            st.markdown("---")
            selected_files = server_file_tree_browser(
                label="Select BAM files from server",
                file_extensions=('.bam',),
                key_prefix="bam_merge",
            )
            input_mode = "server" if selected_files else None

        if not input_mode:
            return

        # --- Output ---
        files_for_name = ([f.name for f in uploaded_files] if input_mode == "upload"
                          else selected_files)
        default_outname = generate_output_filename(files_for_name)

        save_dir = None
        if input_mode == "server":
            st.markdown("---")
            default_parent = os.path.dirname(selected_files[0])
            save_dir = st.text_input(
                "Save to",
                value=os.path.join(default_parent, "merged_bam"),
                key="bam_merge_save_dir",
            )

        output_filename = st.text_input("Output filename", value=default_outname,
                                        key="bam_merge_outname")

        # --- Settings ---
        max_threads = multiprocessing.cpu_count()
        threads = st.slider("Number of threads", min_value=1,
                            max_value=max_threads, value=max_threads // 2)
        mark_duplicates = st.checkbox(
            "Mark duplicates after merge (sambamba markdup)",
            value=True, key="bam_merge_markdup",
            help="If the same library was sequenced multiple times, "
                 "duplicates across runs need to be marked after merging.")

        # --- Submit ---
        if st.button("Merge BAM files", type="primary"):
            if input_mode == "server":
                config = {
                    "input_mode": "server",
                    "input_files": selected_files,
                    "save_dir": save_dir,
                    "output_filename": output_filename,
                    "threads": threads,
                    "mark_duplicates": mark_duplicates,
                }
            else:
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)
                input_paths = []
                for uf in uploaded_files:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    input_paths.append(p)
                out_dir = os.path.join(upload_dir, "merged")
                config = {
                    "input_mode": "upload",
                    "input_files": input_paths,
                    "save_dir": out_dir,
                    "output_filename": output_filename,
                    "threads": threads,
                    "mark_duplicates": mark_duplicates,
                    "upload_dir": upload_dir,
                }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")

    with tab_merge:
        _merge_fragment()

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
                                   key="bammerge_auto_refresh")
        if st.button("Refresh", key="bammerge_refresh"):
            st.rerun()

        @st.fragment(run_every=10 if auto_refresh else None)
        def _monitor_fragment():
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
                    st.markdown(f"**Job {job['name']}**")
                with col_status:
                    st.markdown(f":{color}[{status_str.upper()}]")
                with col_info:
                    n = len(c.get("input_files", []))
                    st.markdown(f"{c.get('input_mode', '?')} / {n} files → "
                                f"{c.get('output_filename', '?')}")

                progress = s.get("progress_pct", 0) / 100
                st.progress(progress, text=s.get("step", ""))

                with st.expander("Details"):
                    st.markdown(f"**Created:** {c.get('created_at', '?')}")
                    st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                    st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                    st.markdown(f"**Threads:** {c.get('threads', '?')}")
                    st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                    if s.get("error"):
                        st.error(f"Error: {s['error']}")

                    if status_str == "done":
                        out_files = s.get("output_files", [])
                        if out_files:
                            st.success(f"Output: `{c.get('save_dir', '')}`")

                        if c.get("input_mode") == "upload" and out_files:
                            existing = [f for f in out_files if os.path.isfile(f)]
                            if existing:
                                st.markdown("---")
                                out_method = st.radio(
                                    "Output method",
                                    ["Download ZIP", "Save to folder"],
                                    key=f"bammerge_out_{job['name']}",
                                    horizontal=True,
                                )
                                if out_method == "Download ZIP":
                                    zip_path = os.path.join(
                                        c.get("upload_dir", "/tmp"),
                                        "merged_bam.zip")
                                    with zipfile.ZipFile(zip_path, 'w',
                                                         zipfile.ZIP_DEFLATED) as zf:
                                        for fp in existing:
                                            zf.write(fp, os.path.basename(fp))
                                    with open(zip_path, "rb") as fh:
                                        st.download_button(
                                            "Download merged BAM (ZIP)",
                                            data=fh,
                                            file_name="merged_bam.zip",
                                            mime="application/zip",
                                            key=f"dl_{job['name']}",
                                        )
                                else:
                                    server_folder_saver(
                                        [(os.path.basename(fp), fp)
                                         for fp in existing],
                                        key_prefix=f"bammerge_sv_{job['name']}",
                                    )

                    log_path = os.path.join(job["dir"], "pipeline.log")
                    if os.path.exists(log_path):
                        if st.button("Show log", key=f"bammerge_log_{job['name']}"):
                            with open(log_path) as f:
                                lines = f.readlines()
                                tail = lines[-80:] if len(lines) > 80 else lines
                                st.code("".join(tail), language="text")

                st.markdown("---")

        _monitor_fragment()


if __name__ == "__main__":
    main()
