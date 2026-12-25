"""
Differential Binding Analysis (with replicates)
-- csaw (sliding window + edgeR QL) / MAnorm2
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
from helper_func import server_file_browser, server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "diff_peaks_rep_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "diff_peaks_replicated_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
NGS_ROOT_DIR = os.environ.get("NGS_DATA_DIR", os.path.expanduser("~/ngs_data"))

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

MODE_LABELS = {
    "csaw": "csaw (sliding window + edgeR QL)",
    "manorm2": "MAnorm2 (ChIP-seq normalization)",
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
            jobs.append(
                {
                    "name": name,
                    "dir": jd,
                    "status": load_job_status(jd),
                    "config": load_job_config(jd),
                }
            )
    jobs.sort(key=lambda x: x["name"], reverse=True)
    return jobs


def submit_job(config):
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    config["job_id"] = job_id
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump(
            {
                "status": "queued",
                "step": "Waiting to start",
                "progress_pct": 0,
                "started_at": None,
                "finished_at": None,
                "error": None,
            },
            f,
            indent=2,
        )

    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    extra_paths = [
        os.path.join(_HOME, "bin"),
        os.path.join(_HOME, "Programs", "NGStools"),
        os.path.join(_HOME, "Programs", "scripts"),
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get(
        "PATH", ""
    )
    subprocess.Popen(
        detached_prefix("diff-peaks-replicated") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Common: BAM selection + group assignment UI
# =============================================================================


def bam_group_selector(key_prefix, need_peaks=False):
    """Select BAM files and assign groups.
    If need_peaks=True, also select a peak file for each BAM.
    Returns: (bam_files, groups, sample_names, peak_files or None)
    """
    st.markdown("#### BAM files")
    bam_files = server_file_tree_browser(
        label="Select BAM files (all conditions)",
        file_extensions=(".bam",),
        key_prefix=f"{key_prefix}_bam",
    )

    if not bam_files:
        return None, None, None, None

    st.markdown(f"**{len(bam_files)} BAM files selected**")

    # Sample names and group assignment
    import pandas as pd

    sample_names = [
        os.path.basename(b).replace(".bam", "") for b in bam_files
    ]

    # Auto-detect group names by removing trailing numbers
    import re
    auto_groups = [re.sub(r'[_\-]?\d+$', '', n) for n in sample_names]

    df_assign = pd.DataFrame(
        {"Sample": sample_names, "Group": auto_groups},
    )

    st.markdown("#### Group assignment")
    st.caption("Edit the Group column to assign conditions")
    edited_df = st.data_editor(
        df_assign,
        use_container_width=True,
        key=f"{key_prefix}_groups",
        disabled=["Sample"],
    )

    groups = edited_df["Group"].tolist()
    sample_names = edited_df["Sample"].tolist()

    # Validate: need at least 2 groups
    unique_groups = list(dict.fromkeys(groups))
    if len(unique_groups) < 2:
        st.warning("At least 2 groups are required for comparison.")
        return None, None, None, None

    # Show group summary
    for g in unique_groups:
        n = groups.count(g)
        st.caption(f"  {g}: {n} samples")

    # Peak files (for MAnorm2)
    peak_files = None
    if need_peaks:
        st.markdown("#### Peak files (per sample)")
        st.caption(
            "Select a peak file for each BAM. "
            "The order must match the BAM files."
        )
        peak_files = server_file_tree_browser(
            label="Select peak files (same order as BAMs)",
            file_extensions=(".bed", ".narrowPeak", ".broadPeak"),
            key_prefix=f"{key_prefix}_peaks",
        )
        if peak_files and len(peak_files) != len(bam_files):
            st.error(
                f"Peak files ({len(peak_files)}) must match "
                f"BAM files ({len(bam_files)})."
            )
            return None, None, None, None

    return bam_files, groups, sample_names, peak_files


# =============================================================================
#  Main UI
# =============================================================================

st.title("Differential Binding Analysis (with replicates)")
st.markdown(
    "Differential binding analysis with replicates.\n\n"
    "- **csaw**: sliding window + edgeR QL (peak-free approach)\n"
    "- **MAnorm2**: ChIP-seq-specific normalization + group comparison"
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    mode = st.radio(
        "##### Analysis method",
        list(MODE_LABELS.keys()),
        format_func=lambda x: MODE_LABELS[x],
        horizontal=True,
        key="dpr_mode",
    )

    st.markdown("---")

    # =================================================================
    #  Mode 1: csaw
    # =================================================================
    if mode == "csaw":
        st.markdown(
            "csaw: Scans the entire genome with sliding windows and "
            "detects differential binding via edgeR QL (Lun & Smyth 2016).\n\n"
            "**No peak calling required.** Only BAM files and group assignments are needed."
        )

        bam_files, groups, sample_names, _ = bam_group_selector(
            "dpr_csaw", need_peaks=False
        )

        st.markdown("#### Parameters")
        col1, col2 = st.columns(2)
        with col1:
            window_width = st.number_input(
                "Window width (bp)",
                value=150, min_value=10, step=50,
                key="dpr_csaw_ww",
                help="Sliding window width. 150bp for TF, 500-1000bp for histone marks",
            )
            window_spacing = st.number_input(
                "Window spacing (bp)",
                value=50, min_value=10, step=10,
                key="dpr_csaw_ws",
            )
            filter_count = st.number_input(
                "Min average count for filtering",
                value=20, min_value=1, step=5,
                key="dpr_csaw_fc",
                help="Windows with average count below this are filtered out",
            )
        with col2:
            merge_tol = st.number_input(
                "Merge tolerance (bp)",
                value=500, min_value=0, step=100,
                key="dpr_csaw_mt",
                help="Merge significant windows within this distance",
            )
            fdr = st.number_input(
                "FDR threshold",
                value=0.05, min_value=0.0, max_value=1.0,
                step=0.01, format="%.3f",
                key="dpr_csaw_fdr",
            )
            norm_method = st.selectbox(
                "Normalization",
                ["TMM", "loess", "none"],
                key="dpr_csaw_norm",
                help="TMM: composition bias correction (recommended). "
                "loess: smooth normalization. none: library size only.",
            )

        pe_mode = st.selectbox(
            "Read mode",
            ["both", "none"],
            format_func=lambda x: {
                "both": "Paired-end (pe='both')",
                "none": "Single-end (pe='none')",
            }[x],
            key="dpr_csaw_pe",
        )

        # Blacklist
        st.markdown("#### Blacklist (optional)")
        _BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
        bl_options = ["None"]
        bl_files_map = {}
        if os.path.isdir(_BL_DIR):
            for f in sorted(os.listdir(_BL_DIR)):
                if f.endswith(".bed") and "greenlist" not in f:
                    bl_options.append(f)
                    bl_files_map[f] = os.path.join(_BL_DIR, f)

        bl_choice = st.selectbox(
            "Built-in blacklist", bl_options, key="dpr_csaw_bl"
        )
        blacklist_path = bl_files_map.get(bl_choice)

        if not blacklist_path:
            custom_bl = server_file_browser(
                label="Or select custom blacklist BED",
                file_extensions=(".bed",),
                key_prefix="dpr_csaw_cbl",
                multiple=False,
            )
            if custom_bl:
                blacklist_path = custom_bl

        # Save dir
        save_dir = None
        if bam_files:
            default_dir = os.path.join(
                os.path.dirname(bam_files[0]), "csaw_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dpr_csaw_save"
            )

        if st.button("Run csaw", type="primary", key="dpr_csaw_run"):
            if not bam_files or not groups:
                st.error("BAM files and group assignment are required.")
            else:
                config = {
                    "analysis_mode": "csaw",
                    "bam_files": bam_files,
                    "groups": groups,
                    "sample_names": sample_names,
                    "window_width": window_width,
                    "window_spacing": window_spacing,
                    "filter_count": filter_count,
                    "merge_tol": merge_tol,
                    "fdr_threshold": fdr,
                    "norm_method": norm_method,
                    "pe_mode": pe_mode,
                    "blacklist_path": blacklist_path,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "csaw_output"
                    ),
                }
                job_id = submit_job(config)
                st.success(
                    f"Job submitted (ID: {job_id}). "
                    "Check progress in the Job Monitor tab."
                )

    # =================================================================
    #  Mode 2: MAnorm2
    # =================================================================
    elif mode == "manorm2":
        st.markdown(
            "MAnorm2: ChIP-seq-specific normalization + group comparison "
            "(Tu et al. 2021).\n\n"
            "**Requires a peak file for each sample.** "
            "Effective when global variability or S/N differs between groups."
        )

        bam_files, groups, sample_names, peak_files = bam_group_selector(
            "dpr_mn2", need_peaks=True
        )

        st.markdown("#### Parameters")
        col1, col2 = st.columns(2)
        with col1:
            fdr = st.number_input(
                "FDR threshold",
                value=0.05, min_value=0.0, max_value=1.0,
                step=0.01, format="%.3f",
                key="dpr_mn2_fdr",
            )
        with col2:
            mn2_norm = st.selectbox(
                "Normalization method",
                ["MAfit", "quantile", "none"],
                key="dpr_mn2_norm",
                help="MAfit: MA-plot based (recommended for ChIP-seq). "
                "quantile: quantile normalization. none: no normalization.",
            )

        save_dir = None
        if bam_files:
            default_dir = os.path.join(
                os.path.dirname(bam_files[0]), "manorm2_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dpr_mn2_save"
            )

        if st.button("Run MAnorm2", type="primary", key="dpr_mn2_run"):
            if not bam_files or not groups:
                st.error("BAM files and group assignment are required.")
            elif not peak_files:
                st.error("Peak files for each sample are required.")
            else:
                config = {
                    "analysis_mode": "manorm2",
                    "bam_files": bam_files,
                    "groups": groups,
                    "sample_names": sample_names,
                    "peak_files": peak_files,
                    "fdr_threshold": fdr,
                    "manorm2_norm": mn2_norm,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "manorm2_output"
                    ),
                }
                job_id = submit_job(config)
                st.success(
                    f"Job submitted (ID: {job_id}). "
                    "Check progress in the Job Monitor tab."
                )


# =====================================================================
#  Tab 2: Job Monitor
# =====================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox(
        "Auto-refresh (10 sec)", value=False, key="dpr_auto_refresh"
    )
    if st.button("Refresh", key="dpr_refresh"):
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
                mode_label = MODE_LABELS.get(
                    c.get("analysis_mode", ""), "?"
                )
                n_samples = len(c.get("bam_files", []))
                st.markdown(f"[{mode_label}] {n_samples} samples")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(
                    f"**Started:** {s.get('started_at', 'Not yet')}"
                )
                st.markdown(
                    f"**Finished:** {s.get('finished_at', 'Not yet')}"
                )
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                # Show groups
                grps = c.get("groups", [])
                names = c.get("sample_names", [])
                if grps and names:
                    st.caption(
                        "Samples: "
                        + ", ".join(
                            f"{n} ({g})" for n, g in zip(names, grps)
                        )
                    )

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if s.get("results"):
                    st.json(s["results"])

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_dpr_{job['name']}",
                            )
                    st.info(
                        f"Results saved to `{c.get('save_dir', '')}`"
                    )

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button(
                        "Show log", key=f"dpr_log_{job['name']}"
                    ):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = (
                                lines[-80:] if len(lines) > 80 else lines
                            )
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
