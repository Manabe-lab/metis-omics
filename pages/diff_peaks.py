"""
Differential Peak Analysis (no replicate)
-- MACS3 bdgdiff / Homer getDifferentialPeaks / MAnorm / Union peak + count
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
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "diff_peaks_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "diff_peaks_worker.py")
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
    "macs3_bdgdiff": "MACS3 bdgdiff",
    "homer_diff": "Homer getDifferentialPeaks",
    "manorm": "MAnorm",
    "union_count": "Union peak + count + FC",
}


# =============================================================================
#  Homer tag directory browser (same pattern as homer-peaks.py)
# =============================================================================


def _find_tag_dirs(path):
    tag_dirs = []
    if not os.path.isdir(path):
        return tag_dirs
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isdir(full) and os.path.isfile(
            os.path.join(full, "tagInfo.txt")
        ):
            tag_dirs.append(name)
    return tag_dirs


def tag_dir_browser(label, key_prefix, multiple=False):
    st.markdown(f"**{label}**")
    nav_key = f"{key_prefix}_td_cur"
    if nav_key not in st.session_state:
        st.session_state[nav_key] = NGS_ROOT_DIR
    cur = st.session_state[nav_key]

    rel = (
        os.path.relpath(cur, NGS_ROOT_DIR)
        if cur.startswith(NGS_ROOT_DIR)
        else cur
    )
    if rel == ".":
        st.caption("NGS data/")
    else:
        st.caption(f"NGS data/{rel}/")

    try:
        all_dirs = sorted(
            [
                d
                for d in os.listdir(cur)
                if os.path.isdir(os.path.join(cur, d)) and not d.startswith(".")
            ]
        )
    except Exception:
        all_dirs = []

    tag_dirs = _find_tag_dirs(cur)
    nav_dirs = [d for d in all_dirs if d not in tag_dirs]

    col_nav, col_open, col_up = st.columns([4, 1, 1])
    with col_nav:
        if nav_dirs:
            selected_nav = st.selectbox(
                "Folder", nav_dirs, key=f"{key_prefix}_td_nav"
            )
        else:
            selected_nav = None
            st.caption("(no subdirectories)")
    with col_open:
        if selected_nav and st.button("Open", key=f"{key_prefix}_td_open"):
            st.session_state[nav_key] = os.path.join(cur, selected_nav)
            st.rerun()
    with col_up:
        if cur != NGS_ROOT_DIR:
            if st.button("Back", key=f"{key_prefix}_td_up"):
                st.session_state[nav_key] = os.path.dirname(cur)
                st.rerun()

    homer_sub = os.path.join(cur, "Homer")
    if os.path.isdir(homer_sub):
        deeper_tags = _find_tag_dirs(homer_sub)
        if deeper_tags:
            st.info(f"Homer/ subfolder: {len(deeper_tags)} tag directories")
            if st.button(
                "Open Homer/", key=f"{key_prefix}_td_open_homer"
            ):
                st.session_state[nav_key] = homer_sub
                st.rerun()

    if tag_dirs:
        st.success(f"{len(tag_dirs)} Homer tag directories found")
        if multiple:
            selected = st.multiselect(
                "Select tag directories",
                tag_dirs,
                key=f"{key_prefix}_td_sel",
            )
            return [os.path.join(cur, d) for d in selected] if selected else []
        else:
            selected = st.selectbox(
                "Select tag directory",
                ["(none)"] + tag_dirs,
                key=f"{key_prefix}_td_sel",
            )
            if selected and selected != "(none)":
                return os.path.join(cur, selected)
            return None
    else:
        st.warning("No Homer tag directories found (looking for tagInfo.txt)")
        return [] if multiple else None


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
        detached_prefix("diff-peaks") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("Differential Binding (no replicate)")
st.markdown(
    "Differential peak detection between 2 conditions without replicates. "
    "Choose from 4 methods."
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])


# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    mode = st.radio(
        "##### Analysis method",
        list(MODE_LABELS.keys()),
        format_func=lambda x: MODE_LABELS[x],
        horizontal=True,
        key="dp_mode",
    )

    st.markdown("---")

    # =================================================================
    #  Mode 1: MACS3 bdgdiff
    # =================================================================
    if mode == "macs3_bdgdiff":
        st.markdown(
            "MACS3 `callpeak -B --SPMR` followed by `bdgdiff` to compare bedGraphs of 2 conditions"
        )

        species = st.selectbox("Species", ["Mouse", "Human"], key="dp_bd_sp")
        genome_size = "mm" if species == "Mouse" else "hs"
        bam_format = st.selectbox(
            "BAM format", ["BAMPE", "BAM"], key="dp_bd_fmt",
            help="Paired-end -> BAMPE, Single-end -> BAM"
        )

        st.markdown("#### Condition 1")
        col1a, col1b = st.columns(2)
        with col1a:
            target1 = server_file_browser(
                label="Target BAM (cond1)",
                file_extensions=(".bam",),
                key_prefix="dp_bd_t1",
                multiple=False,
            )
        with col1b:
            control1 = server_file_browser(
                label="Control BAM (cond1, optional)",
                file_extensions=(".bam",),
                key_prefix="dp_bd_c1",
                multiple=False,
                default_pattern=["IgG", "input"],
            )

        st.markdown("#### Condition 2")
        col2a, col2b = st.columns(2)
        with col2a:
            target2 = server_file_browser(
                label="Target BAM (cond2)",
                file_extensions=(".bam",),
                key_prefix="dp_bd_t2",
                multiple=False,
            )
        with col2b:
            control2 = server_file_browser(
                label="Control BAM (cond2, optional)",
                file_extensions=(".bam",),
                key_prefix="dp_bd_c2",
                multiple=False,
                default_pattern=["IgG", "input"],
            )

        st.markdown("#### Parameters")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            bdg_cutoff = st.number_input(
                "log10LR cutoff (-C)",
                value=3.0, min_value=0.0, step=0.5,
                key="dp_bd_cutoff",
                help="log10 Likelihood Ratio cutoff. Default: 3.0",
            )
        with col_p2:
            bdg_minlen = st.number_input(
                "Min region length (-l)",
                value=200, min_value=10, step=50,
                key="dp_bd_minlen",
            )
        with col_p3:
            bdg_maxgap = st.number_input(
                "Max merge gap (-g)",
                value=100, min_value=0, step=50,
                key="dp_bd_maxgap",
            )

        # Save dir
        save_dir = None
        if target1:
            default_dir = os.path.join(
                os.path.dirname(target1), "bdgdiff_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dp_bd_save"
            )

        if st.button("Run MACS3 bdgdiff", type="primary", key="dp_bd_run"):
            if not target1 or not target2:
                st.error("Target BAM for both conditions is required.")
            else:
                config = {
                    "analysis_mode": "macs3_bdgdiff",
                    "target1_bam": target1,
                    "control1_bam": control1,
                    "target2_bam": target2,
                    "control2_bam": control2,
                    "genome_size": genome_size,
                    "bam_format": bam_format,
                    "bdgdiff_cutoff": bdg_cutoff,
                    "bdgdiff_min_len": bdg_minlen,
                    "bdgdiff_max_gap": bdg_maxgap,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "bdgdiff_output"
                    ),
                }
                job_id = submit_job(config)
                st.success(
                    f"Job submitted (ID: {job_id}). "
                    "Check progress in the Job Monitor tab."
                )

    # =================================================================
    #  Mode 2: Homer getDifferentialPeaks
    # =================================================================
    elif mode == "homer_diff":
        st.markdown(
            "Homer `getDifferentialPeaks` Poisson + fold change comparison"
        )

        input_type = st.radio(
            "Input type",
            ["tag_dir", "bam"],
            format_func=lambda x: {
                "tag_dir": "Homer tag directory",
                "bam": "BAM file (-> auto makeTagDirectory)",
            }[x],
            horizontal=True,
            key="dp_hd_itype",
        )

        st.markdown("#### Peak file")
        peak_file = server_file_browser(
            label="Select peak/BED file",
            file_extensions=(".bed", ".narrowPeak", ".broadPeak", ".txt"),
            key_prefix="dp_hd_peak",
            multiple=False,
        )

        if input_type == "tag_dir":
            st.markdown("#### Target tag directory")
            target_td = tag_dir_browser(
                "Select target tag directory",
                key_prefix="dp_hd_tgt",
            )
            st.markdown("#### Background tag directory")
            bg_td = tag_dir_browser(
                "Select background tag directory",
                key_prefix="dp_hd_bg",
            )
        else:
            st.markdown("#### Target BAM")
            target_bam = server_file_browser(
                label="Select target BAM",
                file_extensions=(".bam",),
                key_prefix="dp_hd_tbam",
                multiple=False,
            )
            st.markdown("#### Background BAM")
            bg_bam = server_file_browser(
                label="Select background BAM",
                file_extensions=(".bam",),
                key_prefix="dp_hd_bbam",
                multiple=False,
            )

        st.markdown("#### Parameters")
        col_h1, col_h2, col_h3 = st.columns(3)
        with col_h1:
            homer_fc = st.number_input(
                "Fold change (-F)",
                value=2.0, min_value=1.0, step=0.5,
                key="dp_hd_fc",
            )
        with col_h2:
            homer_pval = st.number_input(
                "Poisson p-value (-P)",
                value=0.0001, min_value=0.0, step=0.0001,
                format="%.4f",
                key="dp_hd_pval",
            )
        with col_h3:
            homer_size = st.text_input(
                "Region size (-size)",
                value="given",
                key="dp_hd_size",
                help="Peak coordinates ('given') or numeric value",
            )
        homer_rev = st.checkbox(
            "Also find reverse direction (-rev)",
            value=True,
            key="dp_hd_rev",
            help="Also detect peaks enriched in the background",
        )

        save_dir = None
        if peak_file:
            default_dir = os.path.join(
                os.path.dirname(peak_file), "homer_diff_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dp_hd_save"
            )

        if st.button(
            "Run getDifferentialPeaks", type="primary", key="dp_hd_run"
        ):
            if not peak_file:
                st.error("Peak file is required.")
            elif input_type == "tag_dir" and (not target_td or not bg_td):
                st.error("Both target and background tag directories are required.")
            elif input_type == "bam" and (not target_bam or not bg_bam):
                st.error("Both target and background BAM files are required.")
            else:
                config = {
                    "analysis_mode": "homer_diff",
                    "peak_file": peak_file,
                    "input_type": input_type,
                    "fold_change": homer_fc,
                    "pvalue": homer_pval,
                    "size": homer_size,
                    "reverse": homer_rev,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "homer_diff_output"
                    ),
                }
                if input_type == "tag_dir":
                    config["target_tag_dir"] = target_td
                    config["background_tag_dir"] = bg_td
                else:
                    config["target_bam"] = target_bam
                    config["background_bam"] = bg_bam

                job_id = submit_job(config)
                st.success(
                    f"Job submitted (ID: {job_id}). "
                    "Check progress in the Job Monitor tab."
                )

    # =================================================================
    #  Mode 3: MAnorm
    # =================================================================
    elif mode == "manorm":
        st.markdown(
            "MAnorm: MA plot-based normalization using common peaks for "
            "pairwise comparison (Shao et al. 2012). **Designed for no-replicate data.**"
        )

        st.markdown("#### Condition 1")
        col_m1a, col_m1b = st.columns(2)
        with col_m1a:
            mn_peak1 = server_file_browser(
                label="Peak file (cond1)",
                file_extensions=(
                    ".bed", ".narrowPeak", ".broadPeak", ".xls",
                ),
                key_prefix="dp_mn_p1",
                multiple=False,
            )
        with col_m1b:
            mn_read1 = server_file_browser(
                label="Read file / BAM (cond1)",
                file_extensions=(".bam", ".bed"),
                key_prefix="dp_mn_r1",
                multiple=False,
            )

        st.markdown("#### Condition 2")
        col_m2a, col_m2b = st.columns(2)
        with col_m2a:
            mn_peak2 = server_file_browser(
                label="Peak file (cond2)",
                file_extensions=(
                    ".bed", ".narrowPeak", ".broadPeak", ".xls",
                ),
                key_prefix="dp_mn_p2",
                multiple=False,
            )
        with col_m2b:
            mn_read2 = server_file_browser(
                label="Read file / BAM (cond2)",
                file_extensions=(".bam", ".bed"),
                key_prefix="dp_mn_r2",
                multiple=False,
            )

        st.markdown("#### Parameters")
        col_mn1, col_mn2, col_mn3 = st.columns(3)
        with col_mn1:
            mn_m_cutoff = st.number_input(
                "|M value| cutoff",
                value=1.0, min_value=0.0, step=0.1,
                key="dp_mn_mcut",
                help="M value (log2 ratio) cutoff for significance",
            )
        with col_mn2:
            mn_p_cutoff = st.number_input(
                "P-value cutoff",
                value=0.01, min_value=0.0, max_value=1.0,
                step=0.001, format="%.4f",
                key="dp_mn_pcut",
            )
        with col_mn3:
            mn_window = st.number_input(
                "Window size (bp, 0=auto)",
                value=2000, min_value=0, step=100,
                key="dp_mn_win",
                help="Window size for counting reads. Default: 2000",
            )

        mn_read_type = "BAM"
        if mn_read1 and mn_read1.endswith(".bed"):
            mn_read_type = "BED"

        save_dir = None
        if mn_peak1:
            default_dir = os.path.join(
                os.path.dirname(mn_peak1), "manorm_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dp_mn_save"
            )

        if st.button("Run MAnorm", type="primary", key="dp_mn_run"):
            if not all([mn_peak1, mn_peak2, mn_read1, mn_read2]):
                st.error(
                    "Peak files and read files for both conditions are required."
                )
            else:
                config = {
                    "analysis_mode": "manorm",
                    "peak1": mn_peak1,
                    "peak2": mn_peak2,
                    "read1_bam": mn_read1,
                    "read2_bam": mn_read2,
                    "read_type": mn_read_type,
                    "m_cutoff": mn_m_cutoff,
                    "p_cutoff": mn_p_cutoff,
                    "window_size": mn_window if mn_window > 0 else None,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "manorm_output"
                    ),
                }
                job_id = submit_job(config)
                st.success(
                    f"Job submitted (ID: {job_id}). "
                    "Check progress in the Job Monitor tab."
                )

    # =================================================================
    #  Mode 4: Union peak + count + log2FC
    # =================================================================
    elif mode == "union_count":
        st.markdown(
            "Normalized count (CPM) comparison on union peak set + fold change ranking.\n\n"
            "The most conservative approach for no-replicate data. "
            "Analysis focuses on effect size (fold change) rather than p-values."
        )

        input_type = st.radio(
            "Input type",
            ["bam", "tag_dir"],
            format_func=lambda x: {
                "bam": "BAM file (bedtools multicov)",
                "tag_dir": "Homer tag directory (annotatePeaks.pl)",
            }[x],
            horizontal=True,
            key="dp_uc_itype",
        )

        st.markdown("#### Union peak file")
        uc_peak = server_file_browser(
            label="Select union peak file (BED)",
            file_extensions=(".bed", ".narrowPeak", ".broadPeak"),
            key_prefix="dp_uc_peak",
            multiple=False,
        )

        if input_type == "bam":
            st.markdown("#### BAM files")
            col_uc1, col_uc2 = st.columns(2)
            with col_uc1:
                uc_bam1 = server_file_browser(
                    label="BAM (condition 1)",
                    file_extensions=(".bam",),
                    key_prefix="dp_uc_b1",
                    multiple=False,
                )
            with col_uc2:
                uc_bam2 = server_file_browser(
                    label="BAM (condition 2)",
                    file_extensions=(".bam",),
                    key_prefix="dp_uc_b2",
                    multiple=False,
                )
        else:
            st.markdown("#### Tag directories")
            col_uc1, col_uc2 = st.columns(2)
            with col_uc1:
                uc_td1 = tag_dir_browser(
                    "Tag directory (condition 1)",
                    key_prefix="dp_uc_td1",
                )
            with col_uc2:
                uc_td2 = tag_dir_browser(
                    "Tag directory (condition 2)",
                    key_prefix="dp_uc_td2",
                )

        st.markdown("#### Parameters")
        col_uc_p1, col_uc_p2 = st.columns(2)
        with col_uc_p1:
            uc_fc = st.number_input(
                "Fold change cutoff",
                value=2.0, min_value=1.0, step=0.5,
                key="dp_uc_fc",
                help="Fold change cutoff (e.g. 2 = 2-fold)",
            )
        with col_uc_p2:
            uc_mincount = st.number_input(
                "Min total count",
                value=10, min_value=0, step=5,
                key="dp_uc_mincount",
                help="Peaks with total count < threshold are excluded",
            )

        col_name1, col_name2 = st.columns(2)
        with col_name1:
            uc_cond1_name = st.text_input(
                "Condition 1 name", value="cond1", key="dp_uc_n1"
            )
        with col_name2:
            uc_cond2_name = st.text_input(
                "Condition 2 name", value="cond2", key="dp_uc_n2"
            )

        save_dir = None
        if uc_peak:
            default_dir = os.path.join(
                os.path.dirname(uc_peak), "union_count_output"
            )
            save_dir = st.text_input(
                "Save to", value=default_dir, key="dp_uc_save"
            )

        if st.button(
            "Run Union count analysis", type="primary", key="dp_uc_run"
        ):
            if not uc_peak:
                st.error("Union peak file is required.")
            elif input_type == "bam" and (not uc_bam1 or not uc_bam2):
                st.error("Both BAM files are required.")
            elif input_type == "tag_dir" and (not uc_td1 or not uc_td2):
                st.error("Both tag directories are required.")
            else:
                config = {
                    "analysis_mode": "union_count",
                    "peak_file": uc_peak,
                    "input_type": input_type,
                    "fc_cutoff": uc_fc,
                    "min_count": uc_mincount,
                    "cond1_name": uc_cond1_name,
                    "cond2_name": uc_cond2_name,
                    "save_dir": save_dir or os.path.join(
                        JOBS_DIR, "union_count_output"
                    ),
                }
                if input_type == "bam":
                    config["bam1"] = uc_bam1
                    config["bam2"] = uc_bam2
                else:
                    config["tag_dir1"] = uc_td1
                    config["tag_dir2"] = uc_td2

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

    # Clean up old jobs (>7 days)
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox(
        "Auto-refresh (10 sec)", value=False, key="dp_auto_refresh"
    )
    if st.button("Refresh", key="dp_refresh"):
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
                st.markdown(f"[{mode_label}]")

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
                                key=f"dl_dp_{job['name']}",
                            )
                    st.info(
                        f"Results saved to `{c.get('save_dir', '')}`"
                    )

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button(
                        "Show log", key=f"dp_log_{job['name']}"
                    ):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = (
                                lines[-80:] if len(lines) > 80 else lines
                            )
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
