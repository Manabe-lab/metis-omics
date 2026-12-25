"""
Homer Peak Calling -- Peak detection from Homer tag directories using findPeaks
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
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "homer_peaks_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "homer_peaks_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

STYLE_OPTIONS = {
    "factor": "TF ChIP-seq (factor)",
    "histone": "Histone modification (histone)",
    "atac": "ATAC-seq",
    "super": "Super Enhancers (super)",
    "groseq": "GRO-seq transcripts (groseq)",
    "tss": "TSS identification (tss)",
    "dnase": "DNase hypersensitivity (dnase)",
    "mC": "Methylation (mC)",
    "damid": "DamID (damid)",
    "clip": "CLIP-seq (clip)",
}

# ATAC-seq preset: same parameters as detect_ATAC_peaks.py
ATAC_DEFAULTS = {
    "size": 150,
    "localSize": 50000,
    "minDist": 50,
    "fragLength": 0,
}


# =============================================================================
#  Homer tag directory browser
# =============================================================================

NGS_ROOT_DIR = os.path.join(_HOME, "data")


def _find_tag_dirs(path):
    """Find Homer tag directories directly under the specified path"""
    tag_dirs = []
    if not os.path.isdir(path):
        return tag_dirs
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isdir(full) and os.path.isfile(os.path.join(full, "tagInfo.txt")):
            tag_dirs.append(name)
    return tag_dirs


def tag_dir_browser(label, key_prefix, multiple=True):
    """Browse and select Homer tag directories"""
    st.markdown(f"**{label}**")

    nav_key = f"{key_prefix}_td_cur"
    if nav_key not in st.session_state:
        st.session_state[nav_key] = NGS_ROOT_DIR

    cur = st.session_state[nav_key]

    # Breadcrumb
    rel = os.path.relpath(cur, NGS_ROOT_DIR) if cur.startswith(NGS_ROOT_DIR) else cur
    if rel == ".":
        st.caption("data/")
    else:
        st.caption(f"data/{rel}/")

    # Subdirectories (non-tag dirs only for navigation)
    try:
        all_dirs = sorted([
            d for d in os.listdir(cur)
            if os.path.isdir(os.path.join(cur, d)) and not d.startswith(".")
        ])
    except Exception:
        all_dirs = []

    # Tag directories in current folder
    tag_dirs = _find_tag_dirs(cur)
    nav_dirs = [d for d in all_dirs if d not in tag_dirs]

    # Navigation
    col_nav, col_open, col_up = st.columns([4, 1, 1])
    with col_nav:
        if nav_dirs:
            selected_nav = st.selectbox("Folder", nav_dirs,
                                        key=f"{key_prefix}_td_nav")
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

    # Also check one level deeper: if current dir has a "Homer" subfolder
    homer_sub = os.path.join(cur, "Homer")
    if os.path.isdir(homer_sub):
        deeper_tags = _find_tag_dirs(homer_sub)
        if deeper_tags:
            st.info(f"Homer/ subfolder contains {len(deeper_tags)} tag directories")
            if st.button("Open Homer/", key=f"{key_prefix}_td_open_homer"):
                st.session_state[nav_key] = homer_sub
                st.rerun()

    # Tag directory selection
    if tag_dirs:
        st.success(f"{len(tag_dirs)} Homer tag directories found")
        if multiple:
            selected = st.multiselect(
                "Select tag directories",
                tag_dirs,
                default=tag_dirs,
                key=f"{key_prefix}_td_sel")
            return [os.path.join(cur, d) for d in selected] if selected else []
        else:
            selected = st.selectbox(
                "Select tag directory",
                ["(none)"] + tag_dirs,
                key=f"{key_prefix}_td_sel")
            if selected and selected != "(none)":
                return os.path.join(cur, selected)
            return None
    else:
        st.warning("No Homer tag directories found in this folder "
                   "(looking for tagInfo.txt)")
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
                   os.path.join(_HOME, "Programs", "homer", "bin"),
                   os.path.join(_HOME, "Programs", "subread", "bin"),
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("homer-peaks") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("Homer Peak Calling")
st.markdown(
    "Peak calling using Homer `findPeaks`\n\n"
    "Supports ChIP-seq (TF/histone), ATAC-seq, Super Enhancers, and more"
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Style ---
    style_label = st.selectbox(
        "Analysis style",
        list(STYLE_OPTIONS.values()),
        index=0,
        key="hp_style")
    style = [k for k, v in STYLE_OPTIONS.items() if v == style_label][0]

    # HOMER's internal per-style defaults for -L (checked in findPeaks help/source):
    #   factor 4.0 / histone 0 (-region -size 500 -L 0) / atac 2.0
    # Sync the widget when the style changes; if left at the default, -L is not passed
    _HP_STYLE_L = {"factor": 4.0, "histone": 0.0, "atac": 2.0, "super": 4.0}
    if st.session_state.get("_hp_prev_style") != style:
        st.session_state["hp_L"] = _HP_STYLE_L.get(style, 4.0)
        st.session_state["_hp_prev_style"] = style

    st.markdown("---")

    # --- Input mode ---
    input_mode = st.radio(
        "##### Input mode",
        ["Tag directory", "BAM files"],
        horizontal=True, key="hp_input_mode",
        help="Tag directory: Use existing Homer tag directories. "
             "BAM files: Automatically run makeTagDirectory from BAM.")

    tag_dirs = []
    input_tag_dir = None
    bam_files = []
    ctrl_bam = None

    if input_mode == "Tag directory":
        # --- Tag directories ---
        st.markdown("#### Target tag directories")
        tag_dirs = tag_dir_browser("Select target tag directories",
                                   key_prefix="hp_target", multiple=True)

        st.markdown("---")

        # --- Input/Control (optional) ---
        st.markdown("#### Input/Control tag directory (optional)")
        st.caption("IgG or Input control for background subtraction")
        input_tag_dir = tag_dir_browser("Select input tag directory",
                                         key_prefix="hp_input", multiple=False)
    else:
        # --- BAM files ---
        st.markdown("#### Target BAM files")
        st.caption("BAM files are automatically converted to tag directories "
                   "via makeTagDirectory")
        bam_files = server_file_browser(
            label="Select target BAM files",
            file_extensions=('.bam',),
            key_prefix="hp_bam",
            multiple=True,
        )
        if not bam_files:
            bam_files = []

        st.markdown("---")

        # --- Control BAM (optional) ---
        st.markdown("#### Control BAM (optional)")
        st.caption("IgG or Input control BAM")
        ctrl_bam = server_file_browser(
            label="Select control BAM file",
            file_extensions=('.bam',),
            key_prefix="hp_ctrl_bam",
            multiple=False,
            default_pattern=["IgG", "input"],
        )

    st.markdown("---")

    # --- Genome ---
    _GENOME_LIST = ["mm10", "mm39", "hg38"]
    genome_option = st.selectbox("Genome", _GENOME_LIST, key="hp_genome")

    # --- ATAC-seq preset ---
    is_atac = (style == "atac")
    if is_atac:
        st.info("**ATAC-seq preset**: -size 150, -localSize 50000, "
                "-minDist 50, -fragLength 0")

    # --- Options ---
    st.markdown("#### Options")
    col1, col2 = st.columns(2)

    with col1:
        if is_atac:
            size_val = ATAC_DEFAULTS["size"]
            st.text_input("Peak size (-size)", value=str(size_val),
                          disabled=True, key="hp_size_disp")
        else:
            size_auto = st.checkbox("Auto peak size", value=True,
                                    key="hp_size_auto")
            if size_auto:
                size_val = None
            else:
                size_val = st.number_input("Peak size (-size)",
                                           min_value=10, max_value=10000,
                                           value=200, step=50,
                                           key="hp_size")

        if is_atac:
            min_dist = ATAC_DEFAULTS["minDist"]
            st.text_input("Min distance (-minDist)", value=str(min_dist),
                          disabled=True, key="hp_mindist_disp")
        else:
            min_dist_auto = st.checkbox("Auto min distance", value=True,
                                        key="hp_mindist_auto")
            if min_dist_auto:
                min_dist = None
            else:
                min_dist = st.number_input("Min distance (-minDist)",
                                           min_value=1, max_value=100000,
                                           value=500, step=50,
                                           key="hp_mindist")

        if is_atac:
            frag_len = ATAC_DEFAULTS["fragLength"]
            st.text_input("Fragment length (-fragLength)", value=str(frag_len),
                          disabled=True, key="hp_fraglen_disp")
        else:
            frag_len_auto = st.checkbox("Auto fragment length", value=True,
                                        key="hp_fraglen_auto")
            if frag_len_auto:
                frag_len = None
            else:
                frag_len = st.number_input("Fragment length (-fragLength)",
                                           min_value=0, max_value=1000,
                                           value=150, step=10,
                                           key="hp_fraglen")

    with col2:
        fold_input = st.number_input(
            "Fold over input (-F)", min_value=0.0,
            max_value=100.0, value=4.0, step=0.5,
            key="hp_F",
            help="Fold enrichment over input. 0 = skip")
        fold_local = st.number_input(
            "Fold over local (-L)", min_value=0.0,
            max_value=100.0, step=0.5,
            key="hp_L",
            help="Fold enrichment over local background. 0 = skip. "
                 "Auto-synced to HOMER's per-style default when the style "
                 "changes (factor: 4 / histone: 0 / atac: 2). histone uses "
                 "L=0 by design in HOMER, since the local background window "
                 "falls inside broad domains")
        fold_clonal = st.number_input(
            "Clonal fold (-C)", min_value=0.0,
            max_value=100.0, value=2.0, step=0.5,
            key="hp_C",
            help="Fold enrichment limit of unique tag positions. 0 = skip")
        fdr_val = st.number_input(
            "FDR (-fdr)", min_value=0.0, max_value=1.0,
            value=0.001, step=0.001, format="%.4f",
            key="hp_fdr")

    # Additional options
    with st.expander("Advanced options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            if is_atac:
                local_size = ATAC_DEFAULTS["localSize"]
                st.text_input("Local region size (-localSize)",
                              value=str(local_size), disabled=True,
                              key="hp_localsize_disp")
            else:
                local_size = st.number_input(
                    "Local region size (-localSize)",
                    min_value=1000, max_value=200000,
                    value=10000, step=1000, key="hp_localsize",
                    help="Region to check for local tag enrichment")
            tag_threshold = st.number_input(
                "Tag threshold (-tagThreshold, 0=auto)",
                min_value=0, max_value=1000, value=0,
                key="hp_tagthresh")
            poisson_input = st.number_input(
                "Poisson p-value vs input (-P)",
                min_value=0.0, max_value=1.0, value=0.0001,
                step=0.0001, format="%.4f", key="hp_P")
        with adv_col2:
            region = st.checkbox("Extend to full region (-region)",
                                 key="hp_region",
                                 value=(style == "histone"))
            center = st.checkbox("Center on max overlap (-center)",
                                 key="hp_center",
                                 value=(style == "factor"))
            nfr = st.checkbox("Nucleosome-free region (-nfr)",
                              key="hp_nfr")
            strand = st.selectbox("Strand (-strand)",
                                  ["both", "separate"],
                                  key="hp_strand")
        extra_args = st.text_input("Extra arguments", value="",
                                   key="hp_extra",
                                   help="Additional findPeaks arguments")

    # --- Blacklist ---
    st.markdown("#### Blacklist")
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
                             key="hp_blacklist")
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
    if input_mode == "Tag directory" and tag_dirs:
        default_parent = os.path.dirname(tag_dirs[0].rstrip("/"))
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "homer_peaks_output"),
            key="hp_save_dir")
    elif input_mode == "BAM files" and bam_files:
        default_parent = os.path.dirname(bam_files[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "homer_peaks_output"),
            key="hp_save_dir")

    # --- Submit ---
    if st.button("Run Peak Calling", type="primary", key="hp_run"):
        if input_mode == "Tag directory" and not tag_dirs:
            st.error("Please select tag directories.")
        elif input_mode == "BAM files" and not bam_files:
            st.error("Please select BAM files.")
        else:
            if not save_dir:
                save_dir = os.path.join(JOBS_DIR, "homer_peaks_output")

            # Pass a flag only when changed from the HOMER defaults
            # (F4 / C2 / P1e-4 / fdr0.001 / localSize10000) and the
            # style-specific -L default (to avoid overriding the style's
            # internal settings, especially histone's -L 0)
            def _hp_if_changed(val, default):
                return None if val == default else val

            homer_opts = {
                "style": style,
                "size": size_val,
                "minDist": min_dist,
                "fragLength": frag_len,
                "F": _hp_if_changed(fold_input, 4.0),
                "L": _hp_if_changed(fold_local, _HP_STYLE_L.get(style, 4.0)),
                "C": _hp_if_changed(fold_clonal, 2.0),
                "P": _hp_if_changed(poisson_input, 0.0001),
                "fdr": _hp_if_changed(fdr_val, 0.001),
                "localSize": _hp_if_changed(local_size, 10000),
                "tagThreshold": tag_threshold if tag_threshold > 0 else None,
                "region": region,
                "center": center,
                "nfr": nfr,
                "strand": strand,
                "extra_args": extra_args,
            }

            config = {
                "input_mode": input_mode,
                "tag_dirs": tag_dirs if input_mode == "Tag directory" else [],
                "input_tag_dir": input_tag_dir,
                "bam_files": bam_files if input_mode == "BAM files" else [],
                "ctrl_bam": ctrl_bam,
                "save_dir": save_dir,
                "homer_opts": homer_opts,
                "blacklist_path": blacklist_path,
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")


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
                               key="hp_auto_refresh")
    if st.button("Refresh", key="hp_refresh"):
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
                n = len(c.get("tag_dirs", []))
                style_name = c.get("homer_opts", {}).get("style", "?")
                st.markdown(f"{style_name} / {n} samples")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                if s.get("total_peaks"):
                    st.markdown(f"**Total peaks:** {s['total_peaks']}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="homer_peaks_results.zip",
                                mime="application/zip",
                                key=f"dl_hp_{job['name']}",
                            )

                    st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"hp_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
