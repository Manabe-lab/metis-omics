"""
GoPeaks Peak Calling -- CUT&TAG / CUT&RUN peak caller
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
from helper_func import server_file_browser, server_folder_saver

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "gopeaks_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "gopeaks_worker.py")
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
        detached_prefix("gopeaks-peak-calling-app") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("GoPeaks / Summit Peak Calling")
st.caption("Peak caller for CUT&TAG / CUT&RUN (also supports ATAC-seq)")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    peak_caller = st.selectbox(
        "Peak caller",
        ["Summit (recommended)", "GoPeaks"],
        key="gp_peak_caller",
        help="Summit is a Python reimplementation of GoPeaks. Uses the same algorithm "
             "with 90-95% less memory (< 2 GB) and 2-3x faster speed.")

    species = st.selectbox("Select species", ["Mouse", "Human"],
                           key="gp_species")
    _genomes = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
    genome = st.selectbox("Genome", _genomes, key="gp_genome")

    # --- Target BAM ---
    st.markdown("#### Target BAM")
    target_uploaded = st.file_uploader(
        "Upload paired-end BAM file(s)", type="bam",
        accept_multiple_files=True, key="gp_target_upload")

    if target_uploaded:
        target_mode = "upload"
        st.info(f"{len(target_uploaded)} files uploaded")
        target_paths = None
    else:
        target_paths = server_file_browser(
            label="Or select BAM from server",
            file_extensions=('.bam',),
            key_prefix="gp_target",
            multiple=True,
        )
        target_mode = "server" if target_paths else None

    # --- Control BAM (optional) ---
    st.markdown("---")
    st.markdown("#### Control BAM (optional)")
    st.caption("e.g. IgG control. Can be omitted.")
    control_uploaded = st.file_uploader(
        "Upload control paired-end BAM file", type="bam",
        key="gp_control_upload")

    if control_uploaded:
        control_mode = "upload"
    else:
        control_path = server_file_browser(
            label="Or select control BAM from server",
            file_extensions=('.bam',),
            key_prefix="gp_control",
            multiple=False,
            default_pattern=["IgG", "input"],
        )
        control_mode = "server" if control_path else None

    st.markdown("---")

    # --- Parameters ---
    _is_summit = peak_caller.startswith("Summit")
    st.markdown("#### Parameters")

    score_output = st.checkbox(
        "Output scores (--score) [Summit only]",
        help="Outputs BED7 format with signal and p-value. Required for IDR analysis."
             "  \n"
             "  \n**Score calculation method:**"
             "  \n- Calculates signal (read count) and p-value (binomial test) for each bin (default 100bp)"
             "  \n- Filters by FDR correction (Benjamini-Hochberg)"
             "  \n- Aggregates scores when merging adjacent bins:"
             "  \n  - **signal -> max** (maximum signal in merged region = peak intensity)"
             "  \n  - **p-value -> min** (most significant FDR-corrected p-value)"
             "  \n"
             "  \n**Output columns:** chr, start, end, name, signal(max), strand, pval(min)"
             "  \n"
             "  \n**IDR usage:** Use `--input-file-type bed --rank score`"
             " to rank by column 5 (signal)"
             "  \n"
             "  \nWhen OFF, outputs traditional BED3 format (chr, start, end only).",
        key="gp_score",
        disabled=not _is_summit,
    )
    if score_output and not _is_summit:
        st.caption("Warning: --score is only supported by Summit. Not available for GoPeaks.")

    broad = st.checkbox(
        "Broad peak mode (--broad)",
        help="--broad: changes to step=5000, slide=1000, mindist=3000."
             "  \nSuitable for very broad domains such as **H3K27me3**."
             "  \n"
             "  \n**Note: --broad may not be appropriate for H3K27Ac.**"
             " step=5000 may miss the relatively narrow peaks of H3K27Ac,"
             " and signal can disappear after control normalization, leading to"
             " extremely low peak counts."
             " In the paper (Yashar et al., Genome Biol 2022), H3K27Ac/H3K4me1 were"
             " analyzed with default settings (step=100)."
             "  \n"
             "  \n| Target | Recommendation |"
             "  \n|--------|----------------|"
             "  \n| TF, H3K4me3, ATAC-seq | Default |"
             "  \n| H3K27Ac, H3K4me1 | **Default recommended** (per publication) |"
             "  \n| H3K27me3 | --broad |",
        key="gp_broad")

    # Summit + broad: parameters are fixed internally, not adjustable in UI
    _broad_summit = broad and _is_summit
    if _broad_summit:
        st.info("Broad mode: step=5000, slide=1000, mindist=3000 "
                "(set internally by Summit)")

    # Auto-update parameters when broad mode is toggled
    _prev_broad = st.session_state.get("_gp_prev_broad", False)
    if broad != _prev_broad:
        st.session_state["gp_mdist"] = 3000 if broad else 1000
        st.session_state["gp_step"] = 5000 if broad else 100
        st.session_state["gp_slide"] = 1000 if broad else 50
        st.session_state["_gp_prev_broad"] = broad
    else:
        if "gp_mdist" not in st.session_state:
            st.session_state["gp_mdist"] = 1000
        if "gp_step" not in st.session_state:
            st.session_state["gp_step"] = 100
        if "gp_slide" not in st.session_state:
            st.session_state["gp_slide"] = 50

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Output prefix", value="GoPeaks_output",
                              key="gp_name")
        mdist = st.number_input("Merge distance, bp (--mdist/--mindist)",
                                min_value=0, key="gp_mdist",
                                disabled=_broad_summit,
                                help="Distance to merge nearby peaks. "
                                     "Default: 1000 (narrow), 3000 (broad)")
        minreads = st.number_input("Min reads per bin (--minreads)",
                                   value=15, min_value=1, key="gp_minreads",
                                   disabled=_broad_summit,
                                   help="Minimum reads for a bin to be considered. Default: 15")
        pval = st.number_input("P-value threshold (--pval)",
                               value=0.05, step=0.01, format="%.3f",
                               key="gp_pval",
                               disabled=_broad_summit,
                               help="P-value cutoff for peak calling. Default: 0.05")
    with col2:
        step = st.number_input("Bin size, bp (--step)",
                               min_value=1, key="gp_step",
                               disabled=_broad_summit,
                               help="Bin size for peak calling. "
                                    "Default: 100 (narrow), 5000 (broad)")
        slide = st.number_input("Slide size, bp (--slide)",
                                min_value=1, key="gp_slide",
                                disabled=_broad_summit,
                                help="Slide size for bins. "
                                     "Default: 50 (narrow), 1000 (broad)")
        minwidth = st.number_input("Min peak width, bp (--minwidth)",
                                   value=150, min_value=1, key="gp_minwidth",
                                   disabled=_broad_summit,
                                   help="Minimum width of called peaks. Default: 150")

    # --- Chromsize ---
    st.markdown("#### Chromosome sizes")
    _CS_DIR = os.path.join(_STREAMLIT_DIR, "db", "genome_size")
    cs_file = os.path.join(_CS_DIR, f"{genome}.chrom.sizes")
    use_chromsize = st.checkbox("Use chromosome sizes file",
                                value=True, key="gp_use_cs",
                                help="Recommended. Limits peak calling to known chromosomes.")
    chromsize_path = None
    if use_chromsize:
        if os.path.isfile(cs_file):
            chromsize_path = cs_file
            st.caption(f"Using: `{os.path.basename(cs_file)}`")
        else:
            st.warning(f"Chromsize file not found: {os.path.basename(cs_file)}")
            custom_cs = server_file_browser(
                label="Select custom chromsize file",
                file_extensions=('.sizes', '.txt', '.tsv'),
                key_prefix="gp_chromsize",
                multiple=False,
            )
            if custom_cs:
                chromsize_path = custom_cs

    # --- Blacklist ---
    st.markdown("#### Blacklist")
    st.caption("Peaks overlapping blacklist regions are removed after peak calling.")

    _BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
    _BL_TYPES = [
        "CUT&RUN",
        "ENCODEv2",
        "ENCODEv1",
        "None",
    ]
    _BL_FILES = {
        "ENCODEv2": "{genome}-blacklist.v2.bed",
        "ENCODEv1": "{genome}-blacklist.v1.bed",
        "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
        "None": None,
    }
    bl_choice = st.selectbox(
        "Built-in blacklist", _BL_TYPES,
        index=0, key="gp_bl_type")

    blacklist_path = None
    if bl_choice != "None":
        bl_template = _BL_FILES[bl_choice]
        bl_file = os.path.join(_BL_DIR,
                               bl_template.format(genome=genome))
        if os.path.isfile(bl_file):
            blacklist_path = bl_file
            st.caption(f"Using: `{os.path.basename(bl_file)}`")
        else:
            st.warning(f"Blacklist file not found: "
                       f"{os.path.basename(bl_file)}")

    if not blacklist_path and bl_choice != "None":
        custom_bl = server_file_browser(
            label="Or select custom blacklist BED",
            file_extensions=('.bed', '.narrowPeak'),
            key_prefix="gp_blacklist",
            multiple=False,
        )
        if custom_bl:
            blacklist_path = custom_bl

    # --- Output dir ---
    save_dir = None
    if target_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(target_paths[0])
        save_dir = st.text_input("Save to",
                                 value=os.path.join(default_parent,
                                                    "gopeaks_output"),
                                 key="gp_save_dir")

    # --- Submit ---
    _run_label = "Run Summit" if _is_summit else "Run GoPeaks"
    if st.button(_run_label, type="primary"):
        if not target_mode:
            st.error("Please select BAM files.")
        else:
            # Prepare file paths
            upload_dir = None
            if target_mode == "upload" or control_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR,
                                          f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            if target_mode == "upload":
                t_paths = []
                for uf in target_uploaded:
                    p = os.path.join(upload_dir, uf.name)
                    with open(p, "wb") as f:
                        f.write(uf.getvalue())
                    t_paths.append(p)
            else:
                t_paths = target_paths

            # Control BAM
            c_path = None
            if control_mode == "upload":
                c_path = os.path.join(upload_dir, control_uploaded.name)
                with open(c_path, "wb") as f:
                    f.write(control_uploaded.getvalue())
            elif control_mode == "server":
                c_path = control_path

            if not save_dir:
                save_dir = os.path.join(upload_dir or JOBS_DIR,
                                        "gopeaks_output")

            # Build args (parameter names differ between tools)
            gopeaks_args = []
            if score_output and _is_summit:
                gopeaks_args.append("--score")
            if broad and _is_summit:
                # Summit --broad: all params set internally
                gopeaks_args.append("--broad")
            elif broad:
                # GoPeaks --broad: allow custom params
                gopeaks_args.append("--broad")
                gopeaks_args += ["--minreads", str(minreads)]
                gopeaks_args += ["--pval", str(pval)]
                gopeaks_args += ["--minwidth", str(minwidth)]
            else:
                _dist_flag = "--mindist" if _is_summit else "--mdist"
                gopeaks_args += [_dist_flag, str(mdist)]
                gopeaks_args += ["--minreads", str(minreads)]
                gopeaks_args += ["--pval", str(pval)]
                gopeaks_args += ["--step", str(step)]
                gopeaks_args += ["--slide", str(slide)]
                gopeaks_args += ["--minwidth", str(minwidth)]

            # Single job with all BAMs (worker processes sequentially)
            config = {
                "input_mode": target_mode,
                "peak_caller": "summit" if _is_summit else "gopeaks",
                "target_files": t_paths,
                "control_file": c_path,
                "chromsize_file": chromsize_path,
                "save_dir": save_dir,
                "output_prefix": name,
                "gopeaks_args": gopeaks_args,
                "blacklist_path": blacklist_path,
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}, "
                       f"{len(t_paths)} BAM files). "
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
                               key="gp_auto_refresh")
    if st.button("Refresh", key="gp_refresh"):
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
                _tool = c.get("peak_caller", "gopeaks").capitalize()
                _n_bams = len(c.get("target_files", [c.get("target_file", "")]))
                _prefix = c.get("output_prefix", c.get("output_name", "?"))
                st.markdown(f"[{_tool}] {_prefix} ({_n_bams} files)")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if s.get("gopeaks_stderr"):
                    with st.expander("GoPeaks Log"):
                        st.code(s["gopeaks_stderr"], language="text")

                if status_str == "done":
                    per_sample = s.get("per_sample", [])
                    if per_sample:
                        for ps in per_sample:
                            st.success(f"{ps['bam']}: {ps['peaks']} peaks")
                    else:
                        pk = s.get("peak_count", 0)
                        st.success(f"Peaks detected: {pk}")

                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_gp_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"gp_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
