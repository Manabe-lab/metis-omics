"""
MACS3 Peak Calling — callpeak / HMMRATAC (ATAC-seq)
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
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "macs3_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "macs3_worker.py")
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
        detached_prefix("macs3-peak-calling-app") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("MACS3 Peak Calling")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    # --- Mode selector ---
    analysis_mode = st.radio(
        "##### Analysis mode",
        ["callpeak", "hmmratac (ATAC-seq)"],
        horizontal=True, key="macs3_mode",
        help=("**callpeak**: Standard peak calling for ChIP-seq / CUT&RUN. "
              "**hmmratac**: HMM-based peak caller specifically designed for "
              "ATAC-seq. Uses fragment size distribution to separate open "
              "chromatin from nucleosomal signals."))
    is_hmmratac = "hmmratac" in analysis_mode

    species = st.selectbox("Select species", ["Mouse", "Human"])
    genome_size = "mm" if species == "Mouse" else "hs"

    if is_hmmratac:
        _genomes = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
        genome = st.selectbox("Genome", _genomes, key="macs3_genome")
    else:
        genome = None

    # --- Target/Input BAM ---
    bam_label = "Input BAM (ATAC-seq)" if is_hmmratac else "Target BAM"
    st.markdown(f"#### {bam_label}")
    target_uploaded = st.file_uploader(
        f"Upload paired-end BAM file(s)", type="bam",
        accept_multiple_files=True, key="macs3_target_upload")

    if target_uploaded:
        target_mode = "upload"
        st.info(f"{len(target_uploaded)} files uploaded")
        target_paths = None
    else:
        target_paths = server_file_browser(
            label=f"Or select BAM from server",
            file_extensions=('.bam',),
            key_prefix="macs3_target",
            multiple=True,
        )
        target_mode = "server" if target_paths else None

    # --- Control BAM (callpeak only) ---
    if not is_hmmratac:
        st.markdown("---")
        st.markdown("#### Control BAM")
        control_uploaded = st.file_uploader(
            "Upload control paired-end BAM file", type="bam",
            key="macs3_control_upload")

        if control_uploaded:
            control_mode = "upload"
        else:
            control_path = server_file_browser(
                label="Or select control BAM from server",
                file_extensions=('.bam',),
                key_prefix="macs3_control",
                multiple=False,
                default_pattern=["IgG", "input"],
            )
            control_mode = "server" if control_path else None
    else:
        control_uploaded = None
        control_mode = None
        control_path = None

    st.markdown("---")

    # --- Parameters ---
    if is_hmmratac:
        # ======================== HMMRATAC Parameters ========================
        st.sidebar.header("HMMRATAC Parameters")
        name = st.sidebar.text_input("Experiment name (-n)",
                                     value="HMMRATAC_output")

        st.sidebar.subheader("Cutoff Parameters")
        st.sidebar.caption(
            "Run cutoff analysis first to determine optimal -l, -u, -c values")
        cutoff_analysis_only = st.sidebar.checkbox(
            "Cutoff analysis only (--cutoff-analysis-only)",
            help="Only run cutoff analysis and output a report. "
                 "Recommended for first run to determine parameters.")
        hmm_upper = st.sidebar.number_input(
            "Upper fold change cutoff (-u)", value=20, min_value=1,
            help="Upper limit on fold change for choosing training sites. "
                 "Default: 20")
        hmm_lower = st.sidebar.number_input(
            "Lower fold change cutoff (-l)", value=10, min_value=1,
            help="Lower limit on fold change for choosing training sites. "
                 "Default: 10")
        prescan_cutoff = st.sidebar.number_input(
            "Prescan cutoff (-c)", value=1.2, min_value=0.5, step=0.1,
            format="%.1f",
            help="Prescan cutoff for candidate regions (official default 1.2). "
                 "Regions excluded here are never passed to HMM decoding, so a "
                 "low value is recommended. The optimal value can be checked "
                 "with macs3 hmmratac --cutoff-analysis-only")

        st.sidebar.subheader("HMM Parameters")
        hmm_binsize = st.sidebar.number_input(
            "Bin size (--binsize)", value=10, min_value=1,
            help="Bin size for HMM signals. Default: 10")
        openregion_minlen = st.sidebar.number_input(
            "Min open region length (--minlen)", value=100, min_value=1,
            help="Minimum length of accessible regions. Default: 100")
        hmm_maxtrain = st.sidebar.number_input(
            "Max training regions (--maxTrain)", value=1000, min_value=100,
            help="Maximum number of training regions. Default: 1000")

        st.sidebar.subheader("Fragment Distribution")
        min_frag_p = st.sidebar.number_input(
            "Min fragment probability (--min-frag-p)",
            value=0.001, min_value=0.0, max_value=1.0,
            step=0.001, format="%.4f",
            help="Exclude fragments with less than this probability. "
                 "Default: 0.001")

        st.sidebar.subheader("Output Options")
        save_digested = st.sidebar.checkbox(
            "Save digested signals (--save-digested)",
            help="Save short/mono/di/tri-nucleosomal signal bedGraphs")
        save_states = st.sidebar.checkbox(
            "Save state annotations (--save-states)",
            help="Save open/nucleosomal state annotations as BED")
        save_likelihoods = st.sidebar.checkbox(
            "Save likelihoods (--save-likelihoods)",
            help="Save likelihood bedGraphs for each state")

        st.sidebar.subheader("Other")
        keep_dup_hmm = st.sidebar.checkbox(
            "Keep duplicates (--keep-duplicates)",
            help="Keep duplicate reads. Useful for scATAC-seq")
        pileup_short = st.sidebar.checkbox(
            "Pileup only short fragments (--pileup-short)",
            help="Only pileup short (< mono-nuc) fragments for peak calling")

        # Blacklist
        st.markdown("#### Blacklist")
        st.caption("Blacklist regions are excluded from the analysis. "
                   "Recommended for ATAC-seq.")
        _BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
        _BL_TYPES = [
            "CUT&RUN",
            "ATAC+ENCODEv2",
            "ENCODEv2",
            "ENCODEv1",
            "ATAC (mitoblacklist)",
            "None",
        ]
        _BL_FILES = {
            "ENCODEv2": "{genome}-blacklist.v2.bed",
            "ENCODEv1": "{genome}-blacklist.v1.bed",
            "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
            "ATAC (mitoblacklist)": "{genome}_peaks.narrowPeak",
            "ATAC+ENCODEv2": "{genome}.ENCODE.ATAC.bed",
            "None": None,
        }
        bl_choice = st.selectbox(
            "Built-in blacklist", _BL_TYPES,
            index=0, key="macs3_bl_type")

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

        if not blacklist_path:
            custom_bl = server_file_browser(
                label="Or select custom blacklist BED",
                file_extensions=('.bed', '.narrowPeak'),
                key_prefix="macs3_blacklist",
                multiple=False,
            )
            if custom_bl:
                blacklist_path = custom_bl

    else:
        # ======================== callpeak Parameters ========================
        st.markdown("#### callpeak Parameters")
        is_broad = st.checkbox("Enable broad peak calling (--broad)",
                               help="Use for broad peaks like H3K27ac")

        if is_broad:
            default_qvalue = 0.1
            default_broad_cutoff = 0.1
        else:
            default_qvalue = 0.05
            default_broad_cutoff = None

        name = st.text_input("Experiment name (-n)",
                             value="MACS3_output", key="macs3_name")

        cp_col1, cp_col2 = st.columns(2)
        with cp_col1:
            qvalue = st.number_input("q-value cutoff (-q)",
                                     value=default_qvalue,
                                     format="%.3f", step=0.001,
                                     key="macs3_qvalue")
            bw = st.number_input("Band width (--bw)", value=300,
                                 key="macs3_bw")
            mfold_lower = st.number_input("Lower mfold bound", value=5,
                                          key="macs3_mfold_lo")
            mfold_upper = st.number_input("Upper mfold bound", value=50,
                                          key="macs3_mfold_hi")
        with cp_col2:
            pvalue = st.number_input("p-value cutoff (-p)", value=None,
                                     format="%.3f", step=0.001,
                                     key="macs3_pvalue")
            slocal = st.number_input("Small local region (-slocal)",
                                     value=1000, key="macs3_slocal")
            llocal = st.number_input("Large local region (-llocal)",
                                     value=10000, key="macs3_llocal")
            keep_dup = st.selectbox("Handle duplicates (--keep-dup)",
                                    ["1", "auto", "all"],
                                    key="macs3_keepdup")

        with st.expander("Advanced Parameters"):
            adv_col1, adv_col2 = st.columns(2)
            with adv_col1:
                tsize = st.number_input("Tag size (-s)", value=None,
                                        key="macs3_tsize")
                nolambda = st.checkbox(
                    "Use fixed background lambda (--nolambda)",
                    key="macs3_nolambda")
            with adv_col2:
                if is_broad:
                    broad_cutoff = st.number_input(
                        "Broad cutoff", value=default_broad_cutoff,
                        format="%.3f", step=0.001, key="macs3_broadcutoff")
                call_summits = st.checkbox("Call summits (--call-summits)",
                                           key="macs3_summits")
                cutoff_analysis = st.checkbox(
                    "Cutoff analysis (--cutoff-analysis)",
                    key="macs3_cutoff_analysis")

        # --- Blacklist (callpeak) ---
        st.markdown("#### Blacklist")
        st.caption(
            "Peaks overlapping blacklist regions are removed after peak calling.")

        # Genome selection for blacklist (callpeak doesn't require genome
        # for MACS3 itself, but needs it for blacklist file lookup)
        _genomes_cp = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
        genome = st.selectbox("Genome (for blacklist)",
                              _genomes_cp, key="macs3_genome_cp")

        _BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
        _BL_TYPES = [
            "CUT&RUN",
            "ENCODEv2",
            "ATAC+ENCODEv2",
            "ENCODEv1",
            "ATAC (mitoblacklist)",
            "None",
        ]
        _BL_FILES = {
            "ENCODEv2": "{genome}-blacklist.v2.bed",
            "ENCODEv1": "{genome}-blacklist.v1.bed",
            "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
            "ATAC (mitoblacklist)": "{genome}_peaks.narrowPeak",
            "ATAC+ENCODEv2": "{genome}.ENCODE.ATAC.bed",
            "None": None,
        }
        bl_choice = st.selectbox(
            "Built-in blacklist", _BL_TYPES,
            index=0, key="macs3_bl_type_cp")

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
                key_prefix="macs3_blacklist_cp",
                multiple=False,
            )
            if custom_bl:
                blacklist_path = custom_bl

    # --- Output dir ---
    save_dir = None
    if target_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(target_paths[0])
        suffix = "hmmratac_output" if is_hmmratac else "macs3_output"
        save_dir = st.text_input("Save to",
                                 value=os.path.join(default_parent, suffix),
                                 key="macs3_save_dir")

    # --- Submit ---
    btn_label = ("Run HMMRATAC" if is_hmmratac else "Run MACS3 callpeak")
    if st.button(btn_label, type="primary"):
        if not target_mode:
            st.error("Please select BAM files.")
        elif not is_hmmratac and not control_mode:
            st.error("Please select a control BAM file.")
        else:
            # Prepare file paths
            upload_dir = None
            if target_mode == "upload" or (not is_hmmratac
                                           and control_mode == "upload"):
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

            first_target_name = os.path.splitext(
                os.path.basename(t_paths[0]))[0]
            output_name = f"{first_target_name}_{name}"

            if not save_dir:
                save_dir = os.path.join(upload_dir or JOBS_DIR,
                                        "hmmratac_output" if is_hmmratac
                                        else "macs3_output")

            if is_hmmratac:
                # ---- HMMRATAC config ----
                hmmratac_args = ["-f", "BAMPE",
                                 "-u", str(hmm_upper),
                                 "-l", str(hmm_lower),
                                 "-c", str(prescan_cutoff),
                                 "--binsize", str(hmm_binsize),
                                 "--minlen", str(openregion_minlen),
                                 "--maxTrain", str(hmm_maxtrain),
                                 "--min-frag-p", str(min_frag_p)]
                if cutoff_analysis_only:
                    hmmratac_args.append("--cutoff-analysis-only")
                if save_digested:
                    hmmratac_args.append("--save-digested")
                if save_states:
                    hmmratac_args.append("--save-states")
                if save_likelihoods:
                    hmmratac_args.append("--save-likelihoods")
                if keep_dup_hmm:
                    hmmratac_args.append("--keep-duplicates")
                if pileup_short:
                    hmmratac_args.append("--pileup-short")
                if blacklist_path:
                    hmmratac_args += ["-e", blacklist_path]

                config = {
                    "analysis_mode": "hmmratac",
                    "input_mode": target_mode,
                    "target_files": t_paths,
                    "save_dir": save_dir,
                    "hmmratac_args": hmmratac_args,
                    "output_name": output_name,
                }
                if upload_dir:
                    config["upload_dir"] = upload_dir

            else:
                # ---- callpeak config ----
                macs3_args = ["-f", "BAMPE", "-g", genome_size,
                              "-q", str(qvalue)]
                if is_broad:
                    macs3_args += ["--broad", "--broad-cutoff",
                                   str(broad_cutoff)]
                if pvalue:
                    macs3_args += ["-p", str(pvalue)]
                if tsize:
                    macs3_args += ["-s", str(int(tsize))]
                if nolambda:
                    macs3_args.append("--nolambda")
                macs3_args += ["--bw", str(int(bw)),
                               "--mfold", str(int(mfold_lower)),
                               str(int(mfold_upper)),
                               "--slocal", str(int(slocal)),
                               "--llocal", str(int(llocal)),
                               "--keep-dup", keep_dup]
                if call_summits and not is_broad:
                    macs3_args.append("--call-summits")
                if cutoff_analysis:
                    macs3_args.append("--cutoff-analysis")

                if control_mode == "upload":
                    c_path = os.path.join(upload_dir, control_uploaded.name)
                    with open(c_path, "wb") as f:
                        f.write(control_uploaded.getvalue())
                else:
                    c_path = control_path

                config = {
                    "analysis_mode": "callpeak",
                    "input_mode": target_mode,
                    "target_files": t_paths,
                    "control_file": c_path,
                    "save_dir": save_dir,
                    "macs3_args": macs3_args,
                    "output_name": output_name,
                    "blacklist_path": blacklist_path,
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

    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="macs3_auto_refresh")
    if st.button("Refresh", key="macs3_refresh"):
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
                mode_label = c.get("analysis_mode", "callpeak").upper()
                st.markdown(f"[{mode_label}] {c.get('output_name', '?')}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if s.get("macs3_stderr"):
                    with st.expander("MACS3 Log"):
                        st.code(s["macs3_stderr"], language="text")

                if status_str == "done":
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
                                key=f"dl_macs3_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"macs3_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
