"""
Omnipeak Peak Calling -- Universal HMM-based Peak Caller

NAR 2026, Shpynov & Artyomov
Supports narrow (TF/ATAC), mixed (H3K27ac/H3K4me1), broad (H3K36me3/H3K27me3)
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
from datetime import datetime

from helper_func import server_file_browser

# =============================================================================
#  Constants
# =============================================================================

_HOME = os.path.expanduser("~")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "omnipeak_worker.py")
JOBS_DIR = os.path.join(_HOME, ".streamlit_jobs", "omnipeak")
CHROM_SIZES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "db", "genome_size")

GENOMES = {
    "mm10": "mm10.chrom.sizes",
    "mm39": "mm39.chrom.sizes",
    "hg38": "hg38.chrom.sizes",
}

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
    extra_paths = [
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
        os.path.join(_HOME, "bin"),
        os.path.join(_HOME, "Programs", "NGStools"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("omnipeak") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("Omnipeak Peak Calling")
st.markdown(
    "Universal HMM-based peak caller for ChIP-seq / ATAC-seq\n\n"
    "Supports narrow (TF), mixed (H3K27ac/H3K4me1), broad (H3K36me3/H3K27me3). "
    "High quality even without control."
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:

    # --- Genome ---
    genome = st.selectbox("Genome", list(GENOMES.keys()), key="op_genome")
    chrom_sizes = os.path.join(CHROM_SIZES_DIR, GENOMES[genome])

    st.markdown("---")

    # --- Treatment files ---
    st.markdown("#### Treatment BAM/BED files")
    st.caption("Multiple files are treated as replicates")
    treatment_paths = server_file_browser(
        label="Select treatment file(s)",
        file_extensions=('.bam', '.bed', '.bed.gz'),
        key_prefix="op_treatment",
        multiple=True,
    )

    st.markdown("---")

    # --- Control files (optional) ---
    st.markdown("#### Control BAM/BED files (optional)")
    st.caption("One (shared across all treatments) or same number as treatments")
    control_paths = server_file_browser(
        label="Select control file(s)",
        file_extensions=('.bam', '.bed', '.bed.gz'),
        key_prefix="op_control",
        multiple=True,
        default_pattern=["IgG", "input"],
    )

    st.markdown("---")

    # --- Assay Preset ---
    PRESETS = {
        "Default (ChIP-seq / CUT&RUN / CUT&Tag)":
            {"fragment": "auto", "summits": False, "keep_dup": False},
        "Bulk ATAC-seq":
            {"fragment": 0, "summits": True, "keep_dup": False},
        "scATAC-seq":
            {"fragment": 0, "summits": True, "keep_dup": True},
    }
    preset_label = st.selectbox("Assay preset", list(PRESETS.keys()),
                                key="op_preset")
    preset = PRESETS[preset_label]
    is_atac = "ATAC" in preset_label

    if preset_label == "Bulk ATAC-seq":
        st.info("**Bulk ATAC-seq**: `--fragment 0` `--summits` `--clip 0.4`")
    elif preset_label == "scATAC-seq":
        st.info("**scATAC-seq**: `--fragment 0` `--summits` `--clip 0.4` "
                "`--keep-duplicates`")

    # --- Basic Options ---
    st.markdown("#### Basic Options")
    col1, col2 = st.columns(2)

    with col1:
        fdr = st.number_input("FDR threshold (-f)", value=0.05,
                              min_value=0.0, max_value=1.0,
                              step=0.01, format="%.3f", key="op_fdr")

        if is_atac:
            fragment = 0
            st.text_input("Fragment size", value="0 (ATAC-seq)",
                          disabled=True, key="op_frag_disp")
        else:
            frag_mode = st.selectbox("Fragment size", ["auto", "custom"],
                                     key="op_frag_mode")
            if frag_mode == "custom":
                fragment = st.number_input("Fragment (bp)", value=150,
                                           min_value=0, key="op_frag_val")
            else:
                fragment = "auto"

    with col2:
        bin_size = st.number_input("Bin size (-b)", value=100,
                                   min_value=10, step=10, key="op_bin")

        if is_atac:
            summits = True
            st.text_input("Summits", value="ON (ATAC-seq)",
                          disabled=True, key="op_sm_disp")
        else:
            summits = st.checkbox("Call summits (--sm)", key="op_summits",
                                  help="Recommended for TF and ATAC-seq")

    if is_atac:
        keep_dup = preset["keep_dup"]
        st.text_input("Keep duplicates",
                      value="ON" if keep_dup else "OFF",
                      disabled=True, key="op_kd_disp")
    else:
        keep_dup = st.checkbox("Keep duplicates (--kd)", key="op_keepdup")

    # --- Blacklist ---
    st.markdown("#### Blacklist (recommended)")
    st.caption(
        "Blacklist regions are excluded from HMM model training and removed from output. "
        "This is more accurate than post-hoc filtering, so usage is recommended. "
        "For CUT&RUN/CUT&Tag, select the CUT&RUN blacklist."
    )
    BLACKLIST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                  "db", "blacklist")
    BLACKLIST_TYPES = [
        "CUT&RUN",
        "ENCODEv2",
        "ATAC+ENCODEv2",
        "ENCODEv1",
        "ATAC (mitoblacklist)",
        "None",
    ]
    BLACKLIST_FILES = {
        "ENCODEv2": "{genome}-blacklist.v2.bed",
        "ENCODEv1": "{genome}-blacklist.v1.bed",
        "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
        "ATAC (mitoblacklist)": "{genome}_peaks.narrowPeak",
        "ATAC+ENCODEv2": "{genome}.ENCODE.ATAC.bed",
        "None": None,
    }
    bl_default = 2 if is_atac else 0  # ATAC+ENCODEv2 : CUT&RUN
    # Link blacklist to preset changes
    _prev_atac = st.session_state.get("_op_prev_is_atac")
    if _prev_atac is not None and _prev_atac != is_atac:
        st.session_state["op_bl_type"] = BLACKLIST_TYPES[bl_default]
    st.session_state["_op_prev_is_atac"] = is_atac
    bl_choice = st.selectbox(
        "Built-in blacklist",
        BLACKLIST_TYPES,
        index=bl_default, key="op_bl_type")

    blacklist_path = None
    if bl_choice != "None":
        bl_template = BLACKLIST_FILES[bl_choice]
        bl_file = os.path.join(BLACKLIST_DIR,
                               bl_template.format(genome=genome))
        if os.path.isfile(bl_file):
            blacklist_path = bl_file
            st.caption(f"Using: `{os.path.basename(bl_file)}`")
        else:
            st.warning(f"Blacklist file not found: {os.path.basename(bl_file)}")

    if not blacklist_path:
        custom_bl = server_file_browser(
            label="Or select custom blacklist BED",
            file_extensions=('.bed', '.narrowPeak'),
            key_prefix="op_blacklist",
            multiple=False,
        )
        if custom_bl:
            blacklist_path = custom_bl

    # --- Advanced Options ---
    with st.expander("Advanced Options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            multiple_test = st.selectbox("Multiple testing (--multiple)",
                                         ["BH", "BF"], key="op_mht")
            if is_atac:
                clip = 0.4
                st.text_input("Clip threshold", value="0.4 (ATAC-seq)",
                              disabled=True, key="op_clip_disp")
            else:
                clip = st.number_input("Clip threshold (--clip)", value=0.4,
                                       min_value=0.0, max_value=1.0,
                                       step=0.1, key="op_clip")
            hmm_snr = st.number_input("HMM SNR (--hmm-snr)", value=0.1,
                                      min_value=0.0, step=0.05,
                                      format="%.2f", key="op_snr")
            hmm_low = st.number_input("HMM low (--hmm-low)", value=0.3,
                                      min_value=0.0, step=0.1,
                                      format="%.2f", key="op_low")
            iterations = st.number_input("EM iterations (--iterations)",
                                         value=10, min_value=1,
                                         key="op_iter")

        with adv_col2:
            threshold = st.number_input("EM threshold (--threshold)",
                                        value=0.0001, format="%.6f",
                                        step=0.0001, key="op_thr")
            fragmentation = st.number_input("Fragmentation (--fragmentation)",
                                            value=1000, min_value=0,
                                            key="op_fragmentation")
            threads = st.number_input("Threads (-thr)", value=4,
                                      min_value=1, max_value=64,
                                      key="op_threads")
            xmx = st.number_input("Memory -Xmx (GB)", value=8,
                                  min_value=1, max_value=64,
                                  key="op_xmx")

        bigwig = st.checkbox("Generate BigWig (--bigwig)", key="op_bw")
        deep_analysis = st.checkbox("Deep analysis (--deep-analysis)",
                                    key="op_deep")
        keep_cache = st.checkbox("Keep cache (--keep-cache)", key="op_cache")
        no_control_reg = st.checkbox("No control regression (--ncr)",
                                     key="op_ncr")
        extra_args = st.text_input("Extra arguments", value="",
                                   key="op_extra")

    # --- Output dir ---
    save_dir = None
    if treatment_paths:
        default_parent = os.path.dirname(treatment_paths[0])
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "omnipeak_output"),
            key="op_save_dir")

    # --- Submit ---
    if st.button("Run Omnipeak", type="primary", key="op_run"):
        if not treatment_paths:
            st.error("Please select treatment files.")
        elif not os.path.isfile(chrom_sizes):
            st.error(f"Chromosome sizes not found: {chrom_sizes}")
        else:
            if not save_dir:
                save_dir = os.path.join(JOBS_DIR, "omnipeak_output")

            omnipeak_opts = {
                "fdr": fdr,
                "fragment": fragment,
                "bin": bin_size,
                "summits": summits,
                "keep_duplicates": keep_dup,
                "blacklist": blacklist_path if blacklist_path else None,
                "multiple": multiple_test,
                "clip": clip,
                "hmm_snr": hmm_snr,
                "hmm_low": hmm_low,
                "iterations": iterations,
                "threshold": threshold,
                "fragmentation": fragmentation,
                "threads": threads,
                "xmx": xmx,
                "bigwig": bigwig,
                "deep_analysis": deep_analysis,
                "keep_cache": keep_cache,
                "no_control_regression": no_control_reg,
                "extra_args": extra_args,
            }

            config = {
                "treatment_files": treatment_paths,
                "control_files": control_paths if control_paths else [],
                "chrom_sizes": chrom_sizes,
                "save_dir": save_dir,
                "genome": genome,
                "omnipeak_opts": omnipeak_opts,
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")


# =============================================================================
#  Tab 2: Job Monitor
# =============================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Auto-delete jobs older than 7 days
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="op_auto_refresh")
    if st.button("Refresh", key="op_refresh"):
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
                n_treat = len(c.get("treatment_files", []))
                n_ctrl = len(c.get("control_files", []))
                genome_label = c.get("genome", "?")
                ctrl_str = f"+ {n_ctrl} ctrl" if n_ctrl else "no ctrl"
                st.markdown(
                    f"{genome_label} / {n_treat} treatment ({ctrl_str})")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(
                    f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                # Treatment files
                treat_files = c.get("treatment_files", [])
                if treat_files:
                    names = [os.path.basename(f) for f in treat_files]
                    st.markdown(f"**Treatment:** {', '.join(names)}")

                # Control files
                ctrl_files = c.get("control_files", [])
                if ctrl_files:
                    names = [os.path.basename(f) for f in ctrl_files]
                    st.markdown(f"**Control:** {', '.join(names)}")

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
                                file_name="omnipeak_results.zip",
                                mime="application/zip",
                                key=f"dl_op_{job['name']}",
                            )
                    st.info(
                        f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log",
                                 key=f"op_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = (lines[-80:]
                                    if len(lines) > 80 else lines)
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
