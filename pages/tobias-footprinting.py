"""
TOBIAS Footprinting -- ATAC-seq TF footprinting pipeline
ATACorrect -> FootprintScores -> BINDetect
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
import tempfile
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "tobias_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "tobias_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

# Genome FASTA paths
_GENOME_DIR = os.path.join(_STREAMLIT_DIR, "db", "genome")
_GENOME_FASTA = {
    "mm10": os.path.join(_GENOME_DIR, "mm10.fa"),
    "mm39": os.path.join(_GENOME_DIR, "mm39.fa"),
    "hg38": os.path.join(_GENOME_DIR, "hg38.fa"),
}

# Blacklist paths
_BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")

# Motif database paths
_MOTIF_DBS = {
    "JASPAR 2026 (all)": {
        "type": "jaspar_dir",
        "path": os.path.join(_STREAMLIT_DIR, "db", "jaspar2026", "pfms_jaspar"),
    },
    "HOCOMOCO v14 (CORE, all)": {
        "type": "file",
        "path": os.path.join(_STREAMLIT_DIR, "db", "hocomoco14",
                             "H14CORE_homer_format_0.001.motif"),
    },
    "HOCOMOCO v14 (CORE, Human)": {
        "type": "file",
        "path": os.path.join(_STREAMLIT_DIR, "db", "hocomoco14",
                             "H14CORE_HUMAN_homer_0.001.motif"),
    },
    "HOCOMOCO v14 (CORE, Mouse)": {
        "type": "file",
        "path": os.path.join(_STREAMLIT_DIR, "db", "hocomoco14",
                             "H14CORE_MOUSE_homer_0.001.motif"),
    },
    "Custom": {
        "type": "custom",
        "path": None,
    },
}


def prepare_jaspar_combined(jaspar_dir, save_dir):
    """Concatenate individual .jaspar files into one combined file for TOBIAS."""
    combined_path = os.path.join(save_dir, "combined_jaspar.jaspar")
    import glob as globmod
    jaspar_files = sorted(globmod.glob(os.path.join(jaspar_dir, "*.jaspar")))
    if not jaspar_files:
        raise FileNotFoundError(f"No .jaspar files found in {jaspar_dir}")
    with open(combined_path, "w") as out:
        for jf in jaspar_files:
            with open(jf) as inp:
                out.write(inp.read())
            out.write("\n")
    return combined_path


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
        detached_prefix("tobias-footprinting") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("TOBIAS Footprinting")
st.caption("ATAC-seq TF footprinting: ATACorrect -> FootprintScores -> BINDetect")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:
    # --- Species / Genome ---
    species = st.selectbox("Select species", ["Mouse", "Human"],
                           key="tob_species")
    _genomes = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
    genome = st.selectbox("Genome", _genomes, key="tob_genome")

    # Check genome FASTA
    genome_fasta = _GENOME_FASTA.get(genome)
    if genome_fasta and os.path.isfile(genome_fasta):
        st.caption(f"Genome FASTA: `{os.path.basename(genome_fasta)}`")
    else:
        st.warning(f"Genome FASTA not found for {genome}. Please select manually.")
        genome_fasta = None

    # --- ATAC BAM ---
    st.markdown("#### ATAC-seq BAM")
    bam_uploaded = st.file_uploader(
        "Upload ATAC-seq BAM file", type="bam",
        key="tob_bam_upload")

    if bam_uploaded:
        bam_mode = "upload"
    else:
        bam_path = server_file_browser(
            label="Or select BAM from server",
            file_extensions=('.bam',),
            key_prefix="tob_bam",
            multiple=False,
        )
        bam_mode = "server" if bam_path else None

    # --- Peak file ---
    st.markdown("---")
    st.markdown("#### Peak File (BED)")
    peak_uploaded = st.file_uploader(
        "Upload peak file", type=["bed", "narrowPeak", "broadPeak"],
        key="tob_peak_upload")

    if peak_uploaded:
        peak_mode = "upload"
    else:
        peak_path = server_file_browser(
            label="Or select peak file from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
            key_prefix="tob_peak",
            multiple=False,
        )
        peak_mode = "server" if peak_path else None

    # --- Compare BAM (optional, 2-condition comparison) ---
    st.markdown("---")
    st.markdown("#### Compare BAM (optional -- 2-condition comparison)")
    st.caption("Specify to compare footprinting between 2 conditions. Omit for single-condition analysis.")
    compare_uploaded = st.file_uploader(
        "Upload comparison BAM", type="bam",
        key="tob_compare_upload")

    if compare_uploaded:
        compare_mode = "upload"
    else:
        compare_path = server_file_browser(
            label="Or select comparison BAM from server",
            file_extensions=('.bam',),
            key_prefix="tob_compare",
            multiple=False,
        )
        compare_mode = "server" if compare_path else None

    # --- Motif database ---
    st.markdown("---")
    st.markdown("#### Motif Database")
    motif_choice = st.selectbox("Motif database",
                                list(_MOTIF_DBS.keys()),
                                key="tob_motif_db")

    custom_motif_path = None
    if motif_choice == "Custom":
        custom_motif_path = server_file_browser(
            label="Select motif file",
            file_extensions=('.jaspar', '.motif', '.meme', '.pfm'),
            key_prefix="tob_custom_motif",
            multiple=False,
        )

    # --- Parameters ---
    st.markdown("---")
    st.markdown("#### Parameters")
    col1, col2 = st.columns(2)
    with col1:
        condition_name = st.text_input("Condition name", value="condition1",
                                       key="tob_cond_name")
        window = st.number_input("ATACorrect window size", value=100,
                                 min_value=50, max_value=500,
                                 key="tob_window",
                                 help="Window size for bias correction. Default: 100")
    with col2:
        compare_condition_name = st.text_input("Compare condition name",
                                               value="condition2",
                                               key="tob_cond2_name",
                                               disabled=(compare_mode is None))

    # --- Blacklist ---
    st.markdown("#### Blacklist")
    _BL_TYPES = ["ENCODEv2", "ATAC (mm10 only)", "None"]
    _BL_FILES = {
        "ENCODEv2": "{genome}-blacklist.v2.bed",
        "ATAC (mm10 only)": "mm10.ENCODE.ATAC.bed",
        "None": None,
    }
    bl_choice = st.selectbox("Built-in blacklist", _BL_TYPES,
                             index=0, key="tob_bl_type")

    blacklist_path = None
    if bl_choice != "None":
        bl_template = _BL_FILES[bl_choice]
        if "{genome}" in bl_template:
            bl_file = os.path.join(_BL_DIR, bl_template.format(genome=genome))
        else:
            bl_file = os.path.join(_BL_DIR, bl_template)
        if os.path.isfile(bl_file):
            blacklist_path = bl_file
            st.caption(f"Using: `{os.path.basename(bl_file)}`")
        else:
            st.warning(f"Blacklist not found: {os.path.basename(bl_file)}")

    # --- Output dir ---
    save_dir = None
    if bam_mode == "server":
        st.markdown("---")
        default_parent = os.path.dirname(bam_path) if bam_path else JOBS_DIR
        save_dir = st.text_input("Save to",
                                 value=os.path.join(default_parent, "tobias_output"),
                                 key="tob_save_dir")

    # --- Submit ---
    if st.button("Run TOBIAS", type="primary"):
        if not bam_mode:
            st.error("Please select an ATAC-seq BAM file.")
        elif not peak_mode:
            st.error("Please select a peak file.")
        elif not genome_fasta:
            st.error("Genome FASTA not found.")
        else:
            # Prepare upload dir
            upload_dir = None
            needs_upload = (bam_mode == "upload" or peak_mode == "upload"
                            or compare_mode == "upload")
            if needs_upload:
                upload_dir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Handle BAM
            if bam_mode == "upload":
                b_path = os.path.join(upload_dir, bam_uploaded.name)
                with open(b_path, "wb") as f:
                    f.write(bam_uploaded.getvalue())
            else:
                b_path = bam_path

            # Handle peak
            if peak_mode == "upload":
                p_path = os.path.join(upload_dir, peak_uploaded.name)
                with open(p_path, "wb") as f:
                    f.write(peak_uploaded.getvalue())
            else:
                p_path = peak_path

            # Handle compare BAM
            c_bam = None
            if compare_mode == "upload":
                c_bam = os.path.join(upload_dir, compare_uploaded.name)
                with open(c_bam, "wb") as f:
                    f.write(compare_uploaded.getvalue())
            elif compare_mode == "server":
                c_bam = compare_path

            if not save_dir:
                save_dir = os.path.join(upload_dir or JOBS_DIR, "tobias_output")

            # Resolve motif file
            motif_db_info = _MOTIF_DBS[motif_choice]
            if motif_db_info["type"] == "jaspar_dir":
                # Concatenate JASPAR files
                os.makedirs(save_dir, exist_ok=True)
                try:
                    motif_file = prepare_jaspar_combined(
                        motif_db_info["path"], save_dir)
                    st.caption(f"Combined JASPAR motifs -> `{os.path.basename(motif_file)}`")
                except FileNotFoundError as e:
                    st.error(str(e))
                    st.stop()
            elif motif_db_info["type"] == "custom":
                if not custom_motif_path:
                    st.error("Please select a custom motif file.")
                    st.stop()
                motif_file = custom_motif_path
            else:
                motif_file = motif_db_info["path"]
                if not os.path.isfile(motif_file):
                    st.error(f"Motif file not found: {motif_file}")
                    st.stop()

            config = {
                "input_mode": bam_mode,
                "bam_file": b_path,
                "peak_file": p_path,
                "genome_fasta": genome_fasta,
                "motif_file": motif_file,
                "save_dir": save_dir,
                "blacklist_path": blacklist_path,
                "condition_name": condition_name,
                "compare_bam": c_bam,
                "compare_condition_name": compare_condition_name if c_bam else None,
                "tobias_opts": {
                    "window": window,
                },
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

            job_id = submit_job(config)
            mode_label = "2-condition comparison" if c_bam else "single condition"
            st.success(f"Job submitted (ID: {job_id}, {mode_label}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser. "
                    "TOBIAS requires significant computation time, please be patient.")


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
                               key="tob_auto_refresh")
    if st.button("Refresh", key="tob_refresh"):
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
                cond = c.get("condition_name", "?")
                is_cmp = c.get("compare_bam") is not None
                mode = f"{cond} vs {c.get('compare_condition_name', '?')}" if is_cmp else cond
                st.markdown(f"[{'2-cond' if is_cmp else '1-cond'}] {mode}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")
                st.markdown(f"**BAM:** `{os.path.basename(c.get('bam_file', '?'))}`")
                if c.get("compare_bam"):
                    st.markdown(f"**Compare BAM:** `{os.path.basename(c['compare_bam'])}`")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    total_tfs = s.get("total_tfs", 0)
                    is_cmp = s.get("is_comparison", False)
                    st.success(
                        f"**TFs analysed:** {total_tfs}  \n"
                        f"**Mode:** {'2-condition comparison' if is_cmp else 'single condition'}"
                    )

                    # Show key output files
                    results_file = s.get("results_file")
                    if results_file and os.path.isfile(results_file):
                        st.caption(f"Results: `{results_file}`")

                    # Download ZIP
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_tob_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"tob_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
