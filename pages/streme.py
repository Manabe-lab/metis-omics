"""
STREME Motif Analysis -- MEME Suite de novo motif discovery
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
from helper_func import server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "streme_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "streme_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

# Genome FASTA paths - configure via environment variable GENOME_FASTA_DIR
_GENOME_DIR = os.environ.get("GENOME_FASTA_DIR", os.path.join(_HOME, "genomes"))
GENOME_FASTA = {
    "mm10": os.path.join(_GENOME_DIR, "mm10", "genome.fa"),
    "mm39": os.path.join(_GENOME_DIR, "mm39", "genome.fa"),
    "hg38": os.path.join(_GENOME_DIR, "hg38", "genome.fa"),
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
    extra_paths = [os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
                   os.path.join(_HOME, "bin"),
                   os.path.join(_HOME, "Programs", "NGStools")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("streme") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("STREME Motif Analysis")
st.markdown(
    "De novo motif discovery using MEME Suite **STREME**.\n\n"
    "Accepts BED/narrowPeak/broadPeak or FASTA files as input "
    "and automatically detects statistically significant motifs."
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:

    # --- Input type ---
    input_type = st.radio("Input type", ["Peak file (BED)", "FASTA"],
                          horizontal=True, key="st_input_type")
    is_bed = input_type == "Peak file (BED)"

    st.markdown("---")

    # --- Input file ---
    st.markdown("#### Input file")
    if is_bed:
        st.caption("BED/narrowPeak/broadPeak -> automatic FASTA conversion via bedtools getfasta")
        input_uploaded = st.file_uploader(
            "Upload peak file",
            type=["bed", "narrowPeak", "broadPeak"],
            key="st_input_upload")
        if input_uploaded:
            input_mode = "upload"
            input_server = None
        else:
            input_server = server_file_tree_browser(
                label="Or select peak file from server",
                file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
                key_prefix="st_input",
                multiple=False,
            )
            input_mode = "server" if input_server else None
    else:
        input_uploaded = st.file_uploader(
            "Upload FASTA file",
            type=["fa", "fasta"],
            key="st_fasta_upload")
        if input_uploaded:
            input_mode = "upload"
            input_server = None
        else:
            input_server = server_file_tree_browser(
                label="Or select FASTA file from server",
                file_extensions=('.fa', '.fasta', '.fna'),
                key_prefix="st_fasta",
                multiple=False,
            )
            input_mode = "server" if input_server else None

    st.markdown("---")

    # --- Genome (for BED->FASTA) ---
    genome = st.selectbox("Genome", ["mm10", "mm39", "hg38"],
                          key="st_genome",
                          help="Used for BED->FASTA conversion (not needed for FASTA input)")
    genome_fasta = GENOME_FASTA.get(genome, "")

    if is_bed and genome_fasta and not os.path.isfile(genome_fasta):
        st.warning(f"Genome FASTA not found: {genome_fasta}")

    st.markdown("---")

    # --- Control sequences (optional) ---
    with st.expander("Control sequences (usually not required)", expanded=False):
        st.info(
            "**Default (recommended): k-mer frequency-preserving shuffle of input sequences**\n\n"
            "STREME creates a background model by shuffling the input sequences by default. "
            "This appropriately corrects for sequence composition bias, so additional controls "
            "are usually not needed.\n\n"
            "Custom controls are useful for: "
            "comparing peaks between 2 conditions, comparing with all promoter regions, etc."
        )
        ctrl_uploaded = st.file_uploader(
            "Upload control file (BED/FASTA)",
            type=["bed", "narrowPeak", "broadPeak", "fa", "fasta"],
            key="st_ctrl_upload")

        if ctrl_uploaded:
            ctrl_mode = "upload"
            ctrl_server = None
            # Detect type from extension
            ctrl_name = ctrl_uploaded.name.lower()
            ctrl_type = "fasta" if ctrl_name.endswith(('.fa', '.fasta')) else "bed"
        else:
            ctrl_server = server_file_tree_browser(
                label="Or select control file from server",
                file_extensions=('.bed', '.narrowPeak', '.broadPeak',
                                 '.fa', '.fasta'),
                key_prefix="st_ctrl",
                multiple=False,
            )
            if ctrl_server:
                ctrl_mode = "server"
                ctrl_type = "fasta" if ctrl_server.lower().endswith(
                    ('.fa', '.fasta')) else "bed"
            else:
                ctrl_mode = None
                ctrl_type = None

    st.markdown("---")

    # --- Peak preprocessing (BED only) ---
    if is_bed:
        # Detect narrowPeak
        _st_peak_name = ""
        if input_mode == "upload" and input_uploaded:
            _st_peak_name = input_uploaded.name
        elif input_mode == "server" and input_server:
            _st_peak_name = os.path.basename(input_server)
        _st_is_narrowpeak = "narrowpeak" in _st_peak_name.lower()

        st.markdown("#### Peak preprocessing")
        pp_col1, pp_col2 = st.columns(2)
        with pp_col1:
            use_summit = False
            if _st_is_narrowpeak:
                use_summit = st.checkbox(
                    "Use summit position (narrowPeak col.10)",
                    key="st_use_summit",
                    help="Resize peaks centered on the summit position from narrowPeak. "
                         "Recommended for TF ChIP-seq. Not recommended for histone marks "
                         "(e.g. H3K27ac) as the peak center may be near the NFR.")
            if use_summit:
                center_size = st.number_input(
                    "Summit +/- N bp", min_value=25, max_value=5000,
                    value=100, step=25, key="st_summit_size",
                    help="Extract +/-N bp from the summit position (total 2N bp)")
            else:
                region_size = st.selectbox(
                    "Region size", ["given", "Custom"],
                    key="st_region_size",
                    help="given: Use peak coordinates as-is. "
                         "Custom: Extract from peak center with specified size (recommended 100-200bp for TF)")
                if region_size == "Custom":
                    center_size = st.number_input(
                        "Center +/- N bp", min_value=25, max_value=5000,
                        value=100, step=25, key="st_center_size",
                        help="Extract +/-N bp from peak center (total 2N bp)")
                else:
                    center_size = 0
        with pp_col2:
            use_size_filter = st.checkbox(
                "Max peak length filter",
                key="st_size_filter",
                help="Exclude peaks exceeding the specified length. The filtered BED file is also saved in the output.")
            if use_size_filter:
                max_peak_len = st.number_input(
                    "Max peak length (bp)", min_value=100, max_value=100000,
                    value=1000, step=100, key="st_max_peak_len",
                    help="Exclude peaks longer than this from the analysis")
            else:
                max_peak_len = 0
        st.markdown("---")

    # --- Basic Options ---
    st.markdown("#### Options")
    col1, col2 = st.columns(2)

    with col1:
        minw = st.number_input("Min motif width (--minw)",
                               min_value=3, max_value=30,
                               value=8, key="st_minw",
                               help="Minimum motif width to search (bp)")
        maxw = st.number_input("Max motif width (--maxw)",
                               min_value=3, max_value=30,
                               value=15, key="st_maxw",
                               help="Maximum motif width to search (bp)")
        thresh = st.number_input("Significance threshold (--thresh)",
                                 min_value=0.0, max_value=1.0,
                                 value=0.05, step=0.01, format="%.3f",
                                 key="st_thresh",
                                 help="p-value (or E-value) significance threshold. Motifs above this are not reported.")
        rna = st.checkbox("RNA mode (--rna)", key="st_rna",
                          help="RNA sequence analysis mode. Switches alphabet from DNA to RNA.")

    with col2:
        nmotifs = st.number_input("Max motifs (--nmotifs, 0=auto)",
                                  min_value=0, max_value=100,
                                  value=10, key="st_nmotifs",
                                  help="Maximum number of motifs to report. 0 = auto-detect until threshold.")
        order = st.number_input("Background order (--order)",
                                min_value=0, max_value=5,
                                value=2, key="st_order",
                                help="Markov order of the background model. Higher values correct for more complex backgrounds.")
        objfun = st.selectbox("Objective function (--objfun)",
                              ["de (Differential Enrichment)",
                               "cd (Central Distance)"],
                              key="st_objfun",
                              help="de: Differential enrichment between target vs control (default). "
                                   "cd: Motif detection based on distance from peak center.")
        align = st.selectbox("Site alignment (--align)",
                             ["center", "left", "right"],
                             key="st_align",
                             help="Sequence alignment reference point. center: peak center-based (recommended).")

    # --- Advanced Options ---
    with st.expander("Advanced Options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            patience = st.number_input("Patience (--patience)",
                                       min_value=1, max_value=50,
                                       value=3, key="st_patience",
                                       help="Stop search after this many consecutive motifs failing to meet threshold.")
            neval = st.number_input("Seeds to evaluate (--neval)",
                                    min_value=1, max_value=200,
                                    value=25, key="st_neval",
                                    help="Number of seed (candidate motif) evaluations per width. Higher = more accurate but slower.")
            nref = st.number_input("Seeds to refine (--nref)",
                                   min_value=0, max_value=50,
                                   value=4, key="st_nref",
                                   help="Number of seeds to refine after evaluation. 0 = skip refinement.")
        with adv_col2:
            niter = st.number_input("Max refinement iterations (--niter)",
                                    min_value=1, max_value=100,
                                    value=20, key="st_niter",
                                    help="Maximum iterations for motif refinement.")
            seed = st.number_input("Random seed (--seed)",
                                   min_value=0, max_value=999999,
                                   value=0, key="st_seed",
                                   help="Random seed. 0 = random. Set a fixed value for reproducibility.")
            hofract = st.number_input("Hold-out fraction (--hofract)",
                                      min_value=0.0, max_value=0.5,
                                      value=0.1, step=0.05, format="%.2f",
                                      key="st_hofract",
                                      help="Fraction of sequences held out for validation. Used to prevent overfitting.")
        evalue = st.checkbox("Use E-value threshold (--evalue)",
                             key="st_evalue",
                             help="Use E-value (multiple testing corrected) instead of p-value as threshold.")
        extra_args = st.text_input("Extra arguments", value="",
                                   key="st_extra",
                                   help="Additional arguments to pass to STREME (e.g. --totallength 4000000)")

    # --- Output dir ---
    save_dir = None
    if input_mode == "server":
        default_parent = os.path.dirname(input_server)
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "streme_output"),
            key="st_save_dir")

    # --- Submit ---
    if st.button("Run STREME", type="primary", key="st_run"):
        if not input_mode:
            st.error("Please select an input file.")
        elif is_bed and not os.path.isfile(genome_fasta):
            st.error(f"Genome FASTA not found: {genome_fasta}")
        elif minw > maxw:
            st.error("Min width must be <= Max width")
        else:
            upload_dir = None
            if input_mode == "upload" or ctrl_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR,
                                          f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Input file
            if input_mode == "upload":
                in_path = os.path.join(upload_dir, input_uploaded.name)
                with open(in_path, "wb") as f:
                    f.write(input_uploaded.getvalue())
            else:
                in_path = input_server

            # Control file
            ctrl_path = None
            ctrl_type_final = None
            if ctrl_mode == "upload" and ctrl_uploaded:
                ctrl_path = os.path.join(upload_dir, ctrl_uploaded.name)
                with open(ctrl_path, "wb") as f:
                    f.write(ctrl_uploaded.getvalue())
                ctrl_type_final = ctrl_type
            elif ctrl_mode == "server" and ctrl_server:
                ctrl_path = ctrl_server
                ctrl_type_final = ctrl_type

            if not save_dir:
                save_dir = os.path.join(
                    upload_dir or JOBS_DIR, "streme_output")

            # Parse objfun value
            objfun_val = objfun.split(" ")[0]

            streme_opts = {
                "minw": minw,
                "maxw": maxw,
                "thresh": thresh,
                "evalue": evalue,
                "nmotifs": nmotifs,
                "order": order,
                "objfun": objfun_val,
                "align": align,
                "rna": rna,
                "patience": patience,
                "neval": neval,
                "nref": nref,
                "niter": niter,
                "seed": seed,
                "hofract": hofract,
                "extra_args": extra_args,
            }

            config = {
                "input_file": in_path,
                "input_type": "bed" if is_bed else "fasta",
                "genome": genome,
                "genome_fasta": genome_fasta if is_bed else "",
                "control_file": ctrl_path,
                "control_type": ctrl_type_final,
                "save_dir": save_dir,
                "streme_opts": streme_opts,
                "center_size": center_size if is_bed else 0,
                "max_peak_len": max_peak_len if is_bed else 0,
                "use_summit": use_summit if is_bed else False,
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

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
                               key="st_auto_refresh")
    if st.button("Refresh", key="st_refresh"):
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
                in_type = c.get("input_type", "?")
                in_file = os.path.basename(c.get("input_file", "?"))
                st.markdown(f"{c.get('genome', '?')} / {in_type} / {in_file}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                opts = c.get("streme_opts", {})
                st.markdown(
                    f"**Options:** --minw {opts.get('minw', '?')} "
                    f"--maxw {opts.get('maxw', '?')} "
                    f"--thresh {opts.get('thresh', '?')} "
                    f"--objfun {opts.get('objfun', '?')}")

                if s.get("num_motifs") is not None:
                    st.markdown(f"**Motifs found:** {s['num_motifs']}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="streme_results.zip",
                                mime="application/zip",
                                key=f"dl_st_{job['name']}",
                            )

                    if c.get("input_type") != "upload":
                        st.info(
                            f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"st_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
