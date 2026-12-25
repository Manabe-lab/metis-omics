"""
Homer Motif Analysis -- findMotifsGenome.pl motif analysis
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
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "homer_motif_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "homer_motif_worker.py")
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
                   os.path.join(_HOME, "Programs", "homer", "bin"),
                   os.path.join(_HOME, "Programs", "subread", "bin"),
                   os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin")]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("homer-motif") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("Homer Motif Analysis")
st.markdown(
    "De novo motif discovery and known motif enrichment analysis "
    "using findMotifsGenome.pl"
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Peak file ---
    st.markdown("#### Peak file")
    peak_uploaded = st.file_uploader(
        "Upload peak file (BED/narrowPeak/broadPeak/Homer txt)",
        type=["bed", "narrowPeak", "broadPeak", "txt"],
        key="hm_peak_upload")

    if peak_uploaded:
        peak_mode = "upload"
        peak_server = None
    else:
        peak_server = server_file_tree_browser(
            label="Or select peak file from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
            key_prefix="hm_peak",
            multiple=False,
        )
        peak_mode = "server" if peak_server else None

    # Detect narrowPeak
    _peak_name = ""
    if peak_mode == "upload" and peak_uploaded:
        _peak_name = peak_uploaded.name
    elif peak_mode == "server" and peak_server:
        _peak_name = os.path.basename(peak_server)
    _is_narrowpeak = "narrowPeak" in _peak_name.lower() or "narrowpeak" in _peak_name

    st.markdown("---")

    # --- Genome ---
    genome = st.selectbox("Genome", ["mm10", "mm39", "hg38"],
                          key="hm_genome")

    st.markdown("---")

    # --- Background file (optional) ---
    bg_mode = None
    bg_uploaded = None
    bg_server = None

    with st.expander("Background file (usually not required)", expanded=False):
        st.info(
            "**Default (recommended): GC content-matched random genomic regions**\n\n"
            "Peak calling has already selected true peaks using IgG/Input control. "
            "The background for motif analysis is meant to correct sequence composition bias, "
            "so there is no need to use IgG again as background "
            "(Heinz et al. 2010; Tsukanov et al. 2024 NAR Genom Bioinform).\n\n"
            "Custom background is useful for: "
            "comparing peaks between 2 conditions, comparing with specific genomic regions, etc."
        )
        bg_uploaded = st.file_uploader(
            "Upload background file",
            type=["bed", "narrowPeak", "broadPeak", "txt"],
            key="hm_bg_upload")

        if bg_uploaded:
            bg_mode = "upload"
        else:
            bg_server = server_file_tree_browser(
                label="Or select background file from server",
                file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
                key_prefix="hm_bg",
                multiple=False,
            )
            bg_mode = "server" if bg_server else None

    st.markdown("---")

    # --- Known motif database (-mknown) ---
    st.markdown("#### Known motif database")
    _DB_DIR = os.path.join(_STREAMLIT_DIR, "db")
    _is_mouse = genome in ("mm10", "mm39")
    _KNOWN_DB = {
        "Homer built-in (-mset)": None,
        "HOCOMOCO v14 (Mouse, 1245 motifs)": os.path.join(
            _DB_DIR, "hocomoco14", "H14CORE_MOUSE_homer_0.0001.motif"),
        "HOCOMOCO v14 (Human, 1495 motifs)": os.path.join(
            _DB_DIR, "hocomoco14", "H14CORE_HUMAN_homer_0.0001.motif"),
        "JASPAR 2026 CORE vertebrates (1019 motifs)": os.path.join(
            _DB_DIR, "jaspar2026",
            "JASPAR2026_CORE_vertebrates_homer.motif"),
    }
    _default_idx = 0
    known_db_label = st.selectbox(
        "Known motif library",
        list(_KNOWN_DB.keys()), index=_default_idx, key="hm_known_db",
        help="Homer built-in uses -mset option. "
             "HOCOMOCO/JASPAR uses -mknown option with external motif file.")
    known_db_path = _KNOWN_DB[known_db_label]

    if known_db_path and not os.path.isfile(known_db_path):
        st.warning(f"Motif file not found: {os.path.basename(known_db_path)}")
        known_db_path = None

    # --- Basic Options ---
    st.markdown("#### Options")
    col1, col2 = st.columns(2)
    with col1:
        motif_len = st.text_input("Motif lengths (-len)",
                                  value="8,10,12,14", key="hm_len",
                                  help="Comma-separated motif lengths")
        use_summit = False
        if _is_narrowpeak:
            use_summit = st.checkbox(
                "Use summit position (narrowPeak col.10)",
                key="hm_use_summit",
                help="Resize peaks centered on the summit position from narrowPeak. "
                     "Recommended for TF ChIP-seq. Not recommended for histone marks "
                     "(e.g. H3K27ac) as the peak center may be near the NFR.")
        if use_summit:
            size_val = st.number_input("Summit +/- N bp",
                                       min_value=25, max_value=2000,
                                       value=100, step=25, key="hm_summit_size",
                                       help="Extract +/-N bp from the summit position")
            size_option = "summit"
        else:
            size_option = st.selectbox(
                "Region size (-size)", ["given", "Custom"],
                key="hm_size_opt",
                help="given: Use peak coordinates as-is. Custom: Extract from peak center with specified size")
            if size_option == "given":
                size_val = "given"
            else:
                size_val = st.number_input("Fragment size (-size)",
                                           min_value=50, max_value=2000,
                                           value=200, step=50, key="hm_size")
        use_size_filter = st.checkbox(
            "Max peak length filter",
            key="hm_size_filter",
            help="Exclude peaks exceeding the specified length. The filtered BED file is also saved in the output.")
        if use_size_filter:
            max_peak_len = st.number_input(
                "Max peak length (bp)", min_value=100, max_value=100000,
                value=1000, step=100, key="hm_max_peak_len",
                help="Exclude peaks longer than this from the analysis")
        else:
            max_peak_len = 0
        num_motifs = st.number_input("Motifs to optimize (-S)",
                                     min_value=1, max_value=100,
                                     value=25, key="hm_S")
    with col2:
        mismatches = st.number_input("Mismatches (-mis)",
                                     min_value=0, max_value=5,
                                     value=2, key="hm_mis")
        processors = st.number_input("Processors (-p)",
                                     min_value=1, max_value=32,
                                     value=4, key="hm_p")
        if not known_db_path:
            mset = st.selectbox("Motif collection (-mset)",
                                ["auto", "vertebrates", "insects", "worms",
                                 "plants", "yeast", "all"],
                                key="hm_mset")
        else:
            mset = "auto"
            st.caption(f"Using: {known_db_label}")

    cb_col1, cb_col2, cb_col3 = st.columns(3)
    with cb_col1:
        mask = st.checkbox("Mask repeats (-mask)", value=True, key="hm_mask")
        norevopp = st.checkbox("No reverse strand (-norevopp)",
                               key="hm_norevopp")
    with cb_col2:
        nomotif = st.checkbox("Skip de novo (-nomotif)", key="hm_nomotif")
        noknown = st.checkbox("Skip known (-noknown)", key="hm_noknown")
    with cb_col3:
        nocheck = st.checkbox("No de novo vs known check (-nocheck)",
                              key="hm_nocheck")
        bits = st.checkbox("Scale logos (-bits)", key="hm_bits")
        rna = st.checkbox("RNA mode (-rna)", key="hm_rna")

    use_new_bg = st.checkbox(
        "HOMER2 positional background (-useNewBg)",
        value=True, key="hm_useNewBg",
        help="Background selection considering positional dinucleotide content (HOMER2). "
             "Effective for position-dependent sequence biases near TSS. "
             "Increases processing time and memory usage."
    )

    # --- Normalization ---
    norm_options = {"GC% (default)": "gc", "CpG%": "cpg",
                    "No weight": "noweight"}
    norm_label = st.selectbox("Sequence normalization",
                              list(norm_options.keys()),
                              key="hm_norm")
    norm_val = norm_options[norm_label]

    # --- Advanced Options ---
    with st.expander("Advanced options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            use_hyper = st.checkbox(
                "Hypergeometric p-values (-h)", key="hm_hyper",
                help="Use hypergeometric instead of binomial (default)")
            num_seqs = st.number_input(
                "Number of sequences (-N, 0=auto)",
                min_value=0, max_value=500000, value=0, key="hm_N",
                help="Number of sequences for motif finding")
            local_bg = st.number_input(
                "Local background regions (-local, 0=off)",
                min_value=0, max_value=10, value=0, key="hm_local")
            fdr_rand = st.number_input(
                "FDR randomizations (-fdr, 0=off)",
                min_value=0, max_value=1000, value=0, step=10,
                key="hm_fdr")
        with adv_col2:
            nlen = st.number_input(
                "Oligo norm length (-nlen)",
                min_value=1, max_value=10, value=3, key="hm_nlen")
            cache_mb = st.number_input(
                "Cache size MB (-cache)",
                min_value=100, max_value=5000, value=500, step=100,
                key="hm_cache")
            minlp = st.number_input(
                "Stop threshold (-minlp)",
                min_value=-100, max_value=0, value=-10, key="hm_minlp")
            redundant_val = st.number_input(
                "Redundancy filter (-redundant, 0=off)",
                min_value=0.0, max_value=1.0, value=0.0, step=0.1,
                key="hm_redundant",
                help="Remove sequences matching > fraction")
        dump_fasta = st.checkbox("Dump FASTA (-dumpFasta)",
                                 key="hm_dumpfasta")
        chopify = st.checkbox("Chop background (-chopify)",
                              key="hm_chopify",
                              help="Chop large bg regions to avg target size")
        extra_args = st.text_input("Extra arguments", value="",
                                   key="hm_extra",
                                   help="Additional findMotifsGenome.pl args")

    # --- Output dir ---
    save_dir = None
    if peak_mode == "server":
        default_parent = os.path.dirname(peak_server)
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(default_parent, "homer_motif_output"),
            key="hm_save_dir")

    # --- Submit ---
    if st.button("Run Analysis", type="primary", key="hm_run"):
        if not peak_mode:
            st.error("Please select a peak file.")
        else:
            upload_dir = None
            if peak_mode == "upload" or bg_mode == "upload":
                upload_dir = os.path.join(JOBS_DIR,
                                          f"upload_{int(time.time())}")
                os.makedirs(upload_dir, exist_ok=True)

            # Peak file
            if peak_mode == "upload":
                pk_path = os.path.join(upload_dir, peak_uploaded.name)
                with open(pk_path, "wb") as f:
                    f.write(peak_uploaded.getvalue())
            else:
                pk_path = peak_server

            # Background file
            bg_path = None
            if bg_mode == "upload" and bg_uploaded:
                bg_path = os.path.join(upload_dir, bg_uploaded.name)
                with open(bg_path, "wb") as f:
                    f.write(bg_uploaded.getvalue())
            elif bg_mode == "server" and bg_server:
                bg_path = bg_server

            if not save_dir:
                save_dir = os.path.join(
                    upload_dir or JOBS_DIR, "homer_motif_output")

            config = {
                "input_mode": peak_mode,
                "peak_file": pk_path,
                "genome": genome,
                "bg_file": bg_path,
                "save_dir": save_dir,
                "homer_opts": {
                    "len": motif_len,
                    "size": size_val,
                    "size_option": size_option,
                    "use_summit": use_summit,
                    "S": num_motifs,
                    "mis": mismatches,
                    "p": processors,
                    "mask": mask,
                    "norevopp": norevopp,
                    "nomotif": nomotif,
                    "rna": rna,
                    "mset": mset,
                    "known_db": known_db_path,
                    "noknown": noknown,
                    "nocheck": nocheck,
                    "bits": bits,
                    "norm": norm_val,
                    "h": use_hyper,
                    "N": num_seqs if num_seqs > 0 else None,
                    "local": local_bg,
                    "redundant": redundant_val if redundant_val > 0 else None,
                    "fdr": fdr_rand,
                    "nlen": nlen,
                    "cache": cache_mb,
                    "minlp": minlp,
                    "dumpFasta": dump_fasta,
                    "chopify": chopify,
                    "useNewBg": use_new_bg,
                    "extra_args": extra_args,
                    "max_peak_len": max_peak_len,
                },
            }
            if upload_dir:
                config["upload_dir"] = upload_dir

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
                               key="hm_auto_refresh")
    if st.button("Refresh", key="hm_refresh"):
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
                st.markdown(f"{c.get('genome', '?')} / "
                            f"{os.path.basename(c.get('peak_file', '?'))}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                opts = c.get("homer_opts", {})
                st.markdown(f"**Options:** -len {opts.get('len', '?')} "
                            f"-size {opts.get('size', '?')} "
                            f"-S {opts.get('S', '?')} "
                            f"-p {opts.get('p', '?')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_hm_{job['name']}",
                            )

                    if c.get("input_mode") == "server":
                        st.info(
                            f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"hm_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
