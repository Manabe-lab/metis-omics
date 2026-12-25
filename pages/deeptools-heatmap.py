"""
deepTools Heatmap / Profile — peak-centered signal visualization

BAM/bigWig + peak BED → computeMatrix → plotHeatmap / plotProfile
A tool for visually validating peak calling results.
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
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "deeptools_heatmap_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "deeptools_heatmap_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

GENOME_SIZES = {
    "mouse (mm10)": 2652783500,
    "mouse (mm39)": 2654621783,
    "human (hg38)": 2913022398,
}

GENOME_BLACKLISTS = {
    "mouse (mm10)": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm10-blacklist.v2.bed"),
    "mouse (mm39)": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm39-blacklist.v2.bed"),
    "human (hg38)": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "hg38-blacklist.v2.bed"),
}

COLORMAPS = [
    "RdYlBu_r", "RdYlBu", "viridis", "plasma", "inferno", "magma",
    "hot", "hot_r", "coolwarm", "bwr", "seismic",
    "Blues", "Reds", "Greens", "YlOrRd", "PuBuGn",
]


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
    config["save_dir"] = os.path.join(job_dir, "output")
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
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(
        detached_prefix("deeptools-heatmap") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("deepTools Heatmap / Profile")
st.markdown(
    "BAM/bigWig + peak BED → `computeMatrix` → `plotHeatmap` / `plotProfile`\n\n"
    "A tool for visually validating peak calling results. "
    "Displays the signal distribution around peak centers (or across whole regions) as heatmaps and profile plots."
)

tab_run, tab_monitor = st.tabs(["Configuration & Run", "Job Monitor"])

with tab_run:
    # -----------------------------------------------------------------
    # Input Files
    # -----------------------------------------------------------------
    st.markdown("#### Signal files (BAM or bigWig)")
    signal_files = server_file_tree_browser(
        label="Select BAM / bigWig files",
        file_extensions=('.bam', '.bw', '.bigwig'),
        key_prefix="dth_sig",
    )
    if not signal_files:
        signal_files = []

    # Show file types
    if signal_files:
        bam_count = sum(1 for f in signal_files if f.lower().endswith('.bam'))
        bw_count = len(signal_files) - bam_count
        parts = []
        if bam_count:
            parts.append(f"{bam_count} BAM")
        if bw_count:
            parts.append(f"{bw_count} bigWig")
        st.caption(f"Selected: {', '.join(parts)}")

    st.markdown("---")

    st.markdown("#### Peak / Region files")
    st.caption("Selecting multiple peak files displays them side by side as groups on the heatmap "
               "(e.g. comparing MACS2 vs SEACR vs GoPeaks)")
    peak_files = server_file_tree_browser(
        label="Select BED / narrowPeak / broadPeak files",
        file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
        key_prefix="dth_peak",
    )
    if not peak_files:
        peak_files = []

    st.markdown("---")

    # -----------------------------------------------------------------
    # Analysis Mode
    # -----------------------------------------------------------------
    st.markdown("#### Analysis Mode")

    mode = st.selectbox(
        "Mode",
        ["reference-point", "scale-regions"],
        index=0, key="dth_mode",
        help="reference-point: show up/downstream signal relative to the peak center/start/end. "
             "scale-regions: scale each whole peak region to a fixed length.")

    if mode == "reference-point":
        ref_point = st.selectbox(
            "Reference point",
            ["center", "start", "end"],
            index=0, key="dth_refpoint",
            help="center: peak center, start: peak start, end: peak end")

        col_up, col_down = st.columns(2)
        with col_up:
            upstream = st.number_input(
                "Upstream (bp)", min_value=100, max_value=50000,
                value=3000, step=500, key="dth_upstream")
        with col_down:
            downstream = st.number_input(
                "Downstream (bp)", min_value=100, max_value=50000,
                value=3000, step=500, key="dth_downstream")
        body_length = 5000  # not used in reference-point mode
    else:
        col_body, col_up, col_down = st.columns(3)
        with col_body:
            body_length = st.number_input(
                "Region body length (bp)", min_value=500, max_value=50000,
                value=5000, step=500, key="dth_body")
        with col_up:
            upstream = st.number_input(
                "Upstream (bp)", min_value=0, max_value=50000,
                value=3000, step=500, key="dth_upstream_sr")
        with col_down:
            downstream = st.number_input(
                "Downstream (bp)", min_value=0, max_value=50000,
                value=3000, step=500, key="dth_downstream_sr")
        ref_point = "center"  # not used in scale-regions mode

    st.markdown("---")

    # -----------------------------------------------------------------
    # bamCoverage Options (only when BAM input is present)
    # -----------------------------------------------------------------
    has_bam = any(f.lower().endswith('.bam') for f in signal_files) if signal_files else False

    if has_bam:
        st.markdown("#### bamCoverage Options (BAM → bigWig)")

        col1, col2 = st.columns(2)
        with col1:
            bam_normalize = st.selectbox(
                "Normalization",
                ["CPM", "RPGC", "None"],
                index=0, key="dth_norm",
                help="CPM: Counts Per Million, RPGC: 1x genome coverage")

            bam_bin_size = st.number_input(
                "Bin size (bp)", min_value=1, max_value=500,
                value=25, step=5, key="dth_bambin",
                help="Resolution of the coverage calculation")

        with col2:
            bam_smooth = st.number_input(
                "Smooth length (bp)", min_value=0, max_value=1000,
                value=75, step=25, key="dth_smooth",
                help="0 = no smoothing. 3-5x the bin size is recommended")

            frag_auto = st.checkbox(
                "Auto fragment length", value=True, key="dth_frag_auto",
                help="PE: actual fragment size. SE: keep read length")
            if frag_auto:
                extend_reads = "auto"
            else:
                extend_reads = st.number_input(
                    "Fragment length (bp)",
                    min_value=0, max_value=1000, value=150, step=10,
                    key="dth_fraglen",
                    help="0 = no extension (ATAC-seq)")

        # Genome / blacklist (for RPGC)
        genome_label = st.selectbox(
            "Genome", list(GENOME_SIZES.keys()),
            index=0, key="dth_genome")
        eff_genome_size = GENOME_SIZES[genome_label]

        use_blacklist = st.checkbox(
            "Exclude blacklist regions", value=True, key="dth_blacklist")
        blacklist_file = GENOME_BLACKLISTS.get(genome_label) if use_blacklist else None
        if blacklist_file and not os.path.isfile(blacklist_file):
            blacklist_file = None

        st.markdown("---")
    else:
        # Defaults for bigWig-only mode
        bam_normalize = "CPM"
        bam_bin_size = 25
        bam_smooth = 0
        extend_reads = "auto"
        eff_genome_size = 2652783500
        blacklist_file = None
        genome_label = None

    # -----------------------------------------------------------------
    # Heatmap Options
    # -----------------------------------------------------------------
    st.markdown("#### Heatmap / Profile Options")

    col1, col2 = st.columns(2)
    with col1:
        sort_regions = st.selectbox(
            "Sort regions",
            ["descend", "ascend", "no", "keep"],
            index=0, key="dth_sort",
            help="Ordering of regions in the heatmap")

        color_map = st.selectbox(
            "Color map", COLORMAPS,
            index=0, key="dth_cmap")

    with col2:
        use_kmeans = st.checkbox("K-means clustering", value=False, key="dth_use_km")
        if use_kmeans:
            kmeans_k = st.number_input(
                "k (clusters)", min_value=2, max_value=20,
                value=3, step=1, key="dth_km_k")
        else:
            kmeans_k = None

        per_group = st.checkbox(
            "Per-group profile", value=False, key="dth_pergroup",
            help="Show one panel per sample in the profile plot")

    col3, col4 = st.columns(2)
    with col3:
        missing_as_zero = st.checkbox(
            "Treat missing data as zero", value=True, key="dth_missing0")
    with col4:
        out_format = st.selectbox(
            "Output format", ["png", "pdf", "svg"],
            index=0, key="dth_fmt")

    with st.expander("Advanced options"):
        threads = st.number_input(
            "Threads", min_value=1, max_value=32,
            value=4, step=1, key="dth_threads")

    # -----------------------------------------------------------------
    # Submit
    # -----------------------------------------------------------------
    if st.button("Run", type="primary", key="dth_run"):
        errors = []
        if not signal_files:
            errors.append("Please select signal files (BAM/bigWig).")
        if not peak_files:
            errors.append("Please select a peak/region file.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            config = {
                "signal_files": signal_files,
                "peak_files": peak_files,
                "mode": mode,
                "reference_point": ref_point,
                "upstream": upstream,
                "downstream": downstream,
                "body_length": body_length,
                "bamcov_opts": {
                    "bin_size": bam_bin_size,
                    "smooth_length": bam_smooth if bam_smooth > 0 else None,
                    "normalize": bam_normalize,
                    "extend_reads": extend_reads,
                    "effective_genome_size": eff_genome_size,
                    "blacklist": blacklist_file,
                    "threads": threads,
                },
                "heatmap_opts": {
                    "sort_regions": sort_regions,
                    "color_map": color_map,
                    "kmeans": kmeans_k,
                    "missing_data_as_zero": missing_as_zero,
                    "per_group": per_group,
                    "threads": threads,
                    "output_format": out_format,
                },
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "You can track progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")


# =============================================================================
#  Job Monitor
# =============================================================================

with tab_monitor:
    st.subheader("Job Monitor")

    # Clean old jobs (7 days)
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="dth_auto_refresh")
    if st.button("Refresh", key="dth_refresh"):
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
                n = len(c.get("signal_files", []))
                pf = c.get("peak_files", [])
                if not pf:
                    # backward compat with old single peak_file jobs
                    pf = [c["peak_file"]] if c.get("peak_file") else []
                m = c.get("mode", "?")
                st.markdown(f"{n} signals × {len(pf)} peaks / {m}")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")

                st.markdown(f"**Mode:** {c.get('mode', '?')} "
                            f"| **Upstream:** {c.get('upstream', '?')} bp "
                            f"| **Downstream:** {c.get('downstream', '?')} bp")

                hm = c.get("heatmap_opts", {})
                st.markdown(f"**Sort:** {hm.get('sort_regions', '?')} "
                            f"| **Color:** {hm.get('color_map', '?')} "
                            f"| **Format:** {hm.get('output_format', '?')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                # Display images on completion
                if status_str == "done":
                    fmt = hm.get("output_format", "png")

                    # Heatmap
                    hm_file = s.get("heatmap_file")
                    if hm_file and os.path.isfile(hm_file):
                        st.markdown("**Heatmap:**")
                        if fmt == "png":
                            st.image(hm_file, use_container_width=True)
                        else:
                            with open(hm_file, "rb") as fh:
                                st.download_button(
                                    f"Download heatmap.{fmt}",
                                    data=fh,
                                    file_name=f"heatmap.{fmt}",
                                    key=f"dl_hm_{job['name']}",
                                )

                    # Profile
                    pf_file = s.get("profile_file")
                    if pf_file and os.path.isfile(pf_file):
                        st.markdown("**Profile:**")
                        if fmt == "png":
                            st.image(pf_file, use_container_width=True)
                        else:
                            with open(pf_file, "rb") as fh:
                                st.download_button(
                                    f"Download profile.{fmt}",
                                    data=fh,
                                    file_name=f"profile.{fmt}",
                                    key=f"dl_pf_{job['name']}",
                                )

                    # ZIP download
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        st.markdown("---")
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download all results (ZIP)",
                                data=fh,
                                file_name="deeptools_heatmap_results.zip",
                                key=f"dl_zip_{job['name']}",
                            )

                # Log viewer
                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"dth_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
