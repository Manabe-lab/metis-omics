"""
Velocyto (BAM -> loom) — generates spliced/unspliced counts for RNA velocity

Creates a loom file from a cellranger possorted BAM using `velocyto run`.
Computation runs as a background job (velocyto_worker.py, using the
velocyto_env conda environment), so it keeps running even if the browser
tab is closed — equivalent to running Velocyto from SCALA, but detached
from the page session.
"""

import streamlit as st
import os
import json
import time
import subprocess
from metis_detach import detached_prefix
from datetime import datetime
from pathlib import Path

from helper_func import (server_file_tree_browser, server_folder_tree_saver,
                         SCALA_PF_ROOT, NGS_ROOT_DIR)

st.set_page_config(page_title="Velocyto", page_icon="🚀", layout="wide")
st.title("🚀 Velocyto — BAM → loom (spliced/unspliced)")
st.caption("Generates an RNA-velocity loom file from a cellranger BAM (CB/UB tags required). "
           "Includes sorting the BAM by cell barcode, so full-size BAMs can take several hours.")

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "velocyto_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "velocyto_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {"queued": "gray", "processing": "orange",
                 "done": "green", "error": "red"}

BAM_ROOTS = {
    "SCALA Personal Folders": SCALA_PF_ROOT,
    "NGS server": NGS_ROOT_DIR,
}

_CELLRANGER_REF_DIR = os.environ.get(
    "CELLRANGER_REF_DIR", os.path.expanduser("~/cellranger_refs")
)
_GTF_RES = os.environ.get(
    "GTF_RESOURCES_DIR", os.path.expanduser("~/gtf_resources")
)
GTF_PRESETS = {
    "mm10-2020": [
        os.path.join(_CELLRANGER_REF_DIR, "refdata-gex-mm10-2020-A", "genes", "genes.gtf"),
        f"{_GTF_RES}/mm10_genes.gtf",
    ],
    "GRCm39-2024": [
        os.path.join(_CELLRANGER_REF_DIR, "refdata-gex-GRCm39-2024-A", "genes", "genes.gtf.gz"),
        f"{_GTF_RES}/GRCm39_genes.gtf.gz",
    ],
    "GRCh38-2020": [
        os.path.join(_CELLRANGER_REF_DIR, "refdata-gex-GRCh38-2020-A", "genes", "genes.gtf"),
        f"{_GTF_RES}/GRCh38_genes.gtf",
    ],
    "GRCh38-2024": [
        os.path.join(_CELLRANGER_REF_DIR, "refdata-gex-GRCh38-2024-A", "genes", "genes.gtf.gz"),
    ],
}
MASK_PRESETS = {
    "mm10 RepeatMasker (UCSC rmsk)": [
        f"{_GTF_RES}/mm10_rmsk.gtf",
    ],
}


def _first_existing(paths):
    for p in paths:
        if os.path.isfile(p):
            return p
    return None


def default_sample_name(bam_path):
    stem = os.path.splitext(os.path.basename(bam_path))[0]
    if stem in ("possorted_genome_bam", "sample_alignments"):
        return os.path.basename(os.path.dirname(bam_path)) or stem
    return stem


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =============================================================================
#  Tab 1: Run
# =============================================================================
with tab_run:

    @st.fragment
    def _run_tab():
        st.markdown("### 1. Select BAM(s) (cellranger possorted BAM, multiple allowed)")
        root_label = st.radio("BAM location", list(BAM_ROOTS.keys()),
                              horizontal=True, key="vc_root")
        bams = server_file_tree_browser(
            label="BAM files",
            root_dir=BAM_ROOTS[root_label],
            file_extensions=(".bam",),
            key_prefix=f"vc_bam_{root_label.split()[0].lower()}",
        )
        if not bams:
            st.info("Please select a BAM (e.g. possorted_genome_bam.bam). "
                    "A matching .bai index must be present in the same folder.")
            return

        missing_bai = [b for b in bams
                       if not os.path.isfile(b + ".bai")
                       and not os.path.isfile(b.replace(".bam", ".bai"))]
        if missing_bai:
            st.warning("⚠️ No .bai found for: " +
                       ", ".join(os.path.basename(b) for b in missing_bai))

        # Sample names (loom file names)
        st.markdown("### 2. Sample names (loom file names)")
        names = {}
        for b in bams:
            key = f"vc_name_{hash(b)}"
            names[b] = st.text_input(
                f"`…/{os.path.basename(os.path.dirname(b))}/{os.path.basename(b)}`",
                value=default_sample_name(b), key=key)

        st.markdown("### 3. GTF annotation")
        avail_presets = {k: _first_existing(v) for k, v in GTF_PRESETS.items()}
        avail_presets = {k: p for k, p in avail_presets.items() if p}
        gtf_options = list(avail_presets.keys()) + ["Custom (select from tree)"]
        gtf_choice = st.selectbox("GTF", gtf_options, key="vc_gtf_choice")
        if gtf_choice in avail_presets:
            gtf = avail_presets[gtf_choice]
            st.caption(f"Using: `{gtf}`")
        else:
            gtf = server_file_tree_browser(
                label="GTF file", root_dir=NGS_ROOT_DIR,
                file_extensions=(".gtf", ".gtf.gz"),
                key_prefix="vc_gtf", multiple=False)

        # Mask GTF (optional)
        use_mask = st.checkbox(
            "Use repeat mask GTF (officially recommended by velocyto, optional)",
            value=False, key="vc_use_mask",
            help="Prevents reads from expressed repeat regions from distorting "
                 "spliced/unspliced counts. The loom is created without it too.")
        mask_gtf = None
        if use_mask:
            avail_masks = {k: _first_existing(v) for k, v in MASK_PRESETS.items()}
            avail_masks = {k: p for k, p in avail_masks.items() if p}
            mask_options = list(avail_masks.keys()) + ["Custom (select from tree)"]
            mask_choice = st.selectbox("Mask GTF", mask_options, key="vc_mask_choice")
            if mask_choice in avail_masks:
                mask_gtf = avail_masks[mask_choice]
                st.caption(f"Using: `{mask_gtf}`")
            else:
                mask_gtf = server_file_tree_browser(
                    label="Mask GTF file", root_dir=NGS_ROOT_DIR,
                    file_extensions=(".gtf", ".gtf.gz"),
                    key_prefix="vc_mask", multiple=False)

        st.markdown("### 4. Output destination")
        save_dir = server_folder_tree_saver(
            label="Destination folder for the loom",
            root_dir=BAM_ROOTS["SCALA Personal Folders"],
            key_prefix="vc_out",
            last_dir_key="last_velocyto_out",
        )

        import multiprocessing
        threads = st.slider("Threads (samtools sort)", 1,
                            multiprocessing.cpu_count(),
                            min(8, multiprocessing.cpu_count()), key="vc_threads")

        st.markdown("### 5. Run")
        if not gtf:
            st.info("Please select a GTF.")
            return
        if use_mask and not mask_gtf:
            st.info("Please select a mask GTF (or disable masking).")
            return
        if not save_dir:
            st.info("Please select a destination folder.")
            return

        if st.button(f"🚀 Run velocyto ({len(bams)} BAM → loom, background)",
                     type="primary", key="vc_submit"):
            job_id = str(int(time.time()))
            job_dir = os.path.join(JOBS_DIR, job_id)
            os.makedirs(job_dir, exist_ok=True)
            config = {
                "bams": bams,
                "gtf": gtf,
                "mask_gtf": mask_gtf,
                "threads": int(threads),
                "save_dir": save_dir,
                "sample_names": names,
                "job_id": job_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            with open(os.path.join(job_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            with open(os.path.join(job_dir, "status.json"), "w") as f:
                json.dump({"status": "queued", "step": "Waiting to start",
                           "progress_pct": 0, "started_at": None,
                           "finished_at": None, "error": None}, f, indent=2)
            log_file = open(os.path.join(job_dir, "nohup.out"), "w")
            subprocess.Popen(
                detached_prefix("velocyto") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
                stdout=log_file, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            st.success(f"✅ Velocyto job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser. "
                    "When finished, the loom is placed in the destination folder as <sample name>.loom.")

    _run_tab()

# =============================================================================
#  Tab 2: Job Monitor
# =============================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    _old = time.time() - 14 * 86400
    if os.path.isdir(JOBS_DIR):
        import shutil as _sh
        for _j in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _j)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old:
                _sh.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="vc_auto_refresh")
    if st.button("Refresh", key="vc_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _vc_monitor():
        jobs = []
        if os.path.isdir(JOBS_DIR):
            for name in sorted(os.listdir(JOBS_DIR), reverse=True):
                jd = os.path.join(JOBS_DIR, name)
                if os.path.isdir(jd):
                    jobs.append((name, jd,
                                 load_json(os.path.join(jd, "status.json"),
                                           {"status": "unknown", "step": "",
                                            "progress_pct": 0}),
                                 load_json(os.path.join(jd, "config.json"), {})))
        if not jobs:
            st.info("No jobs found.")
        for name, jd, s, c in jobs:
            status_str = s.get("status", "unknown")
            color = STATUS_COLORS.get(status_str, "gray")
            col_id, col_st, col_info = st.columns([2, 2, 5])
            with col_id:
                st.markdown(f"**Job {name}**")
            with col_st:
                st.markdown(f":{color}[{status_str.upper()}]")
            with col_info:
                st.markdown(f"{len(c.get('bams', []))} BAM → "
                            f"`{c.get('save_dir', '?')}`"
                            + (" (with mask)" if c.get("mask_gtf") else ""))
            st.progress(min(s.get("progress_pct", 0), 100) / 100,
                        text=s.get("step", ""))
            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                            f"**Started:** {s.get('started_at', '-')}  \n"
                            f"**Finished:** {s.get('finished_at', '-')}  \n"
                            f"**GTF:** `{c.get('gtf', '?')}`")
                for b in c.get("bams", []):
                    st.caption(f"• {b}")
                if s.get("error"):
                    st.error(s["error"])
                if status_str == "done":
                    st.success("Generated loom file(s):")
                    for lm in s.get("looms", []):
                        st.markdown(f"- `{lm}`")
                    st.caption("Can be used directly with SCALA / scVelo "
                               "(metis' RNA velocity tools).")
                logs = sorted(Path(jd).glob("velocyto_*.log"))
                if logs and st.button("Show velocyto log",
                                      key=f"vc_log_{name}"):
                    with open(logs[-1]) as f:
                        lines = f.readlines()
                    st.code("".join(lines[-60:]), language="text")
            st.markdown("---")

    _vc_monitor()
