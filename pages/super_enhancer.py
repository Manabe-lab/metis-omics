"""Super-enhancer detection via ROSE2.

Identifies super-enhancers from H3K27ac (or BRD4 etc.) peaks and a signal BAM.
Runs ROSE2 1.1.0 (Lin Lab) as a background worker.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from metis_detach import detached_prefix
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helper_func import server_file_tree_browser  # noqa: E402

st.set_page_config(page_title="Super-Enhancer (ROSE2)", page_icon="🌟", layout="wide")
st.title("🌟 Super-Enhancer detection (ROSE2)")
st.caption(
    "Identify super-enhancers from H3K27ac / BRD4 etc. peaks + BAM with ROSE2 (Lin Lab)."
    " SE vs typical enhancers are separated by the inflection point of the ranked enhancer plot."
)

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "rose2_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "super_enhancer_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {"queued": "gray", "processing": "orange",
                 "done": "green", "error": "red"}

with st.expander("ℹ️ What is a super-enhancer / ROSE2 algorithm", expanded=False):
    st.markdown("""
**Super-enhancer (SE)**: a large regulatory region formed by clustering of multiple
densely packed enhancers, driving master regulator genes critical for cell identity
(Whyte et al. 2013, Loven et al. 2013).

### ROSE2 algorithm (Lin et al. *Cell* 2013)
1. Input peaks (typically H3K27ac MACS / Homer peaks) within the **stitching distance**
   (default 12.5 kb) are merged into enhancer clusters
2. Peaks within the **TSS exclusion zone** (default 2.5 kb) of a TSS are removed (promoter exclusion)
3. Signal for each enhancer (BAM read counts, control subtracted if provided) is computed and ranked
4. The **inflection point** of the ranked signal curve (where the slope exceeds x=y) is used as threshold
5. Enhancers to the right of that point are classified as super-enhancers

### Output files
- `*_SuperEnhancers.table.txt`: one row per SE, coordinates + signal + rank
- `*_AllEnhancers.table.txt`: all enhancers (both SE and typical)
- `*_Plot_points.png`: ranked enhancer plot (the classic hockey-stick curve)
""")


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def submit_job(config):
    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    config["job_id"] = job_id
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({"status": "queued", "step": "Waiting to start",
                   "progress_pct": 0, "started_at": None,
                   "finished_at": None, "error": None}, f, indent=2)
    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    subprocess.Popen(
        detached_prefix("super-enhancer") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
    )
    return job_id, job_dir


tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =============================================================================
#  Tab 1: Run
# =============================================================================
with tab_run:
    st.markdown("### 1. Input files")

    peak_file = st.file_uploader(
        "Peak BED / GFF (constituent enhancers, e.g. H3K27ac)",
        type=["bed", "gff", "gff3", "tsv", "txt"],
        help="MACS / Homer / SEACR peak BED can be passed as-is. Minimum 3 columns (chr, start, end)",
    )

    bam_path = server_file_tree_browser(
        label="Signal BAM (for ranking, e.g. H3K27ac/BRD4)",
        file_extensions=(".bam",), key_prefix="se_signal_bam",
        multiple=False,
    )
    control_bam_path = server_file_tree_browser(
        label="Control BAM (optional, IgG/Input, background subtraction)",
        file_extensions=(".bam",), key_prefix="se_control_bam",
        multiple=False,
    )

    if peak_file is None or not bam_path:
        st.info("Upload a peak file and select a signal BAM from the server.")
        st.stop()

    # Automatic species detection (from chr names in the peak file)
    def _guess_genome(peak_bytes: bytes) -> tuple[str, str]:
        try:
            text = peak_bytes.decode("utf-8", errors="replace")
        except Exception:
            return ("HG38", "undetermined — default HG38")
        nums = set()
        max_pos = 0
        for ln in text.splitlines()[:5000]:
            s = ln.strip()
            if not s or s.startswith(("#", "track", "browser")):
                continue
            parts = re.split(r"[\t,\s]+", s)
            if len(parts) < 3:
                continue
            m = re.match(r"chr?(\d+)$", parts[0].lower())
            if m:
                nums.add(int(m.group(1)))
            try:
                max_pos = max(max_pos, int(parts[2]))
            except ValueError:
                continue
        if any(n >= 20 for n in nums):
            return ("HG38", f"chr20+ detected → human (max chr{max(nums)})")
        if 19 in nums and not any(n >= 20 for n in nums):
            return ("MM10", "only chr1–19 → mouse")
        if max_pos > 200_000_000:
            return ("HG38", f"max end={max_pos:,} bp > 200 Mb → human")
        return ("HG38", "undetermined — default HG38")

    guessed_genome, guess_reason = _guess_genome(peak_file.getvalue())
    st.caption(f"🔍 species guess: **{guessed_genome}** ({guess_reason})")

    if not os.path.isfile(bam_path + ".bai") and \
            not os.path.isfile(bam_path.replace(".bam", ".bai")):
        st.warning(f"BAM index (.bai) not found next to {bam_path}. "
                   "ROSE2 may fail.")

    st.markdown("### 2. Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        _g_opts = ["HG38", "HG19", "MM10", "MM9", "MM8", "HG18"]
        genome = st.selectbox(
            "Genome", _g_opts,
            index=_g_opts.index(guessed_genome) if guessed_genome in _g_opts else 0,
            help="Auto-detected from the BED. Manual override allowed.",
        )
    with col2:
        stitch = st.number_input(
            "Stitching distance (bp)", value=12500, min_value=0, step=1000,
            help="Peaks within this distance are merged")
    with col3:
        tss_excl = st.number_input(
            "TSS exclusion zone (bp)", value=2500, min_value=0, step=500,
            help="Peaks within this distance of a TSS are excluded (removes promoters)")

    st.markdown("### 3. Run")
    if st.button("🚀 Run ROSE2 (background)", type="primary"):
        job_id = str(int(time.time()))
        job_dir = os.path.join(JOBS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        peak_local = os.path.join(job_dir, peak_file.name)
        with open(peak_local, "wb") as f:
            f.write(peak_file.getvalue())
        config = {
            "genome": genome,
            "peak_file": peak_local,
            "bam_path": bam_path,
            "control_bam_path": control_bam_path or None,
            "stitch": int(stitch),
            "tss_excl": int(tss_excl),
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
            detached_prefix("super-enhancer") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
            stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        )
        st.success(f"Job submitted (ID: {job_id}). "
                   "You can track progress and results in the Job Monitor tab.")
        st.info("Processing continues even if you close the browser.")

# =============================================================================
#  Tab 2: Job Monitor (results are also shown here)
# =============================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Delete jobs older than 14 days
    _old = time.time() - 14 * 86400
    if os.path.isdir(JOBS_DIR):
        import shutil as _sh
        for _j in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _j)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old:
                _sh.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="se_auto_refresh")
    if st.button("Refresh", key="se_refresh"):
        st.rerun()

    def _parse_rose2_table(path: str) -> pd.DataFrame:
        skip = 0
        with open(path) as f:
            for i, line in enumerate(f):
                if line.startswith("#"):
                    continue
                if line.startswith("REGION_ID"):
                    skip = i
                    break
        return pd.read_csv(path, sep="\t", skiprows=skip)

    def _render_results(job_dir: str, s: dict, c: dict):
        se_path = s.get("se_table")
        if not se_path or not os.path.isfile(se_path):
            st.warning("Result table not found.")
            return
        se_df = _parse_rose2_table(se_path)
        all_df = None
        if s.get("all_table") and os.path.isfile(s["all_table"]):
            all_df = _parse_rose2_table(s["all_table"])

        st.markdown(f"**{len(se_df):,} super-enhancers / "
                    f"{len(all_df) if all_df is not None else '?'} total enhancers**")
        st.dataframe(se_df, use_container_width=True, height=350)

        if s.get("plot_png") and os.path.isfile(s["plot_png"]):
            st.image(s["plot_png"],
                     caption="ROSE2 ranked enhancer signal — above the inflection point = super-enhancers")
        elif all_df is not None and "STITCHED_TF_SIGNAL" in all_df.columns:
            sig = all_df["STITCHED_TF_SIGNAL"].sort_values().reset_index(drop=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(range(len(sig)), sig.values, color="#888", linewidth=1)
            if len(se_df) > 0:
                ax.axvspan(len(sig) - len(se_df), len(sig), color="red",
                           alpha=0.18, label=f"Super-enhancers (n={len(se_df)})")
            ax.set_xlabel("Enhancers ranked by signal")
            ax.set_ylabel("Signal (STITCHED_TF_SIGNAL)")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "📋 Super-enhancer TSV",
                data=se_df.to_csv(sep="\t", index=False).encode("utf-8"),
                file_name=f"super_enhancers_{c.get('genome', '')}.tsv",
                mime="text/tab-separated-values",
                key=f"se_tsv_{os.path.basename(job_dir)}",
            )
        with col_dl2:
            zp = s.get("zip_path")
            if zp and os.path.isfile(zp):
                with open(zp, "rb") as f:
                    st.download_button(
                        "📦 Full ROSE2 output ZIP", data=f,
                        file_name=f"rose2_output_{c.get('genome', '')}.zip",
                        mime="application/zip",
                        key=f"se_zip_{os.path.basename(job_dir)}",
                    )

    @st.fragment(run_every=10 if auto_refresh else None)
    def _se_monitor():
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
                st.markdown(
                    f"{c.get('genome', '?')} / "
                    f"`{os.path.basename(c.get('bam_path', '') or '?')}` "
                    f"(stitch={c.get('stitch', '?')}, tss={c.get('tss_excl', '?')})")
            st.progress(min(s.get("progress_pct", 0), 100) / 100,
                        text=s.get("step", ""))
            with st.expander("Details / Results",
                             expanded=(status_str == "done" and name == jobs[0][0])):
                st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                            f"**Started:** {s.get('started_at', '-')}  \n"
                            f"**Finished:** {s.get('finished_at', '-')}")
                if s.get("command"):
                    st.code(s["command"], language="bash")
                if s.get("error"):
                    st.error(s["error"])
                if status_str == "done":
                    _render_results(jd, s, c)
                log_path = os.path.join(jd, "rose2_stdout.log")
                if os.path.exists(log_path) and \
                        st.button("Show ROSE2 log", key=f"se_log_{name}"):
                    with open(log_path) as f:
                        lines = f.readlines()
                    st.code("".join(lines[-80:]), language="text")
            st.markdown("---")

    _se_monitor()
