"""
Motif → TF Inference Pipeline — one-shot run from HOMER to the integrated table

HOMER de novo/known motif → Tomtom re-annotation → ChIP-Atlas occupancy →
(optional) TOBIAS footprint → (optional) TF expression → TF×evidence table
"""

import streamlit as st
import os
import sys
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _STREAMLIT_DIR)

from helper_func import server_file_tree_browser
from motif_lib.chipatlas import db_available
from motif_lib import integrate as integ

_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "motif_pipeline_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "motif_tf_pipeline_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin",
                           "python3")
os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {"queued": "gray", "processing": "orange",
                 "done": "green", "error": "red"}
STAGE_LABELS = [("homer", "1. HOMER"), ("tomtom", "2. Tomtom"),
                ("chipatlas", "3. ChIP-Atlas"), ("tobias", "4. TOBIAS"),
                ("integrate", "5. Integrate")]
STAGE_ICONS = {"done": "✅", "running": "🔄", "skipped": "⏭️",
               "error": "⚠️", "pending": "⬜"}


def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return default


def get_all_jobs():
    jobs = []
    if os.path.isdir(JOBS_DIR):
        for name in os.listdir(JOBS_DIR):
            jd = os.path.join(JOBS_DIR, name)
            if os.path.isdir(jd) and os.path.isfile(
                    os.path.join(jd, "config.json")):
                jobs.append({
                    "name": name, "dir": jd,
                    "status": load_json(os.path.join(jd, "status.json"),
                                        {"status": "unknown",
                                         "progress_pct": 0, "step": ""}),
                    "config": load_json(os.path.join(jd, "config.json"), {})})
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
                   "progress_pct": 0, "stages": {}}, f, indent=2)
    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]) + os.pathsep + env.get("PATH", "")
    subprocess.Popen(detached_prefix("motif-tf-pipeline") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
                     stdout=log_file, stderr=subprocess.STDOUT,
                     start_new_session=True, env=env)
    return job_id


def _save_uploaded(uploaded, updir):
    fp = os.path.join(updir, uploaded.name)
    with open(fp, "wb") as f:
        f.write(uploaded.getvalue())
    return fp


def show_integrated(merged, key_prefix):
    """Display the integrated table + evidence heatmap"""
    if merged is None or len(merged) == 0:
        st.warning("The integrated table is empty.")
        return
    st.markdown(f"**{len(merged)} TFs** — sorted by evidence count "
                "(motif / de novo / occupancy / footprint)")
    n_show = st.slider("Show top N TFs", 10, min(200, max(11, len(merged))),
                       min(30, len(merged)), key=f"{key_prefix}_n")
    top = merged.head(n_show)

    # Heatmap: -log10(q) per evidence column
    heat_cols = [("homer_q", "motif\n(HOMER known)"),
                 ("tomtom_q", "de novo\n(Tomtom)"),
                 ("chipatlas_q", "occupancy\n(ChIP-Atlas)"),
                 ("tobias_p", "footprint\n(TOBIAS)")]
    heat_cols = [(c, l) for c, l in heat_cols if c in top.columns]
    if heat_cols:
        try:
            import plotly.express as px
            mat = []
            for c, _ in heat_cols:
                v = pd.to_numeric(top[c], errors="coerce")
                mat.append(-np.log10(v.clip(lower=1e-300)))
            z = pd.DataFrame(
                dict(zip([l.replace("\n", " ") for _, l in heat_cols], mat)))
            z.index = top["tf"]
            fig = px.imshow(z.T, aspect="auto",
                            labels=dict(color="-log10(q)"),
                            color_continuous_scale="Reds", zmin=0,
                            zmax=min(50, float(np.nanmax(z.values))
                                     if np.isfinite(z.values).any() else 10))
            fig.update_layout(height=280 + 20 * len(heat_cols),
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True,
                            key=f"{key_prefix}_hm")
        except Exception as e:
            st.caption(f"Heatmap unavailable: {e}")

    st.dataframe(top, use_container_width=True)
    st.download_button(
        "Download integrated table (TSV)",
        data=merged.to_csv(sep="\t", index=False).encode(),
        file_name="integrated_tf_evidence.tsv",
        mime="text/tab-separated-values", key=f"{key_prefix}_dl")


# =============================================================================
#  Main
# =============================================================================

st.title("Motif → TF Inference Pipeline")
st.markdown(
    "Runs **HOMER → Tomtom re-annotation → ChIP-Atlas occupancy → "
    "(optional) TOBIAS → TF×evidence integrated table** in one shot.\n\n"
    "Sequence evidence (motif) alone can only resolve a TF to the family level. "
    "Cross-referencing public ChIP-seq binding (occupancy), footprints, and "
    "expression narrows down the candidate TFs. Each stage can also be run "
    "individually on its own page "
    "(Homer Motif / Motif Re-annotation / ChIP-Atlas Enrichment / "
    "TOBIAS Footprinting)."
)

tab_run, tab_monitor, tab_integrate = st.tabs(
    ["Run pipeline", "Job Monitor", "Integrate existing results"])

# -----------------------------------------------------------------------------
with tab_run:
    genome = st.selectbox("Genome", ["mm10", "hg38"], key="mp_genome")
    if not db_available(genome):
        st.warning(f"The ChIP-Atlas peak DB for {genome} is not prepared, "
                   "so stage 3 will be skipped automatically.")

    start_mode = st.radio(
        "Start from",
        ["Peak BED (full pipeline)", "Existing HOMER results (skip stage 1)"],
        key="mp_start_mode", horizontal=True)
    from_homer = start_mode.startswith("Existing")

    # --- Start from HOMER results ---
    homer_zip_uploaded = None
    homer_server_zip = None
    homer_dir_input = ""
    if from_homer:
        st.markdown("#### HOMER results")
        st.caption("Output ZIP from Homer Motif Analysis, or an output "
                   "directory containing homerResults/")
        homer_zip_uploaded = st.file_uploader(
            "Upload HOMER results ZIP", type=["zip"], key="mp_homer_zip")
        if not homer_zip_uploaded:
            homer_server_zip = server_file_tree_browser(
                label="Or select HOMER ZIP from server",
                file_extensions=('.zip',),
                key_prefix="mp_homer_srv", multiple=False)
        homer_dir_input = st.text_input(
            "Or path to HOMER output directory on server",
            value="", key="mp_homer_dir",
            help="Directory containing homerResults/ or knownResults.txt")

    # --- Peak BED ---
    st.markdown("#### Foreground peaks" +
                (" (optional)" if from_homer else " (analysis target)"))
    if from_homer:
        st.caption("If given, the ChIP-Atlas / TOBIAS stages also run. "
                   "Otherwise only Tomtom + known + integration are run")
    else:
        st.caption("e.g. differentially opened peaks (output of a differential peaks analysis)")
    fg_uploaded = st.file_uploader(
        "Upload foreground BED",
        type=["bed", "narrowPeak", "broadPeak", "txt"], key="mp_fg_up")
    fg_server = None
    if not fg_uploaded:
        fg_server = server_file_tree_browser(
            label="Or select foreground from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
            key_prefix="mp_fg", multiple=False)

    st.markdown("#### Background peaks (recommended)")
    st.caption("All peaks that entered the differential analysis. Used as "
               "the background for HOMER (-bg) and ChIP-Atlas")
    bg_uploaded = st.file_uploader(
        "Upload background BED",
        type=["bed", "narrowPeak", "broadPeak", "txt"], key="mp_bg_up")
    bg_server = None
    if not bg_uploaded:
        bg_server = server_file_tree_browser(
            label="Or select background from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak', '.txt'),
            key_prefix="mp_bg", multiple=False)
    auto_random_bg = st.checkbox(
        "If no background is given, auto-generate a random genome "
        "background and run ChIP-Atlas (bedtools shuffle)",
        value=False, key="mp_auto_bg",
        help="Same approach as the ChIP-Atlas web service default. Note "
             "the bias: TFs common across open chromatin (PU.1/CTCF/AP-1 "
             "etc.) tend to rank high. Specifying all peaks of the "
             "differential analysis as the background is more appropriate")

    if not from_homer:
        with st.expander("HOMER options", expanded=False):
            h_col1, h_col2 = st.columns(2)
            with h_col1:
                motif_len = st.text_input("Motif lengths (-len)",
                                          value="8,10,12", key="mp_len")
                processors = st.number_input("Processors (-p)", 1, 32, 8,
                                             key="mp_p")
            with h_col2:
                size_opt = st.selectbox("Region size (-size)",
                                        ["given", "200", "500"],
                                        key="mp_size")
                nomotif = st.checkbox(
                    "Skip de novo (-nomotif)", key="mp_nomotif",
                    help="Skipping de novo also skips the "
                         "Tomtom stage")
    else:
        motif_len, processors, size_opt, nomotif = "8,10,12", 8, "given", False

    with st.expander("TOBIAS footprinting (optional — if an ATAC BAM is available)",
                     expanded=False):
        st.caption("BAM files are supported from the server only (due to size)")
        tob_bam = server_file_tree_browser(
            label="ATAC BAM (condition 1)", file_extensions=('.bam',),
            key_prefix="mp_tob_bam", multiple=False)
        tob_bam2 = server_file_tree_browser(
            label="ATAC BAM (condition 2, for comparison)",
            file_extensions=('.bam',), key_prefix="mp_tob_bam2",
            multiple=False)
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            cond1 = st.text_input("Condition 1 name", value="cond1",
                                  key="mp_cond1")
        with t_col2:
            cond2 = st.text_input("Condition 2 name", value="cond2",
                                  key="mp_cond2")

    with st.expander("TF expression (optional — RNA-seq results table)", expanded=False):
        st.caption("DESeq2 results or a normalized count table (TSV/CSV, first column = gene names recommended)")
        rna_uploaded = st.file_uploader("Upload RNA table",
                                        type=["tsv", "csv", "txt"],
                                        key="mp_rna_up")
        rna_server = None
        if not rna_uploaded:
            rna_server = server_file_tree_browser(
                label="Or select RNA table from server",
                file_extensions=('.tsv', '.csv', '.txt'),
                key_prefix="mp_rna", multiple=False)
        rna_gene_col = st.text_input("Gene column name (default: first column)",
                                     value="", key="mp_rna_col")

    save_dir = None
    _server_anchor = fg_server or (homer_dir_input
                                   if os.path.isdir(homer_dir_input) else None)
    if _server_anchor:
        _anchor_dir = (os.path.dirname(_server_anchor)
                       if os.path.isfile(_server_anchor) else _server_anchor)
        save_dir = st.text_input(
            "Save to",
            value=os.path.join(_anchor_dir, "motif_tf_pipeline_output"),
            key="mp_save_dir")

    if st.button("Run Pipeline", type="primary", key="mp_run"):
        has_fg = fg_uploaded is not None or fg_server
        has_homer = (homer_zip_uploaded is not None or homer_server_zip
                     or (homer_dir_input and os.path.isdir(homer_dir_input)))
        if from_homer and not has_homer:
            st.error("Please specify HOMER results (ZIP or directory).")
        elif not from_homer and not has_fg:
            st.error("Please specify a foreground BED.")
        else:
            updir = os.path.join(JOBS_DIR, f"upload_{int(time.time())}")
            os.makedirs(updir, exist_ok=True)

            # Resolve the HOMER results (ZIP → extract and locate homerResults)
            skip_homer_dir = None
            if from_homer:
                if homer_dir_input and os.path.isdir(homer_dir_input):
                    skip_homer_dir = homer_dir_input
                else:
                    import zipfile as _zf
                    if homer_zip_uploaded:
                        zpath = _save_uploaded(homer_zip_uploaded, updir)
                    else:
                        zpath = homer_server_zip
                    exdir = os.path.join(updir, "homer_extracted")
                    with _zf.ZipFile(zpath) as z:
                        z.extractall(exdir)
                    for root, dirs, files in os.walk(exdir):
                        if "homerResults" in dirs \
                                or "knownResults.txt" in files:
                            skip_homer_dir = root
                            break
                    if not skip_homer_dir:
                        st.error("homerResults / knownResults.txt not found "
                                 "inside the ZIP.")
                        st.stop()

            fg_path = None
            if fg_uploaded:
                fg_path = _save_uploaded(fg_uploaded, updir)
            elif fg_server:
                fg_path = fg_server
            bg_path = None
            if bg_uploaded:
                bg_path = _save_uploaded(bg_uploaded, updir)
            elif bg_server:
                bg_path = bg_server
            rna_path = None
            if rna_uploaded:
                rna_path = _save_uploaded(rna_uploaded, updir)
            elif rna_server:
                rna_path = rna_server
            if not save_dir:
                save_dir = os.path.join(updir, "motif_tf_pipeline_output")

            config = {
                "fg_bed": fg_path, "bg_bed": bg_path, "genome": genome,
                "save_dir": save_dir, "resume": True,
                "auto_random_bg": bool(auto_random_bg),
                "homer_opts": {"len": motif_len, "size": size_opt,
                               "p": int(processors), "mask": True,
                               "nomotif": nomotif},
                "skip_homer_dir": skip_homer_dir,
                "tobias": ({"bam_file": tob_bam,
                            "compare_bam": tob_bam2 or None,
                            "condition_name": cond1,
                            "compare_condition_name": cond2,
                            "blacklist_path": os.path.join(
                                _STREAMLIT_DIR, "db", "blacklist",
                                f"{genome}-blacklist.v2.bed")}
                           if tob_bam else None),
                "rna_table": rna_path,
                "rna_gene_col": rna_gene_col or None,
                "input_mode": "server" if (fg_server or homer_dir_input
                                           or homer_server_zip)
                              else "upload",
            }
            job_id = submit_job(config)
            _skipped = []
            if not fg_path:
                _skipped += ["ChIP-Atlas (no BED)", "TOBIAS"]
            elif not bg_path and not auto_random_bg:
                _skipped.append("ChIP-Atlas (no background)")
            msg = f"Pipeline submitted (ID: {job_id})."
            if _skipped:
                msg += f" Will skip: {', '.join(_skipped)}."
            st.success(msg + " Check progress in the Job Monitor tab.")

# -----------------------------------------------------------------------------
with tab_monitor:
    st.subheader("Job Monitor")

    _now = time.time()
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _now - 14 * 86400:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="mp_auto_refresh")
    if st.button("Refresh", key="mp_refresh"):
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
                _src = (c.get("fg_bed") or c.get("skip_homer_dir") or "?")
                st.markdown(f"{c.get('genome', '?')} / "
                            f"{os.path.basename(_src.rstrip('/'))}")

            stages = s.get("stages", {})
            stage_line = "  ".join(
                f"{STAGE_ICONS.get(stages.get(k, 'pending'), '⬜')} {lbl}"
                for k, lbl in STAGE_LABELS)
            st.markdown(stage_line)
            st.progress(s.get("progress_pct", 0) / 100,
                        text=s.get("step", ""))

            with st.expander("Details", expanded=(status_str == "done")):
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")
                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    tsv = s.get("integrated_tsv")
                    if tsv and os.path.isfile(tsv):
                        merged = pd.read_csv(tsv, sep="\t")
                        show_integrated(merged, f"mp_{job['name']}")
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download all results (ZIP)", data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_mp_{job['name']}")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"mp_log_{job['name']}"):
                        with open(log_path) as f:
                            st.code("".join(f.readlines()[-100:]),
                                    language="text")
            st.markdown("---")

    _monitor()

# -----------------------------------------------------------------------------
with tab_integrate:
    st.subheader("Integrate existing results")
    st.caption("Integrate results previously produced by the individual "
               "pages. Paths must point to files on the server.")

    sp = st.selectbox("Species", ["mouse", "human"], key="mi_species")
    p_known = st.text_input("HOMER knownResults.txt", key="mi_known")
    p_tomtom = st.text_input("Tomtom tomtom_reannotation.tsv", key="mi_tomtom")
    p_chip = st.text_input("ChIP-Atlas chipatlas_tf_results.tsv",
                           key="mi_chip")
    p_tobias = st.text_input("TOBIAS bindetect_results.txt", key="mi_tobias")
    p_rna = st.text_input("RNA table (TSV/CSV)", key="mi_rna")

    if st.button("Integrate", type="primary", key="mi_run"):
        try:
            homer_ev = (integ.parse_homer_known(p_known, sp)
                        if p_known and os.path.isfile(p_known) else None)
            tomtom_ev = (integ.parse_tomtom(p_tomtom, sp)
                         if p_tomtom and os.path.isfile(p_tomtom) else None)
            chip_ev = (integ.parse_chipatlas(p_chip, sp)
                       if p_chip and os.path.isfile(p_chip) else None)
            tobias_ev = (integ.parse_bindetect(p_tobias, sp)
                         if p_tobias and os.path.isfile(p_tobias) else None)
            rna_ev = (integ.parse_rna(p_rna, species=sp)
                      if p_rna and os.path.isfile(p_rna) else None)
            merged = integ.integrate(homer=homer_ev, tomtom=tomtom_ev,
                                     chipatlas=chip_ev, tobias=tobias_ev,
                                     rna=rna_ev)
            st.session_state["mi_merged"] = merged
        except Exception as e:
            st.error(f"Integration failed: {e}")

    if "mi_merged" in st.session_state:
        show_integrated(st.session_state["mi_merged"], "mi")
