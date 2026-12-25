"""
Homer Quantification — Tag density profiles around peaks (Histogram / Heatmap)

Input:
  - Homer tag directory -> annotatePeaks.pl (-hist / -ghist)
  - BAM files -> deepTools (bamCoverage -> computeMatrix) -> Homer-compatible TSV

Output:
  - Histogram: Average tag density profile (TSV)
  - Heatmap: Per-peak matrix (TSV)
"""

import streamlit as st
import os
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
from helper_func import server_file_browser, server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "homer_quant_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "homer_quantification_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
NGS_ROOT_DIR = os.environ.get("NGS_DATA_DIR", os.path.expanduser("~/ngs_data"))

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

GENOME_OPTIONS = ["mm10", "mm39", "hg38"]

# =============================================================================
#  Homer tag directory browser (from homer-peaks.py)
# =============================================================================

def _find_tag_dirs(path):
    """Find Homer tag directories directly under the given path"""
    tag_dirs = []
    if not os.path.isdir(path):
        return tag_dirs
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isdir(full) and os.path.isfile(os.path.join(full, "tagInfo.txt")):
            tag_dirs.append(name)
    return tag_dirs


def tag_dir_browser(label, key_prefix, multiple=True):
    """Browse and select Homer tag directories"""
    st.markdown(f"**{label}**")

    nav_key = f"{key_prefix}_td_cur"
    if nav_key not in st.session_state:
        st.session_state[nav_key] = NGS_ROOT_DIR

    cur = st.session_state[nav_key]

    # Breadcrumb
    rel = os.path.relpath(cur, NGS_ROOT_DIR) if cur.startswith(NGS_ROOT_DIR) else cur
    if rel == ".":
        st.caption("📂 NGS data/")
    else:
        st.caption(f"📂 NGS data/{rel}/")

    # Subdirectories (non-tag dirs only for navigation)
    try:
        all_dirs = sorted([
            d for d in os.listdir(cur)
            if os.path.isdir(os.path.join(cur, d)) and not d.startswith(".")
        ])
    except Exception:
        all_dirs = []

    tag_dirs = _find_tag_dirs(cur)
    nav_dirs = [d for d in all_dirs if d not in tag_dirs]

    # Navigation
    col_nav, col_open, col_up = st.columns([4, 1, 1])
    with col_nav:
        if nav_dirs:
            selected_nav = st.selectbox("Folder", nav_dirs,
                                        key=f"{key_prefix}_td_nav")
        else:
            selected_nav = None
            st.caption("(no subdirectories)")
    with col_open:
        if selected_nav and st.button("📂 Open", key=f"{key_prefix}_td_open"):
            st.session_state[nav_key] = os.path.join(cur, selected_nav)
            st.rerun()
    with col_up:
        if cur != NGS_ROOT_DIR:
            if st.button("⬆ Back", key=f"{key_prefix}_td_up"):
                st.session_state[nav_key] = os.path.dirname(cur)
                st.rerun()

    # Check Homer subfolder
    homer_sub = os.path.join(cur, "Homer")
    if os.path.isdir(homer_sub):
        deeper_tags = _find_tag_dirs(homer_sub)
        if deeper_tags:
            st.info(f"Homer/ subfolder contains {len(deeper_tags)} tag directories")
            if st.button("📂 Open Homer/", key=f"{key_prefix}_td_open_homer"):
                st.session_state[nav_key] = homer_sub
                st.rerun()

    # Tag directory selection
    if tag_dirs:
        st.success(f"{len(tag_dirs)} Homer tag directories found")
        if multiple:
            selected = st.multiselect(
                "Select tag directories",
                tag_dirs,
                default=tag_dirs,
                key=f"{key_prefix}_td_sel")
            return [os.path.join(cur, d) for d in selected] if selected else []
        else:
            selected = st.selectbox(
                "Select tag directory",
                ["(none)"] + tag_dirs,
                key=f"{key_prefix}_td_sel")
            if selected and selected != "(none)":
                return os.path.join(cur, selected)
            return None
    else:
        st.warning("No Homer tag directories found in this folder "
                   "(looking for tagInfo.txt)")
        return [] if multiple else None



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
        detached_prefix("homer-quantification") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main UI
# =============================================================================

st.title("Peak tag counts for histogram/heatmap")
st.markdown(
    "Generate tag density profiles (Histogram) and "
    "per-peak heatmap matrices (Heatmap) around peak regions.\n\n"
    "Supports both Homer tag directories and BAM files as input."
)

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

with tab_run:
    # --- Input type ---
    input_type = st.radio(
        "Input type",
        ["BAM files", "Homer tag directories"],
        horizontal=True,
        key="hq_input_type")
    is_homer = (input_type != "BAM files")

    st.markdown("---")

    # --- Peak source ---
    st.markdown("#### Peak / Region source")

    if is_homer:
        peak_source = st.radio(
            "Source",
            ["Peak / BED file", "TSS (transcription start sites)", "Gene body (meta-gene)"],
            horizontal=True,
            key="hq_peak_source")
    else:
        peak_source = st.radio(
            "Source",
            ["Peak / BED file"],
            horizontal=True,
            key="hq_peak_source_bam")

    peak_source_key = "file"
    if "TSS" in peak_source:
        peak_source_key = "tss"
    elif "Gene body" in peak_source:
        peak_source_key = "genebody"

    # Peak file input
    peak_file_path = None
    gene_list_path = None

    if peak_source_key == "file":
        peak_input_method = st.radio(
            "Peak file input",
            ["Server file browser", "Upload"],
            horizontal=True,
            key="hq_peak_input_method")

        if peak_input_method == "Server file browser":
            peak_file_path = server_file_browser(
                label="Select peak/BED file",
                root_dir=NGS_ROOT_DIR,
                file_extensions=('.txt', '.bed', '.narrowPeak', '.broadPeak', '.tsv', '.peaks'),
                key_prefix="hq_peak",
                multiple=False)
        else:
            uploaded = st.file_uploader(
                "Upload peak/BED file",
                type=["txt", "bed", "narrowPeak", "broadPeak", "tsv"],
                key="hq_peak_upload")
            if uploaded:
                upload_dir = os.path.join(JOBS_DIR, "_uploads")
                os.makedirs(upload_dir, exist_ok=True)
                peak_file_path = os.path.join(upload_dir, uploaded.name)
                with open(peak_file_path, "wb") as f:
                    f.write(uploaded.getvalue())
                st.caption(f"Uploaded: {uploaded.name}")

    elif peak_source_key == "tss":
        st.info("TSS mode: uses annotatePeaks.pl tss <genome>")
        gene_list_upload = st.file_uploader(
            "Gene list (optional, for subsetting)",
            type=["txt", "csv", "tsv"],
            key="hq_gene_list")
        if gene_list_upload:
            upload_dir = os.path.join(JOBS_DIR, "_uploads")
            os.makedirs(upload_dir, exist_ok=True)
            gene_list_path = os.path.join(upload_dir, gene_list_upload.name)
            with open(gene_list_path, "wb") as f:
                f.write(gene_list_upload.getvalue())
            st.caption(f"Gene list: {gene_list_upload.name}")

    elif peak_source_key == "genebody":
        st.info("Gene body mode: uses makeMetaGeneProfile.pl (Homer tag dir only)")
        peak_input_method = st.radio(
            "Gene/BED file input",
            ["Upload", "Server file browser"],
            horizontal=True,
            key="hq_genebody_input_method")

        if peak_input_method == "Upload":
            uploaded = st.file_uploader(
                "Upload gene/BED file",
                type=["txt", "bed", "tsv"],
                key="hq_genebody_upload")
            if uploaded:
                upload_dir = os.path.join(JOBS_DIR, "_uploads")
                os.makedirs(upload_dir, exist_ok=True)
                peak_file_path = os.path.join(upload_dir, uploaded.name)
                with open(peak_file_path, "wb") as f:
                    f.write(uploaded.getvalue())
        else:
            peak_file_path = server_file_browser(
                label="Select gene/BED file",
                root_dir=NGS_ROOT_DIR,
                file_extensions=('.txt', '.bed', '.tsv'),
                key_prefix="hq_genebody",
                multiple=False)

    st.markdown("---")

    # --- Tag directories / BAM files ---
    if is_homer:
        st.markdown("#### Tag directories")
        tag_dirs = tag_dir_browser("Select tag directories",
                                    key_prefix="hq_tag", multiple=True)
        bam_files = []
    else:
        st.markdown("#### BAM files")
        bam_files = server_file_tree_browser(
            label="Select BAM files",
            file_extensions=('.bam',),
            key_prefix="hq_bam")
        if not bam_files:
            bam_files = []
        tag_dirs = []

    st.markdown("---")

    # --- Analysis mode ---
    st.markdown("#### Analysis mode")
    analysis_mode = st.radio(
        "Mode",
        ["Histogram", "Heatmap", "Both"],
        horizontal=True,
        key="hq_analysis_mode")

    # --- Genome ---
    genome = st.selectbox("Genome", GENOME_OPTIONS, index=0, key="hq_genome")

    st.markdown("---")

    # --- Options ---
    st.markdown("#### Options")

    # Reference mode (BAM mode only)
    ref_mode = "reference-point"
    body_length = 5000
    upstream_flank = 2000
    downstream_flank = 2000
    if not is_homer:
        ref_mode = st.radio(
            "Reference mode",
            ["reference-point", "scale-regions"],
            horizontal=True,
            key="hq_ref_mode",
            help="reference-point: Display profile centered on peak center. "
                 "scale-regions: Scale the entire peak region for display "
                 "(recommended for broadPeak / broad histone marks)")

    col1, col2 = st.columns(2)

    with col1:
        if ref_mode == "scale-regions":
            body_length = st.number_input(
                "Scaled body length (bp)",
                min_value=500, max_value=50000, value=5000, step=500,
                key="hq_body_length",
                help="Scale peak regions to this length")
            upstream_flank = st.number_input(
                "Upstream flank (bp)",
                min_value=0, max_value=50000, value=2000, step=500,
                key="hq_upstream",
                help="Display range upstream of peak start")
            downstream_flank = st.number_input(
                "Downstream flank (bp)",
                min_value=0, max_value=50000, value=2000, step=500,
                key="hq_downstream",
                help="Display range downstream of peak end")
            size_val = body_length + upstream_flank + downstream_flank
        else:
            size_val = st.number_input(
                "Size (total window, bp)",
                min_value=100, max_value=100000, value=4000, step=500,
                key="hq_size",
                help="Total window size around peak center (e.g., 4000 = +/-2000 bp)")
        bin_size = st.number_input(
            "Histogram bin size (bp)",
            min_value=1, max_value=500, value=25, step=5,
            key="hq_bin",
            help="Resolution of the histogram/heatmap")

    with col2:
        frag_auto = st.checkbox("Auto fragment length", value=True, key="hq_frag_auto",
                                help="Extends reads from the 5' end to the specified length "
                                     "in the 3' direction to reconstruct the original fragment coverage. "
                                     "Auto: Homer=auto-detected from tagInfo.txt, "
                                     "BAM(PE)=uses actual fragment size")
        if frag_auto:
            frag_len = None
        else:
            frag_len = st.number_input(
                "Fragment length",
                min_value=0, max_value=1000, value=150, step=10,
                key="hq_fraglen",
                help="Length (bp) to extend reads from the 5' end in the 3' direction. "
                     "ChIP-seq(SE): 150-200 recommended. "
                     "ATAC-seq: 0 (no extension, as Tn5 insertion point is important). "
                     "RNA-seq: 0")

        strand_opt = st.selectbox(
            "Strand",
            ["both", "+", "-"],
            key="hq_strand")

    # Normalization
    if is_homer:
        norm_options = ["1e7 (default)", "none (raw)", "rlog"]
        norm_sel = st.selectbox("Normalization", norm_options, key="hq_norm")
        if "none" in norm_sel:
            norm_val = "none"
        elif "rlog" in norm_sel:
            norm_val = "rlog"
        else:
            norm_val = "1e7"
    else:
        st.caption("BAM mode: CPM normalization (deepTools)")
        norm_val = "CPM"

    # Motif (Homer only)
    motif_files = []
    if is_homer:
        with st.expander("Motif options (Homer only)"):
            center_motif = st.checkbox("Center on motif (-center)", key="hq_center_motif")
            motif_upload = st.file_uploader(
                "Motif file(s)",
                type=["motif", "txt"],
                accept_multiple_files=True,
                key="hq_motif_upload")
            if motif_upload:
                upload_dir = os.path.join(JOBS_DIR, "_uploads")
                os.makedirs(upload_dir, exist_ok=True)
                for mf in motif_upload:
                    mf_path = os.path.join(upload_dir, mf.name)
                    with open(mf_path, "wb") as f:
                        f.write(mf.getvalue())
                    motif_files.append(mf_path)
                st.caption(f"{len(motif_files)} motif file(s) uploaded")

            motif_server = server_file_browser(
                label="Or select motif file from server",
                root_dir=NGS_ROOT_DIR,
                file_extensions=('.motif', '.txt'),
                key_prefix="hq_motif_srv",
                multiple=True)
            if motif_server:
                motif_files.extend(motif_server)
    else:
        center_motif = False

    # Advanced options
    with st.expander("Advanced options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            pc = st.checkbox("Pseudo-count (-pc)", key="hq_pc",
                             help="Use tag counts + 1 for log2 ratio")
            nuc = st.checkbox("Nucleotide content (-nuc)", key="hq_nuc",
                              help="Include nucleotide frequency")
            di = st.checkbox("Dinucleotide content (-di)", key="hq_di",
                             help="Include dinucleotide frequency")
        with adv_col2:
            hist_norm_options = ["(none)", "0 (total)", "1 (fraction)", "2 (max1)"]
            hist_norm_sel = st.selectbox("histNorm", hist_norm_options, key="hq_histnorm")
            hist_norm = None
            if hist_norm_sel != "(none)":
                hist_norm = int(hist_norm_sel[0])

            threads = st.number_input(
                "Threads (BAM mode)", min_value=1, max_value=32,
                value=4, step=1, key="hq_threads")

        extra_args = st.text_input("Extra arguments", value="",
                                   key="hq_extra",
                                   help="Additional annotatePeaks.pl / deepTools arguments")

    # --- Submit ---
    if st.button("Run Quantification", type="primary", key="hq_run"):
        # Validation
        errors = []
        if peak_source_key == "file" and not peak_file_path:
            errors.append("Please specify a Peak/BED file.")
        if peak_source_key == "genebody" and not peak_file_path:
            errors.append("Please specify a Gene/BED file.")
        if is_homer and not tag_dirs:
            errors.append("Please select tag directories.")
        if not is_homer and not bam_files:
            errors.append("Please select BAM files.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            options = {
                "size": size_val,
                "bin_size": bin_size,
                "fragLength": frag_len,
                "strand": strand_opt,
                "norm": norm_val,
                "pc": pc,
                "nuc": nuc,
                "di": di,
                "histNorm": hist_norm,
                "center_motif": center_motif,
                "extra_args": extra_args,
                "reference_mode": ref_mode,
                "body_length": body_length,
                "upstream": upstream_flank,
                "downstream": downstream_flank,
            }

            config = {
                "input_type": "homer" if is_homer else "bam",
                "peak_source": peak_source_key,
                "peak_file": peak_file_path,
                "gene_list_file": gene_list_path,
                "tag_dirs": tag_dirs,
                "bam_files": bam_files,
                "genome": genome,
                "analysis_mode": analysis_mode.lower(),
                "options": options,
                "motif_files": motif_files,
                "save_dir": None,  # set automatically in submit_job
                "threads": threads,
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       "Check progress in the Job Monitor tab.")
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
            if _jn.startswith("_"):
                continue
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="hq_auto_refresh")
    if st.button("Refresh", key="hq_refresh"):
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
                itype = c.get("input_type", "?")
                mode = c.get("analysis_mode", "?")
                if itype == "homer":
                    n = len(c.get("tag_dirs", []))
                    st.markdown(f"Homer / {mode} / {n} samples")
                else:
                    n = len(c.get("bam_files", []))
                    st.markdown(f"BAM / {mode} / {n} samples")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="homer_quant_results.zip",
                                mime="application/zip",
                                key=f"dl_hq_{job['name']}",
                            )

                    # Histogram plot preview
                    save_dir = c.get("save_dir", "")
                    hist_tsv = os.path.join(save_dir, "histogram.tsv")
                    if os.path.isfile(hist_tsv):
                        try:
                            df = pd.read_csv(hist_tsv, sep="\t")
                            if not df.empty and df.shape[1] >= 2:
                                dist_col = df.columns[0]
                                sample_cols = [col for col in df.columns[1:]
                                               if "Tags" not in col]
                                if not sample_cols:
                                    sample_cols = list(df.columns[1:])
                                fig = go.Figure()
                                for col in sample_cols:
                                    label = (col.replace("Coverage ", "")
                                                .replace("coverage ", ""))
                                    fig.add_trace(go.Scatter(
                                        x=df[dist_col], y=df[col],
                                        mode="lines", name=label))
                                # scale-regions: start/end boundary lines
                                ref = c.get("options", {}).get(
                                    "reference_mode", "reference-point")
                                if ref == "scale-regions":
                                    bl = c.get("options", {}).get("body_length", 5000)
                                    fig.add_vline(x=0, line_dash="dash",
                                                  line_color="gray", line_width=0.8,
                                                  annotation_text="start")
                                    fig.add_vline(x=bl, line_dash="dash",
                                                  line_color="gray", line_width=0.8,
                                                  annotation_text="end")
                                    x_title = "Position (bp, body scaled)"
                                else:
                                    fig.add_vline(x=0, line_dash="dash",
                                                  line_color="gray", line_width=0.8)
                                    x_title = "Distance from center (bp)"
                                fig.update_layout(
                                    title="Tag Density Profile",
                                    xaxis_title=x_title,
                                    yaxis_title="Read density",
                                    height=450,
                                    legend=dict(font=dict(size=10)))
                                st.plotly_chart(fig, use_container_width=True)
                        except Exception:
                            pass

                    # PDF download
                    hist_pdf = os.path.join(save_dir, "histogram.pdf")
                    if os.path.isfile(hist_pdf):
                        with open(hist_pdf, "rb") as fh:
                            st.download_button(
                                "Download histogram PDF",
                                data=fh,
                                file_name="histogram.pdf",
                                mime="application/pdf",
                                key=f"dl_pdf_{job['name']}",
                            )

                    # Show output file list
                    out_files = s.get("output_files", [])
                    if out_files:
                        st.markdown("**Output files:**")
                        for fp in out_files:
                            st.markdown(f"- `{os.path.basename(fp)}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log", key=f"hq_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = lines[-80:] if len(lines) > 80 else lines
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
