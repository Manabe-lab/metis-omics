"""
Peak Caller Suite — integrated peak-calling app

Select MACS3 callpeak, MACS3 HMMRATAC, SEACR, GoPeaks/Summit, Homer and
Omnipeak from a checklist and run them together.
"""

import streamlit as st
import subprocess
from metis_detach import detached_prefix
import os
import json
import time
import shutil
import io
import zipfile
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib_venn import venn2, venn3
import plotly.express as px
import plotly.graph_objects as go
from upsetplot import UpSet

from helper_func import server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "peak_suite_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "peak_suite_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin",
                            "python3")
_BL_DIR = os.path.join(_STREAMLIT_DIR, "db", "blacklist")
_CS_DIR = os.path.join(_STREAMLIT_DIR, "db", "genome_size")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

# Blacklist files
_BL_TYPES = ["CUT&RUN", "ENCODEv2", "Kundaje Unified (hg38)",
             "ATAC+ENCODEv2", "ENCODEv1", "ATAC (mitoblacklist)", "None"]
_BL_FILES = {
    "CUT&RUN": "{genome}_CUTnRUN_blacklist.v1.bed",
    "ENCODEv2": "{genome}-blacklist.v2.bed",
    # ENCODE ENCFF356LFX (910 regions, 71.6 Mbp). Manually curated to avoid
    # overlap with genes and cancer drivers. Recommended reference when a
    # fixed list is used (Wall et al., Bioinformatics 2026, btag110). hg38 only
    "Kundaje Unified (hg38)": "{genome}-Kundaje-Unified.bed",
    "ATAC+ENCODEv2": "{genome}.ENCODE.ATAC.bed",
    "ENCODEv1": "{genome}-blacklist.v1.bed",
    "ATAC (mitoblacklist)": "{genome}_peaks.narrowPeak",
    "None": None,
}

# ─── Assay type → default presets ───
# Keys: (assay_type, protocol) → dict of defaults
PRESETS = {
    # TF
    ("TF", "ChIP-seq"): {
        "tools": ["macs3_callpeak", "homer", "omnipeak"],
        "macs3_broad": False, "seacr_mode": "stringent",
        "homer_style": "factor", "homer_region": False, "homer_center": True,
        "bl_default": "ENCODEv2", "control_label": "Input",
    },
    ("TF", "CUT&RUN"): {
        "tools": ["macs3_callpeak", "homer", "seacr", "omnipeak"],
        "macs3_broad": False, "seacr_mode": "stringent",
        "homer_style": "factor", "homer_region": False, "homer_center": True,
        "bl_default": "CUT&RUN", "control_label": "IgG",
    },
    # Histone narrow
    ("Histone (narrow)", "ChIP-seq"): {
        "tools": ["macs3_callpeak", "homer", "omnipeak"],
        "macs3_broad": False, "seacr_mode": "stringent",
        "homer_style": "histone", "homer_region": True, "homer_center": False,
        "bl_default": "ENCODEv2", "control_label": "Input",
    },
    ("Histone (narrow)", "CUT&RUN"): {
        "tools": ["macs3_callpeak", "homer", "seacr", "omnipeak"],
        "macs3_broad": False, "seacr_mode": "stringent",
        "homer_style": "histone", "homer_region": True, "homer_center": False,
        "bl_default": "CUT&RUN", "control_label": "IgG",
    },
    # Histone broad
    ("Histone (broad)", "ChIP-seq"): {
        "tools": ["macs3_callpeak", "homer", "omnipeak"],
        "macs3_broad": True, "seacr_mode": "stringent",
        "homer_style": "histone", "homer_region": True, "homer_center": False,
        "bl_default": "ENCODEv2", "control_label": "Input",
    },
    ("Histone (broad)", "CUT&RUN"): {
        "tools": ["macs3_callpeak", "homer", "seacr", "omnipeak"],
        "macs3_broad": True, "seacr_mode": "stringent",
        "homer_style": "histone", "homer_region": True, "homer_center": False,
        "bl_default": "CUT&RUN", "control_label": "IgG",
    },
    # ATAC-seq (no protocol)
    ("ATAC-seq", None): {
        "tools": ["hmmratac", "homer"],
        "macs3_broad": False, "seacr_mode": "stringent",
        "homer_style": "atac", "homer_region": False, "homer_center": False,
        "bl_default": "ATAC+ENCODEv2", "control_label": None,
    },
}

ALL_TOOLS = [
    ("macs3_callpeak", "MACS3 callpeak"),
    ("hmmratac", "MACS3 HMMRATAC"),
    ("seacr", "SEACR"),
    ("gopeaks", "GoPeaks / Summit"),
    ("homer", "Homer findPeaks"),
    ("omnipeak", "Omnipeak"),
    ("lanceotron", "LanceOtron"),
]


# =============================================================================
#  Job management (same pattern as existing pages)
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
        os.path.join(_HOME, "bin"),
        os.path.join(_HOME, "Programs", "NGStools"),
        os.path.join(_HOME, "Programs", "scripts"),
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "Programs", "subread", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]
    env["PATH"] = (os.pathsep.join(extra_paths) + os.pathsep
                   + env.get("PATH", ""))
    subprocess.Popen(
        detached_prefix("peak-caller-suite") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Peak Comparison utilities
# =============================================================================

def read_peak_bed(filepath):
    """Read a BED/narrowPeak/broadPeak file and return a DataFrame
    with at least chr, start, end columns"""
    try:
        df = pd.read_csv(filepath, sep='\t', header=None,
                         comment='#', dtype={0: str})
        if df.shape[1] >= 3:
            df = df.iloc[:, :3]
            df.columns = ['chr', 'start', 'end']
            df['start'] = pd.to_numeric(df['start'], errors='coerce')
            df['end'] = pd.to_numeric(df['end'], errors='coerce')
            df = df.dropna(subset=['start', 'end'])
            df['start'] = df['start'].astype(int)
            df['end'] = df['end'].astype(int)
            return df
    except Exception:
        pass
    return pd.DataFrame(columns=['chr', 'start', 'end'])


def peaks_to_intervals(df):
    """DataFrame → set of (chr, start, end) tuples"""
    return set(zip(df['chr'], df['start'], df['end']))


def bedtools_intersect_count(file_a, file_b):
    """Count overlapping peaks with bedtools intersect -u"""
    try:
        result = subprocess.run(
            ["bedtools", "intersect", "-u", "-a", file_a, "-b", file_b],
            capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            return len([l for l in result.stdout.strip().split('\n')
                        if l.strip()])
    except Exception:
        pass
    return 0


def compute_jaccard(file_a, file_b):
    """Compute the Jaccard index with bedtools jaccard"""
    try:
        # Sort both files first
        sorted_a = subprocess.run(
            ["bedtools", "sort", "-i", file_a],
            capture_output=True, text=True, timeout=30)
        sorted_b = subprocess.run(
            ["bedtools", "sort", "-i", file_b],
            capture_output=True, text=True, timeout=30)
        if sorted_a.returncode != 0 or sorted_b.returncode != 0:
            return 0.0

        result = subprocess.run(
            ["bedtools", "jaccard",
             "-a", "/dev/stdin", "-b", "/dev/stdin"],
            input=sorted_a.stdout,
            capture_output=True, text=True, timeout=60)
        # This won't work with two stdin, use temp files
    except Exception:
        pass

    # Fallback: use temp files
    import tempfile
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.bed',
                                          delete=False) as fa:
            subprocess.run(["bedtools", "sort", "-i", file_a],
                           stdout=fa, timeout=30)
            fa_path = fa.name
        with tempfile.NamedTemporaryFile(mode='w', suffix='.bed',
                                          delete=False) as fb:
            subprocess.run(["bedtools", "sort", "-i", file_b],
                           stdout=fb, timeout=30)
            fb_path = fb.name

        result = subprocess.run(
            ["bedtools", "jaccard", "-a", fa_path, "-b", fb_path],
            capture_output=True, text=True, timeout=60)
        os.unlink(fa_path)
        os.unlink(fb_path)

        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if len(lines) >= 2:
                parts = lines[1].split('\t')
                if len(parts) >= 3:
                    return float(parts[2])  # jaccard index
    except Exception:
        for f in [fa_path, fb_path]:
            if os.path.exists(f):
                os.unlink(f)
    return 0.0


def compute_overlap_matrix(peak_files_dict):
    """Matrix of overlapping peak counts between tools (bedtools intersect -u)"""
    tools = list(peak_files_dict.keys())
    n = len(tools)
    overlap = np.zeros((n, n), dtype=int)
    for i in range(n):
        fi = peak_files_dict[tools[i]]
        # Diagonal = total peaks
        df_i = read_peak_bed(fi)
        overlap[i, i] = len(df_i)
        for j in range(i + 1, n):
            fj = peak_files_dict[tools[j]]
            count_ij = bedtools_intersect_count(fi, fj)
            overlap[i, j] = count_ij
            overlap[j, i] = bedtools_intersect_count(fj, fi)
    return tools, overlap


def make_consensus_bed(peak_files_dict, min_tools=2):
    """Generate consensus peaks detected by at least N of M tools"""
    import tempfile
    # Combine peaks from all tools into a single BED, merge,
    # then intersect with each tool to count support
    all_peaks = []
    tool_names = list(peak_files_dict.keys())

    for tool, fpath in peak_files_dict.items():
        df = read_peak_bed(fpath)
        if not df.empty:
            all_peaks.append(df)

    if not all_peaks:
        return pd.DataFrame()

    merged = pd.concat(all_peaks, ignore_index=True)

    # Write to temp, sort, merge
    with tempfile.NamedTemporaryFile(mode='w', suffix='.bed',
                                      delete=False) as tmp:
        merged.to_csv(tmp, sep='\t', header=False, index=False)
        tmp_path = tmp.name

    try:
        sort_result = subprocess.run(
            ["bedtools", "sort", "-i", tmp_path],
            capture_output=True, text=True, timeout=30)
        merge_result = subprocess.run(
            ["bedtools", "merge", "-i", "/dev/stdin"],
            input=sort_result.stdout,
            capture_output=True, text=True, timeout=30)
        os.unlink(tmp_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return pd.DataFrame()

    if merge_result.returncode != 0:
        return pd.DataFrame()

    # Parse merged peaks
    lines = [l.strip().split('\t') for l in merge_result.stdout.strip().split('\n')
             if l.strip()]
    if not lines:
        return pd.DataFrame()

    consensus = pd.DataFrame(lines, columns=['chr', 'start', 'end'])
    consensus['start'] = consensus['start'].astype(int)
    consensus['end'] = consensus['end'].astype(int)

    # Count how many tools overlap each merged peak
    with tempfile.NamedTemporaryFile(mode='w', suffix='.bed',
                                      delete=False) as tmp:
        consensus.to_csv(tmp, sep='\t', header=False, index=False)
        cons_path = tmp.name

    tool_hits = {}
    for tool, fpath in peak_files_dict.items():
        try:
            result = subprocess.run(
                ["bedtools", "intersect", "-c",
                 "-a", cons_path, "-b", fpath],
                capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                counts = []
                for line in result.stdout.strip().split('\n'):
                    parts = line.strip().split('\t')
                    counts.append(int(parts[-1]) if parts[-1].isdigit() else 0)
                tool_hits[tool] = counts
        except Exception:
            tool_hits[tool] = [0] * len(consensus)

    os.unlink(cons_path)

    # Build result
    for tool in tool_names:
        if tool in tool_hits:
            consensus[tool] = tool_hits[tool]
            consensus[tool] = (consensus[tool] > 0).astype(int)

    consensus['n_tools'] = consensus[tool_names].sum(axis=1)
    consensus = consensus[consensus['n_tools'] >= min_tools]

    return consensus


# =============================================================================
#  Main UI
# =============================================================================

st.title("Peak Caller Suite")
st.caption("Integrated peak calling: run multiple tools at once and compare results")

tab_run, tab_monitor, tab_compare = st.tabs(
    ["Configuration & Run", "Job Monitor", "Peak Comparison"])


# =====================================================================
#  Tab 1: Configuration & Run
# =====================================================================
with tab_run:
    # --- Assay type & Protocol ---
    st.markdown("#### Common Settings")
    col_a, col_p = st.columns(2)
    with col_a:
        assay_type = st.selectbox(
            "Assay type",
            ["TF", "Histone (narrow)", "Histone (broad)", "ATAC-seq"],
            index=1,
            key="ps_assay",
            help="**TF**: transcription factors (sharp, narrow peaks)\n\n"
                 "**Histone (narrow)**: histone marks forming relatively "
                 "narrow peaks, e.g. H3K4me3, H3K27ac, H3K4me1\n\n"
                 "**Histone (broad)**: histone marks forming broad domains, "
                 "e.g. H3K27me3, H3K36me3, H3K9me3. "
                 "`--broad` is set automatically for MACS3 and GoPeaks\n\n"
                 "**ATAC-seq**: open chromatin analysis")
    with col_p:
        if assay_type == "ATAC-seq":
            protocol = None
            st.text_input("Protocol", value="N/A (ATAC-seq)", disabled=True,
                          key="ps_proto_disp")
        else:
            protocol = st.selectbox("Protocol",
                                    ["ChIP-seq", "CUT&RUN"],
                                    index=1,
                                    key="ps_protocol")

    preset_key = (assay_type, protocol)
    preset = PRESETS.get(preset_key, PRESETS[("TF", "ChIP-seq")])

    col_s, col_g = st.columns(2)
    with col_s:
        species = st.selectbox("Species", ["Mouse", "Human"], key="ps_species")
    with col_g:
        _genomes = ["mm10", "mm39"] if species == "Mouse" else ["hg38"]
        genome = st.selectbox("Genome", _genomes, key="ps_genome")

    genome_size = "mm" if species == "Mouse" else "hs"
    genome_file = os.path.join(_CS_DIR, f"{genome}.chrom.sizes")

    # Blacklist
    _prev_preset_key = st.session_state.get("_ps_prev_preset")
    if _prev_preset_key != preset_key:
        st.session_state["ps_bl_type"] = preset["bl_default"]
        st.session_state["_ps_prev_preset"] = preset_key

    bl_choice = st.selectbox(
        "Blacklist", _BL_TYPES, key="ps_bl_type",
        help="**ENCODEv2**: the standard (Amemiya 2019)."
             "  \n**Kundaje Unified (hg38)**: manually curated list "
             "(ENCFF356LFX). Designed to avoid overlap with genes and cancer "
             "drivers, minimizing the collateral exclusion (e.g. ribosomal "
             "genes) seen in auto-generated lists. Recommended reference when "
             "using a fixed list (Wall et al., Bioinformatics 2026). "
             "Human hg38 only."
             "  \n**CUT&RUN**: CUT&RUN-specific suspect list (Nordin 2023). "
             "Default for the CUT&RUN/CUT&Tag presets.")
    blacklist_path = None
    if bl_choice != "None":
        bl_template = _BL_FILES[bl_choice]
        bl_file = os.path.join(_BL_DIR, bl_template.format(genome=genome))
        if os.path.isfile(bl_file):
            blacklist_path = bl_file
            st.caption(f"Using: `{os.path.basename(bl_file)}`")
        else:
            st.warning(f"Blacklist not found: {os.path.basename(bl_file)}")

    custom_bl = st.file_uploader("Or upload custom blacklist BED",
                                  type=['bed'], key="ps_custom_bl")
    if custom_bl and not blacklist_path:
        _bl_tmp = os.path.join(JOBS_DIR, f"custom_bl_{int(time.time())}.bed")
        with open(_bl_tmp, "wb") as f:
            f.write(custom_bl.getvalue())
        blacklist_path = _bl_tmp

    st.markdown("---")

    # --- Input Files ---
    st.markdown("#### Input Files")
    st.markdown("##### Target BAM")
    target_paths = server_file_tree_browser(
        label="Select target BAM files",
        file_extensions=('.bam',),
        key_prefix="ps_target",
        multiple=True,
    )
    st.caption(
        "When multiple files are selected, each BAM is treated as "
        "**one sample** and each tool calls peaks on it separately "
        "(no pooling; to combine replicates, merge them first with BAM merger). "
        "A single control BAM is shared across all samples."
    )

    if assay_type != "ATAC-seq":
        st.markdown("---")
        _ctrl_label = preset.get("control_label", "Input")
        st.markdown(f"##### Control BAM ({_ctrl_label})")
        control_path = server_file_tree_browser(
            label="Select control BAM file",
            file_extensions=('.bam',),
            key_prefix="ps_control",
            multiple=False,
            default_pattern=["IgG", "input"],
        )
    else:
        control_path = None

    st.markdown("---")

    # --- Peak Callers checklist ---
    st.markdown("#### Peak Callers")
    st.caption("Defaults are set by the preset. Toggle tools manually as needed.")

    # Reset checkboxes when the preset changes
    _prev_preset_tools = st.session_state.get("_ps_prev_tools")
    if _prev_preset_tools != str(preset_key):
        for tool_id, _ in ALL_TOOLS:
            st.session_state[f"ps_chk_{tool_id}"] = tool_id in preset["tools"]
        # MACS3 callpeak
        st.session_state["ps_macs3_broad"] = preset["macs3_broad"]
        st.session_state["ps_macs3_q"] = 0.1 if preset["macs3_broad"] else 0.05
        st.session_state["ps_macs3_summits"] = not preset["macs3_broad"]
        # SEACR
        st.session_state["ps_seacr_mode"] = preset["seacr_mode"]
        # GoPeaks broad defaults
        st.session_state["ps_gp_broad"] = preset["macs3_broad"]
        if preset["macs3_broad"]:
            st.session_state["ps_gp_mdist"] = 3000
            st.session_state["ps_gp_step"] = 5000
            st.session_state["ps_gp_slide"] = 1000
        else:
            st.session_state["ps_gp_mdist"] = 1000
            st.session_state["ps_gp_step"] = 100
            st.session_state["ps_gp_slide"] = 50
        # Homer
        st.session_state["ps_homer_style"] = preset["homer_style"]
        st.session_state["ps_homer_region"] = preset["homer_region"]
        st.session_state["ps_homer_center"] = preset["homer_center"]
        # Omnipeak
        st.session_state["ps_op_summits"] = (
            assay_type in ("ATAC-seq", "TF"))
        st.session_state["_ps_prev_tools"] = str(preset_key)

    selected_tools = []
    for tool_id, tool_label in ALL_TOOLS:
        # HMMRATAC is only shown for ATAC-seq
        if tool_id == "hmmratac" and assay_type != "ATAC-seq":
            st.session_state[f"ps_chk_{tool_id}"] = False
            continue
        default_on = tool_id in preset["tools"]
        if f"ps_chk_{tool_id}" not in st.session_state:
            st.session_state[f"ps_chk_{tool_id}"] = default_on
        checked = st.checkbox(tool_label, key=f"ps_chk_{tool_id}")
        if checked:
            selected_tools.append(tool_id)

    # CUT&RUN benchmark reference
    if protocol == "CUT&RUN":
        with st.expander("Peak caller comparison guide (CUT&RUN)", expanded=False):
            st.markdown("""\
| | MACS3 | SEACR | GoPeaks | LanceOtron |
|---|---|---|---|---|
| **H3K4me3** | **Best F1**. Best suited for sharp peaks | High recall; a strong choice when sensitivity matters | **Best precision**. Highly reproducible — conservative but reliable | High recall but calls too many peaks; tends to over-call |
| **H3K27ac** | Stable, but overall performance below SEACR | **Best F1 and SNR**. Best balance of sensitivity and precision | **Best precision**. A curated, high-confidence peak set | Very large peak counts with low precision |
| **H3K27me3** | Weak at detecting broad peaks | **Best F1**. Best balance for broad marks | Longest peak lengths; captures broad-domain structure well | Highest recall but short peaks; less suited for broad marks |
| **Overall** | **First choice for H3K4me3**. The standard for narrow peaks (incl. TFs) | **First choice for H3K27ac and H3K27me3**. Consistently strong on CUT&RUN | Best when high precision and reproducibility matter (highest IDR reproducibility of all tools) | Suited for sensitivity-driven exploratory work; watch out for false positives |

> Ref: Benchmarking peak calling methods for CUT&RUN, *Bioinformatics* 2025 ([PMC12255880](https://pmc.ncbi.nlm.nih.gov/articles/PMC12255880/))
> Note: this table summarizes histone-mark CUT&RUN results. It does not directly generalize to TF CUT&RUN or ChIP-seq in general.
""")

    # --- Per-tool options (expanders) ---
    if "macs3_callpeak" in selected_tools:
        with st.expander("MACS3 callpeak options"):
            is_broad = preset["macs3_broad"]
            st.checkbox("Broad peak mode (--broad)", value=is_broad,
                        key="ps_macs3_broad", disabled=True,
                        help="Automatically enabled when Histone (broad) is "
                             "selected. Use for histone marks forming broad "
                             "domains such as H3K27me3, H3K36me3, H3K9me3")
            if is_broad:
                st.caption("Broad mode enabled by Histone (broad) preset")
            mc1, mc2 = st.columns(2)
            with mc1:
                macs3_q = st.number_input(
                    "q-value (-q)", value=0.1 if is_broad else 0.05,
                    format="%.3f", step=0.001, key="ps_macs3_q",
                    help="Narrow: 0.05 (default), Broad: 0.1")
                macs3_bw = st.number_input(
                    "Band width (--bw)", value=300, key="ps_macs3_bw")
            with mc2:
                macs3_keepdup = st.selectbox(
                    "Keep duplicates", ["1", "auto", "all"],
                    key="ps_macs3_kd",
                    help="**1** (default): keep at most one read per position. "
                         "**auto**: estimate via binomial distribution. "
                         "**all**: keep all reads."
                         "  \nThis suite standardizes on deduplicated analysis "
                         "(same policy as Abbasova et al. Nat Commun 2025 / "
                         "CUT&RUNTools 2.0 / EpiCypher. BAMs produced by "
                         "fastq2chip are already markdup -r upstream, so this "
                         "setting has almost no effect)."
                         "  \nNote: the Henikoff tutorial and nf-core/cutandrun "
                         "instead recommend keeping duplicates (all) for "
                         "CUT&RUN/CUT&Tag; choose all when duplicates are true "
                         "signal in low-input data")
                macs3_callsummits = st.checkbox(
                    "Call summits", value=not is_broad,
                    key="ps_macs3_summits",
                    help="Not available in broad mode")

    if "hmmratac" in selected_tools:
        with st.expander("MACS3 HMMRATAC options"):
            hc1, hc2 = st.columns(2)
            with hc1:
                hmm_upper = st.number_input("Upper cutoff (-u)", value=20,
                                            key="ps_hmm_u")
                hmm_lower = st.number_input("Lower cutoff (-l)", value=10,
                                            key="ps_hmm_l")
            with hc2:
                hmm_prescan = st.number_input(
                    "Prescan cutoff (-c)", value=1.2, step=0.1,
                    format="%.1f", key="ps_hmm_c",
                    help="Pre-scan threshold for candidate regions. Regions "
                         "excluded here never enter HMM decoding, so the "
                         "official recommendation is to keep it low "
                         "(default 1.2). The dataset-specific optimum can be "
                         "checked with `macs3 hmmratac --cutoff-analysis-only`")
                hmm_binsize = st.number_input("Bin size", value=10,
                                              key="ps_hmm_bin")

    if "seacr" in selected_tools:
        with st.expander("SEACR options"):
            sc1, sc2 = st.columns(2)
            with sc1:
                seacr_mode = st.selectbox(
                    "Mode", ["stringent", "relaxed"],
                    index=(1 if preset["seacr_mode"] == "relaxed" else 0),
                    key="ps_seacr_mode",
                    help="**stringent** (recommended): best for CUT&Tag data. "
                         "Maintains high precision (>75%). Systematically "
                         "validated in Abbasova et al. (Nat Commun 2025)."
                         "  \n**relaxed**: for exploratory analysis or "
                         "recovering weak candidate peaks. Precision drops, "
                         "so not recommended for the final peak set")
                seacr_norm = st.selectbox(
                    "SEACR normalization", ["norm", "non"],
                    key="ps_seacr_norm",
                    help="**norm** (recommended): scales the control (IgG) "
                         "background to the target before comparison. The "
                         "default recommended by the SEACR README and its "
                         "author. This app passes raw (non-normalized) "
                         "bedgraphs to SEACR, so this is the correct choice "
                         "when using IgG."
                         "  \n**non**: no normalization. Use only when target "
                         "and IgG are **already normalized to each other**, "
                         "e.g. via spike-in (nf-core and the Henikoff tutorial "
                         "use non because they spike-in normalize before "
                         "SEACR). Using non with raw bedgraphs and a sparse "
                         "IgG can cause over-calling (see SEACR issue #2)")
            with sc2:
                # On preset switch, initialize to 0.1 for broad and 0.01 for narrow
                # (Abbasova et al. Nat Commun 2025: stringent + 0.01/0.1)
                if st.session_state.get("_ps_seacr_prev_preset") != str(preset_key):
                    st.session_state["ps_seacr_thr"] = \
                        0.1 if preset["macs3_broad"] else 0.01
                    st.session_state["_ps_seacr_prev_preset"] = str(preset_key)
                seacr_threshold = st.number_input(
                    "Numeric threshold (if no control)",
                    step=0.01, key="ps_seacr_thr",
                    help="Top n fraction of peaks based on total signal "
                         "within peaks. Ignored when a control is used")
                seacr_ext = st.number_input(
                    "Peak extension", value=0.1, step=0.1,
                    key="ps_seacr_ext")
            st.caption(
                "**Recommended thresholds** (without control): "
                "narrow marks (e.g. H3K27ac) → **0.01**, "
                "broad marks (e.g. H3K27me3) → **0.1** "
                "(Abbasova et al., *Nat Commun* 2025; stringent mode)")

    if "gopeaks" in selected_tools:
        with st.expander("GoPeaks / Summit options"):
            gp_caller = st.selectbox(
                "Peak caller", ["Summit (recommended)", "GoPeaks"],
                key="ps_gp_caller",
                help="Summit is a Python reimplementation of GoPeaks. Same "
                     "algorithm with 90-95% lower memory use (< 2 GB) and "
                     "2-3x faster runtime")
            _is_summit = st.session_state.get(
                "ps_gp_caller", "Summit").startswith("Summit")

            gp_score = st.checkbox(
                "Output scores (--score) [Summit only]",
                key="ps_gp_score",
                help="Outputs signal and p-value in BED7 format. Required "
                     "for IDR analysis."
                     "  \n**Output columns:** chr, start, end, name, "
                     "signal(max), strand, pval(min)"
                     "  \n**Usage with IDR:** "
                     "`--input-file-type bed --rank score`")
            if gp_score and not _is_summit:
                st.caption("--score is Summit-only; not available with GoPeaks.")

            # Sync broad with the preset (on first render of the expander)
            _gp_prev_preset = st.session_state.get("_ps_gp_prev_preset")
            if _gp_prev_preset != str(preset_key):
                st.session_state["ps_gp_broad"] = preset["macs3_broad"]
                if preset["macs3_broad"]:
                    st.session_state["ps_gp_mdist"] = 3000
                    st.session_state["ps_gp_step"] = 5000
                    st.session_state["ps_gp_slide"] = 1000
                else:
                    st.session_state["ps_gp_mdist"] = 1000
                    st.session_state["ps_gp_step"] = 100
                    st.session_state["ps_gp_slide"] = 50
                st.session_state["_ps_gp_prev_preset"] = str(preset_key)

            gp_broad = st.checkbox(
                "Broad peak mode (--broad)",
                key="ps_gp_broad",
                help="--broad: switches to step=5000, slide=1000, mindist=3000."
                     "  \nAutomatically enabled when Histone (broad) is selected."
                     "  \n**Note: --broad can be inappropriate for H3K27Ac.**"
                     " With step=5000 the relatively narrow H3K27Ac peaks "
                     "cannot be detected; analyze with the default "
                     "(step=100) instead.")
            _broad_summit = gp_broad and _is_summit

            if _broad_summit:
                st.info("Broad mode: step=5000, slide=1000, mindist=3000 "
                        "(fixed internally by Summit)")

            gc1, gc2 = st.columns(2)
            with gc1:
                gp_mdist = st.number_input(
                    "Merge distance (--mdist/--mindist)", value=1000,
                    key="ps_gp_mdist",
                    disabled=_broad_summit,
                    help="Distance to merge nearby peaks. "
                         "Default: 1000 (narrow), 3000 (broad)")
                gp_minreads = st.number_input(
                    "Min reads per bin (--minreads)", value=15,
                    min_value=1, key="ps_gp_mr",
                    disabled=_broad_summit,
                    help="Minimum reads for a bin to be considered. "
                         "Default: 15")
                gp_pval = st.number_input(
                    "P-value threshold (--pval)", value=0.05,
                    format="%.3f", step=0.01, key="ps_gp_pval",
                    disabled=_broad_summit,
                    help="P-value cutoff for peak calling. Default: 0.05")
            with gc2:
                gp_step = st.number_input(
                    "Bin size, bp (--step)", min_value=1,
                    key="ps_gp_step",
                    disabled=_broad_summit,
                    help="Bin size for peak calling. "
                         "Default: 100 (narrow), 5000 (broad)")
                gp_slide = st.number_input(
                    "Slide size, bp (--slide)", min_value=1,
                    key="ps_gp_slide",
                    disabled=_broad_summit,
                    help="Slide size for bins. "
                         "Default: 50 (narrow), 1000 (broad)")
                gp_minwidth = st.number_input(
                    "Min peak width, bp (--minwidth)", value=150,
                    min_value=1, key="ps_gp_minwidth",
                    disabled=_broad_summit,
                    help="Minimum peak width. Default: 150")

    if "homer" in selected_tools:
        with st.expander("Homer findPeaks options"):
            homer_style = st.selectbox(
                "Style",
                ["factor", "histone", "atac", "super"],
                index=["factor", "histone", "atac", "super"].index(
                    preset["homer_style"]),
                key="ps_homer_style",
                help="**factor**: for TF ChIP-seq. Narrow peaks."
                     "  \n**histone**: for histone marks. Broader regions; "
                     "recommended together with -region."
                     "  \n**atac**: for ATAC-seq. Automatically sets "
                     "-size 150, -localSize 50000, -minDist 50, -fragLength 0."
                     "  \n**super**: super-enhancer detection")
            # HOMER's internal per-style defaults for -L (from findPeaks help / source):
            #   factor: 4.0 / histone: 0 (-region -size 500 -L 0) / atac: 2.0
            # Always passing -L would override the style's setting (especially
            # histone's L=0) and broad domains would be removed by the 4x local
            # filter, so sync to the style default and skip the -L flag entirely
            # when unchanged (see homer_opts construction below)
            _HOMER_STYLE_L = {"factor": 4.0, "histone": 0.0,
                              "atac": 2.0, "super": 4.0}
            _cur_style = st.session_state.get("ps_homer_style",
                                              preset["homer_style"])
            if st.session_state.get("_ps_homer_prev_style") != _cur_style:
                st.session_state["ps_homer_L"] = _HOMER_STYLE_L.get(
                    _cur_style, 4.0)
                st.session_state["_ps_homer_prev_style"] = _cur_style

            hc1, hc2 = st.columns(2)
            with hc1:
                homer_F = st.number_input(
                    "Fold over input (-F)", value=4.0, step=0.5,
                    key="ps_homer_F",
                    help="Fold enrichment over input. 0 = skip")
                homer_fdr = st.number_input(
                    "FDR", value=0.001, step=0.001, format="%.4f",
                    key="ps_homer_fdr")
            with hc2:
                homer_L = st.number_input(
                    "Fold over local (-L)", step=0.5,
                    key="ps_homer_L",
                    help="Fold enrichment over local background. 0 = skip. "
                         "Automatically synced to HOMER's per-style default "
                         "when the style changes "
                         "(factor: 4 / histone: 0 / atac: 2). "
                         "For histone, the local background window falls "
                         "inside broad domains, so L=0 is HOMER's design "
                         "(with L>0 domains disappear)")
                homer_region = st.checkbox(
                    "Extend to region (-region)",
                    value=preset["homer_region"],
                    key="ps_homer_region",
                    help="Recommended for histone-mark analysis. Extends "
                         "peaks to the full surrounding enriched region")
                homer_center = st.checkbox(
                    "Center on max overlap (-center)",
                    value=preset["homer_center"],
                    key="ps_homer_center",
                    help="Recommended for TF ChIP-seq. Centers peaks on the "
                         "position of maximum overlap")

    if "omnipeak" in selected_tools:
        with st.expander("Omnipeak options"):
            oc1, oc2 = st.columns(2)
            with oc1:
                op_fdr = st.number_input(
                    "FDR (-f)", value=0.05, step=0.01, format="%.3f",
                    key="ps_op_fdr")
                op_bin = st.number_input(
                    "Bin size", value=100, step=10, key="ps_op_bin")
            with oc2:
                op_threads = st.number_input(
                    "Threads", value=4, min_value=1, key="ps_op_thr")
                op_xmx = st.number_input(
                    "Memory (GB)", value=8, min_value=1, key="ps_op_xmx")
            op_summits = st.checkbox(
                "Call summits",
                value=(assay_type in ("ATAC-seq", "TF")),
                key="ps_op_summits",
                help="Recommended for TF and ATAC-seq (default ON)")

    if "lanceotron" in selected_tools:
        with st.expander("LanceOtron options"):
            st.caption("Deep-learning peak caller. BAM files are automatically converted to bigWig")
            lc1, lc2 = st.columns(2)
            with lc1:
                lt_threshold = st.number_input(
                    "Threshold (-t)", value=4.0,
                    min_value=0.0, max_value=100.0,
                    step=0.5, key="ps_lt_thr",
                    help="Initial threshold for peak selection. Default: 4.0")
            with lc2:
                lt_window = st.number_input(
                    "Window (-w)", value=400,
                    min_value=50, max_value=10000,
                    step=50, key="ps_lt_win",
                    help="Rolling mean window size (bp). Default: 400")

    # --- Output dir ---
    save_dir = None
    if target_paths:
        st.markdown("---")
        default_parent = os.path.dirname(target_paths[0])
        save_dir = st.text_input(
            "Save results to",
            value=os.path.join(default_parent, "peak_suite_output"),
            key="ps_save_dir")

    # --- Submit ---
    st.markdown("---")
    if st.button("Run Peak Calling", type="primary", key="ps_run"):
        if not target_paths:
            st.error("Please select target BAM file(s).")
        elif not selected_tools:
            st.error("Please select at least one tool.")
        elif (assay_type != "ATAC-seq" and not control_path
              and "seacr" not in selected_tools):
            st.warning("No control BAM selected. Continuing anyway.")
        else:
            # Build output name from first target
            first_name = os.path.splitext(
                os.path.basename(target_paths[0]))[0]

            # Build MACS3 callpeak args
            macs3_args = ["-f", "BAMPE", "-g", genome_size]
            if "macs3_callpeak" in selected_tools:
                is_broad = st.session_state.get("ps_macs3_broad", False)
                q_val = st.session_state.get("ps_macs3_q", 0.05)
                macs3_args += ["-q", str(q_val)]
                if is_broad:
                    macs3_args += ["--broad", "--broad-cutoff", str(q_val)]
                macs3_args += ["--bw",
                               str(st.session_state.get("ps_macs3_bw", 300))]
                macs3_args += ["--keep-dup",
                               st.session_state.get("ps_macs3_kd", "1")]
                if st.session_state.get("ps_macs3_summits") and not is_broad:
                    macs3_args.append("--call-summits")

            # Build HMMRATAC args
            hmmratac_args = ["-f", "BAMPE"]
            if "hmmratac" in selected_tools:
                hmmratac_args += [
                    "-u", str(st.session_state.get("ps_hmm_u", 20)),
                    "-l", str(st.session_state.get("ps_hmm_l", 10)),
                    "-c", str(st.session_state.get("ps_hmm_c", 1.2)),
                    "--binsize", str(st.session_state.get("ps_hmm_bin", 10)),
                ]
                if blacklist_path:
                    hmmratac_args += ["-e", blacklist_path]

            # Build SEACR opts
            seacr_opts = {}
            if "seacr" in selected_tools:
                seacr_opts = {
                    "mode": st.session_state.get("ps_seacr_mode", "stringent"),
                    "seacr_normalization": st.session_state.get(
                        "ps_seacr_norm", "norm"),
                    "numeric_threshold": st.session_state.get(
                        "ps_seacr_thr", 0.01),
                    "peak_extension": st.session_state.get(
                        "ps_seacr_ext", 0.1),
                    "normalization_method": "None",
                    "norm_params": {},
                    "remove_overlapping": "yes",
                }

            # Build GoPeaks opts
            gopeaks_opts = {}
            if "gopeaks" in selected_tools:
                _is_summit = st.session_state.get(
                    "ps_gp_caller", "Summit").startswith("Summit")
                _gp_broad = st.session_state.get("ps_gp_broad", False)
                _gp_args = []
                if st.session_state.get("ps_gp_score") and _is_summit:
                    _gp_args.append("--score")
                if _gp_broad and _is_summit:
                    # Summit --broad: all params set internally
                    _gp_args.append("--broad")
                elif _gp_broad:
                    # GoPeaks --broad: allow custom params
                    _gp_args.append("--broad")
                    _gp_args += ["--minreads",
                                 str(st.session_state.get("ps_gp_mr", 15))]
                    _gp_args += ["--pval",
                                 str(st.session_state.get("ps_gp_pval", 0.05))]
                    _gp_args += ["--minwidth",
                                 str(st.session_state.get("ps_gp_minwidth", 150))]
                else:
                    _dist_flag = ("--mindist" if _is_summit else "--mdist")
                    _gp_args += [
                        _dist_flag,
                        str(st.session_state.get("ps_gp_mdist", 1000)),
                        "--minreads",
                        str(st.session_state.get("ps_gp_mr", 15)),
                        "--pval",
                        str(st.session_state.get("ps_gp_pval", 0.05)),
                        "--step",
                        str(st.session_state.get("ps_gp_step", 100)),
                        "--slide",
                        str(st.session_state.get("ps_gp_slide", 50)),
                        "--minwidth",
                        str(st.session_state.get("ps_gp_minwidth", 150)),
                    ]
                gopeaks_opts = {
                    "peak_caller": "summit" if _is_summit else "gopeaks",
                    "gopeaks_args": _gp_args,
                }

            # Build Homer opts
            homer_opts = {}
            if "homer" in selected_tools:
                _h_style = st.session_state.get("ps_homer_style", "factor")
                # Values equal to HOMER's global defaults or per-style internal
                # defaults are set to None so the flag is not passed at all
                # (respect the style's settings; in particular don't override
                # histone's -L 0 with -L 4)
                _style_L = {"factor": 4.0, "histone": 0.0,
                            "atac": 2.0, "super": 4.0}.get(_h_style, 4.0)

                def _if_changed(val, default):
                    return None if val == default else val

                homer_opts = {
                    "style": _h_style,
                    "size": None,
                    "minDist": None,
                    "fragLength": None,
                    "F": _if_changed(
                        st.session_state.get("ps_homer_F", 4.0), 4.0),
                    "L": _if_changed(
                        st.session_state.get("ps_homer_L", _style_L), _style_L),
                    "C": None,       # keep HOMER default 2.0
                    "P": None,       # keep HOMER default 1e-4
                    "fdr": _if_changed(
                        st.session_state.get("ps_homer_fdr", 0.001), 0.001),
                    "localSize": None,   # keep HOMER default 10000
                    "tagThreshold": None,
                    "region": st.session_state.get("ps_homer_region", False),
                    "center": st.session_state.get("ps_homer_center", False),
                    "nfr": False,
                    "strand": "both",
                    "extra_args": "",
                }
                # ATAC-seq preset
                if homer_opts["style"] == "atac":
                    homer_opts.update({
                        "size": 150, "localSize": 50000,
                        "minDist": 50, "fragLength": 0,
                    })

            # Build Omnipeak opts
            omnipeak_opts = {}
            if "omnipeak" in selected_tools:
                is_atac_op = (assay_type == "ATAC-seq")
                omnipeak_opts = {
                    "fdr": st.session_state.get("ps_op_fdr", 0.05),
                    "fragment": 0 if is_atac_op else "auto",
                    "bin": st.session_state.get("ps_op_bin", 100),
                    "summits": st.session_state.get("ps_op_summits", False),
                    "keep_duplicates": False,
                    "multiple": "BH",
                    "clip": 0.4,
                    "hmm_snr": 0.1,
                    "hmm_low": 0.3,
                    "iterations": 10,
                    "threshold": 0.0001,
                    "fragmentation": 1000,
                    "threads": st.session_state.get("ps_op_thr", 4),
                    "xmx": st.session_state.get("ps_op_xmx", 8),
                    "bigwig": False,
                    "deep_analysis": False,
                    "keep_cache": False,
                    "no_control_regression": False,
                    "extra_args": "",
                }

            if not save_dir:
                save_dir = os.path.join(JOBS_DIR, "peak_suite_output")

            config = {
                "assay_type": assay_type,
                "protocol": protocol,
                "species": species,
                "genome": genome,
                "genome_size": genome_size,
                "genome_file": genome_file,
                "blacklist_path": blacklist_path,
                "target_files": target_paths,
                "control_file": control_path,
                "selected_tools": selected_tools,
                "output_name": first_name,
                "save_dir": save_dir,
                "macs3_callpeak_args": macs3_args,
                "hmmratac_args": hmmratac_args,
                "seacr_opts": seacr_opts,
                "gopeaks_opts": gopeaks_opts,
                "homer_opts": homer_opts,
                "omnipeak_opts": omnipeak_opts,
                "lanceotron_opts": {
                    "threshold": st.session_state.get("ps_lt_thr", 4.0),
                    "window": st.session_state.get("ps_lt_win", 400),
                },
            }

            job_id = submit_job(config)
            st.success(f"Job submitted (ID: {job_id}). "
                       f"{len(selected_tools)} tools selected. "
                       "Check progress in the Job Monitor tab.")
            st.info("Processing continues even if you close the browser.")


# =====================================================================
#  Tab 2: Job Monitor
# =====================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Cleanup old jobs
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="ps_auto_refresh")
    if st.button("Refresh", key="ps_refresh"):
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
                tools = c.get("selected_tools", [])
                st.markdown(
                    f"{c.get('assay_type', '?')} / {len(tools)} tools")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(
                    f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**Save dir:** `{c.get('save_dir', '?')}`")

                # Per-tool status
                tool_st = s.get("tool_status", {})
                tool_summary = s.get("tool_summary", {})
                display = tool_summary if tool_summary else tool_st
                if display:
                    st.markdown("**Tool status:**")
                    for t_name, t_info in display.items():
                        t_status = t_info.get("status", "?")
                        t_color = STATUS_COLORS.get(t_status, "gray")
                        peaks = t_info.get("peaks",
                                           t_info.get("peak_count", ""))
                        pk_str = f" — {peaks} peaks" if peaks else ""
                        st.markdown(
                            f"- :{t_color}[{t_status}] **{t_name}**{pk_str}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name="peak_suite_results.zip",
                                mime="application/zip",
                                key=f"dl_ps_{job['name']}",
                            )
                    st.info(f"Results saved to `{c.get('save_dir', '')}`")

                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log",
                                 key=f"ps_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = (lines[-80:]
                                    if len(lines) > 80 else lines)
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()


# =====================================================================
#  Tab 3: Peak Comparison
# =====================================================================
with tab_compare:
    st.subheader("Peak Comparison")
    st.caption("Compare results from completed jobs. At least two tools are required.")

    # --- Source selection: completed job or manual upload ---
    compare_source = st.radio(
        "Data source",
        ["Completed Suite job", "Upload BED files"],
        horizontal=True, key="ps_cmp_source")

    # sample_peak_files: {sample_name: {tool: filepath}}
    sample_peak_files = {}

    if compare_source == "Completed Suite job":
        done_jobs = [j for j in get_all_jobs()
                     if j["status"].get("status") == "done"]
        if not done_jobs:
            st.info("No completed jobs found.")
        else:
            job_labels = [f"Job {j['name']} — "
                          f"{j['config'].get('assay_type', '?')}"
                          for j in done_jobs]
            sel_idx = st.selectbox("Select job", range(len(done_jobs)),
                                   format_func=lambda i: job_labels[i],
                                   key="ps_cmp_job")
            sel_job = done_jobs[sel_idx]
            pf = sel_job["status"].get("peak_files", {})

            if pf:
                target_files_cfg = sel_job["config"].get("target_files", [])
                # List of sample names (from BAM file names)
                sample_stems = []
                for tf in target_files_cfg:
                    tf_base = os.path.splitext(os.path.basename(tf))[0]
                    tf_stem = tf_base.replace(".sorted", "")
                    sample_stems.append(tf_stem)

                for tool, files in pf.items():
                    for fpath in files:
                        if not os.path.isfile(fpath):
                            continue
                        bn = os.path.basename(fpath)
                        if "_summits" in bn:
                            continue
                        # Match to a sample
                        # After stripping the tool prefix, prefer prefix matches
                        matched = None
                        bn_strip = bn
                        for tp in [f"{tool}_", f"{tool.replace('_callpeak','')}_"]:
                            if bn_strip.startswith(tp):
                                bn_strip = bn_strip[len(tp):]
                                break
                        best_len = 0
                        for stem in sample_stems:
                            if bn_strip.startswith(stem) and len(stem) > best_len:
                                matched = stem
                                best_len = len(stem)
                        # Fallback: substring match (longest first)
                        if matched is None:
                            for stem in sample_stems:
                                if stem in bn and len(stem) > best_len:
                                    matched = stem
                                    best_len = len(stem)
                        if matched is None:
                            matched = bn.split("_peaks")[0].split(
                                "_filtered")[0].split("_omnipeak")[0].split(
                                "_L-tron")[0].split(".stringent")[0].split(
                                ".relaxed")[0]
                        if matched not in sample_peak_files:
                            sample_peak_files[matched] = {}
                        if tool not in sample_peak_files[matched]:
                            sample_peak_files[matched][tool] = fpath

                if sample_peak_files:
                    for sname, tools in sorted(sample_peak_files.items()):
                        st.caption(
                            f"**{sname}**: {', '.join(tools.keys())}")
            else:
                st.warning("Peak files not found in job status.")
    else:
        # Upload mode — 1 sample
        st.markdown("**Upload peak files (BED/narrowPeak/broadPeak)**")
        uploaded_peaks = st.file_uploader(
            "Upload peak files", type=["bed", "narrowPeak", "broadPeak"],
            accept_multiple_files=True, key="ps_cmp_upload")
        if uploaded_peaks:
            _tmp_dir = os.path.join(JOBS_DIR, "_compare_tmp")
            os.makedirs(_tmp_dir, exist_ok=True)
            upload_dict = {}
            for uf in uploaded_peaks:
                p = os.path.join(_tmp_dir, uf.name)
                with open(p, "wb") as f:
                    f.write(uf.getvalue())
                label = os.path.splitext(uf.name)[0]
                upload_dict[label] = p
            if upload_dict:
                sample_peak_files["uploaded"] = upload_dict

    # --- Run comparison ---
    _any_valid = any(len(v) >= 2 for v in sample_peak_files.values())
    if sample_peak_files and not _any_valid:
        st.warning("Comparison requires at least two tool results per sample.")
    elif _any_valid:
        n_samples = len(sample_peak_files)
        n_tools_total = max(len(v) for v in sample_peak_files.values())
        st.success(f"{n_samples} sample(s), max {n_tools_total} tools")

        if st.button("Run Comparison", type="primary", key="ps_cmp_run"):
            st.session_state["_ps_cmp_data"] = sample_peak_files

    # --- Results ---
    cmp_data = st.session_state.get("_ps_cmp_data", {})
    if not cmp_data:
        pass
    elif not any(len(v) >= 2 for v in cmp_data.values()):
        pass
    else:
        sample_names = sorted(cmp_data.keys())
        n_samples = len(sample_names)

        # Read all peak files
        # all_peak_dfs: {sample: {tool: DataFrame}}
        all_peak_dfs = {}
        for sample, tools in cmp_data.items():
            all_peak_dfs[sample] = {}
            for tool, fpath in tools.items():
                all_peak_dfs[sample][tool] = read_peak_bed(fpath)

        # ── 1. Peak Count bar chart (all samples combined) ──
        st.markdown("---")
        st.markdown("### Peak Count")
        count_rows = []
        for sample in sample_names:
            for tool, df in all_peak_dfs[sample].items():
                count_rows.append({
                    "Sample": sample, "Tool": tool, "Peaks": len(df)})
        if count_rows:
            df_counts = pd.DataFrame(count_rows)
            if n_samples == 1:
                fig_count = px.bar(
                    df_counts, x="Tool", y="Peaks", color="Tool")
                fig_count.update_layout(showlegend=False)
            else:
                fig_count = px.bar(
                    df_counts, x="Tool", y="Peaks",
                    color="Sample", barmode="group")
            fig_count.update_layout(height=400)
            st.plotly_chart(fig_count, use_container_width=True)

        # ── 2. Peak Width Distribution (all samples combined) ──
        st.markdown("---")
        st.markdown("### Peak Width Distribution")
        width_rows = []
        for sample in sample_names:
            for tool, df in all_peak_dfs[sample].items():
                if not df.empty:
                    widths = (df['end'] - df['start']).values
                    for w in widths:
                        width_rows.append({
                            "Sample": sample, "Tool": tool,
                            "Width (bp)": int(w)})
        if width_rows:
            df_width = pd.DataFrame(width_rows)
            if n_samples == 1:
                fig_width = px.violin(
                    df_width, x="Tool", y="Width (bp)",
                    color="Tool", box=True, points=False)
                fig_width.update_layout(showlegend=False)
            else:
                fig_width = px.violin(
                    df_width, x="Tool", y="Width (bp)",
                    color="Sample", box=True, points=False)
            fig_width.update_layout(height=500)
            st.plotly_chart(fig_width, use_container_width=True)

            # Summary stats
            group_cols = (["Sample", "Tool"] if n_samples > 1
                          else ["Tool"])
            st.dataframe(
                df_width.groupby(group_cols)["Width (bp)"]
                .describe().round(0).astype(int),
                use_container_width=True)

        # ── 3-5: per-sample comparisons ──
        for sample in sample_names:
            sample_tools = cmp_data[sample]
            peak_dfs = all_peak_dfs[sample]
            tool_names = list(sample_tools.keys())
            n_tools = len(tool_names)

            if n_tools < 2:
                continue

            if n_samples > 1:
                st.markdown("---")
                st.markdown(f"## Sample: {sample}")

            # ── 3. Overlap (Venn / UpSet) ──
            st.markdown("---")
            st.markdown("### Peak Overlap")

            if n_tools <= 3:
                st.markdown("#### Venn Diagram")
                fig_venn, ax_venn = plt.subplots(figsize=(8, 6))

                if n_tools == 2:
                    t1, t2 = tool_names[0], tool_names[1]
                    f1, f2 = sample_tools[t1], sample_tools[t2]
                    n1 = len(peak_dfs[t1])
                    n2 = len(peak_dfs[t2])
                    overlap_12 = bedtools_intersect_count(f1, f2)
                    venn2(subsets=(n1 - overlap_12, n2 - overlap_12,
                                  overlap_12),
                          set_labels=(t1, t2), ax=ax_venn)

                elif n_tools == 3:
                    t1, t2, t3 = tool_names
                    f1 = sample_tools[t1]
                    f2 = sample_tools[t2]
                    f3 = sample_tools[t3]
                    n1, n2, n3 = (len(peak_dfs[t1]), len(peak_dfs[t2]),
                                  len(peak_dfs[t3]))

                    o12 = bedtools_intersect_count(f1, f2)
                    o13 = bedtools_intersect_count(f1, f3)
                    o23 = bedtools_intersect_count(f2, f3)

                    import tempfile
                    with tempfile.NamedTemporaryFile(
                            mode='w', suffix='.bed',
                            delete=False) as tmp:
                        r12 = subprocess.run(
                            ["bedtools", "intersect", "-u",
                             "-a", f1, "-b", f2],
                            capture_output=True, text=True, timeout=60)
                        tmp.write(r12.stdout)
                        tmp_path = tmp.name
                    o123 = bedtools_intersect_count(tmp_path, f3)
                    os.unlink(tmp_path)

                    venn3(subsets=(
                        n1 - o12 - o13 + o123,
                        n2 - o12 - o23 + o123,
                        o12 - o123,
                        n3 - o13 - o23 + o123,
                        o13 - o123,
                        o23 - o123,
                        o123,
                    ), set_labels=(t1, t2, t3), ax=ax_venn)

                title = "Peak Overlap (bedtools intersect -u)"
                if n_samples > 1:
                    title += f" — {sample}"
                ax_venn.set_title(title)
                st.pyplot(fig_venn)
                plt.close(fig_venn)

            if n_tools >= 2:
                st.markdown("#### UpSet Plot")
                try:
                    consensus_full = make_consensus_bed(
                        sample_tools, min_tools=1)
                    if not consensus_full.empty:
                        bool_cols = {
                            t: consensus_full[t].astype(bool)
                            for t in tool_names
                            if t in consensus_full.columns}
                        if bool_cols:
                            bool_df = pd.DataFrame(bool_cols)
                            counts = bool_df.groupby(
                                list(bool_df.columns)).size()
                            fig_upset = plt.figure(figsize=(10, 5))
                            upset = UpSet(counts, show_counts=False,
                                          sort_by='cardinality')
                            axes = upset.plot(fig=fig_upset)
                            # Manually add count labels (workaround
                            # for upsetplot + numpy >=2 bug)
                            ax_inter = axes["intersections"]
                            for bar in ax_inter.patches:
                                h = bar.get_height()
                                if h > 0:
                                    ax_inter.text(
                                        float(bar.get_x()
                                              + bar.get_width() / 2),
                                        float(h),
                                        f"{int(h)}",
                                        ha="center", va="bottom",
                                        fontsize=8)
                            st.pyplot(fig_upset)
                            plt.close(fig_upset)
                except Exception as e:
                    import traceback
                    st.warning(f"UpSet plot error: {e}")
                    st.code(traceback.format_exc())

            # ── 4. Jaccard Similarity Heatmap ──
            st.markdown("---")
            st.markdown("### Jaccard Similarity")
            with st.expander("About the Jaccard Index", expanded=False):
                st.markdown("""\
Computed with `bedtools jaccard`.

**Jaccard = intersection(A, B) / union(A, B)**

- **intersection**: total bases (bp) covered by both A and B
- **union**: total bases covered by A and B (bp) − intersection

The index is computed on **genomic base pairs (bp)**, not peak counts.
For example, if one 1000-bp peak in A and ten 100-bp peaks in B cover
the same region, they are still scored by the number of overlapping bp.
""")

            jaccard_matrix = np.zeros((n_tools, n_tools))
            for i in range(n_tools):
                jaccard_matrix[i, i] = 1.0
                for j in range(i + 1, n_tools):
                    jac = compute_jaccard(sample_tools[tool_names[i]],
                                          sample_tools[tool_names[j]])
                    jaccard_matrix[i, j] = jac
                    jaccard_matrix[j, i] = jac

            # Cluster by similarity
            _tnames = list(tool_names)
            if n_tools >= 3:
                from scipy.cluster.hierarchy import linkage, leaves_list
                from scipy.spatial.distance import squareform
                dist = 1.0 - jaccard_matrix
                np.fill_diagonal(dist, 0)
                condensed = squareform(dist, checks=False)
                order = leaves_list(linkage(condensed, method='average'))
                _tnames = [tool_names[i] for i in order]
                jaccard_matrix = jaccard_matrix[np.ix_(order, order)]

            fig_jac = px.imshow(
                jaccard_matrix,
                x=_tnames, y=_tnames,
                color_continuous_scale="YlOrRd",
                zmin=0, zmax=1,
                text_auto=".3f",
                labels={"color": "Jaccard Index"},
            )
            title_jac = "Jaccard Similarity"
            if n_samples > 1:
                title_jac += f" — {sample}"
            fig_jac.update_layout(height=500, title=title_jac)
            st.plotly_chart(fig_jac, use_container_width=True)

            # ── 5. Consensus Peaks ──
            st.markdown("---")
            st.markdown("### Consensus Peaks")
            _slider_key = f"ps_cmp_min_tools_{sample}"
            if n_tools <= 2:
                min_n = 2
            else:
                min_n = st.slider(
                    "Minimum number of tools",
                    min_value=2, max_value=n_tools, value=2,
                    key=_slider_key)

            consensus_df = make_consensus_bed(sample_tools,
                                              min_tools=min_n)

            if consensus_df.empty:
                st.info("No consensus peaks found with current threshold.")
            else:
                st.success(
                    f"{len(consensus_df)} consensus peaks "
                    f"(found in {min_n}/{n_tools}+ tools)")

                summary = (consensus_df.groupby('n_tools').size()
                           .reset_index(name='count'))
                fig_cons = px.bar(
                    summary, x='n_tools', y='count',
                    labels={"n_tools": "Number of tools",
                            "count": "Peaks"},
                )
                fig_cons.update_layout(height=350)
                st.plotly_chart(fig_cons, use_container_width=True)

                display_cols = ['chr', 'start', 'end', 'n_tools'] + [
                    t for t in tool_names if t in consensus_df.columns]
                st.dataframe(consensus_df[display_cols].head(200),
                             use_container_width=True)

                bed_content = consensus_df[
                    ['chr', 'start', 'end', 'n_tools']]\
                    .to_csv(sep='\t', header=False, index=False)
                _dl_key = f"ps_cmp_dl_cons_{sample}"
                st.download_button(
                    f"Download consensus peaks (BED, n>={min_n})",
                    data=bed_content,
                    file_name=f"consensus_{sample}_min{min_n}.bed",
                    mime="text/tab-separated-values",
                    key=_dl_key)

        # ── 6. Genomic Annotation ──
        st.markdown("---")
        st.markdown("### Genomic Annotation")
        st.caption("Compare how each tool's peaks are distributed across the genome")

        # Peak Distribution by Chromosome
        st.markdown("#### Peak Distribution by Chromosome")
        chr_data = []
        for sample in sample_names:
            for tool, df in all_peak_dfs[sample].items():
                if not df.empty:
                    label = (f"{tool} ({sample})" if n_samples > 1
                             else tool)
                    chr_counts = df['chr'].value_counts()
                    major = [c for c in chr_counts.index
                             if c.startswith('chr') and
                             c.replace('chr', '').replace('X', '1')
                             .replace('Y', '1').replace('M', '1').isdigit()]
                    for chrom in major:
                        chr_data.append({
                            "Label": label,
                            "Chromosome": chrom,
                            "Peaks": chr_counts[chrom],
                        })

        if chr_data:
            df_chr = pd.DataFrame(chr_data)
            totals = df_chr.groupby("Label")["Peaks"].sum()
            df_chr["Percentage"] = df_chr.apply(
                lambda r: r["Peaks"] / totals[r["Label"]] * 100, axis=1)
            fig_chr = px.bar(
                df_chr, x="Label", y="Percentage", color="Chromosome",
                barmode="stack",
                labels={"Percentage": "% of peaks", "Label": ""},
            )
            fig_chr.update_layout(height=500)
            st.plotly_chart(fig_chr, use_container_width=True)

        # Peak Size Categories
        st.markdown("#### Peak Size Categories")
        size_data = []
        for sample in sample_names:
            for tool, df in all_peak_dfs[sample].items():
                if not df.empty:
                    label = (f"{tool} ({sample})" if n_samples > 1
                             else tool)
                    widths = df['end'] - df['start']
                    cats = pd.cut(
                        widths,
                        bins=[0, 200, 500, 1000, 5000, float('inf')],
                        labels=['<200bp', '200-500bp', '500-1000bp',
                                '1-5kb', '>5kb'])
                    for cat, count in cats.value_counts().items():
                        size_data.append({
                            "Label": label,
                            "Size Category": cat,
                            "Count": count,
                        })

        if size_data:
            df_size = pd.DataFrame(size_data)
            fig_size = px.bar(
                df_size, x="Label", y="Count",
                color="Size Category", barmode="group",
                category_orders={"Size Category": [
                    '<200bp', '200-500bp', '500-1000bp', '1-5kb', '>5kb']},
                labels={"Label": ""},
            )
            fig_size.update_layout(height=400)
            st.plotly_chart(fig_size, use_container_width=True)

        # =================================================================
        # ── 7. Cross-sample comparison (all sample×tool combinations) ──
        # =================================================================
        if n_samples >= 2:
            # Build flat dict: {"sample / tool": filepath}
            cross_files = {}
            for sample in sample_names:
                for tool, fpath in cmp_data[sample].items():
                    label = f"{sample} / {tool}"
                    cross_files[label] = fpath

            cross_labels = sorted(cross_files.keys())
            n_cross = len(cross_labels)

            if n_cross >= 2:
                st.markdown("---")
                st.markdown("## Cross-sample Comparison")
                st.caption(
                    "Compare every sample × tool combination individually")

                # Peak count
                st.markdown("### Peak Count")
                cross_counts = []
                for label in cross_labels:
                    parts = label.split(" / ", 1)
                    s_name, t_name = parts[0], parts[1]
                    df = all_peak_dfs[s_name].get(t_name,
                                                  pd.DataFrame())
                    cross_counts.append({
                        "Label": label, "Sample": s_name,
                        "Tool": t_name, "Peaks": len(df)})
                df_cc = pd.DataFrame(cross_counts)
                fig_cc = px.bar(
                    df_cc, x="Label", y="Peaks", color="Sample",
                    labels={"Label": ""})
                fig_cc.update_layout(height=400,
                                     xaxis_tickangle=-45)
                st.plotly_chart(fig_cc, use_container_width=True)

                # UpSet
                st.markdown("### UpSet Plot")
                try:
                    cons_cross = make_consensus_bed(
                        cross_files, min_tools=1)
                    if not cons_cross.empty:
                        bc = {
                            lb: cons_cross[lb].astype(bool)
                            for lb in cross_labels
                            if lb in cons_cross.columns}
                        if bc:
                            bdf = pd.DataFrame(bc)
                            cnts = bdf.groupby(
                                list(bdf.columns)).size()
                            fig_u = plt.figure(figsize=(12, 6))
                            up = UpSet(cnts, show_counts=False,
                                       sort_by='cardinality')
                            axu = up.plot(fig=fig_u)
                            ax_i = axu["intersections"]
                            for bar in ax_i.patches:
                                hh = bar.get_height()
                                if hh > 0:
                                    ax_i.text(
                                        float(bar.get_x()
                                              + bar.get_width() / 2),
                                        float(hh), f"{int(hh)}",
                                        ha="center", va="bottom",
                                        fontsize=7)
                            st.pyplot(fig_u)
                            plt.close(fig_u)
                except Exception as e:
                    st.warning(f"UpSet plot error: {e}")

                # Jaccard heatmap
                st.markdown("### Jaccard Similarity")
                with st.expander("About the Jaccard Index",
                                 expanded=False):
                    st.markdown("""\
Computed with `bedtools jaccard`.

**Jaccard = intersection(A, B) / union(A, B)**

- **intersection**: total bases (bp) covered by both A and B
- **union**: total bases covered by A and B (bp) − intersection

The index is computed on **genomic base pairs (bp)**, not peak counts.
For example, if one 1000-bp peak in A and ten 100-bp peaks in B cover
the same region, they are still scored by the number of overlapping bp.
""")
                jac_c = np.zeros((n_cross, n_cross))
                for i in range(n_cross):
                    jac_c[i, i] = 1.0
                    for j in range(i + 1, n_cross):
                        jv = compute_jaccard(
                            cross_files[cross_labels[i]],
                            cross_files[cross_labels[j]])
                        jac_c[i, j] = jv
                        jac_c[j, i] = jv

                # Cluster by similarity
                _clabels = list(cross_labels)
                if n_cross >= 3:
                    from scipy.cluster.hierarchy import (linkage,
                                                         leaves_list)
                    from scipy.spatial.distance import squareform
                    dist_c = 1.0 - jac_c
                    np.fill_diagonal(dist_c, 0)
                    cond_c = squareform(dist_c, checks=False)
                    order_c = leaves_list(
                        linkage(cond_c, method='average'))
                    _clabels = [cross_labels[i] for i in order_c]
                    jac_c = jac_c[np.ix_(order_c, order_c)]

                fig_jc = px.imshow(
                    jac_c,
                    x=_clabels, y=_clabels,
                    color_continuous_scale="YlOrRd",
                    zmin=0, zmax=1, text_auto=".3f",
                    labels={"color": "Jaccard Index"},
                )
                fig_jc.update_layout(
                    height=200 + 80 * n_cross,
                    title="Jaccard Similarity — Cross-sample",
                    xaxis_tickangle=-45)
                st.plotly_chart(fig_jc, use_container_width=True)

                # Consensus
                st.markdown("### Consensus Peaks")
                min_nc = st.slider(
                    "Minimum number of sample×tool combinations",
                    min_value=2, max_value=n_cross, value=2,
                    key="ps_cmp_min_tools_cross")
                cons_c = make_consensus_bed(
                    cross_files, min_tools=min_nc)
                if cons_c.empty:
                    st.info("No consensus peaks found.")
                else:
                    st.success(
                        f"{len(cons_c)} consensus peaks "
                        f"(found in {min_nc}/{n_cross}+ combinations)")
                    sm = (cons_c.groupby('n_tools').size()
                          .reset_index(name='count'))
                    fig_cm = px.bar(
                        sm, x='n_tools', y='count',
                        labels={"n_tools": "Number of combinations",
                                "count": "Peaks"})
                    fig_cm.update_layout(height=350)
                    st.plotly_chart(fig_cm, use_container_width=True)

                    dcols = (['chr', 'start', 'end', 'n_tools']
                             + [lb for lb in cross_labels
                                if lb in cons_c.columns])
                    st.dataframe(cons_c[dcols].head(200),
                                 use_container_width=True)

                    bed_c = cons_c[
                        ['chr', 'start', 'end', 'n_tools']]\
                        .to_csv(sep='\t', header=False, index=False)
                    st.download_button(
                        "Download consensus peaks (BED)",
                        data=bed_c,
                        file_name=f"consensus_cross_min{min_nc}.bed",
                        mime="text/tab-separated-values",
                        key="ps_cmp_dl_cons_cross")
