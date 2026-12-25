"""
ChromHMM Chromatin State Annotation
"""

import streamlit as st
import os
import re
import json
import time
import shutil
import subprocess
from metis_detach import detached_prefix
import pandas as pd
from pathlib import Path
from datetime import datetime
from helper_func import server_file_tree_browser

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "chromhmm_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "chromhmm_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin",
                           "python3")
CHROMHMM_JAR_DEFAULT = os.path.join(_HOME, "Programs", "ChromHMM",
                                    "ChromHMM.jar")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {
    "queued": "gray",
    "processing": "orange",
    "done": "green",
    "error": "red",
}

COMMON_MARKS = [
    "H3K4me1", "H3K4me3", "H3K27ac", "H3K27me3",
    "H3K36me3", "H3K9me3", "H3K9ac", "H3K4me2",
    "H3K79me2", "H2A.Z", "H3K9me1", "H4K20me1",
]

# Control BAM identifiers (case-insensitive)
_CONTROL_KEYWORDS = ["igg", "input", "control", "wce"]

# Pre-build lookup: lowercase mark -> canonical mark
_MARK_LOWER = {m.lower(): m for m in COMMON_MARKS}
# Short-form lookup: e.g. "k4me1" -> "H3K4me1", "k27ac" -> "H3K27ac"
_MARK_SHORT = {}
for m in COMMON_MARKS:
    # H3K4me1 -> k4me1, H2A.Z -> 2a.z (skip prefix)
    for prefix in ("H3", "H4", "H2"):
        if m.startswith(prefix):
            _MARK_SHORT[m[len(prefix):].lower()] = m
            break


def _detect_mark(filename: str):
    """Detect histone mark name from filename.

    Returns:
        (mark, is_control): mark is the detected COMMON_MARKS name (str or None),
                            is_control indicates whether it is an IgG/Input control.
    """
    base = os.path.splitext(os.path.basename(filename))[0]  # remove .bam
    base_lower = base.lower()

    # Check control keywords first
    for kw in _CONTROL_KEYWORDS:
        if kw in base_lower:
            return None, True

    # Try exact mark match (case-insensitive substring)
    for mark in COMMON_MARKS:
        if mark.lower() in base_lower:
            return mark, False

    # Try short-form: K4me1, K27ac, etc.
    for short, mark in _MARK_SHORT.items():
        if short in base_lower:
            return mark, False

    return None, False


def _detect_cell(filename: str, mark: str | None, is_control: bool) -> str:
    """Infer Cell/Condition name from filename.

    Removes mark name, control keywords, extensions, and sorted tags, returns the remainder.
    """
    base = os.path.basename(filename)
    # Remove extensions: .sorted.bam, .bam, .dedup.bam, etc.
    name = re.sub(r'(?:\.sorted|\.dedup|\.filtered|\.rmdup|\.markdup)*'
                  r'\.bam$', '', base, flags=re.IGNORECASE)

    # Remove detected mark (case-insensitive)
    if mark:
        name = re.sub(re.escape(mark), '', name, flags=re.IGNORECASE)
        # Also try short form
        for prefix in ("H3", "H4", "H2"):
            if mark.startswith(prefix):
                short = mark[len(prefix):]
                name = re.sub(re.escape(short), '', name, flags=re.IGNORECASE)
                break

    # Remove control keywords
    if is_control:
        for kw in _CONTROL_KEYWORDS:
            name = re.sub(kw, '', name, flags=re.IGNORECASE)

    # Remove common suffixes/tags
    for tag in ["_CR", "_trimmed", "_dedup", "_filtered"]:
        name = re.sub(re.escape(tag), '', name, flags=re.IGNORECASE)

    # Clean up: strip leading/trailing underscores, hyphens, dots
    name = re.sub(r'[_.\-]+$', '', name)
    name = re.sub(r'^[_.\-]+', '', name)
    # Collapse multiple separators
    name = re.sub(r'[_]{2,}', '_', name)
    name = re.sub(r'[-]{2,}', '-', name)

    return name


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
    env["PATH"] = (os.pathsep.join(extra_paths)
                   + os.pathsep + env.get("PATH", ""))
    subprocess.Popen(
        detached_prefix("chromhmm") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    return job_id


# =============================================================================
#  Main
# =============================================================================

st.title("ChromHMM Chromatin State Annotation")
st.caption(
    "Infer chromatin states from histone modification ChIP-seq data."
    " (Ernst & Kellis, Nature Methods 2012)")

tab_run, tab_monitor = st.tabs(["Run", "Job Monitor"])

# =====================================================================
#  Tab 1: Run
# =====================================================================
with tab_run:

    # --- ChromHMM JAR path ---
    chromhmm_jar = st.text_input(
        "ChromHMM.jar path",
        value=CHROMHMM_JAR_DEFAULT,
        key="chromhmm_jar_path",
    )
    if not os.path.isfile(chromhmm_jar):
        st.error(f"ChromHMM.jar not found: {chromhmm_jar}")
        st.info(
            "Install: `cd ~/Programs && "
            "wget https://github.com/jernst98/ChromHMM/raw/master/"
            "ChromHMM.zip && unzip ChromHMM.zip`")
        st.stop()

    # --- Genome ---
    st.markdown("---")
    genome = st.selectbox(
        "Genome assembly",
        ["mm10", "mm39", "hg38"],
        key="chromhmm_genome",
    )
    chromhmm_dir = os.path.dirname(chromhmm_jar)
    chromsizes_file = os.path.join(chromhmm_dir, "CHROMSIZES",
                                   f"{genome}.txt")
    if not os.path.isfile(chromsizes_file):
        chromsizes_file = os.path.join(_STREAMLIT_DIR, "db", "genome_size",
                                       f"{genome}.chrom.sizes")
    if not os.path.isfile(chromsizes_file):
        st.error(f"Chromosome sizes file not found for {genome}")
        st.stop()

    # --- Cell-Mark File Table ---
    st.markdown("---")
    st.markdown("#### Cell-Mark File Table")
    st.caption(
        "Specify the cell type / condition, histone mark, ChIP BAM, and "
        "Control BAM for each row. Control BAM is optional (can be left empty).")

    if "chromhmm_table" not in st.session_state:
        st.session_state.chromhmm_table = pd.DataFrame({
            "Cell/Condition": [""],
            "Mark": ["H3K4me3"],
            "ChIP BAM": [""],
            "Control BAM": [""],
        })

    col_add1, col_add2 = st.columns([1, 3])
    with col_add1:
        n_add = st.number_input("Rows to add", min_value=1, max_value=20,
                                value=1, key="chromhmm_nrows")
    with col_add2:
        if st.button("Add rows", key="chromhmm_add"):
            new_rows = pd.DataFrame({
                "Cell/Condition": [""] * n_add,
                "Mark": ["H3K4me3"] * n_add,
                "ChIP BAM": [""] * n_add,
                "Control BAM": [""] * n_add,
            })
            st.session_state.chromhmm_table = pd.concat(
                [st.session_state.chromhmm_table, new_rows],
                ignore_index=True)
            st.rerun()

    edited_table = st.data_editor(
        st.session_state.chromhmm_table,
        column_config={
            "Cell/Condition": st.column_config.TextColumn(
                "Cell/Condition",
                help="Cell type or condition name (e.g., Macrophage_WT)",
                width="medium",
            ),
            "Mark": st.column_config.SelectboxColumn(
                "Histone Mark",
                options=COMMON_MARKS,
                help="Histone modification",
                width="small",
            ),
            "ChIP BAM": st.column_config.TextColumn(
                "ChIP BAM path",
                help="Absolute path to ChIP BAM file",
                width="large",
            ),
            "Control BAM": st.column_config.TextColumn(
                "Control BAM (optional)",
                help="Absolute path to Input/IgG control BAM",
                width="large",
            ),
        },
        use_container_width=True,
        num_rows="dynamic",
        key="chromhmm_table_editor",
    )

    # --- BAM auto-generate table ---
    st.markdown("##### Auto-generate table from BAM files")
    st.caption(
        "Select ChIP BAM and Control BAM files, then click 'Generate table' "
        "to auto-detect Mark and Cell names from filenames.")

    chip_bams = server_file_tree_browser(
        label="ChIP BAM files",
        file_extensions=('.bam',),
        key_prefix="chromhmm_chip",
    )
    ctrl_bams = server_file_tree_browser(
        label="Control BAM files (IgG / Input)",
        file_extensions=('.bam',),
        key_prefix="chromhmm_ctrl",
    )

    merge_replicates = st.checkbox(
        "Merge replicates",
        value=False,
        key="chromhmm_merge_rep",
        help="Merge multiple samples from the same condition into one Cell/Condition. "
             "Removes leading sample numbers (e.g. 1_, 2-1_) from filenames.",
    )
    with st.expander("About Cell/Condition naming"):
        st.markdown("""
In ChromHMM, rows with the **same Cell/Condition name + same Mark** are
**merged as replicates** (combined during BinarizeBam).

| Mode | Example: `1_BMDM_H3K4me3`, `2_BMDM_H3K4me3` | Result |
|--------|------|------|
| **No merge** (default) | `1_BMDM`, `2_BMDM` | Separate segmentation per sample |
| **Merge** | Both become `BMDM` | Replicates combined into one segmentation |

When merging, leading sample numbers (`1_`, `2-1_`, etc.) are automatically removed.
You can also manually edit Cell/Condition names after table generation.
""".strip())

    if st.button("Generate table", key="chromhmm_auto_gen"):
        if not chip_bams:
            st.warning("Please select ChIP BAM files.")
        else:
            rows = []
            # Parse control BAMs
            ctrl_info = []
            if ctrl_bams:
                for cb in ctrl_bams:
                    _, _ = _detect_mark(cb)
                    cell = _detect_cell(cb, None, True)
                    if merge_replicates:
                        cell = re.sub(r'^[\d]+[-_]', '', cell)
                    ctrl_info.append({"path": cb, "cell": cell})

            for chip_path in chip_bams:
                mark, is_ctrl = _detect_mark(chip_path)
                if is_ctrl:
                    st.info(f"Detected as control: {os.path.basename(chip_path)}"
                            " -- skipped")
                    continue
                cell = _detect_cell(chip_path, mark, False)
                if merge_replicates:
                    cell = re.sub(r'^[\d]+[-_]', '', cell)

                # Match control BAM by cell name (prefix match)
                matched_ctrl = ""
                if ctrl_info:
                    # Try exact match first
                    for ci in ctrl_info:
                        if ci["cell"].lower() == cell.lower():
                            matched_ctrl = ci["path"]
                            break
                    # Try prefix match
                    if not matched_ctrl:
                        for ci in ctrl_info:
                            if (cell.lower().startswith(ci["cell"].lower())
                                    or ci["cell"].lower().startswith(
                                        cell.lower())):
                                matched_ctrl = ci["path"]
                                break
                    # Fall back to first control
                    if not matched_ctrl:
                        matched_ctrl = ctrl_info[0]["path"]

                rows.append({
                    "Cell/Condition": cell,
                    "Mark": mark if mark else "",
                    "ChIP BAM": chip_path,
                    "Control BAM": matched_ctrl,
                })

            if rows:
                st.session_state.chromhmm_table = pd.DataFrame(rows)
                # Auto-set output directory from first ChIP BAM
                st.session_state.chromhmm_savedir = os.path.join(
                    os.path.dirname(rows[0]["ChIP BAM"]),
                    "chromhmm_output")
                st.rerun()
            else:
                st.warning("No valid ChIP BAM files found.")

    # --- Model Parameters ---
    st.markdown("---")
    st.markdown("#### Model Parameters")

    # Calculate max/recommended states from unique marks in table
    _unique_marks = edited_table["Mark"].dropna().astype(str).str.strip()
    _unique_marks = _unique_marks[_unique_marks != ""]
    _n_marks = _unique_marks.nunique()
    _max_states = 2 ** _n_marks if _n_marks > 0 else 25
    # Recommended: ENCODE uses ~2.5x marks -> states (5 marks -> 15)
    if _n_marks >= 5:
        _rec_states = min(_max_states, _n_marks * 3)
    elif _n_marks >= 3:
        _rec_states = min(_max_states, _n_marks * 2 + 2)
    elif _n_marks >= 1:
        _rec_states = min(_max_states, _n_marks + 2)
    else:
        _rec_states = 15

    # Clamp existing session state value to new max
    if "chromhmm_nstates" in st.session_state:
        if st.session_state.chromhmm_nstates > _max_states:
            st.session_state.chromhmm_nstates = _rec_states

    col1, col2 = st.columns(2)
    with col1:
        num_states = st.number_input(
            "Number of chromatin states",
            min_value=2, max_value=_max_states, value=_rec_states, step=1,
            key="chromhmm_nstates",
            help=f"Number of marks in table: {_n_marks} -> upper limit 2^{_n_marks}="
                 f"{_max_states}, recommended {_rec_states}",
        )
        bin_size = st.number_input(
            "Bin size (bp)",
            value=200, min_value=50, max_value=1000, step=50,
            key="chromhmm_binsize",
        )
    with col2:
        max_processors = st.number_input(
            "Max processors",
            value=4, min_value=1, max_value=32,
            key="chromhmm_nproc",
        )
        java_memory = st.selectbox(
            "Java memory",
            ["4000M", "8000M", "12000M", "16000M"],
            index=1,
            key="chromhmm_mem",
            help="Large datasets (many marks/cells) may need 12-16GB",
        )

    # --- Advanced BinarizeBam options ---
    with st.expander("BinarizeBam Advanced Options"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            poisson_thresh = st.number_input(
                "Poisson threshold (-p)",
                value=0.0001, min_value=0.0, max_value=1.0,
                step=0.0001, format="%.4f",
                key="chromhmm_poissonthresh",
                help="P-value threshold for Poisson model. Default 0.0001.",
            )
            fold_thresh = st.number_input(
                "Fold enrichment threshold (-f)",
                value=0.0, min_value=0.0, step=0.5, format="%.1f",
                key="chromhmm_foldthresh",
                help="0 = use Poisson threshold (default). "
                     "Positive value: fold over expected to call present.",
            )
        with adv_col2:
            center_reads = st.checkbox(
                "Center reads (-center)",
                key="chromhmm_center",
                help="Center single-end reads to estimated fragment midpoint",
            )
            paired_end = st.checkbox(
                "Paired-end mode (-paired)",
                value=True,
                key="chromhmm_paired",
                help="Use paired-end information for read extension",
            )
        init_method = st.selectbox(
            "Model initialization",
            ["information", "random"],
            key="chromhmm_init",
            help="information: data-informed (recommended). "
                 "random: random initialization.",
        )

    # --- Output directory ---
    st.markdown("---")
    # Auto-detect default from first ChIP BAM path in table
    _first_chip = edited_table["ChIP BAM"].astype(str).str.strip()
    _first_chip = _first_chip[_first_chip != ""].head(1)
    _default_savedir = ""
    if len(_first_chip) > 0:
        _default_savedir = os.path.join(
            os.path.dirname(_first_chip.iloc[0]), "chromhmm_output")

    save_dir = st.text_input(
        "Output directory",
        value=_default_savedir,
        key="chromhmm_savedir",
    )
    with st.expander("Files created in the output directory"):
        st.markdown("""
```
output_dir/
├── work/                          # Intermediate files (BinarizeBam output)
│   ├── cellmarkfiletable.txt      #   ChromHMM input table
│   └── *_binary.txt               #   Binarized data
├── model_output/                  # LearnModel output
│   ├── emissions_N.png/txt        #   Emission probabilities (mark x state)
│   ├── transitions_N.png/txt      #   Transition probabilities (state x state)
│   ├── overlap_N.png/txt          #   Genome annotation overlap
│   ├── *_N_segments.bed           #   State segmentation per sample
│   ├── *_N_dense.bed              #   UCSC dense BED
│   ├── *_N_expanded.bed           #   UCSC expanded BED
│   └── model_N.txt               #   Trained model
└── ChromHMM_Nstate.zip            # ZIP archive of model_output
```
""".strip())

    # Auto-update output name prefix when num_states changes
    _prev_key = "_chromhmm_prev_nstates"
    if _prev_key in st.session_state:
        prev_n = st.session_state[_prev_key]
        if prev_n != num_states and "chromhmm_outname" in st.session_state:
            old_suffix = f"{prev_n}state"
            new_suffix = f"{num_states}state"
            cur = st.session_state["chromhmm_outname"]
            if cur.endswith(old_suffix):
                st.session_state["chromhmm_outname"] = (
                    cur[:-len(old_suffix)] + new_suffix)
    st.session_state[_prev_key] = num_states

    output_name = st.text_input(
        "Output name prefix",
        value=f"ChromHMM_{num_states}state",
        key="chromhmm_outname",
    )

    # --- Submit ---
    if st.button("Run ChromHMM", type="primary", key="chromhmm_run"):
        # Validate table
        valid_rows = edited_table[
            (edited_table["Cell/Condition"].astype(str).str.strip() != "") &
            (edited_table["ChIP BAM"].astype(str).str.strip() != "")
        ]

        if len(valid_rows) == 0:
            st.error("No valid rows in the Cell-Mark table. "
                     "Cell/Condition and ChIP BAM are required.")
        else:
            n_marks = len(valid_rows["Mark"].unique())
            if n_marks < 2:
                st.warning("ChromHMM recommends multiple histone marks "
                           "(at least 2). Proceeding with only 1.")

            # Verify BAM files
            missing = []
            for _, row in valid_rows.iterrows():
                chip = str(row["ChIP BAM"]).strip()
                if not os.path.isfile(chip):
                    missing.append(chip)
                ctrl = str(row["Control BAM"]).strip()
                if ctrl and ctrl != "nan" and not os.path.isfile(ctrl):
                    missing.append(ctrl)

            if missing:
                st.error("BAM files not found:\n" +
                         "\n".join(missing[:5]))
            else:
                # Build cell_mark_table
                cell_mark_table = []
                for _, row in valid_rows.iterrows():
                    ctrl = str(row["Control BAM"]).strip()
                    if ctrl == "nan":
                        ctrl = ""
                    cell_mark_table.append({
                        "cell": str(row["Cell/Condition"]).strip(),
                        "mark": str(row["Mark"]).strip(),
                        "chip_bam": str(row["ChIP BAM"]).strip(),
                        "control_bam": ctrl,
                    })

                # Determine save_dir
                _save = save_dir.strip()
                if not _save:
                    _save = os.path.join(
                        os.path.dirname(cell_mark_table[0]["chip_bam"]),
                        "chromhmm_output")

                config = {
                    "genome": genome,
                    "chromhmm_jar": chromhmm_jar,
                    "chromsizes_file": chromsizes_file,
                    "cell_mark_table": cell_mark_table,
                    "num_states": num_states,
                    "bin_size": bin_size,
                    "binarize_opts": {
                        "fold_thresh": (fold_thresh
                                        if fold_thresh > 0 else None),
                        "poisson_thresh": poisson_thresh,
                        "center": center_reads,
                        "paired": paired_end,
                    },
                    "learn_opts": {
                        "max_processors": max_processors,
                        "init_method": init_method,
                        "java_memory": java_memory,
                    },
                    "save_dir": _save,
                    "output_name": output_name,
                }

                job_id = submit_job(config)
                st.success(f"Job submitted (ID: {job_id}). "
                           "Check progress in the Job Monitor tab.")
                st.info("Processing continues even if you close the browser.")


# =====================================================================
#  Tab 2: Job Monitor
# =====================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Clean up old jobs (7 days)
    _now = time.time()
    _old_dt = _now - 7 * 86400
    if os.path.isdir(JOBS_DIR):
        for _jn in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _jn)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old_dt:
                shutil.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="chromhmm_auto_refresh")
    if st.button("Refresh", key="chromhmm_refresh"):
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
                n_marks = len(c.get("cell_mark_table", []))
                n_st = c.get("num_states", "?")
                st.markdown(
                    f"{c.get('genome', '?')} / {n_st} states / "
                    f"{n_marks} marks")

            progress = s.get("progress_pct", 0) / 100
            st.progress(progress, text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(
                    f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(
                    f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(
                    f"**Save dir:** `{c.get('save_dir', '?')}`")

                cmt = c.get("cell_mark_table", [])
                if cmt:
                    cells = sorted(set(e["cell"] for e in cmt))
                    marks = sorted(set(e["mark"] for e in cmt))
                    st.caption(f"Cells: {', '.join(cells)}")
                    st.caption(f"Marks: {', '.join(marks)}")

                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                # Display result images when done
                if status_str == "done":
                    n_st_val = c.get("num_states", 15)
                    out_dir = s.get("output_dir", "")

                    emissions_png = os.path.join(
                        out_dir, f"emissions_{n_st_val}.png")
                    transitions_png = os.path.join(
                        out_dir, f"transitions_{n_st_val}.png")
                    overlap_png = os.path.join(
                        out_dir, f"overlap_{n_st_val}.png")

                    img_col1, img_col2 = st.columns(2)
                    with img_col1:
                        if os.path.isfile(emissions_png):
                            st.image(emissions_png,
                                     caption="Emission Parameters")
                    with img_col2:
                        if os.path.isfile(transitions_png):
                            st.image(transitions_png,
                                     caption="Transition Parameters")

                    if os.path.isfile(overlap_png):
                        st.image(overlap_png,
                                 caption="Genome Annotation Overlap")

                    # TSS/TES/CpG neighborhood
                    for label, prefix in [
                        ("RefSeq TSS", "RefSeqTSS"),
                        ("RefSeq TES", "RefSeqTES"),
                        ("CpG Island", "CpGIsland"),
                    ]:
                        png = os.path.join(
                            out_dir,
                            f"{prefix}_neighborhood_{n_st_val}.png")
                        if os.path.isfile(png):
                            st.image(png, caption=f"{label} Neighborhood")

                    # Download ZIP
                    zip_path = s.get("zip_path")
                    if zip_path and os.path.isfile(zip_path):
                        with open(zip_path, "rb") as fh:
                            st.download_button(
                                "Download results (ZIP)",
                                data=fh,
                                file_name=os.path.basename(zip_path),
                                mime="application/zip",
                                key=f"dl_chromhmm_{job['name']}",
                            )

                    st.info(
                        f"Results saved to `{c.get('save_dir', '')}`")

                # Show log
                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path):
                    if st.button("Show log",
                                 key=f"chromhmm_log_{job['name']}"):
                        with open(log_path) as f:
                            lines = f.readlines()
                            tail = (lines[-80:]
                                    if len(lines) > 80 else lines)
                            st.code("".join(tail), language="text")

            st.markdown("---")

    _monitor()
