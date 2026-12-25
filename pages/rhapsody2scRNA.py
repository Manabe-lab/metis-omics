"""
BD Rhapsody FASTQ -> scRNA-seq count matrix (rhapsody2scRNA)

Runs the official BD Rhapsody Sequence Analysis Pipeline v3.0 (CWL + docker)
in a background worker and saves the results to the SCALA personal folder.

Supports: WTA (whole transcriptome) + Sample Tags (SMK) option
"""

import glob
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
from dotenv import load_dotenv

load_dotenv()

_PAGE_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PAGE_PARENT_DIR not in sys.path:
    sys.path.insert(0, _PAGE_PARENT_DIR)
from user_prefs import save_last_dir
from helper_func import server_folder_tree_saver

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = _PAGE_PARENT_DIR
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "rhapsody2scrna_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "rhapsody2scrna_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")
CWLTOOL_PATH = os.path.join(_HOME, "venv_cwltool", "bin", "cwltool")
CWL_GLOB = os.path.join(_HOME, "Programs", "rhapsody_cwl", "CRSwDev-cwl-*", "v3.0",
                        "rhapsody_pipeline_3.0.cwl")

# Candidate directories for the reference archives. The first one that exists is used.
_REF_BASE_DIR = os.environ.get("RHAPSODY_REF_DIR", os.path.expanduser("~/rhapsody_refs"))
_REF_CANDIDATE_DIRS = [_REF_BASE_DIR]


def _find_ref(fname):
    for d in _REF_CANDIDATE_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return os.path.join(_REF_CANDIDATE_DIRS[0], fname)


REFERENCES = {
    "Mouse WTA (GRCm39, 2025-10)": _find_ref("RhapRef_Mouse_WTA_2025-10.tar.gz"),
    "Human WTA (GRCh38, 2025-10)": _find_ref("RhapRef_Human_WTA_2025-10.tar.gz"),
}
SCALA_BASE = os.environ.get(
    "SCALA_DATA_DIR",
    os.path.expanduser("~/scala_data/Personal_folders"),
)
WORK_ROOT = os.environ.get("NGS_WORK_ROOT", os.path.join(_STREAMLIT_DIR, "temp"))

STATUS_COLORS = {"queued": "gray", "running": "blue", "done": "green",
                 "error": "red", "cancelled": "orange"}

os.makedirs(JOBS_DIR, exist_ok=True)

st.title("Rhapsody2scRNA")
st.caption("BD Rhapsody FASTQ -> official Sequence Analysis Pipeline v3.0 (WTA / Sample Tags)")


# =============================================================================
#  SCALA output directory browser (same spec as fastq2scrna)
# =============================================================================

def scala_dir_browser(key_prefix):
    st.markdown("**SCALA output directory**")
    if not os.path.isdir(SCALA_BASE):
        st.warning(f"SCALA directory not accessible: `{SCALA_BASE}`")
        return st.text_input("SCALA destination path", value=SCALA_BASE + "/",
                             key=f"{key_prefix}_scala_dest_text")

    # --- Pick the destination from a folder tree (new subfolders are
    #     created when the job actually runs) ---
    dest = server_folder_tree_saver(
        label="Personal_folders",
        root_dir=SCALA_BASE,
        key_prefix=f"{key_prefix}_scala",
        last_dir_key="last_scala_personal",
    ) or ""
    if dest and os.path.isdir(dest):
        save_last_dir("last_dir", dest)  # also reflected in SCALA's "My Folder" picker
    return dest


# =============================================================================
#  Extracting SMK info from a sample sheet (LLM)
# =============================================================================

def read_uploaded_file_content(uploaded_file):
    """Read the contents of an uploaded file as text"""
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            xls = pd.ExcelFile(uploaded_file)
            parts = []
            for sheet in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet, header=None)
                parts.append(f"=== Sheet: {sheet} ===\n{df.to_string(index=False)}")
            uploaded_file.seek(0)
            return "\n\n".join(parts)
        except Exception as e:
            st.error(f"Error reading Excel file: {e}")
            return None
    try:
        content = uploaded_file.read().decode("utf-8")
        uploaded_file.seek(0)
        return content
    except UnicodeDecodeError:
        try:
            uploaded_file.seek(0)
            content = uploaded_file.read().decode("shift_jis")
            uploaded_file.seek(0)
            return content
        except Exception:
            st.error("Could not detect the file encoding.")
            return None


def extract_sample_tags_with_llm(content, file_name=""):
    """Extract BD Rhapsody SMK tag assignments from a sample sheet / experiment notes"""
    try:
        import anthropic
    except ImportError:
        st.error("The anthropic package is not installed.")
        return None
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        st.error("ANTHROPIC_API_KEY is not set.")
        return None

    prompt = f"""Extract BD Rhapsody Sample Multiplexing Kit (SMK / Sample Tag) information from the following file content.

File name: {file_name}

File content:
```
{content}
```

Information to extract:
- Kit species (human / mouse / flex). Infer from the SampleTag species, the antibody's reactive species, or the sample's organism.
- SampleTag numbers (roughly 1-12) and their corresponding sample names.

Return ONLY the following JSON format (no explanation):

```json
{{
  "sample_tags_version": "mouse",
  "tags": [
    {{"number": 5, "name": "young"}},
    {{"number": 6, "name": "old"}}
  ]
}}
```

Notes:
- Normalize sample names to alphanumeric characters and hyphens only (convert spaces or non-English text to hyphens or English equivalents).
- If you determine SMK is not being used, return {{"sample_tags_version": "none", "tags": []}}.
"""
    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-5", max_tokens=2000,
            messages=[{"role": "user", "content": prompt}])
        text = response.content[0].text
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group(0)) if m else None
    except Exception as e:
        st.error(f"LLM extraction error: {e}")
        return None


# =============================================================================
#  Job Management
# =============================================================================

def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def list_jobs():
    jobs = []
    if not os.path.isdir(JOBS_DIR):
        return jobs
    for name in sorted(os.listdir(JOBS_DIR), reverse=True):
        d = os.path.join(JOBS_DIR, name)
        if os.path.isdir(d):
            jobs.append({"name": name, "dir": d,
                         "status": load_json(os.path.join(d, "status.json"),
                                             {"status": "unknown", "step": "", "progress_pct": 0}),
                         "config": load_json(os.path.join(d, "config.json"), {})})
    return jobs


def submit_job(config):
    # Prevent duplicate concurrent jobs on the same FASTQ folder
    for j in list_jobs():
        if (j["status"].get("status") in ("queued", "running")
                and j["config"].get("fastq_dir") == config["fastq_dir"]):
            st.error(f"A job on the same FASTQ folder is already running: `{j['name']}`.")
            return None

    if "scala_dest" in config:
        _sd = (config.get("scala_dest") or "").rstrip("/")
        if (not _sd or not os.path.isabs(_sd)
                or os.path.realpath(_sd) == os.path.realpath(SCALA_BASE)):
            st.error("The SCALA destination is not set. Please select or create a personal folder.")
            return None

    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    config["job_id"] = job_id
    config["work_dir"] = os.path.join(WORK_ROOT, f"rhapsody2scrna_{job_id}")
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({"status": "queued", "step": "Waiting to start", "progress_pct": 0,
                   "started_at": None, "finished_at": None, "error": None}, f, indent=2)

    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    proc = subprocess.Popen(detached_prefix("rhapsody2scrna") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
                            stdout=log_file, stderr=subprocess.STDOUT,
                            start_new_session=True)
    config["pid"] = proc.pid
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return job_id


def abort_job(job_dir, delete_files=True):
    import shutil
    import signal
    config = load_json(os.path.join(job_dir, "config.json"), {})
    pid = config.get("pid")
    msg = ""
    if pid:
        try:
            os.killpg(int(pid), signal.SIGTERM)
            time.sleep(0.3)
            try:
                os.killpg(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            msg = f"Stopped worker (pgid {pid})."
            for _ in range(5):
                try:
                    if os.waitpid(int(pid), os.WNOHANG)[0]:
                        break
                except Exception:
                    break
                time.sleep(0.1)
        except ProcessLookupError:
            msg = "Worker had already exited."
        except Exception as e:
            msg = f"kill failed: {e}"
    else:
        msg = "No worker PID recorded."

    if delete_files:
        wd = config.get("work_dir")
        if wd and os.path.isdir(wd) and "rhapsody2scrna_" in os.path.basename(wd):
            shutil.rmtree(wd, ignore_errors=True)
        shutil.rmtree(job_dir, ignore_errors=True)
        msg += " Removed working files."
    else:
        sp = os.path.join(job_dir, "status.json")
        s = load_json(sp, {})
        s.update({"status": "cancelled",
                  "finished_at": datetime.now().isoformat(timespec="seconds")})
        with open(sp, "w") as f:
            json.dump(s, f, indent=2)
    return True, msg


# =============================================================================
#  UI
# =============================================================================

tab_run, tab_monitor = st.tabs(["Run Pipeline", "Job Monitor"])

with tab_run:
    # --- Environment check ---
    cwl_files = glob.glob(CWL_GLOB)
    env_issues = []
    if not cwl_files:
        env_issues.append(f"CWL file not found: `{CWL_GLOB}`")
    if not os.path.exists(CWLTOOL_PATH):
        env_issues.append(f"cwltool not found: `{CWLTOOL_PATH}`")
    ref_ok = {k: os.path.exists(v) for k, v in REFERENCES.items()}
    if env_issues:
        st.error("Environment is not fully set up:\n" + "\n".join(f"- {x}" for x in env_issues))

    st.subheader("1. FASTQ")
    fastq_dir = st.text_input(
        "FASTQ folder (directory containing R1/R2 .fastq.gz files)",
        key="rhap_fastq_dir",
        placeholder="e.g. /path/to/scala_data/Personal_folders/... or /mnt/...",
    )
    fastq_files = []
    if fastq_dir and os.path.isdir(fastq_dir):
        fastq_files = sorted(glob.glob(os.path.join(fastq_dir, "*.fastq.gz"))
                             + glob.glob(os.path.join(fastq_dir, "*.fq.gz")))

        # Extract sample names from bcl2fastq-style naming (Sample_S1_L001_R1_001)
        # and let the user pick which ones to include if the folder holds
        # multiple samples.
        def _sample_prefix(path):
            m = re.match(r"(.+?)_S\d+_L\d{3}_R[12]_\d{3}\.f(ast)?q\.gz$",
                         os.path.basename(path))
            return m.group(1) if m else None

        prefixes = sorted({p for p in (_sample_prefix(f) for f in fastq_files) if p})
        if len(prefixes) > 1:
            chosen = st.multiselect(
                "Samples (libraries) to include in this job", prefixes, default=[],
                key="rhap_sample_sel",
                help="Select all libraries from the same cartridge together "
                     "(WTA + SampleTag + AbSeq, etc.). Samples from a different "
                     "cartridge should be a separate job.")
            fastq_files = [f for f in fastq_files if _sample_prefix(f) in chosen]

        r1 = [f for f in fastq_files if re.search(r"_R1[_.]", os.path.basename(f))]
        r2 = [f for f in fastq_files if re.search(r"_R2[_.]", os.path.basename(f))]
        if fastq_files:
            st.success(f"{len(fastq_files)} files detected (R1: {len(r1)} / R2: {len(r2)})")
            with st.expander("Detected files"):
                st.code("\n".join(os.path.basename(f) for f in fastq_files), language="text")
            if len(r1) != len(r2) or not r1:
                st.warning("The R1/R2 pairs may be incomplete. Please check the file names.")
        else:
            st.warning("No `.fastq.gz` files found.")
    elif fastq_dir:
        st.warning("The folder does not exist.")

    st.subheader("2. Settings")

    # --- Auto-fill SMK settings from a sample sheet ---
    with st.expander("📋 Auto-fill from a sample sheet (SMK multiplexing)"):
        st.caption("Extract SampleTag numbers and sample names from an experiment "
                   "notes file / sample sheet (Excel/CSV/TXT) using an LLM, and "
                   "populate the Sample Tags settings below.")
        sheet_file = st.file_uploader("Sample sheet / experiment notes",
                                      type=["xlsx", "xls", "csv", "tsv", "txt"],
                                      key="rhap_sheet_file")
        if sheet_file is not None and st.button("Extract with LLM", type="primary",
                                                key="rhap_extract_llm"):
            content = read_uploaded_file_content(sheet_file)
            if content:
                with st.spinner("Extracting SampleTag information with the LLM..."):
                    result = extract_sample_tags_with_llm(content, sheet_file.name)
                if result and result.get("sample_tags_version") in ("human", "mouse", "flex"):
                    tags = result.get("tags") or []
                    st.session_state["rhap_tags"] = result["sample_tags_version"]
                    st.session_state["rhap_tagnames"] = "\n".join(
                        f"{t['number']}-{t['name']}" for t in tags
                        if t.get("number") and t.get("name"))
                    st.success(f"Extraction complete: {result['sample_tags_version']} / "
                               f"{len(tags)} tags -> applied to the Sample Tags fields")
                    st.rerun()
                elif result:
                    st.warning("Could not confirm SMK usage. Please set it up manually.")

    col1, col2 = st.columns(2)
    with col1:
        ref_label = st.selectbox(
            "Reference (WTA)",
            [k + ("" if ref_ok[k] else " ⚠ not downloaded") for k in REFERENCES],
            key="rhap_ref")
        ref_key = ref_label.replace(" ⚠ not downloaded", "")
        run_name = st.text_input("Run name (letters, digits, hyphens)", key="rhap_runname",
                                 placeholder="e.g. my-rhapsody-experiment")
        threads = st.number_input("Maximum threads", 4, 32, 16, key="rhap_threads")
    with col2:
        tags_ver = st.selectbox("Sample Tags (SMK)", ["none", "human", "mouse", "flex"],
                                key="rhap_tags",
                                help="Select only if a sample tag multiplexing kit was used")
        tag_names_txt = ""
        if tags_ver != "none":
            tag_names_txt = st.text_area(
                "Tag names (optional, one per line: e.g. 4-mySample)", key="rhap_tagnames", height=90)
        exact_cells = st.number_input("Exact cell count (0 = automatic)", 0, 500000, 0,
                                      key="rhap_exact",
                                      help="Only set this if you want to fix the cell count. 0 = automatic calling")
        expected_cells = st.number_input("Expected cell count (0 = unspecified)", 0, 500000, 0,
                                         key="rhap_expected")
    col3, col4, col5 = st.columns(3)
    with col3:
        exclude_intronic = st.checkbox("Exclude intronic reads", value=False, key="rhap_intronic")
    with col4:
        generate_bam = st.checkbox("Generate BAM", value=False, key="rhap_bam",
                                   help="BAM output (results in a large file)")
    with col5:
        cleanup = st.checkbox("Cleanup work dir", value=True, key="rhap_cleanup",
                              help="Delete the working area after results are copied out")

    st.subheader("3. Output")
    scala_dest = scala_dir_browser("rhap")

    st.subheader("4. Submit")
    ready = (not env_issues and fastq_files and ref_ok.get(ref_key, False)
             and scala_dest)
    if not ref_ok.get(ref_key, False):
        st.warning("The selected reference has not been downloaded yet.")
    if st.button("Submit Job", type="primary", key="rhap_submit", disabled=not ready):
        config = {
            "fastq_dir": fastq_dir,
            "fastq_files": fastq_files,
            "reference": REFERENCES[ref_key],
            "reference_name": ref_key,
            "sample_tags_version": None if tags_ver == "none" else tags_ver,
            "tag_names": [t.strip() for t in tag_names_txt.splitlines() if t.strip()],
            "exact_cell_count": exact_cells or None,
            "expected_cell_count": expected_cells or None,
            "exclude_intronic_reads": exclude_intronic,
            "generate_bam": generate_bam,
            "run_name": run_name or None,
            "threads": int(threads),
            "cleanup": cleanup,
            "scala_dest": scala_dest,
        }
        job_id = submit_job(config)
        if job_id:
            st.success(f"Job submitted! ID: {job_id}")
            st.info("Processing continues even if you close the browser. Check progress in the Job Monitor tab.")

with tab_monitor:
    auto_refresh = st.checkbox("Auto refresh (10s)", value=True, key="rhap_auto")

    @st.fragment(run_every=10 if auto_refresh else None)
    def _rhap_monitor_fragment():
        jobs = list_jobs()
        if not jobs:
            st.info("No jobs found.")
            return
        for job in jobs:
            s, c = job["status"], job["config"]
            status_str = s.get("status", "unknown")
            color = STATUS_COLORS.get(status_str, "gray")
            col_id, col_st, col_info = st.columns([2, 2, 4])
            with col_id:
                st.markdown(f"**Job {job['name']}**")
            with col_st:
                st.markdown(f":{color}[{status_str.upper()}]")
            with col_info:
                st.markdown(f"{c.get('reference_name', '?')} / "
                            f"{len(c.get('fastq_files', []))} fastq")
            st.progress(min(1.0, s.get("progress_pct", 0) / 100), text=s.get("step", ""))

            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}")
                st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                st.markdown(f"**FASTQ dir:** `{c.get('fastq_dir', '?')}`")
                st.markdown(f"**Work dir:** `{c.get('work_dir', '?')}`")
                if c.get("scala_dest"):
                    st.markdown(f"**SCALA dest:** `{c.get('scala_dest')}`")
                if s.get("error"):
                    st.error(f"Error: {s['error']}")

                if status_str == "done":
                    for rp in s.get("reports", []):
                        if os.path.isfile(rp):
                            with open(rp, "rb") as fh:
                                fname = os.path.basename(rp)
                                st.download_button(
                                    f"Download {fname}", data=fh.read(), file_name=fname,
                                    key=f"rhap_dl_{job['name']}_{fname}")
                    if s.get("results_dir"):
                        st.success(f"Results: `{s['results_dir']}`")

                for logname in ("pipeline.log", "cwltool.log"):
                    lp = os.path.join(job["dir"], logname)
                    if os.path.exists(lp):
                        if st.button(f"Show {logname}", key=f"rhap_log_{job['name']}_{logname}"):
                            with open(lp) as f:
                                lines = f.readlines()
                            st.code("".join(lines[-80:]), language="text")

                if status_str not in ("done", "error", "cancelled"):
                    confirm_key = f"rhap_confirm_stop_{job['name']}"
                    if st.session_state.get(confirm_key):
                        st.warning("Are you sure you want to stop this job and delete its "
                                   "generated files? This cannot be undone.")
                        cy, cn = st.columns(2)
                        with cy:
                            if st.button("Yes, stop and delete",
                                         key=f"rhap_stop_yes_{job['name']}", type="primary"):
                                st.session_state.pop(confirm_key, None)
                                ok, m = abort_job(job["dir"], delete_files=True)
                                st.warning(f"Job {job['name']}: {m}")
                                st.rerun()
                        with cn:
                            if st.button("Cancel", key=f"rhap_stop_no_{job['name']}"):
                                st.session_state.pop(confirm_key, None)
                                st.rerun()
                    else:
                        if st.button("⛔ Stop & delete files",
                                     key=f"rhap_stop_{job['name']}",
                                     help="Stop the worker and delete this job's working files and management data."):
                            st.session_state[confirm_key] = True
                            st.rerun()
            st.markdown("---")

    _rhap_monitor_fragment()
