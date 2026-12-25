"""
Download public data for SCALA and cellxgene
Downloads from GEO (GSE/GSM) / E-MTAB / URL into a server folder.
- The destination is picked from a folder tree (new subfolders are created when the job runs)
- For a GSE, metadata is fetched from family.soft and an LLM download plan can be generated
- Download, expansion and 10x organization run as a background job (download_worker.py)
"""

import streamlit as st
import os
import re
import json
import time
import subprocess
from metis_detach import detached_prefix
from pathlib import Path
from ftplib import FTP

import requests
from dotenv import load_dotenv

from helper_func import server_folder_tree_saver
from geo_sra_utils import fetch_geo_family_soft

load_dotenv()

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOME = str(Path.home())
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "download_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "download_worker.py")
PYTHON_PATH = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "python3")

os.makedirs(JOBS_DIR, exist_ok=True)

STATUS_COLORS = {"queued": "gray", "processing": "orange",
                 "done": "green", "error": "red"}

# Destination roots. Override via environment variables for your deployment.
_DATA_BASE = os.environ.get("METIS_DATA_DIR", os.path.expanduser("~/metis_data"))
ROOTS = {
    "SCALA": os.environ.get(
        "METIS_SCALA_PF_DIR", os.path.join(_DATA_BASE, "SCALA_personal_folders")),
    "cellxgene": os.environ.get(
        "METIS_CELLXGENE_UPLOAD_DIR", os.path.join(_DATA_BASE, "cellxgene_upload")),
}

_PROCESSED_EXT = (".h5ad", ".h5", ".rds", ".loom", ".qs",
                  ".h5ad.gz", ".rds.gz", ".mtx.gz")


# =============================================================================
#  Metadata / file list retrieval
# =============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_gse_meta(accession, schema_version=2):
    """Fetch series info from family.soft (acc.cgi is CAPTCHA-protected, so avoid it)"""
    return fetch_geo_family_soft(accession)


def _gse_file_items(meta):
    """Build a {name, url, gsm} file list from the metadata"""
    items, seen = [], set()
    for s in meta["series"]["supplementary"]:
        if s["url"] not in seen:
            seen.add(s["url"])
            items.append({"name": s["name"], "url": s["url"], "gsm": ""})
    for gsm, info in meta["samples"].items():
        for name, url in zip(info["supplementary"], info["supplementary_urls"]):
            if url not in seen:
                seen.add(url)
                items.append({"name": name, "url": url, "gsm": gsm})
    return items


@st.cache_data(ttl=3600, show_spinner=False)
def _list_gsm_suppl(gsm):
    """Single GSM: list the suppl directory over FTP"""
    num = re.sub(r"\D", "", gsm)
    stub = f"GSM{num[:-3]}nnn" if len(num) > 3 else "GSMnnn"
    path = f"/geo/samples/{stub}/GSM{num}/suppl/"
    with FTP("ftp.ncbi.nlm.nih.gov") as ftp:
        ftp.login(user="anonymous", passwd="")
        files = ftp.nlst(path)
    items = []
    for f in files:
        name = f.rsplit("/", 1)[-1]
        if name.lower() in ("filelist.txt",):
            continue
        items.append({"name": name,
                      "url": "https://ftp.ncbi.nlm.nih.gov" + f, "gsm": gsm})
    return items


@st.cache_data(ttl=600, show_spinner=False)
def get_emtab_files(accession):
    """Fetch the file list from the BioStudies API"""
    study_url = f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{accession}"
    info_url = f"{study_url}/info"
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
    study = session.get(study_url, timeout=30)
    study.raise_for_status()
    study = study.json()
    info = session.get(info_url, timeout=30)
    info.raise_for_status()
    http_base = info.json().get("httpLink", "")

    files = []

    def _collect(section):
        for group in section.get("files", []):
            entries = group if isinstance(group, list) else [group]
            for f in entries:
                if isinstance(f, dict) and f.get("type") == "file":
                    files.append({"name": f["path"], "gsm": "",
                                  "url": f"{http_base}/Files/{f['path']}"})
        for sub in section.get("subsections", []):
            subs = sub if isinstance(sub, list) else [sub]
            for item in subs:
                if isinstance(item, dict):
                    _collect(item)

    _collect(study.get("section", {}))
    return files


# =============================================================================
#  LLM download plan
# =============================================================================

def generate_llm_plan(accession, meta, file_items, purpose):
    """Generate a download plan with an LLM from metadata + file list"""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        st.error("ANTHROPIC_API_KEY is not set (check your .env).")
        return None
    try:
        import anthropic
    except ImportError:
        st.error("The anthropic package is not installed.")
        return None

    lines = [f"Accession: {accession}"]
    if meta:
        s = meta["series"]
        if s.get("summary"):
            lines.append("Summary: " + s["summary"][:1500])
        if s.get("overall_design"):
            lines.append("Overall design: " + s["overall_design"][:800])
        lines.append("\nGSM\ttitle\tsource\tcharacteristics\tsupplementary")
        for gsm, info in list(meta["samples"].items())[:150]:
            ch = "; ".join(f"{k}: {v}" for k, v in
                           list(info["characteristics"].items())[:6])
            lines.append(f"{gsm}\t{info.get('title', '')}\t"
                         f"{info.get('source_name', '')}\t{ch}\t"
                         f"{', '.join(info['supplementary'])}")
    lines.append("\nCandidate files for download:")
    for it in file_items[:300]:
        lines.append(f"- {it['name']}" + (f" ({it['gsm']})" if it["gsm"] else ""))

    prompt = f"""We are downloading files from a public dataset to a server for use with {purpose}.
Read the metadata and file list below and output, as JSON, a plan of which files should be downloaded.

{chr(10).join(lines)}

Criteria:
- Directly usable by SCALA / cellxgene (Seurat / Scanpy loading): 10x triplets (barcodes/features|genes/matrix),
  .h5 (filtered_feature_bc_matrix), .h5ad, .rds, .loom and similar processed data
- RAW.tar is a bundle of all GSM supplementary files. Skip it if individual files suffice
- When both filtered and raw exist, prefer filtered and mention raw in a note
- bulk RNA-seq count matrices (.txt/.csv/.tsv) can also be analysis targets
- Metadata-like files (series matrix etc.) are usually unnecessary

Return ONLY the following JSON:
{{
  "plan": "a 3-6 sentence plan (what to download and how it will be used)",
  "warnings": ["any caveats"],
  "species": "mouse | human | other | null",
  "files": [
    {{"name": "file name (must exactly match the list above)", "download": true/false,
      "category": "10x_matrix|h5|h5ad|rds|loom|counts|raw_tar|metadata|other",
      "sample": "corresponding sample name (concise)", "note": "remarks"}}
  ]
}}"""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        # claude-sonnet-5 uses adaptive thinking by default when thinking is omitted
        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        if not text:
            st.error(f"The LLM returned no text "
                     f"(stop_reason: {response.stop_reason})")
            return None
        m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        raw = m.group(1) if m else None
        if raw is None:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            raw = m.group(0) if m else None
        if raw is None:
            st.error("Could not extract JSON from the LLM response.")
            return None
        plan = json.loads(raw)
    except Exception as e:
        st.error(f"LLM API error: {e}")
        return None

    # Defensive type fixes
    if not isinstance(plan.get("warnings"), list):
        plan["warnings"] = [str(plan["warnings"])] if plan.get("warnings") else []
    if not isinstance(plan.get("files"), list):
        plan["files"] = []
    plan["files"] = [f for f in plan["files"]
                     if isinstance(f, dict) and f.get("name")]
    return plan


# =============================================================================
#  Job management
# =============================================================================

def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def get_all_jobs():
    jobs = []
    if os.path.isdir(JOBS_DIR):
        for name in sorted(os.listdir(JOBS_DIR), reverse=True):
            jd = os.path.join(JOBS_DIR, name)
            if os.path.isdir(jd):
                jobs.append({
                    "name": name, "dir": jd,
                    "status": load_json(os.path.join(jd, "status.json"),
                                        {"status": "unknown", "step": "",
                                         "progress_pct": 0}),
                    "config": load_json(os.path.join(jd, "config.json"), {}),
                })
    return jobs


def submit_job(config):
    from datetime import datetime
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
    proc = subprocess.Popen(
        detached_prefix("download") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
    )
    config["pid"] = proc.pid
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return job_id


# =============================================================================
#  UI
# =============================================================================

st.markdown("### Download public data for SCALA and cellxgene")

tab_dl, tab_monitor = st.tabs(["Download", "Job Monitor"])

# =============================================================================
#  Tab 1: Download
# =============================================================================
with tab_dl:
    purpose = st.radio("Download for", list(ROOTS.keys()), horizontal=True,
                       key="dl_purpose")
    root_dir = ROOTS[purpose]

    if not os.path.isdir(root_dir):
        st.error(f"Cannot access the destination root: {root_dir}")
        st.stop()

    save_dir = server_folder_tree_saver(
        label=f"Destination folder ({purpose})",
        root_dir=root_dir,
        key_prefix=f"dl_{purpose.lower()}",
        last_dir_key=f"last_dl_{purpose.lower()}",
    )

    st.divider()
    source = st.radio("Download source", ["GSE/GSM", "E-MTAB", "URL"],
                      horizontal=True, key="dl_source")

    file_items = []      # [{"name","url","gsm"}]
    selected_names = []
    rawtar_name = None
    accession = ""
    meta = None
    plan = None

    # ------------------------------------------------------------------
    #  GSE / GSM
    # ------------------------------------------------------------------
    if source == "GSE/GSM":
        accession = st.text_input("GSE/GSM accession (e.g. GSE123456)",
                                  key="dl_acc").strip()
        if accession and re.fullmatch(r"GSE\d+", accession, re.I):
            accession = accession.upper()
            try:
                with st.spinner("Fetching GEO metadata (family.soft)..."):
                    meta = _fetch_gse_meta(accession)
            except Exception as e:
                st.error(f"Metadata fetch error: {e}")
            if meta:
                with st.expander("Series info", expanded=False):
                    st.markdown(f"**Summary:** {meta['series']['summary'][:1500]}")
                    st.markdown("**Overall design:** "
                                f"{meta['series']['overall_design'][:800]}")
                    st.caption(f"{len(meta['samples'])} GSM samples")
                file_items = _gse_file_items(meta)
        elif accession and re.fullmatch(r"GSM\d+", accession, re.I):
            accession = accession.upper()
            try:
                with st.spinner("Fetching GSM supplementary files..."):
                    file_items = _list_gsm_suppl(accession)
            except Exception as e:
                st.error(f"File list fetch error: {e}")
        elif accession:
            st.warning("Please enter a GSE or GSM accession.")

        # --- LLM plan ---
        if file_items:
            plan_key = f"dl_plan_{accession}"
            col_llm, col_clr = st.columns([3, 1])
            with col_llm:
                if st.button("🤖 Generate LLM download plan",
                             key="dl_plan_btn", type="secondary",
                             disabled=not os.getenv("ANTHROPIC_API_KEY")):
                    with st.spinner("LLM is analyzing the metadata..."):
                        _plan = generate_llm_plan(accession, meta,
                                                  file_items, purpose)
                    if _plan:
                        st.session_state[plan_key] = _plan
                        rec = [f["name"] for f in _plan["files"]
                               if f.get("download")]
                        known = {it["name"] for it in file_items}
                        st.session_state[f"dl_sel_{accession}"] = \
                            [n for n in rec if n in known]
                        st.rerun()
            with col_clr:
                if plan_key in st.session_state and \
                        st.button("Clear plan", key="dl_plan_clear"):
                    st.session_state.pop(plan_key, None)
                    st.session_state.pop(f"dl_sel_{accession}", None)
                    st.rerun()

            plan = st.session_state.get(plan_key)
            if plan:
                with st.expander("📋 LLM plan", expanded=True):
                    st.markdown(plan.get("plan", ""))
                    for w in plan.get("warnings", []):
                        st.warning(w)
                    notes = {f["name"]: f for f in plan["files"]}
                    st.dataframe(
                        [{"File": it["name"], "GSM": it["gsm"],
                          "DL": "✓" if notes.get(it["name"], {}).get("download")
                                else "",
                          "Category": notes.get(it["name"], {}).get("category", ""),
                          "Sample": notes.get(it["name"], {}).get("sample", ""),
                          "Note": notes.get(it["name"], {}).get("note", "")}
                         for it in file_items],
                        hide_index=True, use_container_width=True, height=280)

    # ------------------------------------------------------------------
    #  E-MTAB
    # ------------------------------------------------------------------
    elif source == "E-MTAB":
        accession = st.text_input("E-MTAB ID (e.g. E-MTAB-11115)",
                                  key="dl_emtab").strip()
        if accession:
            try:
                with st.spinner("Fetching file list from BioStudies..."):
                    file_items = get_emtab_files(accession)
            except Exception as e:
                st.error(f"E-MTAB fetch error: {e}")
            if accession and not file_items:
                st.info("No downloadable files found. "
                        f"For FASTQ, check ENA: "
                        f"https://www.ebi.ac.uk/ena/browser/view/{accession}")

    # ------------------------------------------------------------------
    #  URL
    # ------------------------------------------------------------------
    else:
        urls_text = st.text_area(
            "Download URLs (one per line)", key="dl_urls",
            placeholder="https://example.com/data1.tar.gz\n"
                        "https://example.com/data2.h5ad")
        for u in urls_text.splitlines():
            u = u.strip()
            if u:
                file_items.append(
                    {"name": os.path.basename(u).split("?")[0] or "download",
                     "url": u, "gsm": ""})

    # ------------------------------------------------------------------
    #  File selection / options / submit
    # ------------------------------------------------------------------
    if file_items:
        st.markdown(f"##### File selection ({len(file_items)} files)")
        names = [it["name"] for it in file_items]

        rawtar_candidates = [n for n in names if n.endswith("_RAW.tar")]
        mode_rawtar = False
        if rawtar_candidates:
            mode_rawtar = st.radio(
                "Download method", ["Select individual files", "RAW.tar bundle"],
                horizontal=True, key="dl_rawtar_mode") == "RAW.tar bundle"

        if mode_rawtar:
            rawtar_name = rawtar_candidates[0]
            selected_names = [rawtar_name]
            st.info(f"{rawtar_name} will be downloaded and expanded.")
        else:
            sel_key = f"dl_sel_{accession or 'url'}"
            if sel_key not in st.session_state:
                st.session_state[sel_key] = [n for n in names
                                             if not n.endswith("_RAW.tar")]
            selected_names = st.multiselect(
                "Files", names, key=sel_key,
                help="Generating an LLM plan auto-selects the recommended files")

        col_o1, col_o2, col_o3 = st.columns(3)
        with col_o1:
            expand = st.checkbox("Expand archives", value=True, key="dl_expand",
                                 help="Expand tar.gz / tar / gz "
                                      "(10x barcodes etc. stay compressed)")
        with col_o2:
            organize = st.checkbox("Organize 10x files into per-sample folders",
                                   value=(source == "GSE/GSM"),
                                   key="dl_organize")
        with col_o3:
            use_llm_org = st.checkbox(
                "Use LLM for organizing", key="dl_use_llm",
                value=bool(os.getenv("ANTHROPIC_API_KEY")),
                disabled=not os.getenv("ANTHROPIC_API_KEY"),
                help="Classify samples from file names with an LLM "
                     "(falls back to pattern matching on failure)")

        st.divider()
        if not save_dir:
            st.info("Please select a destination folder.")
        elif not selected_names:
            st.info("Please select files to download.")
        else:
            n_sel = len(selected_names)
            if st.button(f"⬇️ Start download ({n_sel} files → "
                         f"{os.path.basename(save_dir)}/)",
                         type="primary", key="dl_submit"):
                sel_set = set(selected_names)
                config = {
                    "source": {"GSE/GSM": "geo", "E-MTAB": "emtab",
                               "URL": "url"}[source],
                    "accession": accession,
                    "save_dir": save_dir,
                    "files": [{"name": it["name"], "url": it["url"]}
                              for it in file_items if it["name"] in sel_set],
                    "rawtar_name": rawtar_name,
                    "expand": expand,
                    "organize_10x": organize,
                    "use_llm": use_llm_org,
                    "llm_plan": plan,
                }
                job_id = submit_job(config)
                st.success(f"Job submitted (ID: {job_id}). "
                           "Check the progress in the Job Monitor tab.")
                st.info("The download continues even if you close the browser.")

# =============================================================================
#  Tab 2: Job Monitor
# =============================================================================
with tab_monitor:
    st.subheader("Job Monitor")

    # Delete job records older than 14 days (downloaded data is not deleted)
    _old = time.time() - 14 * 86400
    if os.path.isdir(JOBS_DIR):
        import shutil as _sh
        for _j in os.listdir(JOBS_DIR):
            _jd = os.path.join(JOBS_DIR, _j)
            if os.path.isdir(_jd) and os.path.getmtime(_jd) < _old:
                _sh.rmtree(_jd, ignore_errors=True)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False,
                               key="dl_auto_refresh")
    if st.button("Refresh", key="dl_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _dl_monitor():
        jobs = get_all_jobs()
        if not jobs:
            st.info("No jobs found.")
        for job in jobs:
            s, c = job["status"], job["config"]
            status_str = s.get("status", "unknown")
            color = STATUS_COLORS.get(status_str, "gray")
            col_id, col_st, col_info = st.columns([2, 2, 5])
            with col_id:
                st.markdown(f"**Job {job['name']}**")
            with col_st:
                st.markdown(f":{color}[{status_str.upper()}]")
            with col_info:
                st.markdown(f"{c.get('accession') or c.get('source', '?')} / "
                            f"{len(c.get('files', []))} files → "
                            f"`{c.get('save_dir', '?')}`")
            st.progress(min(s.get("progress_pct", 0), 100) / 100,
                        text=s.get("step", ""))
            with st.expander("Details"):
                st.markdown(f"**Created:** {c.get('created_at', '?')}  \n"
                            f"**Started:** {s.get('started_at', '-')}  \n"
                            f"**Finished:** {s.get('finished_at', '-')}")
                if c.get("llm_plan"):
                    st.markdown("**LLM plan:** " +
                                c["llm_plan"].get("plan", "")[:500])
                if s.get("error"):
                    st.error(s["error"])
                if status_str == "done":
                    st.success(f"Saved to: `{c.get('save_dir', '')}`")
                log_path = os.path.join(job["dir"], "pipeline.log")
                if os.path.exists(log_path) and \
                        st.button("Show log", key=f"dl_log_{job['name']}"):
                    with open(log_path) as f:
                        lines = f.readlines()
                    st.code("".join(lines[-80:]), language="text")
            st.markdown("---")

    _dl_monitor()
