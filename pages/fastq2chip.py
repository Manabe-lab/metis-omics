"""
FASTQ -> ChIP-seq / CUT&RUN / ATAC-seq BAM

Data sources:
  1. SFTP server: Nova-seq/{run}/SampleSheet/{project}/Other/{sample}/
  2. Azenta OSS: download from Alibaba Cloud OSS via ossutil
  3. Upload: upload local files

Pipeline:
  fastp -> STAR (EndToEnd) -> sort/dedup -> HOMER -> [CUT&RUN: fragment bedGraph]
"""

import streamlit as st
import paramiko
import os
import json
import time
import subprocess
from metis_detach import detached_prefix
import stat as stat_module
import re
from pathlib import Path
from datetime import datetime
from helper_func import clear_old_directories, server_folder_tree_saver, NGS_ROOT_DIR

# Relax Streamlit's static file serving limits (needed for large files like BAM).
# The module path differs by version:
#   < 1.57: streamlit.web.server.app_static_file_handler
#   >= 1.57: streamlit.web.server.starlette.starlette_server_config (constant is Final)
# If neither module is found / cannot be overridden, warn and continue
# (this only affects static file downloads, not SFTP/upload).
def _patch_static_file_limits():
    targets = [
        "streamlit.web.server.app_static_file_handler",
        "streamlit.web.server.starlette.starlette_server_config",
    ]
    import importlib
    for modname in targets:
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        try:
            mod.MAX_APP_STATIC_FILE_SIZE = 10 * 1024 * 1024 * 1024  # 10 GB
        except Exception:
            pass  # Final constant on some versions cannot be overridden; ignore
        try:
            existing = getattr(mod, "SAFE_APP_STATIC_FILE_EXTENSIONS", ())
            mod.SAFE_APP_STATIC_FILE_EXTENSIONS = (
                *existing, ".bam", ".bai", ".bedgraph", ".bw", ".txt", ".tsv", ".csv",
            )
        except Exception:
            pass
        return  # only patch the first module found
_patch_static_file_limits()

# =============================================================================
#  Constants
# =============================================================================

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(_STREAMLIT_DIR, "temp", "fastq2chip_jobs")
WORKER_SCRIPT = os.path.join(_STREAMLIT_DIR, "fastq2chip_worker.py")
PYTHON_PATH = os.path.join(str(Path.home()), "anaconda3", "envs", "shiny", "bin", "python3")

GENOME_OPTIONS = ["mm10", "hg38"]
ASSAY_TYPES = ["chipseq", "cutandrun", "atacseq"]
ASSAY_LABELS = {
    "chipseq": "ChIP-seq",
    "cutandrun": "CUT&RUN",
    "atacseq": "ATAC-seq",
}

STATUS_COLORS = {
    "queued": "gray",
    "downloading": "blue",
    "trimming": "orange",
    "mapping": "orange",
    "dedup": "violet",
    "homer": "violet",
    "bedgraph": "violet",
    "finalizing": "violet",
    "done": "green",
    "error": "red",
}

os.makedirs(JOBS_DIR, exist_ok=True)

# =============================================================================
#  SFTP Connection
# =============================================================================

def get_sftp_connection():
    """Get an SFTP connection (cached in session_state)"""
    if "sftp_ssh" in st.session_state and st.session_state.sftp_ssh is not None:
        try:
            transport = st.session_state.sftp_ssh.get_transport()
            if transport is not None and transport.is_active():
                return st.session_state.sftp_ssh, st.session_state.sftp_client
        except Exception:
            pass

    try:
        cred = st.secrets["sftp"]
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(cred["host"], username=cred["username"], password=cred["password"])
        sftp = ssh.open_sftp()
        st.session_state.sftp_ssh = ssh
        st.session_state.sftp_client = sftp
        return ssh, sftp
    except Exception as e:
        st.error(f"SFTP connection failed: {e}")
        return None, None


def list_remote_dir(sftp, path):
    """List the contents of a remote directory"""
    try:
        items = sftp.listdir_attr(path)
        dirs = []
        files = []
        for item in items:
            if stat_module.S_ISDIR(item.st_mode):
                dirs.append(item.filename)
            else:
                files.append((item.filename, item.st_size))
        return sorted(dirs), sorted(files, key=lambda x: x[0])
    except Exception as e:
        st.error(f"Cannot list directory: {e}")
        return [], []


def scan_directory_tree(sftp, path):
    """Scan the run directory tree, focusing on FASTQ files"""
    projects = []
    try:
        top_items = sftp.listdir_attr(path)
        top_dirs = {i.filename: i for i in top_items if stat_module.S_ISDIR(i.st_mode)}

        # Look for SampleSheet in:
        #   {run}/SampleSheet/          (old layout)
        #   {run}/analysis/SampleSheet/ (new layout)
        #   {run}/                      (fallback)
        if "SampleSheet" in top_dirs:
            base = f"{path}/SampleSheet"
        elif "analysis" in top_dirs:
            try:
                analysis_items = sftp.listdir_attr(f"{path}/analysis")
                analysis_dirs = {i.filename for i in analysis_items
                                 if stat_module.S_ISDIR(i.st_mode)}
                if "SampleSheet" in analysis_dirs:
                    base = f"{path}/analysis/SampleSheet"
                else:
                    base = f"{path}/analysis"
            except Exception:
                base = path
        else:
            base = path

        proj_items = sftp.listdir_attr(base)
        proj_dirs = sorted(
            [i for i in proj_items if stat_module.S_ISDIR(i.st_mode)],
            key=lambda x: x.filename,
        )

        for pd in proj_dirs:
            proj_name = pd.filename
            proj_path = f"{base}/{proj_name}"
            samples = []

            other_path = f"{proj_path}/Other"
            try:
                sample_items = sftp.listdir_attr(other_path)
            except Exception:
                other_path = proj_path
                try:
                    sample_items = sftp.listdir_attr(other_path)
                except Exception:
                    continue

            sample_dirs = sorted(
                [i for i in sample_items if stat_module.S_ISDIR(i.st_mode)],
                key=lambda x: x.filename,
            )

            for sd in sample_dirs:
                sample_path = f"{other_path}/{sd.filename}"
                try:
                    files = sftp.listdir_attr(sample_path)
                except Exception:
                    continue
                fastqs = [
                    (f.filename, f.st_size)
                    for f in files
                    if f.filename.endswith((".fastq.gz", ".fq.gz"))
                ]
                if fastqs:
                    samples.append({"name": sd.filename, "files": sorted(fastqs)})

            if samples:
                projects.append({"project": proj_name, "samples": samples})

    except Exception:
        pass

    # Fallback: if nothing found via the SampleSheet layout, search recursively for FASTQ
    if not projects:
        projects = _scan_fastq_recursive(sftp, path)

    return projects


def _scan_fastq_recursive(sftp, path, max_depth=5):
    """Recursively search for directories containing FASTQ files.

    A directory containing FASTQ files is treated as a sample, and its
    parent directory is treated as the project.
    """
    found = {}  # parent_dir -> [{"name": sample_name, "files": [(name, size)]}]

    def _walk(current, depth):
        if depth > max_depth:
            return
        try:
            items = sftp.listdir_attr(current)
        except Exception:
            return
        fastqs = [
            (i.filename, i.st_size) for i in items
            if not stat_module.S_ISDIR(i.st_mode)
            and i.filename.endswith((".fastq.gz", ".fq.gz"))
        ]
        if fastqs:
            parent = os.path.dirname(current)
            sample_name = os.path.basename(current)
            key = parent
            if key not in found:
                found[key] = []
            found[key].append({"name": sample_name, "files": sorted(fastqs)})
            return  # stop descending once FASTQ files are found

        subdirs = sorted(
            [i for i in items if stat_module.S_ISDIR(i.st_mode)],
            key=lambda x: x.filename,
        )
        for sd in subdirs:
            if sd.filename.startswith("."):
                continue
            _walk(f"{current}/{sd.filename}", depth + 1)

    _walk(path, 0)

    projects = []
    for parent, samples in sorted(found.items()):
        proj_name = os.path.basename(parent)
        projects.append({"project": proj_name, "samples": samples})
    return projects


def format_project_tree(projects):
    """Format the project tree for text display"""
    lines = []
    for proj in projects:
        total_size = sum(s for sample in proj["samples"] for _, s in sample["files"])
        n_samples = len(proj["samples"])
        lines.append(f"📁 {proj['project']}/  ({n_samples} samples, {format_size(total_size)})")
        for sample in proj["samples"]:
            lines.append(f"    📁 {sample['name']}/")
            for fname, sz in sample["files"]:
                lines.append(f"        🧬 {fname}  ({format_size(sz)})")
    return "\n".join(lines)


def scan_samples(sftp, project_dir):
    """Detect samples within a project directory"""
    samples = []

    # Pattern 1: samples inside an Other/ subdirectory
    other_dir = f"{project_dir}/Other"
    try:
        sample_dirs = sftp.listdir_attr(other_dir)
        for sd in sorted(sample_dirs, key=lambda x: x.filename):
            if not stat_module.S_ISDIR(sd.st_mode):
                continue
            sample_path = f"{other_dir}/{sd.filename}"
            fastq = []
            try:
                for f in sftp.listdir_attr(sample_path):
                    if f.filename.endswith((".fastq.gz", ".fq.gz")):
                        fastq.append((f.filename, f.st_size))
            except:
                continue
            if fastq:
                r1 = [f for f in fastq if "_R1" in f[0] or "_1." in f[0]]
                r2 = [f for f in fastq if "_R2" in f[0] or "_2." in f[0]]
                samples.append({
                    "name": sd.filename,
                    "remote_dir": sample_path,
                    "files": fastq,
                    "r1": r1[0] if r1 else None,
                    "r2": r2[0] if r2 else None,
                })
    except:
        pass

    # Pattern 2: fastq.gz files directly under the project directory
    if not samples:
        try:
            for f in sftp.listdir_attr(project_dir):
                if f.filename.endswith((".fastq.gz", ".fq.gz")):
                    samples.append({
                        "name": f.filename,
                        "remote_dir": project_dir,
                        "files": [(f.filename, f.st_size)],
                        "r1": (f.filename, f.st_size) if "_R1" in f.filename or "_1." in f.filename else None,
                        "r2": (f.filename, f.st_size) if "_R2" in f.filename or "_2." in f.filename else None,
                    })
        except:
            pass

    return samples


# =============================================================================
#  Azenta OSS Utilities
# =============================================================================

def list_oss_files(oss_path, access_key_id, access_key_secret, endpoint):
    """List files under an OSS path using ossutil"""
    cmd = [
        os.path.join(_STREAMLIT_DIR, "ossutil"), "ls", oss_path,
        "-i", access_key_id,
        "-k", access_key_secret,
        "-e", endpoint,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        return None, result.stderr

    files = []
    for line in result.stdout.strip().split("\n"):
        if not line.strip() or line.startswith("Last") or line.startswith("Object"):
            continue
        parts = line.split()
        if len(parts) >= 8 and parts[-1].startswith("oss://"):
            obj_path = parts[-1]
            fname = os.path.basename(obj_path.rstrip("/"))
            try:
                size = int(parts[4])
            except (ValueError, IndexError):
                size = 0
            if fname and size > 0:
                files.append({"name": fname, "path": obj_path, "size": size})
    return files, None


def parse_oss_samples(files):
    """Detect paired-end samples from an OSS file listing"""
    fastq_files = [f for f in files if f["name"].endswith((".fastq.gz", ".fq.gz"))]

    paired = {}
    for f in fastq_files:
        name = f["name"]
        m = re.match(r'(.+)_(?:L\d+_)?1\.(f(?:ast)?q\.gz)', name)
        if m:
            key = m.group(1)
            if key not in paired:
                paired[key] = {"name": key, "r1": None, "r2": None}
            paired[key]["r1"] = f
            continue
        m = re.match(r'(.+)_(?:L\d+_)?2\.(f(?:ast)?q\.gz)', name)
        if m:
            key = m.group(1)
            if key not in paired:
                paired[key] = {"name": key, "r1": None, "r2": None}
            paired[key]["r2"] = f
            continue
        m = re.match(r'(.+)_R1(.+)', name)
        if m:
            key = m.group(1)
            if key not in paired:
                paired[key] = {"name": key, "r1": None, "r2": None}
            paired[key]["r1"] = f
            continue
        m = re.match(r'(.+)_R2(.+)', name)
        if m:
            key = m.group(1)
            if key not in paired:
                paired[key] = {"name": key, "r1": None, "r2": None}
            paired[key]["r2"] = f
            continue

    return list(paired.values())


# =============================================================================
#  Common Utilities
# =============================================================================

def format_size(size_bytes):
    """Format a file size into a human-readable string"""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


LAB_NGS_BASE = os.environ.get("NGS_DATA_DIR", os.path.expanduser("~/ngs_data"))


def pipeline_config_ui(key_prefix, default_save_to_lab=False):
    """Pipeline configuration UI"""
    col1, col2 = st.columns(2)
    with col1:
        genome = st.selectbox("Genome", GENOME_OPTIONS, index=0, key=f"{key_prefix}_genome")
    with col2:
        assay_type = st.selectbox(
            "Assay type", ASSAY_TYPES,
            format_func=lambda x: ASSAY_LABELS[x],
            index=0,
            key=f"{key_prefix}_assay_type",
        )

    if assay_type == "cutandrun":
        st.info("CUT&RUN: a fragment bedGraph for SEACR will also be generated.")
    elif assay_type == "atacseq":
        st.info("ATAC-seq: chrM reads will be removed.")

    # --- Save directory selection ---
    st.markdown("**Save directory**")
    lab_ngs_available = os.path.isdir(LAB_NGS_BASE)

    if lab_ngs_available:
        save_to_lab = st.checkbox(
            "Save to shared storage",
            value=default_save_to_lab,
            key=f"{key_prefix}_save_to_lab",
        )
    else:
        save_to_lab = False

    if save_to_lab:
        # --- Pick the save directory from a folder tree (new subfolders are
        #     created when the job actually runs) ---
        local_dir = server_folder_tree_saver(
            label="Save directory (shared storage)",
            root_dir=LAB_NGS_BASE,
            key_prefix=f"{key_prefix}_lab",
            last_dir_key="last_lab_ngs",
        ) or ""
    else:
        local_dir = st.text_input(
            "Local directory",
            value=os.path.join(str(Path.home()), "NGS", "metis") + "/",
            key=f"{key_prefix}_local_dir",
        )

    # --- Display track / HOMER options ---
    bigwig_normalize = st.selectbox(
        "bigWig normalization (display track)",
        ["CPM", "RPGC", "BPM", "None"],
        index=0,
        key=f"{key_prefix}_bigwig_normalize",
        help="A display bigWig (via bamCoverage) is always generated. Normalization method: "
             "CPM = total-read-count normalization (standard), RPGC = 1x genome coverage, "
             "BPM = TPM-like, None = raw coverage. CPM (or similar) is recommended when "
             "comparing samples.",
    )

    make_homer_bedgraph = st.checkbox(
        "Generate HOMER bedGraph (visualization)",
        value=False,
        key=f"{key_prefix}_make_homer_bedgraph",
        help="Also generate a visualization bedGraph via HOMER tag2bedGraph. Off by default "
             "(the bigWig is used for display). The tag directory itself is always created.",
    )

    include_homer_tags = st.checkbox(
        "Include Homer tag directories in results",
        value=True,
        key=f"{key_prefix}_include_homer_tags",
        help="Homer tag directories are large. "
             "Enable to include them in collected results "
             "(needed for findPeaks/motif/annotatePeaks).",
    )

    cleanup = st.checkbox(
        "Cleanup after completion (delete FASTQ and intermediate files)",
        value=True,
        key=f"{key_prefix}_cleanup",
    )

    return (genome, assay_type, local_dir, save_to_lab, include_homer_tags,
            cleanup, make_homer_bedgraph, bigwig_normalize)


# =============================================================================
#  Job Management
# =============================================================================

def load_job_status(job_dir):
    status_path = os.path.join(job_dir, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as f:
            return json.load(f)
    return {"status": "unknown", "step": "", "progress_pct": 0}


def load_job_config(job_dir):
    config_path = os.path.join(job_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {}


def get_all_jobs():
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        job_dir = os.path.join(JOBS_DIR, name)
        if os.path.isdir(job_dir):
            status = load_job_status(job_dir)
            config = load_job_config(job_dir)
            jobs.append({"name": name, "dir": job_dir, "status": status, "config": config})
    jobs.sort(key=lambda x: x["name"], reverse=True)
    return jobs


def _job_fingerprint(config):
    """Stable hash identifying an equivalent run (excludes volatile fields/passwords)."""
    import hashlib
    ignore = {"job_id", "created_at", "fingerprint", "pid"}
    relevant = {k: v for k, v in config.items()
                if k not in ignore and "password" not in k.lower()}
    blob = json.dumps(relevant, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _job_is_active(job_dir, cfg):
    """Return True (active) if the status is non-terminal and the worker is alive."""
    status = ""
    sp = os.path.join(job_dir, "status.json")
    if os.path.exists(sp):
        try:
            with open(sp) as f:
                status = (json.load(f).get("status") or "").lower()
        except Exception:
            pass
    if status in {"done", "completed", "error", "cancelled", "canceled"}:
        return False
    pid = cfg.get("pid")
    if pid:
        try:
            os.kill(int(pid), 0)
            return True          # worker alive = active
        except Exception:
            return False         # worker gone = effectively stopped (allow re-run)
    return True                  # unknown pid (legacy job): treat as active to be safe


def _find_active_duplicate(fingerprint):
    """Return the job ID of an active job with the same fingerprint (None if none)."""
    if not os.path.isdir(JOBS_DIR):
        return None
    for jid in sorted(os.listdir(JOBS_DIR), reverse=True):
        jd = os.path.join(JOBS_DIR, jid)
        cp = os.path.join(jd, "config.json")
        if not os.path.isfile(cp):
            continue
        try:
            with open(cp) as f:
                cfg = json.load(f)
        except Exception:
            continue
        fp = cfg.get("fingerprint") or _job_fingerprint(cfg)
        if fp == fingerprint and _job_is_active(jd, cfg):
            return jid
    return None


def submit_job(config, force=False):
    fingerprint = _job_fingerprint(config)
    if not force:
        dup = _find_active_duplicate(fingerprint)
        if dup:
            st.error(
                f"⚠️ A job with the same configuration (`{dup}`) is already running, "
                "so this duplicate submission was blocked. "
                "Please wait for that job to finish or stop it before resubmitting."
            )
            return None

    # Prevent saving directly under the shared storage root / to an invalid path
    # (the UI leaves local_dir="" in that case).
    if config.get("save_to_lab"):
        _ld = config.get("local_dir") or ""
        if (not _ld or not os.path.isabs(_ld)
                or os.path.realpath(_ld.rstrip("/")) == os.path.realpath(LAB_NGS_BASE)):
            st.error("The save directory is not set. Please select or create a subfolder rather than the shared storage root.")
            return None

    job_id = str(int(time.time()))
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    config["fingerprint"] = fingerprint
    config["job_id"] = job_id
    config["created_at"] = datetime.now().isoformat(timespec='seconds')
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump({
            "status": "queued", "step": "Waiting to start",
            "progress_pct": 0, "started_at": None, "finished_at": None, "error": None,
        }, f, indent=2)

    log_file = open(os.path.join(job_dir, "nohup.out"), "w")
    env = os.environ.copy()
    _home = str(Path.home())
    extra_paths = [
        os.path.join(_home, "bin"),
        os.path.join(_home, "Programs", "NGStools"),
        os.path.join(_home, "Programs", "homer", "bin"),
        os.path.join(_home, "Programs", "scripts"),
    ]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    proc = subprocess.Popen(
        detached_prefix("fastq2chip") + [PYTHON_PATH, WORKER_SCRIPT, job_dir],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        env=env,
    )
    # Record the worker PID in config.json (used to check liveness for duplicate
    # detection; the worker itself never overwrites config.json).
    try:
        config["pid"] = proc.pid
        with open(os.path.join(job_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
    return job_id


def _job_sample_names(config):
    """Extract the list of processed sample names from a config."""
    names = []
    for key in ("sftp_samples", "oss_samples", "samples", "upload_samples"):
        for s in (config.get(key) or []):
            n = s.get("name") if isinstance(s, dict) else (s if isinstance(s, str) else None)
            if n:
                names.append(n)
    return names


def _delete_job_files(job_dir, config):
    """Delete the outputs of an aborted job.
    - On shared storage (save_to_lab), other jobs' data lives alongside this
      one, so only files matching this job's **sample names** are deleted
      (patterns are anchored so a delimiter immediately follows the name,
      avoiding accidental matches on similarly-named samples).
    - A dedicated local dir (not save_to_lab) is removed entirely.
    - Finally, the job_dir itself is removed.
    Returns: list of removed paths."""
    import shutil
    import glob as _glob
    removed = []
    local_dir = config.get("local_dir")
    save_to_lab = config.get("save_to_lab", False)

    def _rm(path):
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
            removed.append(path)
        except Exception:
            pass

    if local_dir and os.path.isdir(local_dir):
        if not save_to_lab:
            # Guard against deleting a mount root or an otherwise too-shallow path.
            _real = os.path.realpath(local_dir)
            if (not os.path.ismount(_real) and _real.count(os.sep) >= 3
                    and _real != os.path.realpath(str(Path.home()))):
                _rm(local_dir)  # job-dedicated dir -> remove entirely
        else:
            so = os.path.join(local_dir, "trimmed", "STAR_out")
            for n in _job_sample_names(config):
                patterns = [
                    os.path.join(local_dir, f"{n}_R1.fastq.gz"),
                    os.path.join(local_dir, f"{n}_R2.fastq.gz"),
                    os.path.join(local_dir, "trimmed", f"{n}_*.fastq.gz"),
                    os.path.join(local_dir, "fastp_reports", f"{n}.*"),
                    os.path.join(so, f"{n}.sam"),
                    os.path.join(so, f"{n}_*.out"),
                    os.path.join(so, "bam", f"{n}.*"),       # sorted/dedup bam, bai, metrics
                    os.path.join(so, "bigwig", f"{n}.bw"),
                    os.path.join(so, "seacr_input", f"{n}.*"),
                ]
                for pat in patterns:
                    for f in _glob.glob(pat):
                        _rm(f)
                hd = os.path.join(so, "Homer", n)
                if os.path.isdir(hd):
                    _rm(hd)

    _rm(job_dir)  # job management dir (config/status/log/results)
    return removed


def abort_job(job_dir, delete_files=True):
    """Stop a running job: kill the worker's process group and update status.json
    to 'cancelled'. The worker is launched with start_new_session, so PID == PGID
    and killpg also stops its children (fastp/STAR/samtools etc.).
    If delete_files=True, also delete the job's outputs (sample-scoped) and job_dir.
    Returns: (killed: bool, message: str)."""
    import signal
    from datetime import datetime as _dt

    pid = None
    cp = os.path.join(job_dir, "config.json")
    config = {}
    try:
        with open(cp) as f:
            config = json.load(f)
            pid = config.get("pid")
    except Exception:
        cp = os.path.join(job_dir, "config.json")
        try:
            with open(cp) as f:
                config = json.load(f)
                pid = config.get("pid")
        except Exception:
            pass

    killed = False
    msg = ""
    if pid:
        try:
            os.killpg(int(pid), signal.SIGTERM)
            os.killpg(int(pid), signal.SIGKILL)
            killed = True
            msg = f"Stopped worker (pgid {pid})."
            # Reap the zombie (the worker is a child of streamlit). Wait up to ~0.5s.
            import time as _time
            for _ in range(5):
                try:
                    reaped = os.waitpid(int(pid), os.WNOHANG)[0]
                except Exception:
                    break
                if reaped:
                    break
                _time.sleep(0.1)
        except ProcessLookupError:
            msg = "Worker had already exited."
        except Exception as e:
            msg = f"kill failed: {e}"
    else:
        msg = "No worker PID recorded (legacy job). The process may need to be stopped manually."

    if not delete_files:
        # Only update status to cancelled (keep the files)
        sp = os.path.join(job_dir, "status.json")
        try:
            with open(sp) as f:
                stt = json.load(f)
        except Exception:
            stt = {}
        stt.update({"status": "cancelled", "step": "Aborted by user",
                    "finished_at": _dt.now().isoformat(timespec="seconds")})
        try:
            with open(sp, "w") as f:
                json.dump(stt, f, indent=2)
        except Exception:
            pass
        return killed, msg

    # Delete files (job_dir disappears too, so no need to update status)
    removed = _delete_job_files(job_dir, config)
    msg += f" Removed {len(removed)} generated file(s)."
    return killed, msg


# =============================================================================
#  UI
# =============================================================================

st.title("FASTQ to ChIP/CUT&RUN/ATAC BAM")

tab_sftp, tab_oss, tab_upload, tab_geo, tab_monitor = st.tabs(
    ["SFTP", "Azenta OSS", "Upload", "GEO / SRA", "Job Monitor"])

# =============================================================================
#  Tab 1: SFTP
# =============================================================================

with tab_sftp:
    st.subheader("1. Select FASTQ files from SFTP server")
    st.caption("Navigate: Nova-seq → {run} → SampleSheet → **{project}** → Scan")
    st.caption("Each project under SampleSheet (e.g. Aoki_ChIP-seq) should be run as a separate job.")

    remote_dir = st.text_input(
        "Remote directory path",
        value=st.session_state.get("chip_sftp_remote_dir", "/data/sequencing"),
        key="chip_remote_dir_input",
    )

    if st.button("Browse", type="primary", key="chip_sftp_browse"):
        st.session_state.chip_sftp_remote_dir = remote_dir

    if "chip_sftp_remote_dir" in st.session_state:
        ssh, sftp = get_sftp_connection()
        if sftp is not None:
            current_dir = st.session_state.chip_sftp_remote_dir
            st.caption(f"Current: `{current_dir}`")
            dirs, files = list_remote_dir(sftp, current_dir)

            if dirs:
                selected_run = st.selectbox(
                    "Run directory",
                    ["-- select --"] + dirs,
                    key="chip_subdir_nav",
                )

                if selected_run != "-- select --":
                    prev = st.session_state.get("_chip_prev_subdir_nav")
                    if prev != selected_run:
                        st.session_state._chip_prev_subdir_nav = selected_run
                        target = f"{current_dir}/{selected_run}"
                        with st.spinner("Scanning directory tree..."):
                            projects = scan_directory_tree(sftp, target)
                            st.session_state.chip_sftp_dir_tree = (selected_run, target, projects)

                if "chip_sftp_dir_tree" in st.session_state and len(st.session_state.chip_sftp_dir_tree) == 3:
                    tree_name, tree_base, tree_projects = st.session_state.chip_sftp_dir_tree
                    if tree_projects:
                        with st.expander(f"**Project structure under {tree_name}/**", expanded=True):
                            st.code(format_project_tree(tree_projects), language="text")

                        proj_names = [p["project"] for p in tree_projects]
                        selected_proj = st.selectbox(
                            "Project to process",
                            ["-- select --"] + proj_names,
                            key="chip_proj_nav",
                        )
                        if selected_proj != "-- select --":
                            # Build the path via SampleSheet/.
                            # Candidates: analysis/SampleSheet/, SampleSheet/, directly under
                            proj_path = None
                            for candidate in [
                                f"{tree_base}/analysis/SampleSheet/{selected_proj}",
                                f"{tree_base}/SampleSheet/{selected_proj}",
                                f"{tree_base}/{selected_proj}",
                            ]:
                                try:
                                    sftp.stat(candidate)
                                    proj_path = candidate
                                    break
                                except Exception:
                                    continue
                            if proj_path is None:
                                proj_path = f"{tree_base}/{selected_proj}"

                            prev_proj = st.session_state.get("_chip_prev_proj_nav")
                            if prev_proj != selected_proj:
                                st.session_state._chip_prev_proj_nav = selected_proj
                                st.session_state.chip_sftp_remote_dir = proj_path
                                with st.spinner("Scanning samples..."):
                                    samples = scan_samples(sftp, proj_path)
                                    st.session_state.chip_sftp_samples = samples

                            if "chip_sftp_samples" in st.session_state and st.session_state.chip_sftp_samples:
                                samples = st.session_state.chip_sftp_samples
                                st.success(f"**{len(samples)} samples found**")
                                for s in samples:
                                    paired = "paired" if s['r1'] and s['r2'] else "INCOMPLETE"
                                    st.text(f"  {s['name']}: {paired}  R1={format_size(s['r1'][1]) if s['r1'] else '?'} R2={format_size(s['r2'][1]) if s['r2'] else '?'}")
                                total_size = sum(f[1] for s in samples for f in s["files"])
                                st.info(f"Total download size: **{format_size(total_size)}**")
                            elif "chip_sftp_samples" in st.session_state:
                                st.warning("No FASTQ samples found in this project.")

                    elif tree_name:
                        st.warning(f"No FASTQ samples found under {tree_name}/.")

    st.markdown("---")

    st.subheader("2. Pipeline Configuration")
    sftp_genome, sftp_assay_type, sftp_local_dir, sftp_save_to_lab, sftp_include_homer, sftp_cleanup, sftp_make_homer_bg, sftp_bigwig_norm = pipeline_config_ui("chip_sftp", default_save_to_lab=True)

    st.markdown("---")

    st.subheader("3. Submit")

    has_samples = "chip_sftp_samples" in st.session_state and len(st.session_state.get("chip_sftp_samples", [])) > 0

    if has_samples:
        samples = st.session_state.chip_sftp_samples
        paired_samples = [s for s in samples if s["r1"] and s["r2"]]
        project_name = os.path.basename(st.session_state.get("chip_sftp_remote_dir", "").rstrip("/"))
        st.markdown(f"**Project: {project_name}** — {len(paired_samples)} paired-end samples / {ASSAY_LABELS[sftp_assay_type]} / {sftp_genome}")

        if not paired_samples:
            st.error("No paired-end samples found.")
        elif st.button("Submit Job", type="primary", key="chip_sftp_submit"):
            cred = st.secrets["sftp"]
            project_name = os.path.basename(st.session_state.chip_sftp_remote_dir.rstrip("/"))
            sftp_samples = []
            for s in paired_samples:
                sftp_samples.append({
                    "name": s["name"],
                    "remote_dir": s["remote_dir"],
                    "r1": s["r1"][0],
                    "r2": s["r2"][0],
                })
            config = {
                "data_source": "sftp",
                "project_name": project_name,
                "sftp_host": cred["host"],
                "sftp_username": cred["username"],
                "sftp_password": cred["password"],
                "sftp_samples": sftp_samples,
                "local_dir": sftp_local_dir,
                "save_to_lab": sftp_save_to_lab,
                "include_homer_tags": sftp_include_homer,
                "make_homer_bedgraph": sftp_make_homer_bg,
                "bigwig_normalize": sftp_bigwig_norm,
                "genome": sftp_genome,
                "assay_type": sftp_assay_type,
                "cleanup": sftp_cleanup,
            }
            job_id = submit_job(config)
            if job_id:
                st.success(f"Job submitted! ID: {job_id}")
                st.info("Processing continues even if you close the browser. Check progress in the Job Monitor tab.")
    else:
        st.warning("First connect to the SFTP server and scan for FASTQ files.")


# =============================================================================
#  Tab 2: Azenta OSS
# =============================================================================

with tab_oss:
    st.subheader("1. Azenta/GENEWIZ OSS Settings")
    st.caption("Enter the OSS information from the GENEWIZ email.")

    oss_path = st.text_input(
        "OSS Path (Add to OSS)",
        value=st.session_state.get("chip_oss_path", ""),
        key="chip_oss_path_input",
        placeholder="oss://gwjapan/2026.2/60-1286302729/N2602837_60-1286302729_20260213152423",
    )

    col_oss1, col_oss2 = st.columns(2)
    with col_oss1:
        oss_key_id = st.text_input("AccessKeyId", key="chip_oss_key_id")
    with col_oss2:
        oss_key_secret = st.text_input("AccessKeySecret", type="password", key="chip_oss_key_secret")

    oss_region = st.selectbox(
        "Region",
        ["oss-ap-northeast-1 (Tokyo)", "oss-ap-southeast-1 (Singapore)", "oss-cn-shanghai"],
        index=0,
        key="chip_oss_region",
    )
    oss_endpoint = oss_region.split(" ")[0] + ".aliyuncs.com"

    if st.button("List files", type="primary", key="chip_oss_list"):
        if not oss_key_id or not oss_key_secret:
            st.error("Please enter AccessKeyId and AccessKeySecret.")
        else:
            with st.spinner("Listing OSS files..."):
                path = oss_path.rstrip("/") + "/"
                files, err = list_oss_files(path, oss_key_id, oss_key_secret, oss_endpoint)
                if err:
                    st.error(f"OSS error: {err}")
                elif files:
                    st.session_state.chip_oss_files = files
                    st.session_state.chip_oss_path = oss_path
                else:
                    st.warning("No files found at this path.")

    if "chip_oss_files" in st.session_state and st.session_state.chip_oss_files:
        files = st.session_state.chip_oss_files
        fastq_files = [f for f in files if f["name"].endswith((".fastq.gz", ".fq.gz"))]
        other_files = [f for f in files if not f["name"].endswith((".fastq.gz", ".fq.gz"))]

        st.success(f"**{len(fastq_files)} FASTQ files** / {len(other_files)} other files")

        samples = parse_oss_samples(files)
        st.session_state.chip_oss_samples = samples

        if samples:
            for s in samples:
                paired = "paired" if s["r1"] and s["r2"] else "INCOMPLETE"
                r1_size = format_size(s["r1"]["size"]) if s["r1"] else "?"
                r2_size = format_size(s["r2"]["size"]) if s["r2"] else "?"
                st.text(f"  {s['name']}: {paired}  R1={r1_size} R2={r2_size}")

            total_size = sum(
                f["size"] for s in samples for f in [s["r1"], s["r2"]] if f
            )
            st.info(f"Total download size: **{format_size(total_size)}**")
        else:
            st.warning("Could not pair the FASTQ files.")

        if other_files:
            with st.expander(f"Other files ({len(other_files)})"):
                for f in other_files:
                    st.text(f"  {f['name']} ({format_size(f['size'])})")

    st.markdown("---")

    st.subheader("2. Pipeline Configuration")
    oss_genome, oss_assay_type, oss_local_dir, oss_save_to_lab, oss_include_homer, oss_cleanup, oss_make_homer_bg, oss_bigwig_norm = pipeline_config_ui("chip_oss")

    st.markdown("---")

    st.subheader("3. Submit")

    has_oss_samples = "chip_oss_samples" in st.session_state and len(st.session_state.get("chip_oss_samples", [])) > 0

    if has_oss_samples:
        samples = st.session_state.chip_oss_samples
        paired_samples = [s for s in samples if s["r1"] and s["r2"]]
        oss_project = os.path.basename(st.session_state.get("chip_oss_path", "").rstrip("/"))
        st.markdown(f"**Project: {oss_project}** — {len(paired_samples)} paired-end samples / {ASSAY_LABELS[oss_assay_type]} / {oss_genome}")

        if not paired_samples:
            st.error("No paired-end samples found.")
        elif not oss_key_id or not oss_key_secret:
            st.error("Please enter AccessKeyId and AccessKeySecret.")
        elif st.button("Submit Job", type="primary", key="chip_oss_submit"):
            oss_samples_config = []
            for s in paired_samples:
                oss_samples_config.append({
                    "name": s["name"],
                    "r1_name": s["r1"]["name"],
                    "r1_path": s["r1"]["path"],
                    "r2_name": s["r2"]["name"],
                    "r2_path": s["r2"]["path"],
                })
            config = {
                "data_source": "oss",
                "project_name": oss_project,
                "oss_path": oss_path.rstrip("/") + "/",
                "oss_access_key_id": oss_key_id,
                "oss_access_key_secret": oss_key_secret,
                "oss_endpoint": oss_endpoint,
                "oss_samples": oss_samples_config,
                "local_dir": oss_local_dir,
                "save_to_lab": oss_save_to_lab,
                "include_homer_tags": oss_include_homer,
                "make_homer_bedgraph": oss_make_homer_bg,
                "bigwig_normalize": oss_bigwig_norm,
                "genome": oss_genome,
                "assay_type": oss_assay_type,
                "cleanup": oss_cleanup,
            }
            job_id = submit_job(config)
            if job_id:
                st.success(f"Job submitted! ID: {job_id}")
                st.info("Processing continues even if you close the browser. Check progress in the Job Monitor tab.")
    else:
        st.warning("First list the OSS files.")


# =============================================================================
#  Tab 3: Upload
# =============================================================================

with tab_upload:
    st.subheader("1. Upload FASTQ files")
    st.caption("Upload local FASTQ files to run the pipeline.")

    uploaded_files = st.file_uploader(
        "FASTQ files (.fastq.gz / .fq.gz)",
        type=["gz"],
        accept_multiple_files=True,
        key="chip_upload_fastq",
    )

    if uploaded_files:
        fastq_files = [f for f in uploaded_files if f.name.endswith((".fastq.gz", ".fq.gz"))]
        other_files = [f for f in uploaded_files if not f.name.endswith((".fastq.gz", ".fq.gz"))]

        if other_files:
            st.warning(f"{len(other_files)} non-FASTQ files ignored: {', '.join(f.name for f in other_files)}")

        if fastq_files:
            paired = {}
            for f in fastq_files:
                name = f.name
                m = re.match(r'(.+?)_(?:L\d+_)?(?:R?1)\.(f(?:ast)?q\.gz)', name)
                if m:
                    key = m.group(1)
                    if key not in paired:
                        paired[key] = {"name": key, "r1": None, "r2": None}
                    paired[key]["r1"] = f
                    continue
                m = re.match(r'(.+?)_(?:L\d+_)?(?:R?2)\.(f(?:ast)?q\.gz)', name)
                if m:
                    key = m.group(1)
                    if key not in paired:
                        paired[key] = {"name": key, "r1": None, "r2": None}
                    paired[key]["r2"] = f
                    continue
                m = re.match(r'(.+?)_R1(.+)', name)
                if m:
                    key = m.group(1)
                    if key not in paired:
                        paired[key] = {"name": key, "r1": None, "r2": None}
                    paired[key]["r1"] = f
                    continue
                m = re.match(r'(.+?)_R2(.+)', name)
                if m:
                    key = m.group(1)
                    if key not in paired:
                        paired[key] = {"name": key, "r1": None, "r2": None}
                    paired[key]["r2"] = f
                    continue

            samples = list(paired.values())
            paired_samples = [s for s in samples if s["r1"] and s["r2"]]

            st.success(f"**{len(fastq_files)} files uploaded → {len(paired_samples)} paired-end samples**")
            for s in samples:
                status = "paired" if s["r1"] and s["r2"] else "INCOMPLETE"
                r1_name = s["r1"].name if s["r1"] else "?"
                r2_name = s["r2"].name if s["r2"] else "?"
                st.text(f"  {s['name']}: {status}  R1={r1_name}  R2={r2_name}")

            total_size = sum(f.size for f in fastq_files)
            st.info(f"Total size: **{format_size(total_size)}**")

            st.session_state.chip_upload_paired_samples = paired_samples
            st.session_state.chip_upload_fastq_files = fastq_files
        else:
            st.warning("No FASTQ files (.fastq.gz / .fq.gz) found.")

    st.markdown("---")

    st.subheader("2. Pipeline Configuration")
    up_genome, up_assay_type, up_local_dir, up_save_to_lab, up_include_homer, up_cleanup, up_make_homer_bg, up_bigwig_norm = pipeline_config_ui("chip_upload")

    st.markdown("---")

    st.subheader("3. Submit")

    has_upload_samples = len(st.session_state.get("chip_upload_paired_samples", [])) > 0

    if has_upload_samples:
        paired_samples = st.session_state.chip_upload_paired_samples
        st.markdown(f"**{len(paired_samples)} paired-end samples** / {ASSAY_LABELS[up_assay_type]} / {up_genome}")

        if st.button("Submit Job", type="primary", key="chip_upload_submit"):
            save_dir = up_local_dir
            os.makedirs(save_dir, exist_ok=True)

            with st.spinner("Saving uploaded files..."):
                for f in st.session_state.chip_upload_fastq_files:
                    local_path = os.path.join(save_dir, f.name)
                    with open(local_path, "wb") as out:
                        out.write(f.getbuffer())

            config = {
                "data_source": "local",
                "project_name": "upload",
                "local_dir": save_dir,
                "save_to_lab": up_save_to_lab,
                "include_homer_tags": up_include_homer,
                "make_homer_bedgraph": up_make_homer_bg,
                "bigwig_normalize": up_bigwig_norm,
                "genome": up_genome,
                "assay_type": up_assay_type,
                "cleanup": up_cleanup,
            }
            job_id = submit_job(config)
            if job_id:
                st.success(f"Job submitted! ID: {job_id}")
                st.info("Processing continues even if you close the browser. Check progress in the Job Monitor tab.")
    else:
        st.warning("First upload FASTQ files.")


# =============================================================================
#  Tab 4: GEO / SRA
# =============================================================================

with tab_geo:
    from geo_ui import geo_source_ui

    st.subheader("1. Fetch FASTQ from GEO / SRA")
    _geo_default_dir = NGS_ROOT_DIR
    geo_runs_cfg, geo_accession, geo_taxon = geo_source_ui(
        "chipgeo", _geo_default_dir, assay_label="ChIP/ATAC/CUT&RUN")

    # Pre-select the Genome from the taxon (user can still change it)
    if geo_taxon and not st.session_state.get("chipgeo_genome_defaulted"):
        if geo_taxon.startswith("Homo"):
            st.session_state["chipgeo_genome"] = "hg38"
        elif geo_taxon.startswith("Mus"):
            st.session_state["chipgeo_genome"] = "mm10"
        st.session_state["chipgeo_genome_defaulted"] = True

    st.markdown("---")
    st.subheader("2. Pipeline Configuration")
    geo_genome, geo_assay_type, geo_local_dir, geo_save_to_lab, geo_include_homer, \
        geo_cleanup, geo_make_homer_bg, geo_bigwig_norm = pipeline_config_ui("chipgeo")

    st.markdown("---")
    st.subheader("3. Submit")

    if geo_runs_cfg:
        n_samples = len(geo_runs_cfg["samples"])
        st.markdown(f"**{geo_accession}: {n_samples} samples** / {geo_assay_type} / {geo_genome}")
        if st.button("Submit Job", type="primary", key="chipgeo_submit"):
            config = {
                "data_source": "geo",
                "project_name": geo_accession,
                "local_dir": os.path.join(geo_local_dir, geo_accession),
                "geo_runs": geo_runs_cfg,
                "save_to_lab": geo_save_to_lab,
                "include_homer_tags": geo_include_homer,
                "make_homer_bedgraph": geo_make_homer_bg,
                "bigwig_normalize": geo_bigwig_norm,
                "genome": geo_genome,
                "assay_type": geo_assay_type,
                "cleanup": geo_cleanup,
            }
            job_id = submit_job(config)
            if job_id:
                st.success(f"Job submitted! ID: {job_id}")
                st.info("Processing continues even if you close the browser. Check progress in the Job Monitor tab.")
    else:
        st.warning("First search and select samples from GEO / SRA.")


# =============================================================================
#  Tab 5: Job Monitor
# =============================================================================

with tab_monitor:
    st.subheader("Job Monitor")

    clear_old_directories(JOBS_DIR, date=7)

    auto_refresh = st.checkbox("Auto-refresh (10 sec)", value=False, key="chip_auto_refresh")

    if st.button("Refresh", key="chip_refresh"):
        st.rerun()

    @st.fragment(run_every=10 if auto_refresh else None)
    def _chip_monitor_fragment():
        jobs = get_all_jobs()

        if not jobs:
            st.info("No jobs found.")
        else:
            for job in jobs:
                s = job["status"]
                c = job["config"]
                status_str = s.get("status", "unknown")
                color = STATUS_COLORS.get(status_str, "gray")

                col_id, col_status, col_info = st.columns([2, 2, 4])
                with col_id:
                    project = c.get("project_name", "")
                    source = c.get("data_source", "sftp").upper()
                    label = f"**{project}** [{source}]" if project else f"**Job {job['name']}**"
                    st.markdown(label)
                with col_status:
                    st.markdown(f":{color}[{status_str.upper()}]")
                with col_info:
                    genome_str = c.get("genome", "?")
                    assay_str = ASSAY_LABELS.get(c.get("assay_type", ""), c.get("assay_type", "?"))
                    n_samples = len(c.get("sftp_samples", c.get("oss_samples", [])))
                    st.markdown(f"{genome_str} / {assay_str} / {n_samples} samples")

                progress = s.get("progress_pct", 0) / 100
                st.progress(progress, text=s.get("step", ""))

                with st.expander("Details"):
                    st.markdown(f"**Created:** {c.get('created_at', '?')}")
                    st.markdown(f"**Started:** {s.get('started_at', 'Not yet')}")
                    st.markdown(f"**Finished:** {s.get('finished_at', 'Not yet')}")
                    st.markdown(f"**Data source:** {c.get('data_source', 'sftp')}")
                    st.markdown(f"**Assay type:** {ASSAY_LABELS.get(c.get('assay_type', ''), '?')}")
                    st.markdown(f"**Local dir:** `{c.get('local_dir', '?')}`")

                    if s.get("error"):
                        st.error(f"Error: {s['error']}")

                    log_path = os.path.join(job["dir"], "pipeline.log")
                    if os.path.exists(log_path):
                        if st.button("Show log", key=f"chip_log_{job['name']}"):
                            with open(log_path) as f:
                                lines = f.readlines()
                                tail = lines[-50:] if len(lines) > 50 else lines
                                st.code("".join(tail), language="text")

                    # Only active jobs can be stopped (stop + delete outputs, two-step confirm)
                    if status_str not in ("done", "completed", "error",
                                           "cancelled", "canceled"):
                        confirm_key = f"chip_confirm_stop_{job['name']}"
                        if st.session_state.get(confirm_key):
                            st.warning("Are you sure you want to stop this job and delete its "
                                       "generated files? This cannot be undone.")
                            col_yes, col_no = st.columns(2)
                            with col_yes:
                                if st.button("Yes, stop and delete",
                                             key=f"chip_stop_yes_{job['name']}",
                                             type="primary"):
                                    st.session_state.pop(confirm_key, None)
                                    killed, m = abort_job(job["dir"], delete_files=True)
                                    st.warning(f"Job {job['name']}: {m}")
                                    st.rerun()
                            with col_no:
                                if st.button("Cancel",
                                             key=f"chip_stop_no_{job['name']}"):
                                    st.session_state.pop(confirm_key, None)
                                    st.rerun()
                        else:
                            if st.button("⛔ Stop & delete files",
                                         key=f"chip_stop_{job['name']}",
                                         help="Stop the worker and delete this job's "
                                              "generated files (per sample) and management data."):
                                st.session_state[confirm_key] = True
                                st.rerun()

                    if status_str == "done":
                        import zipfile
                        import io
                        import glob as glob_mod

                        save_to_lab = s.get("save_to_lab", False)

                        # Resolve file paths: filename -> full_path
                        file_map = {}
                        fastp_dir = ""

                        if save_to_lab:
                            base_dir = s.get("results_dir", c.get("local_dir", ""))
                            if base_dir and os.path.isdir(base_dir):
                                st.info(f"Results saved to: `{base_dir}`")
                                bam_dir = os.path.join(base_dir, "trimmed", "STAR_out", "bam")
                                seacr_dir = os.path.join(base_dir, "trimmed", "STAR_out", "seacr_input")
                                star_out_dir = os.path.join(base_dir, "trimmed", "STAR_out")
                                fastp_dir = os.path.join(base_dir, "fastp_reports")
                                if os.path.isdir(bam_dir):
                                    for f in os.listdir(bam_dir):
                                        if f.endswith((".dedup.bam", ".dedup.bam.bai", "_metrics.txt")):
                                            file_map[f] = os.path.join(bam_dir, f)
                                if os.path.isdir(seacr_dir):
                                    for f in os.listdir(seacr_dir):
                                        if f.endswith(".bedgraph"):
                                            file_map[f] = os.path.join(seacr_dir, f)
                                if os.path.isdir(star_out_dir):
                                    for f in os.listdir(star_out_dir):
                                        if f.endswith("Log.final.out"):
                                            file_map[f] = os.path.join(star_out_dir, f)
                        else:
                            results_dir = os.path.join(job["dir"], "results")
                            if os.path.isdir(results_dir):
                                for f in os.listdir(results_dir):
                                    fpath = os.path.join(results_dir, f)
                                    if os.path.isfile(fpath):
                                        file_map[f] = fpath
                                fastp_dir = os.path.join(results_dir, "fastp_reports")

                        if file_map:
                            # Categorize files
                            bam_files = sorted([f for f in file_map if f.endswith(".dedup.bam")])
                            bai_files = sorted([f for f in file_map if f.endswith(".dedup.bam.bai")])
                            metrics_files = sorted([f for f in file_map if f.endswith("_metrics.txt")])
                            bedgraph_files = sorted([f for f in file_map if f.endswith(".bedgraph")])
                            log_files = sorted([f for f in file_map if f.endswith("Log.final.out")])

                            # Create symlinks under static
                            static_dir = os.path.join(
                                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "static", f"chip_{job['name']}",
                            )
                            os.makedirs(static_dir, exist_ok=True)
                            for fname, src_path in file_map.items():
                                dst = os.path.join(static_dir, fname)
                                if os.path.isfile(src_path) and not os.path.exists(dst):
                                    os.symlink(src_path, dst)

                            def static_url(fname):
                                return f"/app/static/chip_{job['name']}/{fname}"

                            def download_all_button(label, file_list, btn_key):
                                """Generate a button that downloads files sequentially via JS"""
                                files_js = json.dumps([
                                    {"name": f, "url": static_url(f)}
                                    for f in file_list
                                ])
                                total_size = sum(
                                    os.path.getsize(file_map[f])
                                    for f in file_list if f in file_map
                                )
                                st.iframe(f"""
                                <button id="btn_{btn_key}" onclick="downloadAll_{btn_key}()" style="
                                    background-color:#ff4b4b; color:white; border:none;
                                    padding:8px 16px; border-radius:6px; cursor:pointer;
                                    font-size:14px; font-weight:500;">
                                    {label} ({format_size(total_size)})
                                </button>
                                <span id="status_{btn_key}" style="margin-left:10px; font-size:13px; color:#666;"></span>
                                <script>
                                async function downloadAll_{btn_key}() {{
                                    const btn = document.getElementById('btn_{btn_key}');
                                    if (btn.disabled) return;
                                    btn.disabled = true;
                                    btn.style.opacity = '0.5';
                                    btn.style.cursor = 'not-allowed';
                                    const files = {files_js};
                                    const status = document.getElementById('status_{btn_key}');
                                    status.textContent = 'If the browser asks for permission to download multiple files, click "Allow".';
                                    await new Promise(r => setTimeout(r, 1000));
                                    for (let i = 0; i < files.length; i++) {{
                                        status.textContent = `Downloading ${{i+1}}/${{files.length}}: ${{files[i].name}}`;
                                        const a = document.createElement('a');
                                        a.href = files[i].url;
                                        a.download = files[i].name;
                                        document.body.appendChild(a);
                                        a.click();
                                        document.body.removeChild(a);
                                        if (i < files.length - 1) {{
                                            await new Promise(r => setTimeout(r, 3000));
                                        }}
                                    }}
                                    status.textContent = `${{files.length}} files queued. Large files (BAM etc.) may take several minutes to complete.`;
                                    btn.disabled = false;
                                    btn.style.opacity = '1';
                                    btn.style.cursor = 'pointer';
                                }}
                                </script>
                                """, height=45)

                            # --- BAM + BAI ---
                            if bam_files:
                                bam_bai = []
                                for f in bam_files:
                                    bam_bai.append(f)
                                    bai = f + ".bai"
                                    if bai in bai_files:
                                        bam_bai.append(bai)
                                st.markdown(f"**BAM + index** ({len(bam_files)} samples)")
                                download_all_button(
                                    f"Download All BAM + BAI",
                                    bam_bai, f"bam_{job['name']}",
                                )
                                with st.expander("Individual downloads"):
                                    for f in bam_files:
                                        size = format_size(os.path.getsize(file_map[f])) if f in file_map else ""
                                        bai_name = f + ".bai"
                                        bai_link = f" | [.bai]({static_url(bai_name)})" if bai_name in bai_files else ""
                                        st.markdown(
                                            f"[{f}]({static_url(f)}) ({size}){bai_link}",
                                            unsafe_allow_html=False,
                                        )

                            # --- bedGraph files ---
                            if bedgraph_files:
                                st.markdown(f"**Fragment bedGraph** ({len(bedgraph_files)} files)")
                                download_all_button(
                                    f"Download All bedGraph",
                                    bedgraph_files, f"bg_{job['name']}",
                                )

                            # --- Dedup metrics (zipped) ---
                            if metrics_files:
                                st.markdown(f"**Dedup metrics** ({len(metrics_files)} files)")
                                buf = io.BytesIO()
                                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                                    for fname in metrics_files:
                                        zf.write(file_map[fname], fname)
                                st.download_button(
                                    f"dedup_metrics.zip ({format_size(buf.tell())})",
                                    data=buf.getvalue(),
                                    file_name="dedup_metrics.zip",
                                    key=f"chip_dl_{job['name']}_metrics_zip",
                                )

                            # --- STAR logs (zipped) ---
                            if log_files:
                                st.markdown(f"**STAR logs** ({len(log_files)} files)")
                                buf = io.BytesIO()
                                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                                    for fname in log_files:
                                        zf.write(file_map[fname], fname)
                                st.download_button(
                                    f"star_logs.zip ({format_size(buf.tell())})",
                                    data=buf.getvalue(),
                                    file_name="star_logs.zip",
                                    key=f"chip_dl_{job['name']}_logs_zip",
                                )

                            # --- fastp reports (HTML only, zipped) ---
                            if fastp_dir and os.path.isdir(fastp_dir):
                                html_files = sorted(
                                    f for f in os.listdir(fastp_dir) if f.endswith(".html")
                                )
                                if html_files:
                                    st.markdown(f"**fastp reports** ({len(html_files)} HTML files)")
                                    buf = io.BytesIO()
                                    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                                        for hf in html_files:
                                            zf.write(os.path.join(fastp_dir, hf), hf)
                                    st.download_button(
                                        f"fastp_reports.zip ({format_size(buf.tell())})",
                                        data=buf.getvalue(),
                                        file_name="fastp_reports.zip",
                                        key=f"chip_dl_{job['name']}_fastp_zip",
                                    )

                st.markdown("---")

    _chip_monitor_fragment()
