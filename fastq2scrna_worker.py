"""
fastq2scrna_worker.py - Cell Ranger scRNA-seq pipeline background worker

Usage:
    python3 fastq2scrna_worker.py /path/to/job_dir

Status transitions:
    queued -> downloading -> renaming -> mkfastq -> cellranger -> copying_results -> done / error
"""

import sys
import os
import json
import time
import logging
import traceback
import subprocess
import paramiko
import re
import shutil
import glob as glob_mod
import zipfile
import requests
from pathlib import Path
from datetime import datetime

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
_HOME = str(Path.home())
CELLRANGER = os.path.join(_HOME, "Programs", "Chromium", "cellranger")
_CELLRANGER_MAJOR = None


def _cellranger_major():
    """Major version of cellranger (--create-bam is required/supported from 8.0)."""
    global _CELLRANGER_MAJOR
    if _CELLRANGER_MAJOR is None:
        try:
            result = subprocess.run([CELLRANGER, "--version"],
                                    capture_output=True, text=True, timeout=60)
            m = re.search(r"(\d+)\.\d+", result.stdout or "")
            _CELLRANGER_MAJOR = int(m.group(1)) if m else 8
        except Exception:
            _CELLRANGER_MAJOR = 8
    return _CELLRANGER_MAJOR


OSSUTIL = os.path.join(_STREAMLIT_DIR, "ossutil")
sys.path.insert(0, _STREAMLIT_DIR)
from alignment_lock import alignment_lock


# =============================================================================
#  Utilities
# =============================================================================

def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    """Atomically update status.json."""
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


# =============================================================================
#  SFTP Download
# =============================================================================

def download_sftp_bcl(config, job_dir, logger):
    """Download a BCL run directory via SFTP (for mkfastq)."""
    sftp_cfg = config["sftp_config"]
    run_dir = config["mkfastq"]["run_dir"]
    local_run_dir = os.path.join(config["work_dir"], "bcl_run", os.path.basename(run_dir))

    # Only treat the run as "already downloaded" if RTAComplete.txt exists.
    # An empty directory (leftover from a failed rsync) triggers a re-download
    # (rsync -a can resume incrementally from a partial download).
    if os.path.isdir(local_run_dir) and os.path.exists(
            os.path.join(local_run_dir, "RTAComplete.txt")):
        logger.info(f"BCL run already exists locally: {local_run_dir}")
        return local_run_dir

    logger.info(f"Downloading BCL run via SFTP: {run_dir}")
    update_status(job_dir, status="downloading", step="Connecting to SFTP...", progress_pct=2)

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(sftp_cfg["host"], username=sftp_cfg["username"], password=sftp_cfg["password"])

    # rsync over SSH for BCL directories (large, many files)
    # Pass the password via the SSHPASS env var instead of argv
    # (keeps it out of ps output and logs)
    cmd = [
        "rsync", "-a", "--info=progress2",
        "-e", "sshpass -e ssh -o StrictHostKeyChecking=no",
        f"{sftp_cfg['username']}@{sftp_cfg['host']}:{run_dir}/",
        local_run_dir + "/",
    ]
    logger.info(f"rsync command: {' '.join(cmd)}")

    os.makedirs(local_run_dir, exist_ok=True)
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=7200,
        env={**os.environ, "SSHPASS": sftp_cfg["password"]},
    )
    if result.returncode != 0:
        raise RuntimeError(f"rsync failed: {result.stderr}")

    ssh.close()
    logger.info(f"BCL download complete: {local_run_dir}")
    return local_run_dir


def download_sftp_files(config, job_dir, logger):
    """Download individual files via SFTP."""
    sftp_cfg = config["sftp_config"]
    files = config["sftp_files"]
    local_dir = os.path.join(config["work_dir"], "fastq")
    os.makedirs(local_dir, exist_ok=True)

    logger.info(f"Downloading {len(files)} files via SFTP")
    update_status(job_dir, status="downloading", step="Connecting to SFTP...", progress_pct=2)

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(sftp_cfg["host"], username=sftp_cfg["username"], password=sftp_cfg["password"])
    sftp = ssh.open_sftp()

    total = len(files)
    for i, f in enumerate(files):
        remote_path = f["path"]
        local_path = os.path.join(local_dir, f["name"])

        # Skip if already exists with same size
        if os.path.exists(local_path):
            try:
                local_size = os.path.getsize(local_path)
                if local_size == f.get("size", 0) and local_size > 0:
                    logger.info(f"  Skip (exists): {f['name']}")
                    continue
            except Exception:
                pass

        pct = int(5 + 15 * i / max(total, 1))
        update_status(job_dir, step=f"Downloading {f['name']} ({i+1}/{total})", progress_pct=pct)
        logger.info(f"  Downloading: {f['name']}")
        sftp.get(remote_path, local_path)

    sftp.close()
    ssh.close()
    logger.info(f"SFTP download complete: {local_dir}")
    return local_dir


def download_dropbox_files(config, job_dir, logger):
    """Download a ZIP from a Dropbox shared link and extract FASTQ files."""
    url = config["dropbox_url"]
    work_dir = config["work_dir"]
    local_dir = os.path.join(work_dir, "fastq")
    os.makedirs(local_dir, exist_ok=True)

    # Convert to direct download link (dl=1)
    dl_url = re.sub(r'[?&]dl=\d', '', url)
    dl_url += ('&' if '?' in dl_url else '?') + 'dl=1'
    zip_path = os.path.join(work_dir, "dropbox_download.zip")

    # Check if already downloaded
    expected_size = config.get("dropbox_zip_size", 0)
    if (os.path.exists(zip_path) and expected_size > 0
            and os.path.getsize(zip_path) == expected_size):
        logger.info("ZIP already downloaded, skipping download")
    else:
        update_status(job_dir, status="downloading",
                      step="Downloading from Dropbox...", progress_pct=2)
        logger.info(f"Downloading from Dropbox: {url}")

        with requests.get(dl_url, stream=True, allow_redirects=True, timeout=30) as r:
            r.raise_for_status()
            total = int(r.headers.get('content-length', 0))
            downloaded = 0
            with open(zip_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(2 + 13 * downloaded / total)  # 2-15%
                            step_msg = (f"Downloading from Dropbox... "
                                        f"{downloaded / 1e9:.1f}/{total / 1e9:.1f} GB")
                            update_status(job_dir, step=step_msg, progress_pct=pct)

        logger.info(f"Download complete: {zip_path} ({os.path.getsize(zip_path)} bytes)")

    # Extract FASTQ files from ZIP (flatten directory structure)
    update_status(job_dir, step="Extracting ZIP...", progress_pct=16)
    logger.info("Extracting FASTQ files from ZIP...")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        members = [m for m in zf.namelist()
                   if m.lower().endswith(('.fastq.gz', '.fq.gz'))
                   and not os.path.basename(m).startswith('.')]
        total_m = len(members)
        logger.info(f"  Found {total_m} FASTQ files in ZIP")

        for i, member in enumerate(members):
            fname = os.path.basename(member)
            dest = os.path.join(local_dir, fname)
            if not os.path.exists(dest):
                with zf.open(member) as src, open(dest, 'wb') as dst:
                    shutil.copyfileobj(src, dst)
                logger.info(f"  Extracted: {fname}")
            else:
                logger.info(f"  Skip (exists): {fname}")
            pct = int(16 + 4 * (i + 1) / max(total_m, 1))  # 16-20%
            update_status(job_dir, step=f"Extracting {fname} ({i+1}/{total_m})",
                          progress_pct=pct)

    # Remove ZIP to save disk space
    try:
        os.remove(zip_path)
        logger.info("Removed ZIP file to save disk space")
    except Exception as e:
        logger.warning(f"Failed to remove ZIP: {e}")

    logger.info(f"Dropbox download + extract complete: {local_dir}")
    return local_dir


def download_gdrive_files(config, job_dir, logger):
    """Download files from a Google Drive shared folder."""
    import gdown

    url = config["gdrive_url"]
    work_dir = config["work_dir"]
    local_dir = os.path.join(work_dir, "fastq")
    os.makedirs(local_dir, exist_ok=True)

    update_status(job_dir, status="downloading",
                  step="Downloading from Google Drive...", progress_pct=2)
    logger.info(f"Downloading from Google Drive: {url}")

    # Download entire folder via gdown
    try:
        downloaded_files = gdown.download_folder(
            url=url,
            output=local_dir,
            quiet=False,
            remaining_ok=True,
        )
        if downloaded_files is None:
            raise RuntimeError("gdown returned None — URL may be invalid or access denied")
        logger.info(f"gdown downloaded {len(downloaded_files)} files")
    except Exception as e:
        logger.error(f"gdown folder download failed: {e}")
        # If folder download fails, raise the error
        raise

    update_status(job_dir, step="Organizing downloaded files...", progress_pct=16)

    # Collect FASTQ files from downloaded content (including subdirectories)
    # gdown preserves folder structure, so flatten it
    fastq_count = 0
    for root, dirs, files in os.walk(local_dir):
        for fname in files:
            if fname.lower().endswith(('.fastq.gz', '.fq.gz')):
                src = os.path.join(root, fname)
                dest = os.path.join(local_dir, fname)
                if src != dest:
                    if not os.path.exists(dest):
                        shutil.move(src, dest)
                        logger.info(f"  Moved: {fname}")
                    else:
                        logger.info(f"  Skip (exists): {fname}")
                fastq_count += 1

    # Remove empty subdirectories
    for root, dirs, files in os.walk(local_dir, topdown=False):
        if root != local_dir and not os.listdir(root):
            os.rmdir(root)

    logger.info(f"Google Drive download complete: {local_dir} ({fastq_count} FASTQ files)")
    return local_dir


def download_oss_files(config, job_dir, logger):
    """Download files from Alibaba Cloud OSS."""
    files = config["oss_files"]
    local_dir = os.path.join(config["work_dir"], "fastq")
    os.makedirs(local_dir, exist_ok=True)

    total = len(files)
    logger.info(f"Downloading {total} files from OSS")

    for i, f in enumerate(files):
        local_path = os.path.join(local_dir, f["name"])

        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            logger.info(f"  Skip (exists): {f['name']}")
            continue

        pct = int(5 + 15 * i / max(total, 1))
        update_status(job_dir, step=f"Downloading {f['name']} ({i+1}/{total})", progress_pct=pct)
        logger.info(f"  Downloading: {f['name']}")

        cmd = [
            OSSUTIL, "cp", f["path"], local_path,
            "-i", config["oss_access_key_id"],
            "-k", config["oss_access_key_secret"],
            "-e", config["oss_endpoint"],
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            raise RuntimeError(f"ossutil download failed for {f['name']}: {result.stderr}")

    # MD5 verification
    try:
        parent_path = os.path.dirname(files[0]["path"].rstrip("/"))
        md5_oss_path = parent_path + "/md5.md5"
        md5_local = os.path.join(local_dir, "md5.md5")
        cmd = [
            OSSUTIL, "cp", md5_oss_path, md5_local,
            "-i", config["oss_access_key_id"],
            "-k", config["oss_access_key_secret"],
            "-e", config["oss_endpoint"],
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0 and os.path.isfile(md5_local):
            logger.info("Running MD5 verification...")
            result = subprocess.run(["md5sum", "-c", "md5.md5"],
                                    capture_output=True, text=True, cwd=local_dir)
            if result.returncode == 0:
                logger.info("MD5 verification passed")
            else:
                logger.warning(f"MD5 verification failed: {result.stdout}")
    except Exception as e:
        logger.info(f"MD5 verification skipped: {e}")

    logger.info(f"OSS download complete: {local_dir}")
    return local_dir


# =============================================================================
#  GEO / SRA Download
# =============================================================================

def _find_tool(name):
    """Resolve sra-tools binaries etc. (PATH, then ~/Programs/NGStools)."""
    return shutil.which(name) or os.path.join(_HOME, "Programs", "NGStools", name)


def _wget_resume(url, dest, expected_bytes, job_dir, label, logger):
    """Resumable download with wget -c. Reports progress to status.json every 5 s."""
    proc = subprocess.Popen(
        ["wget", "-c", "-q", "--tries=3", "--retry-connrefused",
         "--timeout=60", "-O", dest, url],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    while proc.poll() is None:
        time.sleep(5)
        try:
            done_gb = os.path.getsize(dest) / 1e9
        except OSError:
            done_gb = 0.0
        if expected_bytes:
            update_status(job_dir, step=f"GEO: {label} {done_gb:.1f}/{expected_bytes/1e9:.1f} GB")
        else:
            update_status(job_dir, step=f"GEO: {label} {done_gb:.1f} GB")
    if proc.returncode != 0:
        stderr = (proc.stderr.read() or "")[-500:]
        raise RuntimeError(f"wget failed for {url}: {stderr}")


def _fetch_ena_run(run, run_tmp, job_dir, label, logger):
    """Download fastq.gz files already split into _1/_2 (_3) directly from ENA."""
    urls = [u for u in run.get("ena_urls", []) if re.search(r"_\d\.fastq\.gz$", u)]
    sizes = run.get("ena_bytes", [])
    size_map = dict(zip(run.get("ena_urls", []), sizes)) if len(sizes) == len(run.get("ena_urls", [])) else {}
    files = []
    for url in urls:
        dest = os.path.join(run_tmp, os.path.basename(url))
        logger.info(f"  ENA download: {url}")
        _wget_resume(url, dest, size_map.get(url), job_dir,
                     f"{label} {os.path.basename(url)}", logger)
        files.append(dest)
    return files


def _dump_sra_run(srr, sra_dir, run_tmp, threads, job_dir, label, logger):
    """Recover fastq from SRA via prefetch + fasterq-dump.

    For 10x data the barcode read (R1) is treated as technical, so
    --include-technical is required. File order is not deterministic, so the
    caller classifies files by read length (classify_read_files).
    """
    dump_dir = os.path.join(run_tmp, "dump")
    os.makedirs(dump_dir, exist_ok=True)

    spot_limit = os.getenv("METIS_GEO_SPOT_LIMIT")
    if spot_limit:
        # Test mode: only the first N spots (no prefetch needed; fastq-dump
        # includes technical reads by default)
        update_status(job_dir, step=f"GEO: {label} fastq-dump (first {spot_limit} spots)...")
        logger.info(f"  fastq-dump -X {spot_limit} (test mode): {srr}")
        result = subprocess.run(
            [_find_tool("fastq-dump"), "-X", str(spot_limit), "--split-files",
             "--gzip", "-O", dump_dir, srr],
            capture_output=True, text=True, timeout=7200,
        )
        if result.returncode != 0:
            raise RuntimeError(f"fastq-dump failed for {srr}: {result.stderr[-500:]}")
    else:
        os.makedirs(sra_dir, exist_ok=True)
        update_status(job_dir, step=f"GEO: {label} prefetch (fetching SRA)...")
        logger.info(f"  prefetch: {srr}")
        for attempt in (1, 2):
            result = subprocess.run(
                [_find_tool("prefetch"), srr, "--max-size", "u", "-O", sra_dir],
                capture_output=True, text=True, timeout=4 * 3600,
            )
            if result.returncode == 0:
                break
            logger.warning(f"  prefetch attempt {attempt} failed for {srr}: {result.stderr[-300:]}")
            time.sleep(10)
        else:
            raise RuntimeError(f"prefetch failed for {srr}: {result.stderr[-500:]}")

        update_status(job_dir, step=f"GEO: {label} fasterq-dump (extracting fastq)...")
        logger.info(f"  fasterq-dump: {srr}")
        result = subprocess.run(
            [_find_tool("fasterq-dump"), "--split-files", "--include-technical",
             "-e", str(threads), "-t", run_tmp, "-O", dump_dir,
             os.path.join(sra_dir, srr)],
            capture_output=True, text=True, timeout=8 * 3600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"fasterq-dump failed for {srr}: {result.stderr[-500:]}")

    files = sorted(glob_mod.glob(os.path.join(dump_dir, "*.fastq*")))
    if len(files) < 2:
        raise RuntimeError(
            f"{srr}: only {len(files)} fastq file(s) were dumped "
            f"(cannot split into R1/R2): {[os.path.basename(f) for f in files]}"
        )
    return files


def _gzip_file(path, threads, logger):
    """Compress with pigz (or gzip if unavailable) and return the .gz path."""
    pigz = shutil.which("pigz")
    if pigz:
        cmd = [pigz, "-p", str(min(threads, 8)), path]
    else:
        cmd = ["gzip", path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=4 * 3600)
    if result.returncode != 0:
        raise RuntimeError(f"gzip failed for {path}: {result.stderr[-300:]}")
    return path + ".gz"


def download_geo_runs(config, job_dir, logger):
    """Download runs from GEO/SRA and produce Cell Ranger-named fastq files.

    If ENA hosts R1/R2-split fastq files, download them directly with wget;
    otherwise recover them via prefetch + fasterq-dump --include-technical.
    Multiple runs per GSM are split into lanes (L001, L002, ...).
    """
    from geo_sra_utils import classify_read_files

    geo = config["geo_runs"]
    work_dir = config["work_dir"]
    fastq_dir = os.path.join(work_dir, "fastq")
    sra_dir = os.path.join(work_dir, "sra_cache")
    tmp_root = os.path.join(work_dir, "geo_tmp")
    os.makedirs(fastq_dir, exist_ok=True)
    threads = min(16, int(config.get("localcores") or 16))

    runs_flat = []
    for sample in geo["samples"]:
        for lane, run in enumerate(sorted(sample["runs"], key=lambda r: r["srr"]), 1):
            runs_flat.append((sample, lane, run))
    total = len(runs_flat)
    logger.info(f"GEO/SRA download: {geo.get('accession')} — {total} runs, {len(geo['samples'])} samples")

    spot_limit = os.getenv("METIS_GEO_SPOT_LIMIT")

    for i, (sample, lane, run) in enumerate(runs_flat):
        name = sample["sample_name"]
        srr = run["srr"]
        label = f"{srr} ({i + 1}/{total})"
        targets = {
            r: os.path.join(fastq_dir, f"{name}_S1_L{lane:03d}_{r}_001.fastq.gz")
            for r in ("R1", "R2")
        }

        # Resume: skip lanes that are already complete
        if all(os.path.exists(t) and os.path.getsize(t) > 0 for t in targets.values()):
            logger.info(f"  Skip (exists): {srr} -> {name} L{lane:03d}")
            continue

        pct = int(2 + 36 * i / max(total, 1))
        update_status(job_dir, status="downloading",
                      step=f"GEO: downloading {label}...", progress_pct=pct)

        run_tmp = os.path.join(tmp_root, srr)
        shutil.rmtree(run_tmp, ignore_errors=True)  # Remove partial leftovers from a previous attempt
        os.makedirs(run_tmp, exist_ok=True)

        ena_split = [u for u in run.get("ena_urls", []) if re.search(r"_\d\.fastq\.gz$", u)]
        if len(ena_split) >= 2 and not spot_limit:
            files = _fetch_ena_run(run, run_tmp, job_dir, label, logger)
        else:
            files = _dump_sra_run(srr, sra_dir, run_tmp, threads, job_dir, label, logger)

        # Classify R1 (barcode) / R2 (cDNA) / I1 / I2 by read length
        cls = classify_read_files(files)
        logger.info(
            f"  Read classification {srr}: "
            + ", ".join(
                f"{k}={os.path.basename(cls[k])} ({cls['lengths'][cls[k]]}bp)"
                for k in ("R1", "R2", "I1", "I2") if cls.get(k)
            )
        )

        update_status(job_dir, step=f"GEO: {label} compressing/placing...")
        for read in ("R1", "R2"):
            src = cls[read]
            if not src.endswith(".gz"):
                src = _gzip_file(src, threads, logger)
            os.replace(src, targets[read])
        logger.info(f"  {srr} -> {os.path.basename(targets['R1'])}, {os.path.basename(targets['R2'])}")

        # Cleanup (I1/I2 are not needed by Cell Ranger, so discard them)
        shutil.rmtree(run_tmp, ignore_errors=True)
        shutil.rmtree(os.path.join(sra_dir, srr), ignore_errors=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    shutil.rmtree(sra_dir, ignore_errors=True)
    update_status(job_dir, step="GEO/SRA download complete", progress_pct=38)
    logger.info(f"GEO/SRA download complete: {fastq_dir}")
    return fastq_dir


def run_geo_count_pipeline(config, job_dir, logger):
    """GEO count mode: per-sample DL -> count -> copy results -> delete.

    Downloading all samples at once would exhaust disk space, so peak usage
    is limited to one sample at most (DL + dump temp + pipestance).
    Per-sample resume: completed samples are recorded via markers in
    work_dir/geo_done/ and skipped on resubmission.
    """
    geo = config["geo_runs"]
    work_dir = config["work_dir"]
    fastq_dir = os.path.join(work_dir, "fastq")
    done_dir = os.path.join(work_dir, "geo_done")
    os.makedirs(done_dir, exist_ok=True)

    samples = geo["samples"]
    total = len(samples)
    all_web_summaries = list(load_prev_web_summaries(job_dir))
    failed = []

    # Write the LLM analysis plan/warnings into the results folder
    # (records the context of the reanalysis)
    llm_plan = geo.get("llm_plan") or {}
    scala_dest = config.get("scala_dest")
    if scala_dest:
        try:
            # The UI passes a new subfolder without creating it (lazy creation)
            os.makedirs(scala_dest, exist_ok=True)
            plan_path = os.path.join(
                scala_dest, f"{geo.get('accession', 'GEO')}_ANALYSIS_PLAN.md")
            with open(plan_path, "w") as f:
                f.write(f"# {geo.get('accession', '')} reanalysis notes\n\n")
                f.write(f"Retrieved: {now_iso()}\n\n")
                if llm_plan.get("plan"):
                    f.write("## Analysis plan (LLM)\n" + llm_plan["plan"] + "\n\n")
                if llm_plan.get("warnings"):
                    f.write("## Warnings (LLM)\n")
                    for w in llm_plan["warnings"]:
                        f.write(f"- {w}\n")
                    f.write("\n")
                excl = llm_plan.get("excluded") or {}
                if excl:
                    f.write("## Excluded samples\n")
                    for k, v in excl.items():
                        f.write(f"- {k}: {v}\n")
                    f.write("\n")
                f.write("## Analyzed samples\n")
                for s in samples:
                    f.write(
                        f"- {s['sample_name']} ({s['gsm']} {s.get('title', '')}): "
                        + ", ".join(r["srr"] for r in s["runs"]) + "\n"
                    )
            logger.info(f"Analysis plan written: {plan_path}")
        except OSError as e:
            logger.warning(f"ANALYSIS_PLAN.md write failed: {e}")

    for i, sample in enumerate(samples):
        name = sample["sample_name"]
        marker = os.path.join(done_dir, f"{name}.done")
        if os.path.exists(marker):
            logger.info(f"=== GEO sample {i+1}/{total}: {name} — already done, skip ===")
            continue

        logger.info(f"=== GEO sample {i+1}/{total}: {name} ===")
        update_status(job_dir, geo_sample_progress=f"{i+1}/{total} ({name})")
        try:
            # 1. Download only this sample's runs
            sub_config = dict(config)
            sub_config["geo_runs"] = {**geo, "samples": [sample]}
            download_geo_runs(sub_config, job_dir, logger)

            # 2. cellranger count
            config["count"] = {
                "sample_name": name,
                "id": name,
                "fastqs_dir": fastq_dir,
            }
            out_dir = run_cellranger_count(config, fastq_dir, job_dir, logger)

            # 3. annotate (only if configured)
            annotate_dirs = []
            if config.get("run_annotate"):
                annotate_out = run_cellranger_annotate(out_dir, config, job_dir, logger)
                if annotate_out:
                    annotate_dirs.append(annotate_out)

            # 4. Copy results to SCALA
            ws = copy_results_to_scala(config, [out_dir], job_dir, logger,
                                       annotate_dirs=annotate_dirs)
            all_web_summaries.extend(ws or [])
            update_status(job_dir, web_summaries=all_web_summaries)

            # 5. Remove intermediates (this sample's fastq and pipestance)
            for f in glob_mod.glob(os.path.join(fastq_dir, f"{name}_S1_*")):
                os.remove(f)
            shutil.rmtree(out_dir, ignore_errors=True)
            for ad in annotate_dirs:
                shutil.rmtree(ad, ignore_errors=True)
            with open(marker, "w") as f:
                f.write(now_iso())
            logger.info(f"=== Sample {name} complete, intermediates cleaned ===")

        except Exception as e:
            logger.error(f"Sample {name} failed: {e}")
            logger.error(traceback.format_exc())
            failed.append(name)
            update_status(job_dir, geo_failed_samples=failed)
            # Clean up leftovers of the failed sample and move on to the next
            for f in glob_mod.glob(os.path.join(fastq_dir, f"{name}_S1_*")):
                try:
                    os.remove(f)
                except OSError:
                    pass

    if failed and len(failed) == total:
        raise RuntimeError(f"All samples failed: {', '.join(failed)}")
    if failed:
        logger.warning(f"Some samples failed: {', '.join(failed)}")
    return all_web_summaries


def load_prev_web_summaries(job_dir):
    """Carry over web_summaries from previous runs on resubmission."""
    try:
        with open(os.path.join(job_dir, "status.json")) as f:
            return json.load(f).get("web_summaries", []) or []
    except Exception:
        return []


# =============================================================================
#  FASTQ Rename
# =============================================================================

def rename_fastq_files(config, fastq_dir, job_dir, logger):
    """Rename Azenta-format FASTQ files to Cell Ranger naming convention."""
    rename_cfg = config.get("rename", {})
    if not rename_cfg.get("enabled"):
        return

    mapping = rename_cfg.get("mapping", {})
    if not mapping:
        logger.info("No rename mapping provided, skipping")
        return

    update_status(job_dir, status="renaming", step="Renaming FASTQ files...", progress_pct=22)
    logger.info(f"Renaming {len(mapping)} files")

    for old_name, new_name in mapping.items():
        old_path = os.path.join(fastq_dir, old_name)
        new_path = os.path.join(fastq_dir, new_name)
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
            logger.info(f"  {old_name} -> {new_name}")
        else:
            logger.warning(f"  File not found: {old_name}")


_CELLRANGER_FASTQ_RE = re.compile(r'.+_S\d+_L\d{3}_[RI]\d_\d{3}\.fastq\.gz$')


def rename_with_llm_worker(fastq_dir, job_dir, logger):
    """Use an LLM to determine rename mapping and rename extracted FASTQ files
    to Cell Ranger naming convention."""
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_STREAMLIT_DIR, ".env"))

    import anthropic

    filenames = sorted([f for f in os.listdir(fastq_dir)
                        if f.endswith(('.fastq.gz', '.fq.gz'))])

    if not filenames:
        logger.info("No FASTQ files found, skip LLM rename")
        return

    # Skip if already in Cell Ranger format
    if all(_CELLRANGER_FASTQ_RE.match(f) for f in filenames):
        logger.info("Files already in Cell Ranger format, skip rename")
        return

    update_status(job_dir, status="renaming",
                  step="LLM determining rename pattern...", progress_pct=21)
    logger.info(f"LLM rename: {len(filenames)} files to process")

    file_list = "\n".join(filenames)
    prompt = f"""Please rename the following FASTQ files to the format required by Cell Ranger.

## Cell Ranger FASTQ file naming convention (required)

```
{{SampleName}}_S1_L001_R{{Read}}_001.fastq.gz
```

Field descriptions:
- **SampleName**: Sample name. Preserve the sample-identifying portion of the original filename.
  This name will be used as the fastq_id in cellranger multi, so use a meaningful name.
- **S1**: Sample number. Always use S1.
- **L001**: Lane number. Always normalize to L001.
- **R1 / R2**: Read 1 or Read 2. Determine from the original filename.
  - "1", "R1", "_1." -> R1
  - "2", "R2", "_2." -> R2
- **001**: Chunk number. Always 001.
- Extension must be **.fastq.gz** (convert .fq.gz -> .fastq.gz)

## Files to rename

```
{file_list}
```

## Output format

Return the following JSON format. Return **only JSON**:

```json
{{
  "mapping": {{
    "original_filename1": "new_filename1",
    "original_filename2": "new_filename2"
  }},
  "detected_pattern": "One-line description of the detected filename pattern"
}}
```

Notes:
- Paired R1 and R2 files must share the same SampleName
- R1/R2 of the same sample must use the same SampleName
- Provide mappings for all files
"""

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set, cannot perform LLM rename")

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    # claude-sonnet-5 defaults to adaptive thinking, so content[0] may be a
    # ThinkingBlock — join only the text blocks
    text = "".join(b.text for b in response.content if b.type == "text")

    # Extract JSON
    json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if json_match:
        result = json.loads(json_match.group(1))
    else:
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
        else:
            raise RuntimeError("LLM rename: could not extract JSON from response")

    mapping = result.get("mapping", {})
    pattern_desc = result.get("detected_pattern", "")
    logger.info(f"LLM detected pattern: {pattern_desc}")
    logger.info(f"LLM rename mapping: {len(mapping)} files")

    # Validation
    invalid = [v for v in mapping.values() if not _CELLRANGER_FASTQ_RE.match(v)]
    if invalid:
        logger.warning(f"Some renamed files don't match Cell Ranger format: {invalid[:3]}")

    # Execute rename
    update_status(job_dir, step="Renaming FASTQ files...", progress_pct=22)
    renamed = 0
    for old_name, new_name in mapping.items():
        old_path = os.path.join(fastq_dir, old_name)
        new_path = os.path.join(fastq_dir, new_name)
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
            logger.info(f"  {old_name} -> {new_name}")
            renamed += 1
        else:
            logger.warning(f"  File not found: {old_name}")

    logger.info(f"LLM rename complete: {renamed}/{len(mapping)} files renamed")


# =============================================================================
#  cellranger mkfastq
# =============================================================================

def _resolve_flowcell_subdir(fastq_path, logger):
    """Auto-detect the flowcell ID subdirectory within mkfastq output.

    cellranger mkfastq outputs FASTQs to fastq_path/{FLOWCELL_ID}/.
    cellranger multi [libraries] fastqs requires the path including the flowcell ID.
    """
    if not os.path.isdir(fastq_path):
        return fastq_path
    subdirs = [d for d in os.listdir(fastq_path)
               if os.path.isdir(os.path.join(fastq_path, d))]
    if len(subdirs) == 1:
        resolved = os.path.join(fastq_path, subdirs[0])
        logger.info(f"  Flowcell subdir detected: {subdirs[0]} -> {resolved}")
        return resolved
    elif len(subdirs) > 1:
        logger.warning(f"  Multiple subdirs in fastq_path: {subdirs}, using parent")
    return fastq_path


def run_mkfastq(config, job_dir, logger):
    """Run cellranger mkfastq."""
    mkfastq_cfg = config["mkfastq"]
    run_dir = mkfastq_cfg.get("local_run_dir", mkfastq_cfg["run_dir"])
    work_dir = config["work_dir"]
    localcores = mkfastq_cfg.get("localcores", 128)

    update_status(job_dir, status="mkfastq", step="Running cellranger mkfastq...", progress_pct=25)

    # Resume: do not rerun mkfastq if its outputs already exist
    # (a leftover pipestance dir makes cellranger fail with "already exists",
    #  so reuse completed mkfastq output on job resubmission)
    _cmo_sheet = mkfastq_cfg.get("cmo_sample_sheet", "").strip()
    _cmo_needed = bool(_cmo_sheet and len(_cmo_sheet.split("\n")) > 1)
    _gex_out = os.path.join(work_dir, "mkfastq_gex", "outs", "fastq_path")
    _cmo_out = os.path.join(work_dir, "mkfastq_cmo", "outs", "fastq_path")
    if os.path.isdir(_gex_out) and (not _cmo_needed or os.path.isdir(_cmo_out)):
        logger.info("mkfastq outputs already exist — skipping mkfastq (resume)")
        gex_fastq_dir = _resolve_flowcell_subdir(_gex_out, logger)
        cmo_fastq_dir = _resolve_flowcell_subdir(_cmo_out, logger) if _cmo_needed else None
        return gex_fastq_dir, cmo_fastq_dir

    # Write GEX sample sheet
    gex_sheet_path = os.path.join(work_dir, "gex_sample_sheet.csv")
    with open(gex_sheet_path, "w") as f:
        f.write(mkfastq_cfg["gex_sample_sheet"])

    # mkfastq command
    mkfastq_id = "mkfastq_gex"
    cmd = [
        CELLRANGER, "mkfastq",
        f"--id={mkfastq_id}",
        f"--run={run_dir}",
        f"--csv={gex_sheet_path}",
        f"--localcores={localcores}",
    ]

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=work_dir, timeout=86400)
    logger.info(f"mkfastq stdout:\n{result.stdout[-2000:]}")
    if result.returncode != 0:
        logger.error(f"mkfastq stderr:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"cellranger mkfastq failed (exit {result.returncode})")

    gex_fastq_dir = os.path.join(work_dir, mkfastq_id, "outs", "fastq_path")
    gex_fastq_dir = _resolve_flowcell_subdir(gex_fastq_dir, logger)
    logger.info(f"GEX FASTQ output: {gex_fastq_dir}")

    # CMO mkfastq (if needed)
    cmo_fastq_dir = None
    cmo_sheet = mkfastq_cfg.get("cmo_sample_sheet", "").strip()
    if cmo_sheet and len(cmo_sheet.split("\n")) > 1:
        update_status(job_dir, step="Running cellranger mkfastq (CMO)...", progress_pct=35)

        cmo_sheet_path = os.path.join(work_dir, "cmo_sample_sheet.csv")
        with open(cmo_sheet_path, "w") as f:
            f.write(cmo_sheet)

        cmo_mkfastq_id = "mkfastq_cmo"
        cmd = [
            CELLRANGER, "mkfastq",
            f"--id={cmo_mkfastq_id}",
            f"--run={run_dir}",
            f"--csv={cmo_sheet_path}",
            f"--localcores={localcores}",
        ]

        logger.info(f"Running CMO mkfastq: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=work_dir, timeout=86400)
        logger.info(f"CMO mkfastq stdout:\n{result.stdout[-2000:]}")
        if result.returncode != 0:
            logger.error(f"CMO mkfastq stderr:\n{result.stderr[-2000:]}")
            raise RuntimeError(f"cellranger mkfastq (CMO) failed (exit {result.returncode})")

        cmo_fastq_dir = os.path.join(work_dir, cmo_mkfastq_id, "outs", "fastq_path")
        cmo_fastq_dir = _resolve_flowcell_subdir(cmo_fastq_dir, logger)
        logger.info(f"CMO FASTQ output: {cmo_fastq_dir}")

    return gex_fastq_dir, cmo_fastq_dir


# =============================================================================
#  cellranger count
# =============================================================================

def run_cellranger_count(config, fastq_dir, job_dir, logger):
    """Run cellranger count."""
    count_cfg = config["count"]
    sample_name = count_cfg["sample_name"]
    run_id = count_cfg.get("id", sample_name)
    fastqs = count_cfg.get("fastqs_dir") or fastq_dir
    reference = config["reference"]
    work_dir = config["work_dir"]
    localcores = config.get("localcores", 64)
    localmem = config.get("localmem", 128)

    # Remove existing pipestance if present (leftover from previous failed run)
    pipestance_dir = os.path.join(work_dir, run_id)
    if os.path.exists(pipestance_dir):
        logger.info(f"Removing existing pipestance: {pipestance_dir}")
        shutil.rmtree(pipestance_dir)

    update_status(job_dir, status="cellranger",
                  step=f"Waiting for alignment slot (cellranger count)...", progress_pct=40)

    cmd = [
        CELLRANGER, "count",
        f"--id={run_id}",
        f"--fastqs={fastqs}",
        f"--sample={sample_name}",
        f"--transcriptome={reference}",
        f"--localcores={localcores}",
        f"--localmem={localmem}",
    ]
    # cellranger 8+ requires --create-bam; 7.x does not support it (use --no-bam)
    if _cellranger_major() >= 8:
        cmd.append(f"--create-bam={'true' if config.get('create_bam') else 'false'}")
    elif not config.get("create_bam"):
        cmd.append("--no-bam")

    logger.info(f"Running: {' '.join(cmd)}")

    with alignment_lock(job_dir, update_status, logger):
        update_status(job_dir,
                      step=f"Running cellranger count ({sample_name})...", progress_pct=40)

        # Stream output and parse progress
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=work_dir,
        )

        for line in process.stdout:
            logger.info(line.rstrip())
            # Parse Cell Ranger progress from stdout
            pct = _parse_cellranger_progress(line)
            if pct is not None:
                update_status(job_dir, progress_pct=int(40 + pct * 0.5),
                              step=f"cellranger count ({sample_name}): {pct}%")

        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"cellranger count failed (exit {process.returncode})")

    logger.info(f"cellranger count complete: {run_id}")
    return os.path.join(work_dir, run_id)


# =============================================================================
#  cellranger multi
# =============================================================================

def run_cellranger_multi(multi_config, config, fastq_dir, job_dir, logger):
    """Run cellranger multi."""
    run_id = multi_config["id"]
    work_dir = config["work_dir"]

    # Remove an existing pipestance if present (leftover from a previous
    # failure; cellranger refuses to start if the --id directory exists)
    _pipestance = os.path.join(work_dir, run_id)
    if os.path.exists(_pipestance):
        logger.info(f"Removing existing pipestance: {_pipestance}")
        shutil.rmtree(_pipestance)
    reference = config["reference"]
    localcores = config.get("localcores", 64)
    localmem = config.get("localmem", 128)

    update_status(job_dir, status="cellranger",
                  step=f"Waiting for alignment slot (cellranger multi)...", progress_pct=40)

    # Generate and write multi.csv
    multi_csv_content = multi_config["multi_csv_content"]
    multi_csv_path = os.path.join(work_dir, f"multi_{run_id}.csv")
    with open(multi_csv_path, "w") as f:
        f.write(multi_csv_content)

    logger.info(f"multi.csv ({run_id}):\n{multi_csv_content}")

    cmd = [
        CELLRANGER, "multi",
        f"--id={run_id}",
        f"--csv={multi_csv_path}",
        f"--localcores={localcores}",
        f"--localmem={localmem}",
    ]

    # Remove existing pipestance if present (leftover from previous failed run)
    pipestance_dir = os.path.join(work_dir, run_id)
    if os.path.exists(pipestance_dir):
        logger.info(f"Removing existing pipestance: {pipestance_dir}")
        shutil.rmtree(pipestance_dir)

    logger.info(f"Running: {' '.join(cmd)}")

    with alignment_lock(job_dir, update_status, logger):
        update_status(job_dir,
                      step=f"Running cellranger multi ({run_id})...", progress_pct=40)

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=work_dir,
        )

        for line in process.stdout:
            logger.info(line.rstrip())
            pct = _parse_cellranger_progress(line)
            if pct is not None:
                update_status(job_dir, progress_pct=int(40 + pct * 0.5),
                              step=f"cellranger multi ({run_id}): {pct}%")

        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"cellranger multi ({run_id}) failed (exit {process.returncode})")

    logger.info(f"cellranger multi complete: {run_id}")
    return os.path.join(work_dir, run_id)


def _parse_cellranger_progress(line):
    """Parse progress percentage from Cell Ranger stdout.

    Cell Ranger outputs lines like:
        "(80%) [runtime=xxx, mem=xxx]"
    """
    m = re.search(r'\((\d+)%\)', line)
    if m:
        return int(m.group(1))
    return None


def build_multi_csv_for_worker(multi_cfg, config, gex_fastqs, cmo_fastqs):
    """Generate multi.csv content from multi-mode configuration (worker side).

    Builds the CSV sections: [gene-expression], [libraries], [samples].
    Handles cmo-set definitions and fastqs directory resolution.
    """
    reference = config["reference"]
    create_bam = config.get("create_bam", True)

    lines = []

    # [gene-expression]
    lines.append("[gene-expression]")
    lines.append(f"reference,{reference}")

    # cmo-set -- hashtag/CMO definitions (only those used in GEM wells)
    hashtags = multi_cfg.get("hashtags", [])
    if hashtags:
        # Extract needed hashtag IDs from samples' cmo_ids
        _samples = multi_cfg.get("samples", [])
        _needed_ids = set()
        for _s in _samples:
            _cids = _s.get("cmo_ids", [])
            if isinstance(_cids, str):
                _needed_ids.update(_cids.split("|"))
            else:
                _needed_ids.update(_cids)
        if _needed_ids:
            hashtags = [h for h in hashtags if h["id"] in _needed_ids]
        # Write cmo-set CSV
        cmo_set_dir = os.path.join(config["work_dir"], "cmo_sets")
        os.makedirs(cmo_set_dir, exist_ok=True)
        cmo_set_path = os.path.join(cmo_set_dir, f"cmo_set_{multi_cfg.get('id', 'default')}.csv")
        with open(cmo_set_path, "w") as f:
            f.write("id,name,read,pattern,sequence,feature_type\n")
            for h in hashtags:
                f.write(f"{h['id']},{h['name']},{h['read']},{h['pattern']},{h['sequence']},{h['feature_type']}\n")

        lines.append(f"cmo-set,{cmo_set_path}")

    # cellranger 8+ uses the create-bam key; 7.x does not support it
    # (BAM is generated by default; suppress with no-bam)
    if _cellranger_major() >= 8:
        lines.append(f"create-bam,{'true' if create_bam else 'false'}")
    elif not create_bam:
        lines.append("no-bam,true")
    lines.append("")

    # [libraries]
    lines.append("[libraries]")
    lines.append("fastq_id,fastqs,feature_types")
    for lib in multi_cfg.get("libraries", []):
        # Resolve fastqs directory
        fastqs = lib["fastqs"]
        if fastqs == "" or fastqs == "(auto)":
            if lib["feature_types"] == "Gene Expression":
                fastqs = gex_fastqs
            else:
                fastqs = cmo_fastqs or gex_fastqs
        # Multiple directories (comma-separated) need separate rows
        # (to avoid conflict with CSV column delimiter)
        # Only use directories that contain files matching the fastq_id
        fq_id = lib["fastq_id"]
        _added = False
        for fq_dir in fastqs.split(","):
            fq_dir = fq_dir.strip()
            if not fq_dir:
                continue
            # Check if directory contains files matching fastq_id_S{N} pattern
            if os.path.isdir(fq_dir):
                has_match = any(
                    f.startswith(fq_id + "_S") and f.endswith((".fastq.gz", ".fq.gz"))
                    for f in os.listdir(fq_dir)
                )
                if has_match:
                    lines.append(f"{fq_id},{fq_dir},{lib['feature_types']}")
                    _added = True
            else:
                lines.append(f"{fq_id},{fq_dir},{lib['feature_types']}")
                _added = True
        if not _added:
            # Fallback: add all directories without filtering
            for fq_dir in fastqs.split(","):
                fq_dir = fq_dir.strip()
                if fq_dir:
                    lines.append(f"{fq_id},{fq_dir},{lib['feature_types']}")
    lines.append("")

    # [samples]
    samples = multi_cfg.get("samples", [])
    if samples:
        lines.append("[samples]")
        lines.append("sample_id,cmo_ids")
        for s in samples:
            cmo_str = s["cmo_ids"] if isinstance(s["cmo_ids"], str) else "|".join(s["cmo_ids"])
            lines.append(f"{s['sample_id']},{cmo_str}")

    return "\n".join(lines)


# =============================================================================
#  cellranger annotate (cell type annotation)
# =============================================================================

def run_cellranger_annotate(out_dir, config, job_dir, logger):
    """Run cellranger annotate for cell type annotation on count/multi output."""
    run_id = os.path.basename(out_dir)
    work_dir = config["work_dir"]
    localcores = config.get("localcores", 64)
    localmem = config.get("localmem", 128)

    # Locate matrix.h5
    # count mode: outs/filtered_feature_bc_matrix.h5
    # multi mode: outs/multi/count/filtered_feature_bc_matrix.h5
    matrix_h5 = None
    for candidate in [
        os.path.join(out_dir, "outs", "filtered_feature_bc_matrix.h5"),
        os.path.join(out_dir, "outs", "multi", "count", "filtered_feature_bc_matrix.h5"),
    ]:
        if os.path.isfile(candidate):
            matrix_h5 = candidate
            break

    if not matrix_h5:
        logger.warning(f"No filtered_feature_bc_matrix.h5 found for {run_id}, skipping annotate")
        return None

    annotate_id = f"{run_id}_annotate"

    # Remove existing pipestance if present
    pipestance_dir = os.path.join(work_dir, annotate_id)
    if os.path.exists(pipestance_dir):
        logger.info(f"Removing existing annotate pipestance: {pipestance_dir}")
        shutil.rmtree(pipestance_dir)

    cmd = [
        CELLRANGER, "annotate",
        f"--id={annotate_id}",
        f"--matrix={matrix_h5}",
        "--cell-annotation-model=auto",
        f"--localcores={localcores}",
        f"--localmem={localmem}",
    ]

    # Cloud token path (if specified)
    token_path = config.get("tenx_cloud_token_path")
    if token_path:
        cmd.append(f"--tenx-cloud-token-path={token_path}")

    logger.info(f"Running: {' '.join(cmd)}")
    update_status(job_dir, step=f"Running cellranger annotate ({run_id})...", progress_pct=88)

    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=work_dir,
    )

    for line in process.stdout:
        logger.info(line.rstrip())

    process.wait()
    if process.returncode != 0:
        logger.error(f"cellranger annotate failed for {run_id} (exit {process.returncode})")
        return None  # annotate failure does not halt the entire pipeline

    logger.info(f"cellranger annotate complete: {annotate_id}")
    return os.path.join(work_dir, annotate_id)


# =============================================================================
#  Results Copy
# =============================================================================

def copy_results_to_scala(config, output_dirs, job_dir, logger, annotate_dirs=None):
    """Copy filtered_feature_bc_matrix and web_summary.html to SCALA destination."""
    scala_dest = config.get("scala_dest")
    if not scala_dest:
        logger.info("No SCALA destination configured, skipping copy")
        return []
    # The UI passes a new subfolder without creating it (lazy creation)
    os.makedirs(scala_dest, exist_ok=True)

    update_status(job_dir, status="copying_results",
                  step="Copying results to SCALA...", progress_pct=92)

    web_summaries = []
    mode = config.get("mode", "count")

    # Build sample_id -> group mapping (for folder structure)
    sample_to_group = {}
    if mode == "multi":
        multi_cfg = config.get("multi", {})
        for mc in multi_cfg.get("multi_configs", []):
            for s in mc.get("samples", []):
                sid = s.get("sample_id", "")
                grp = s.get("group", "")
                if sid and grp:
                    sample_to_group[sid] = grp
        # single-well fallback
        if not sample_to_group:
            for s in multi_cfg.get("samples", []):
                sid = s.get("sample_id", "")
                grp = s.get("group", "")
                if sid and grp:
                    sample_to_group[sid] = grp

    # Additional count runs are copied as count mode
    count_extra_ids = set(config.get("_count_extra_dirs", []))

    for out_dir in output_dirs:
        if not os.path.isdir(out_dir):
            logger.warning(f"Output directory not found: {out_dir}")
            continue

        run_id = os.path.basename(out_dir)
        effective_mode = "count" if run_id in count_extra_ids else mode

        if effective_mode == "multi":
            # run_dest = scala_dest/{run_id}/ (per GEM well)
            run_dest = os.path.join(scala_dest, run_id)

            # per_sample_outs/{sample}/ -> run_dest/per_sample_outs/{sample}/
            per_sample_dir = os.path.join(out_dir, "outs", "per_sample_outs")
            if os.path.isdir(per_sample_dir):
                for sample_name in os.listdir(per_sample_dir):
                    sample_dir = os.path.join(per_sample_dir, sample_name)
                    sample_dest_base = os.path.join(
                        run_dest, "per_sample_outs", sample_name)

                    # Matrix: handles both with/without count/ subdir (Cell Ranger 9.x omits count/)
                    matrix_dir = None
                    for _candidate in [
                        os.path.join(sample_dir, "count", "sample_filtered_feature_bc_matrix"),
                        os.path.join(sample_dir, "sample_filtered_feature_bc_matrix"),
                        os.path.join(sample_dir, "count", "sample_feature_bc_matrix"),
                        os.path.join(sample_dir, "sample_feature_bc_matrix"),
                    ]:
                        if os.path.isdir(_candidate):
                            matrix_dir = _candidate
                            break
                    if matrix_dir:
                        dest = os.path.join(sample_dest_base, "filtered_feature_bc_matrix")
                        os.makedirs(dest, exist_ok=True)
                        for f in os.listdir(matrix_dir):
                            src = os.path.join(matrix_dir, f)
                            if os.path.isfile(src):
                                shutil.copy2(src, os.path.join(dest, f))
                                logger.info(f"  Copied: {sample_name}/{f}")

                    # h5 files -- handles both with/without count/ subdir
                    for h5_name in ["sample_filtered_feature_bc_matrix.h5",
                                    "sample_molecule_info.h5"]:
                        h5_src = None
                        for _search in [os.path.join(sample_dir, "count"), sample_dir]:
                            _candidate = os.path.join(_search, h5_name)
                            if os.path.isfile(_candidate):
                                h5_src = _candidate
                                break
                        if h5_src:
                            os.makedirs(sample_dest_base, exist_ok=True)
                            shutil.copy2(h5_src, os.path.join(sample_dest_base, h5_name))
                            logger.info(f"  Copied: {sample_name}/{h5_name}")

                    # BAM files (for RNA velocity) -- handles both with/without count/ subdir
                    os.makedirs(sample_dest_base, exist_ok=True)
                    for bam_name in ["sample_alignments.bam", "sample_alignments.bam.bai"]:
                        bam_src = None
                        for _search in [os.path.join(sample_dir, "count"), sample_dir]:
                            _candidate = os.path.join(_search, bam_name)
                            if os.path.isfile(_candidate):
                                bam_src = _candidate
                                break
                        if bam_src:
                            shutil.copy2(bam_src, os.path.join(sample_dest_base, bam_name))
                            logger.info(f"  Copied: {sample_name}/{bam_name}")

                    # per-sample web_summary.html
                    sample_ws = os.path.join(sample_dir, "web_summary.html")
                    if os.path.isfile(sample_ws):
                        _ws_dest = os.path.join(sample_dest_base, "web_summary.html")
                        shutil.copy2(sample_ws, _ws_dest)
                        web_summaries.append(_ws_dest)
                        logger.info(f"  Copied: {sample_name}/web_summary.html")

            # outs/filtered_feature_bc_matrix + .h5 (run-level combined matrix)
            os.makedirs(run_dest, exist_ok=True)
            run_matrix = os.path.join(out_dir, "outs", "filtered_feature_bc_matrix")
            if os.path.isdir(run_matrix):
                dest = os.path.join(run_dest, "filtered_feature_bc_matrix")
                os.makedirs(dest, exist_ok=True)
                for f in os.listdir(run_matrix):
                    src = os.path.join(run_matrix, f)
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(dest, f))
                        logger.info(f"  Copied: {run_id}/filtered_feature_bc_matrix/{f}")
            for h5_name in ["filtered_feature_bc_matrix.h5",
                            "raw_feature_bc_matrix.h5"]:
                h5_src = os.path.join(out_dir, "outs", h5_name)
                if os.path.isfile(h5_src):
                    shutil.copy2(h5_src, os.path.join(run_dest, h5_name))
                    logger.info(f"  Copied: {run_id}/{h5_name}")

            # web_summary.html -> run_dest
            ws = os.path.join(out_dir, "outs", "multi", "web_summary.html")
            if not os.path.isfile(ws):
                ws = os.path.join(out_dir, "outs", "web_summary.html")
            if os.path.isfile(ws):
                ws_dest = os.path.join(run_dest, "web_summary.html")
                shutil.copy2(ws, ws_dest)
                web_summaries.append(ws_dest)
                logger.info(f"  Copied: {run_id}/web_summary.html")

        elif effective_mode == "count":
            # count: outs/filtered_feature_bc_matrix/
            matrix_dir = os.path.join(out_dir, "outs", "filtered_feature_bc_matrix")
            if os.path.isdir(matrix_dir):
                dest = os.path.join(scala_dest, run_id, "filtered_feature_bc_matrix")
                os.makedirs(dest, exist_ok=True)
                for f in os.listdir(matrix_dir):
                    src = os.path.join(matrix_dir, f)
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(dest, f))
                        logger.info(f"  Copied: {run_id}/{f}")

            # h5 files
            h5_dest = os.path.join(scala_dest, run_id)
            os.makedirs(h5_dest, exist_ok=True)
            for h5_name in ["filtered_feature_bc_matrix.h5",
                            "raw_feature_bc_matrix.h5"]:
                h5_src = os.path.join(out_dir, "outs", h5_name)
                if os.path.isfile(h5_src):
                    shutil.copy2(h5_src, os.path.join(h5_dest, h5_name))
                    logger.info(f"  Copied: {run_id}/{h5_name}")

            # BAM files (for RNA velocity)
            bam_dest = os.path.join(scala_dest, run_id)
            os.makedirs(bam_dest, exist_ok=True)
            for bam_name in ["possorted_genome_bam.bam", "possorted_genome_bam.bam.bai"]:
                bam_src = os.path.join(out_dir, "outs", bam_name)
                if os.path.isfile(bam_src):
                    shutil.copy2(bam_src, os.path.join(bam_dest, bam_name))
                    logger.info(f"  Copied: {run_id}/{bam_name}")

            # web_summary.html -> group folder
            ws = os.path.join(out_dir, "outs", "web_summary.html")
            if os.path.isfile(ws):
                ws_group_dest = os.path.join(scala_dest, run_id, "web_summary.html")
                shutil.copy2(ws, ws_group_dest)
                web_summaries.append(ws_group_dest)
                logger.info(f"  Copied: {run_id}/web_summary.html")

    # --- Copy annotate output (cell_types/ directory) ---
    if annotate_dirs:
        for annotate_dir in annotate_dirs:
            if not os.path.isdir(annotate_dir):
                continue
            annotate_id = os.path.basename(annotate_dir)
            # annotate_id = "{run_id}_annotate" -> restore original run_id
            orig_run_id = annotate_id.replace("_annotate", "")
            cell_types_dir = os.path.join(annotate_dir, "outs", "cell_types")
            if os.path.isdir(cell_types_dir):
                dest = os.path.join(scala_dest, orig_run_id, "cell_types")
                shutil.copytree(cell_types_dir, dest, dirs_exist_ok=True)
                logger.info(f"  Copied: {orig_run_id}/cell_types/")
                # Also copy web_summary_cell_types.html
                ws = os.path.join(cell_types_dir, "web_summary_cell_types.html")
                if os.path.isfile(ws):
                    web_summaries.append(os.path.join(dest, "web_summary_cell_types.html"))

    logger.info(f"SCALA copy complete: {scala_dest}")
    return web_summaries


# =============================================================================
#  Main Pipeline
# =============================================================================

def main(job_dir):
    config_path = os.path.join(job_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    # Logger setup
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger("fastq2scrna")

    # Redirect stdout/stderr to log file
    log_fh = open(log_path, "a")
    sys.stdout = log_fh
    sys.stderr = log_fh

    try:
        update_status(job_dir, status="downloading", started_at=now_iso(),
                      step="Starting pipeline...", progress_pct=1)

        mode = config.get("mode", "count")
        data_source = config.get("data_source", "local")
        work_dir = config.get("work_dir", "/tmp/scrna_work")
        os.makedirs(work_dir, exist_ok=True)

        logger.info(f"=== scRNA Cell Ranger Pipeline ===")
        logger.info(f"Job ID: {config.get('job_id')}")
        logger.info(f"Mode: {mode}")
        logger.info(f"Data source: {data_source}")
        logger.info(f"Work dir: {work_dir}")

        # =====================================================================
        # Step 1: Download / Prepare files
        # =====================================================================
        fastq_dir = os.path.join(work_dir, "fastq")
        gex_fastq_dir = None
        cmo_fastq_dir = None

        if data_source == "oss":
            fastq_dir = download_oss_files(config, job_dir, logger)
        elif data_source == "sftp" and "mkfastq" not in config:
            fastq_dir = download_sftp_files(config, job_dir, logger)
        elif data_source == "upload":
            fastq_dir = config.get("upload_dir", os.path.join(work_dir, "fastq"))
            update_status(job_dir, step="Using uploaded files", progress_pct=20)
        elif data_source == "local_folder":
            src_dirs = config.get("fastq_dirs", [])
            if not src_dirs:
                # Backward compatibility: single directory
                _sd = config.get("fastq_dir", fastq_dir)
                src_dirs = [_sd] if _sd else []
            logger.info(f"Using local folders: {src_dirs}")

            rename_cfg = config.get("rename", {})
            if rename_cfg.get("enabled"):
                # Create symlinks per subdirectory for renaming
                mapping = rename_cfg.get("mapping", {})
                link_dirs = []
                for si, sd in enumerate(src_dirs):
                    sub_name = os.path.basename(sd) or f"run_{si}"
                    link_dir = os.path.join(work_dir, "fastq", sub_name)
                    os.makedirs(link_dir, exist_ok=True)
                    for old_name, new_name in mapping.items():
                        src = os.path.join(sd, old_name)
                        dst = os.path.join(link_dir, new_name)
                        if os.path.exists(src):
                            os.symlink(os.path.abspath(src), dst)
                    # Also link files that don't need renaming
                    for fname in os.listdir(sd):
                        if fname.endswith((".fastq.gz", ".fq.gz")) and fname not in mapping:
                            src = os.path.join(sd, fname)
                            dst = os.path.join(link_dir, fname)
                            if not os.path.exists(dst):
                                os.symlink(os.path.abspath(src), dst)
                    link_dirs.append(link_dir)
                    logger.info(f"  Symlinks: {sub_name}/ ({len(os.listdir(link_dir))} files)")
                fastq_dir = ",".join(link_dirs)
                config["rename"]["enabled"] = False
            else:
                fastq_dir = ",".join(src_dirs)
            update_status(job_dir, step="Using local FASTQ folder", progress_pct=20)
        elif data_source == "dropbox":
            # Phase 2: use pre-downloaded fastq_dir if available
            pre_dl = config.get("fastq_dir")
            if pre_dl and os.path.isdir(pre_dl) and os.listdir(pre_dl):
                fastq_dir = pre_dl
                logger.info(f"Using pre-downloaded FASTQ dir: {fastq_dir}")
                update_status(job_dir, step="Using pre-downloaded files", progress_pct=20)
            else:
                fastq_dir = download_dropbox_files(config, job_dir, logger)

            # download_only phase: return file list and exit
            if config.get("phase") == "download_only":
                extracted = []
                for root, dirs, files in os.walk(fastq_dir):
                    for fname in sorted(files):
                        fpath = os.path.join(root, fname)
                        rel = os.path.relpath(fpath, fastq_dir)
                        extracted.append({
                            "name": fname,
                            "path": rel,
                            "size": os.path.getsize(fpath),
                        })
                logger.info(f"download_only: {len(extracted)} files extracted")
                update_status(
                    job_dir, status="download_complete",
                    step=f"Download complete: {len(extracted)} FASTQ files",
                    progress_pct=100,
                    finished_at=now_iso(),
                    extracted_files=extracted,
                    fastq_dir=fastq_dir,
                )
                return

        elif data_source == "gdrive":
            # Phase 2: use pre-downloaded fastq_dir if available
            pre_dl = config.get("fastq_dir")
            if pre_dl and os.path.isdir(pre_dl) and os.listdir(pre_dl):
                fastq_dir = pre_dl
                logger.info(f"Using pre-downloaded FASTQ dir: {fastq_dir}")
                update_status(job_dir, step="Using pre-downloaded files", progress_pct=20)
            else:
                fastq_dir = download_gdrive_files(config, job_dir, logger)

            # download_only phase: return file list and exit
            if config.get("phase") == "download_only":
                extracted = []
                for root, dirs, files in os.walk(fastq_dir):
                    for fname in sorted(files):
                        fpath = os.path.join(root, fname)
                        rel = os.path.relpath(fpath, fastq_dir)
                        extracted.append({
                            "name": fname,
                            "path": rel,
                            "size": os.path.getsize(fpath),
                        })
                logger.info(f"download_only: {len(extracted)} files extracted")
                update_status(
                    job_dir, status="download_complete",
                    step=f"Download complete: {len(extracted)} FASTQ files",
                    progress_pct=100,
                    finished_at=now_iso(),
                    extracted_files=extracted,
                    fastq_dir=fastq_dir,
                )
                return

        elif data_source == "geo":
            if config.get("mode") == "count":
                # To save disk, DL -> count -> copy -> delete one sample at a
                # time. Peak disk usage stays within a single (largest) sample
                web_summaries = run_geo_count_pipeline(config, job_dir, logger)
                update_status(
                    job_dir, status="done", progress_pct=100,
                    step="Pipeline complete (GEO per-sample)",
                    finished_at=now_iso(),
                    web_summaries=web_summaries,
                    scala_copied=bool(config.get("scala_dest")),
                )
                logger.info("=== Pipeline complete (GEO per-sample) ===")
                return
            # multi mode needs all libraries at once, so bulk-download
            fastq_dir = download_geo_runs(config, job_dir, logger)

        elif data_source == "local_bcl" and "mkfastq" in config:
            # Local BCL run: no SFTP download needed, use local path directly
            local_run_dir = config["mkfastq"]["run_dir"]
            config["mkfastq"]["local_run_dir"] = local_run_dir
            logger.info(f"Using local BCL run: {local_run_dir}")
            update_status(job_dir, step=f"Using local BCL: {os.path.basename(local_run_dir)}", progress_pct=20)

        elif data_source == "sftp" and "mkfastq" in config:
            # Download BCL run from SFTP
            local_run_dir = download_sftp_bcl(config, job_dir, logger)
            config["mkfastq"]["local_run_dir"] = local_run_dir
            update_status(job_dir, progress_pct=20)

        # =====================================================================
        # Step 2: Rename (Azenta / Dropbox / Google Drive)
        # =====================================================================
        rename_cfg = config.get("rename", {})
        if rename_cfg.get("enabled"):
            if rename_cfg.get("auto_llm"):
                # Dropbox/GDrive: auto-rename via LLM
                rename_with_llm_worker(fastq_dir, job_dir, logger)
            else:
                rename_fastq_files(config, fastq_dir, job_dir, logger)

        # =====================================================================
        # Step 3: mkfastq (Local NovaSeq)
        # =====================================================================
        if config.get("mkfastq") and mode != "mkfastq":
            gex_fastq_dir, cmo_fastq_dir = run_mkfastq(config, job_dir, logger)
            fastq_dir = gex_fastq_dir  # default
        elif mode == "mkfastq":
            # mkfastq only mode
            gex_fastq_dir, cmo_fastq_dir = run_mkfastq(config, job_dir, logger)
            update_status(
                job_dir, status="done", progress_pct=100,
                step="mkfastq complete",
                finished_at=now_iso(),
                web_summaries=[],
                scala_copied=False,
            )
            logger.info("mkfastq only mode complete")
            return

        # =====================================================================
        # Step 4: Cell Ranger count / multi
        # =====================================================================
        output_dirs = []

        if mode == "count":
            count_cfg = config.get("count", {})
            count_configs = count_cfg.get("count_configs", [])

            if count_configs:
                # Multiple sample count (mkfastq + count x N)
                total = len(count_configs)
                for i, cc in enumerate(count_configs):
                    sample_name = cc["sample_name"]
                    run_id = cc.get("id", sample_name)
                    logger.info(f"=== count {i+1}/{total}: {sample_name} ===")
                    # Temporarily override count config
                    config["count"] = {
                        "sample_name": sample_name,
                        "id": run_id,
                        "fastqs_dir": cc.get("fastqs_dir") or gex_fastq_dir or fastq_dir,
                    }
                    out_dir = run_cellranger_count(config, fastq_dir, job_dir, logger)
                    output_dirs.append(out_dir)
            else:
                # Single sample count
                out_dir = run_cellranger_count(config, fastq_dir, job_dir, logger)
                output_dirs.append(out_dir)

        elif mode == "multi":
            multi_cfg = config.get("multi", {})
            multi_configs = multi_cfg.get("multi_configs", [])

            if multi_configs:
                # Multiple multi configs
                for mc in multi_configs:
                    # Build multi_csv_content if not already provided
                    if "multi_csv_content" not in mc:
                        gfq = gex_fastq_dir or fastq_dir
                        cfq = cmo_fastq_dir or fastq_dir
                        mc["multi_csv_content"] = build_multi_csv_for_worker(mc, config, gfq, cfq)
                    out_dir = run_cellranger_multi(mc, config, fastq_dir, job_dir, logger)
                    output_dirs.append(out_dir)
            else:
                # Single multi config (built by UI)
                hashtags = multi_cfg.get("hashtags", [])
                libraries = multi_cfg.get("libraries", [])
                samples = multi_cfg.get("samples", [])

                # Generate run_id from sample names
                run_id = config.get("job_id", "multi_run")

                mc = {
                    "id": run_id,
                    "hashtags": hashtags,
                    "libraries": libraries,
                    "samples": samples,
                }

                # Generate multi.csv content
                gfq = gex_fastq_dir or fastq_dir
                cfq = cmo_fastq_dir or fastq_dir
                mc["multi_csv_content"] = build_multi_csv_for_worker(mc, config, gfq, cfq)

                out_dir = run_cellranger_multi(mc, config, fastq_dir, job_dir, logger)
                output_dirs.append(out_dir)

        # --- Additional: run cellranger count in multi mode (for combined BAM) ---
        count_extra_dirs = []
        if mode == "multi" and config.get("also_run_count"):
            logger.info("=== Running additional cellranger count for combined BAM ===")
            multi_cfg = config.get("multi", {})
            multi_configs = multi_cfg.get("multi_configs", [])
            if not multi_configs:
                multi_configs = [multi_cfg]

            for mc in multi_configs:
                gex_libs = [lib for lib in mc.get("libraries", [])
                            if lib.get("feature_types") == "Gene Expression"]
                for lib in gex_libs:
                    gex_sample = lib["fastq_id"]
                    gex_fastqs = lib.get("fastqs", "")
                    if gex_fastqs == "" or gex_fastqs == "(auto)":
                        gex_fastqs = gex_fastq_dir or fastq_dir

                    count_run_id = f"{mc.get('id', gex_sample)}_count"
                    count_config = {
                        **config,
                        "count": {
                            "sample_name": gex_sample,
                            "id": count_run_id,
                            "fastqs_dir": gex_fastqs,
                        },
                        "create_bam": True,
                    }
                    try:
                        count_out = run_cellranger_count(count_config, fastq_dir, job_dir, logger)
                        output_dirs.append(count_out)
                        count_extra_dirs.append(count_out)
                    except Exception as e:
                        logger.error(f"Additional count run failed for {gex_sample}: {e}")

            # Store count_extra_dirs basenames in config (for mode detection during copy)
            config["_count_extra_dirs"] = [os.path.basename(d) for d in count_extra_dirs]

        # =====================================================================
        # Step 4.5: Cell type annotation (cellranger annotate)
        # =====================================================================
        annotate_dirs = []
        if config.get("run_annotate"):
            logger.info("=== Running cell type annotation ===")
            for out_dir in output_dirs:
                annotate_out = run_cellranger_annotate(out_dir, config, job_dir, logger)
                if annotate_out:
                    annotate_dirs.append(annotate_out)

        # =====================================================================
        # Step 5: Copy results to SCALA
        # =====================================================================
        web_summaries = copy_results_to_scala(config, output_dirs, job_dir, logger,
                                              annotate_dirs=annotate_dirs)

        # =====================================================================
        # Done
        # =====================================================================
        update_status(
            job_dir, status="done", progress_pct=100,
            step="Pipeline complete",
            finished_at=now_iso(),
            web_summaries=web_summaries,
            scala_copied=bool(config.get("scala_dest")),
        )
        logger.info("=== Pipeline complete ===")

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        logger.error(traceback.format_exc())
        update_status(
            job_dir,
            status="error",
            error=str(e),
            finished_at=now_iso(),
        )
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <job_dir>", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1])
