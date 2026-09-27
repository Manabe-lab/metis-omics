#!/usr/bin/env python3
"""
fastq2chip_worker.py - Background worker for ChIP-seq/CUT&RUN/ATAC-seq pipeline

Usage: python3 fastq2chip_worker.py /path/to/job_dir

Reads config.json from job_dir, executes the pipeline
(download -> fastp -> STAR EndToEnd -> sort/dedup -> HOMER -> [bedGraph]),
and updates status.json for UI polling.

Supports three data sources:
  - sftp: SFTP server (paramiko)
  - oss: Azenta/GENEWIZ (ossutil)
  - local: Uploaded files

Designed to run detached from Streamlit via nohup.
"""

import sys
import os
import json
import time
import logging
import traceback
import subprocess
import paramiko
from pathlib import Path

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
_OSSUTIL = os.path.join(_STREAMLIT_DIR, "ossutil")
sys.path.insert(0, _STREAMLIT_DIR)
from alignment_lock import alignment_lock

# Import functions from Fastq2ChIP.py
sys.path.insert(0, os.path.join(str(Path.home()), "Programs", "scripts"))
from Fastq2ChIP import (
    GENOME_CONFIG,
    find_paired_files,
    run_fastp,
    run_star_mapping,
    sort_and_dedup,
    run_homer,
    generate_bigwig,
    generate_fragment_bedgraph,
)



def _safe_to_delete_dir(path):
    """Guard against accidentally deleting mount roots, shallow paths, or the home directory."""
    if not path:
        return False
    real = os.path.realpath(str(path))
    if not os.path.isdir(real) or os.path.ismount(real):
        return False
    if real.count(os.sep) < 3:  # Reject paths shallower than /mnt/XXX or /home/user
        return False
    if real == os.path.realpath(str(Path.home())):
        return False
    return True


def now_iso():
    from datetime import datetime
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    """Atomically update status.json."""
    status_path = os.path.join(job_dir, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as f:
            status = json.load(f)
    else:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


# =============================================================================
#  SFTP Download
# =============================================================================

def download_sftp_files(config, job_dir, logger):
    """Download FASTQ files from SFTP server per sample subdirectory."""
    local_dir = config["local_dir"]
    os.makedirs(local_dir, exist_ok=True)

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        config["sftp_host"],
        username=config["sftp_username"],
        password=config["sftp_password"],
    )
    sftp = ssh.open_sftp()

    samples = config["sftp_samples"]
    total_files = sum(1 for s in samples for _ in [s["r1"], s["r2"]] if _)
    file_idx = 0

    for s in samples:
        remote_dir = s["remote_dir"]
        for fname in [s["r1"], s["r2"]]:
            if not fname:
                continue
            file_idx += 1
            remote_path = f"{remote_dir}/{fname}"
            local_path = os.path.join(local_dir, fname)

            if os.path.exists(local_path):
                try:
                    remote_stat = sftp.stat(remote_path)
                    if os.path.getsize(local_path) == remote_stat.st_size:
                        logger.info(f"  Skip (exists): {fname}")
                        continue
                except:
                    pass

            update_status(
                job_dir,
                step=f"Downloading {fname} ({file_idx}/{total_files})",
                progress_pct=int(5 + 15 * file_idx / total_files),
            )
            logger.info(f"  Downloading: {fname} ({file_idx}/{total_files})")
            sftp.get(remote_path, local_path)

    sftp.close()
    ssh.close()
    logger.info(f"  SFTP download complete: {file_idx} files -> {local_dir}")
    return local_dir


# =============================================================================
#  OSS Download (Azenta/GENEWIZ)
# =============================================================================

def download_oss_files(config, job_dir, logger):
    """Download FASTQ files from Alibaba Cloud OSS via ossutil."""
    local_dir = config["local_dir"]
    os.makedirs(local_dir, exist_ok=True)

    oss_samples = config["oss_samples"]
    access_key_id = config["oss_access_key_id"]
    access_key_secret = config["oss_access_key_secret"]
    endpoint = config["oss_endpoint"]

    total_files = sum(1 for s in oss_samples for _ in ["r1", "r2"] if s.get(f"{_}_path"))
    file_idx = 0

    for s in oss_samples:
        for key in ["r1", "r2"]:
            oss_path = s.get(f"{key}_path")
            fname = s.get(f"{key}_name")
            if not oss_path or not fname:
                continue
            file_idx += 1
            local_path = os.path.join(local_dir, fname)

            if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
                logger.info(f"  Skip (exists): {fname}")
                continue

            update_status(
                job_dir,
                step=f"Downloading {fname} ({file_idx}/{total_files})",
                progress_pct=int(5 + 15 * file_idx / total_files),
            )
            logger.info(f"  Downloading from OSS: {fname} ({file_idx}/{total_files})")

            cmd = [
                _OSSUTIL, "cp", oss_path, local_path,
                "-i", access_key_id,
                "-k", access_key_secret,
                "-e", endpoint,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                raise RuntimeError(f"ossutil download failed for {fname}: {result.stderr}")
            logger.info(f"  Downloaded: {fname} ({os.path.getsize(local_path)} bytes)")

    # MD5 verification
    if oss_samples:
        first_r1_path = oss_samples[0].get("r1_path", "")
        if first_r1_path:
            parent = first_r1_path.rsplit("/", 1)[0] + "/"
            md5_remote = parent + "md5.md5"
            md5_local = os.path.join(local_dir, "md5.md5")
            try:
                cmd = [
                    _OSSUTIL, "cp", md5_remote, md5_local,
                    "-i", access_key_id,
                    "-k", access_key_secret,
                    "-e", endpoint,
                ]
                subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if os.path.exists(md5_local):
                    logger.info("  MD5 file downloaded. Verifying...")
                    result = subprocess.run(
                        ["md5sum", "-c", "md5.md5"],
                        capture_output=True, text=True, cwd=local_dir,
                    )
                    if result.returncode == 0:
                        logger.info("  MD5 verification: PASSED")
                    else:
                        logger.warning(f"  MD5 verification failed: {result.stdout} {result.stderr}")
            except Exception as e:
                logger.info(f"  MD5 verification skipped: {e}")

    logger.info(f"  OSS download complete: {file_idx} files -> {local_dir}")
    return local_dir


# =============================================================================
#  Results Collection
# =============================================================================

def collect_results(job_dir, config, logger):
    """Collect result files.

    save_to_lab=True: files remain in local_dir, just collect paths
    save_to_lab=False: copy to job_dir/results/
    """
    import shutil
    import glob

    local_dir = config["local_dir"]
    save_to_lab = config.get("save_to_lab", False)
    include_homer_tags = config.get("include_homer_tags", False)

    trimmed_dir = os.path.join(local_dir, "trimmed")
    star_out = os.path.join(trimmed_dir, "STAR_out")
    bam_dir = os.path.join(star_out, "bam")
    seacr_dir = os.path.join(star_out, "seacr_input")
    homer_dir = os.path.join(star_out, "Homer")
    bigwig_dir = os.path.join(star_out, "bigwig")
    fastp_dir = os.path.join(local_dir, "fastp_reports")

    if save_to_lab:
        # No copy needed: just collect file names
        collected = []
        if os.path.isdir(bam_dir):
            for f in glob.glob(os.path.join(bam_dir, "*.dedup.bam")):
                collected.append(os.path.basename(f))
                bai = f + ".bai"
                if os.path.exists(bai):
                    collected.append(os.path.basename(bai))
            for f in glob.glob(os.path.join(bam_dir, "*.dedup_metrics.txt")):
                collected.append(os.path.basename(f))
        if os.path.isdir(seacr_dir):
            for f in glob.glob(os.path.join(seacr_dir, "*.bedgraph")):
                collected.append(os.path.basename(f))
        if os.path.isdir(bigwig_dir):
            for f in glob.glob(os.path.join(bigwig_dir, "*.bw")):
                collected.append(f"bigwig/{os.path.basename(f)}")
        if include_homer_tags and os.path.isdir(homer_dir):
            for d in os.listdir(homer_dir):
                if os.path.isdir(os.path.join(homer_dir, d)):
                    collected.append(f"Homer/{d}/")
        if os.path.isdir(fastp_dir):
            collected.append("fastp_reports/")
        if os.path.isdir(star_out):
            for f in glob.glob(os.path.join(star_out, "*Log.final.out")):
                collected.append(os.path.basename(f))
        logger.info(f"  Results in {local_dir}: {collected}")
        return collected

    # Legacy mode: copy to job_dir/results/
    results_dir = os.path.join(job_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    collected = []

    # BAM + .bai
    if os.path.isdir(bam_dir):
        for bam_file in glob.glob(os.path.join(bam_dir, "*.dedup.bam")):
            name = os.path.basename(bam_file)
            shutil.copy2(bam_file, os.path.join(results_dir, name))
            collected.append(name)
            bai_file = bam_file + ".bai"
            if os.path.exists(bai_file):
                bai_name = os.path.basename(bai_file)
                shutil.copy2(bai_file, os.path.join(results_dir, bai_name))
                collected.append(bai_name)

        for metrics_file in glob.glob(os.path.join(bam_dir, "*.dedup_metrics.txt")):
            name = os.path.basename(metrics_file)
            shutil.copy2(metrics_file, os.path.join(results_dir, name))
            collected.append(name)

    # fragment bedGraph (CUT&RUN)
    if os.path.isdir(seacr_dir):
        for bg_file in glob.glob(os.path.join(seacr_dir, "*.bedgraph")):
            name = os.path.basename(bg_file)
            shutil.copy2(bg_file, os.path.join(results_dir, name))
            collected.append(name)

    # bigWig (display)
    if os.path.isdir(bigwig_dir):
        dest_bw = os.path.join(results_dir, "bigwig")
        os.makedirs(dest_bw, exist_ok=True)
        for bw_file in glob.glob(os.path.join(bigwig_dir, "*.bw")):
            name = os.path.basename(bw_file)
            shutil.copy2(bw_file, os.path.join(dest_bw, name))
            collected.append(f"bigwig/{name}")

    # Homer tag directories
    if include_homer_tags and os.path.isdir(homer_dir):
        dest_homer = os.path.join(results_dir, "Homer")
        if os.path.exists(dest_homer):
            shutil.rmtree(dest_homer)
        shutil.copytree(homer_dir, dest_homer)
        for d in os.listdir(homer_dir):
            if os.path.isdir(os.path.join(homer_dir, d)):
                collected.append(f"Homer/{d}/")

    # fastp reports
    if os.path.isdir(fastp_dir):
        dest_fastp = os.path.join(results_dir, "fastp_reports")
        if os.path.exists(dest_fastp):
            shutil.rmtree(dest_fastp)
        shutil.copytree(fastp_dir, dest_fastp)
        collected.append("fastp_reports/")

    # STAR logs
    if os.path.isdir(star_out):
        for log_file in glob.glob(os.path.join(star_out, "*Log.final.out")):
            name = os.path.basename(log_file)
            shutil.copy2(log_file, os.path.join(results_dir, name))
            collected.append(name)

    logger.info(f"  Results collected: {collected}")
    return collected


# =============================================================================
#  Main
# =============================================================================

def main(job_dir):
    config_path = os.path.join(job_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger("fastq2chip")

    sys.stdout = open(log_path, "a")
    sys.stderr = sys.stdout

    data_source = config.get("data_source", "sftp")
    assay_type = config.get("assay_type", "chipseq")

    try:
        logger.info("=" * 60)
        logger.info(f"  Job started: {job_dir}")
        logger.info(f"  Data source: {data_source}")
        logger.info(f"  Genome: {config['genome']}")
        logger.info(f"  Assay type: {assay_type}")
        logger.info("=" * 60)

        # === Step 1: Download ===
        if data_source == "local":
            local_dir = config["local_dir"]
            update_status(
                job_dir,
                status="trimming",
                step="Using uploaded FASTQ files",
                progress_pct=20,
                started_at=now_iso(),
                error=None,
            )
            logger.info(f"  Local FASTQ dir: {local_dir}")
        elif data_source == "geo":
            update_status(
                job_dir,
                status="downloading",
                step="Starting GEO/SRA download",
                progress_pct=5,
                started_at=now_iso(),
                error=None,
            )
            from geo_sra_download import download_geo_runs_bulk
            local_dir = download_geo_runs_bulk(
                config["geo_runs"], config["local_dir"],
                lambda **kw: update_status(job_dir, **kw), logger)
        else:
            update_status(
                job_dir,
                status="downloading",
                step=f"Starting {'OSS' if data_source == 'oss' else 'SFTP'} download",
                progress_pct=5,
                started_at=now_iso(),
                error=None,
            )
            if data_source == "oss":
                local_dir = download_oss_files(config, job_dir, logger)
            else:
                local_dir = download_sftp_files(config, job_dir, logger)

        genome = config["genome"]

        # === Step 2: fastp ===
        update_status(job_dir, status="trimming", step="Running fastp", progress_pct=25)
        logger.info("\n>>> fastp (QC & trimming)")
        fastq_dirs = [local_dir]
        trimmed_dirs = run_fastp(fastq_dirs)

        # === Step 3: STAR mapping (EndToEnd) ===
        update_status(job_dir, status="mapping", step="Waiting for STAR alignment slot...", progress_pct=35)
        logger.info("\n>>> STAR mapping (EndToEnd, no splicing)")
        with alignment_lock(job_dir, update_status, logger):
            update_status(job_dir, step="Running STAR alignment (EndToEnd)", progress_pct=35)
            star_out_dirs = run_star_mapping(trimmed_dirs, genome)

        # === Step 4: sort + dedup + [chrM removal] ===
        update_status(
            job_dir, status="dedup",
            step=f"BAM sort & dedup ({assay_type})",
            progress_pct=60,
        )
        logger.info(f"\n>>> BAM sort & dedup ({assay_type})")
        sort_and_dedup(star_out_dirs, assay_type)

        # === Step 5: HOMER (tag dir always; visualization bedGraph is optional via config) ===
        make_homer_bedgraph = config.get("make_homer_bedgraph", False)
        update_status(job_dir, status="homer", step="HOMER makeTagDirectory", progress_pct=78)
        logger.info("\n>>> HOMER makeTagDirectory "
                    f"(bedGraph={'on' if make_homer_bedgraph else 'off'})")
        run_homer(star_out_dirs, genome, make_bedgraph=make_homer_bedgraph)

        # === Step 5.5: bigWig (display; always generated) ===
        bigwig_norm = config.get("bigwig_normalize", "CPM")
        update_status(job_dir, status="bigwig", step="bigWig (display)", progress_pct=84)
        logger.info(f"\n>>> bigWig (display, normalize={bigwig_norm})")
        generate_bigwig(star_out_dirs, normalize=bigwig_norm)

        # === Step 6: CUT&RUN fragment bedGraph ===
        if assay_type == "cutandrun":
            update_status(job_dir, status="bedgraph", step="Fragment bedGraph for SEACR", progress_pct=88)
            logger.info("\n>>> Fragment bedGraph for SEACR")
            generate_fragment_bedgraph(star_out_dirs, genome)

        # === Collect results ===
        update_status(job_dir, status="finalizing", step="Collecting results", progress_pct=93)
        logger.info("\n>>> Collecting results")
        collected = collect_results(job_dir, config, logger)

        # === Cleanup ===
        if config.get("cleanup"):
            import shutil
            import glob as glob_mod
            update_status(job_dir, status="finalizing", step="Cleaning up temp files", progress_pct=98)
            save_to_lab = config.get("save_to_lab", False)
            if save_to_lab:
                logger.info("\n>>> Selective cleanup: removing FASTQ and intermediate files")
                # Raw FASTQ
                for f in glob_mod.glob(os.path.join(local_dir, "*.fastq.gz")) + \
                         glob_mod.glob(os.path.join(local_dir, "*.fq.gz")):
                    try:
                        os.remove(f)
                        logger.info(f"  Removed: {os.path.basename(f)}")
                    except Exception as e:
                        logger.warning(f"  Failed: {f}: {e}")
                # Trimmed FASTQ
                trimmed_dir = os.path.join(local_dir, "trimmed")
                for f in glob_mod.glob(os.path.join(trimmed_dir, "*.fastq.gz")):
                    try:
                        os.remove(f)
                        logger.info(f"  Removed: {os.path.basename(f)}")
                    except Exception:
                        pass
                # SAM files
                star_out_dir = os.path.join(trimmed_dir, "STAR_out")
                for f in glob_mod.glob(os.path.join(star_out_dir, "*.sam")):
                    try:
                        os.remove(f)
                        logger.info(f"  Removed: {os.path.basename(f)}")
                    except Exception:
                        pass
            else:
                logger.info("\n>>> Cleanup: removing FASTQ and intermediate files")
                if _safe_to_delete_dir(local_dir):
                    try:
                        shutil.rmtree(local_dir)
                        logger.info(f"  Removed: {local_dir}")
                    except Exception as e:
                        logger.warning(f"  Cleanup failed: {e}")
                else:
                    logger.warning(
                        f"  Cleanup skipped: {local_dir} looks like a mount root or similar; not deleting")

        update_status(
            job_dir,
            status="done",
            step="Complete",
            progress_pct=100,
            finished_at=now_iso(),
            results=collected,
            results_dir=config["local_dir"] if config.get("save_to_lab") else os.path.join(job_dir, "results"),
            save_to_lab=config.get("save_to_lab", False),
        )
        logger.info("\n" + "=" * 60)
        logger.info(f"  Pipeline completed! ({assay_type})")
        logger.info("=" * 60)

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
        print(f"Usage: {sys.argv[0]} /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
