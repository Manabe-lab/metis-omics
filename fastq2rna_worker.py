#!/usr/bin/env python3
"""
fastq2rna_worker.py - Background worker for RNA-seq pipeline

Usage: python3 fastq2rna_worker.py /path/to/job_dir

Reads config.json from job_dir, executes the pipeline
(download -> fastp -> STAR/Salmon -> count table),
and updates status.json for UI polling.

Supports two data sources:
  - sftp: SFTP server (paramiko)
  - oss: Azenta/GENEWIZ (ossutil)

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

# Import functions from Fastq2RNA.py
sys.path.insert(0, os.path.join(str(Path.home()), "Programs", "scripts"))
from Fastq2RNA import (
    GENOME_CONFIG,
    find_paired_files,
    run_fastp,
    run_star_mapping,
    run_homer_count,
    run_featurecounts,
    run_salmon_quant,
    aggregate_salmon_counts,
    convert_to_bam,
    generate_bigwig,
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
    """Download FASTQ files from SFTP server per sample subdirectory.

    Server structure:
      {project}/Other/{sample}/{sample}_R1.fastq.gz
      {project}/Other/{sample}/{sample}_R2.fastq.gz

    Downloads to: local_dir/ (flat)
    """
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

            # Skip if already downloaded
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
    """Download FASTQ files from Alibaba Cloud OSS via ossutil.

    Azenta structure:
      oss://gwjapan/{date}/{project_id}/{delivery_id}/{run}/
        +-- {sample}_L1_1.fq.gz
        +-- {sample}_L1_2.fq.gz
        +-- md5.md5
        +-- QC_summary.xls

    Downloads to: local_dir/ (flat)
    """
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

            # Skip if already downloaded (size check)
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

    # MD5 verification (if md5.md5 file is available)
    oss_path = config.get("oss_path", "")
    md5_remote = oss_path + "md5.md5" if not oss_path.endswith("md5.md5") else oss_path
    # Estimate md5 file path (same directory as samples)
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
    count_tool = config["count_tool"]

    trimmed_dir = os.path.join(local_dir, "trimmed")
    star_out = os.path.join(trimmed_dir, "STAR_out")
    salmon_out = os.path.join(trimmed_dir, "salmon_out")
    fastp_dir = os.path.join(local_dir, "fastp_reports")

    if save_to_lab:
        # No copy needed: just collect file names
        collected = []
        # Count table
        if count_tool == "salmon":
            if os.path.exists(os.path.join(salmon_out, "counts_salmon.tsv")):
                collected.append("counts_salmon.tsv")
            if os.path.exists(os.path.join(salmon_out, "tpm_salmon.tsv")):
                collected.append("tpm_salmon.tsv")
        elif count_tool == "featurecounts":
            if os.path.exists(os.path.join(star_out, "counts.txt")):
                collected.append("counts.txt")
        elif count_tool == "homer":
            if os.path.exists(os.path.join(star_out, "Homer", "Raw.txt")):
                collected.append("Raw.txt")
        # BAM
        bam_dir = os.path.join(star_out, "bam")
        if os.path.isdir(bam_dir):
            for f in sorted(os.listdir(bam_dir)):
                if f.endswith((".sorted.bam", ".sorted.bam.bai")):
                    collected.append(f)
        # bigWig
        bigwig_dir = os.path.join(star_out, "bigwig")
        if os.path.isdir(bigwig_dir):
            for f in sorted(os.listdir(bigwig_dir)):
                if f.endswith(".bw"):
                    collected.append(f)
        # fastp reports
        if os.path.isdir(fastp_dir):
            collected.append("fastp_reports/")
        # STAR logs
        if os.path.isdir(star_out):
            for f in sorted(os.listdir(star_out)):
                if f.endswith("Log.final.out"):
                    collected.append(f)
        logger.info(f"  Results in {local_dir}: {collected}")
        return collected

    # Legacy mode: copy to job_dir/results/
    results_dir = os.path.join(job_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    collected = []

    # Count table
    if count_tool == "salmon":
        salmon_tsv = os.path.join(salmon_out, "counts_salmon.tsv")
        if os.path.exists(salmon_tsv):
            shutil.copy2(salmon_tsv, os.path.join(results_dir, "counts_salmon.tsv"))
            collected.append("counts_salmon.tsv")
        tpm_tsv = os.path.join(salmon_out, "tpm_salmon.tsv")
        if os.path.exists(tpm_tsv):
            shutil.copy2(tpm_tsv, os.path.join(results_dir, "tpm_salmon.tsv"))
            collected.append("tpm_salmon.tsv")
    else:
        if count_tool == "featurecounts":
            counts_file = os.path.join(star_out, "counts.txt")
            if os.path.exists(counts_file):
                shutil.copy2(counts_file, os.path.join(results_dir, "counts.txt"))
                collected.append("counts.txt")
        elif count_tool == "homer":
            raw_txt = os.path.join(star_out, "Homer", "Raw.txt")
            if os.path.exists(raw_txt):
                shutil.copy2(raw_txt, os.path.join(results_dir, "Raw.txt"))
                collected.append("Raw.txt")

    # BAM
    bam_dir = os.path.join(star_out, "bam")
    if os.path.isdir(bam_dir):
        for f in sorted(os.listdir(bam_dir)):
            if f.endswith((".sorted.bam", ".sorted.bam.bai")):
                shutil.copy2(os.path.join(bam_dir, f), os.path.join(results_dir, f))
                collected.append(f)

    # bigWig
    bigwig_dir = os.path.join(star_out, "bigwig")
    if os.path.isdir(bigwig_dir):
        for f in sorted(os.listdir(bigwig_dir)):
            if f.endswith(".bw"):
                shutil.copy2(os.path.join(bigwig_dir, f), os.path.join(results_dir, f))
                collected.append(f)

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
    # Read config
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
    logger = logging.getLogger("fastq2rna")

    # Redirect stdout/stderr to log file (capture Fastq2RNA.py print output)
    sys.stdout = open(log_path, "a")
    sys.stderr = sys.stdout

    data_source = config.get("data_source", "sftp")

    try:
        logger.info("=" * 60)
        logger.info(f"  Job started: {job_dir}")
        logger.info(f"  Data source: {data_source}")
        logger.info(f"  Genome: {config['genome']}")
        logger.info(f"  Count tool: {config['count_tool']}")
        logger.info("=" * 60)

        # === Step 1: Download (skip for local) ===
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

        # === Step 2: fastp ===
        update_status(job_dir, status="trimming", step="Running fastp", progress_pct=25)
        logger.info("\n>>> fastp (QC & trimming)")
        fastq_dirs = [local_dir]
        trimmed_dirs, is_paired = run_fastp(fastq_dirs)

        if not is_paired:
            logger.info("  *** Single-End (SE) mode ***")

        count_tool = config["count_tool"]
        genome = config["genome"]

        if count_tool == "salmon":
            # === Salmon path ===
            update_status(job_dir, status="mapping", step="Running Salmon quant", progress_pct=45)
            logger.info("\n>>> Salmon quant")
            salmon_out_dirs = run_salmon_quant(trimmed_dirs, genome, is_paired)

            update_status(job_dir, status="counting", step="Gene-level aggregation", progress_pct=80)
            logger.info("\n>>> Gene aggregation")
            aggregate_salmon_counts(salmon_out_dirs, genome)

        else:
            # === STAR path ===
            annotation = config.get("annotation", "refseq")
            update_status(job_dir, status="mapping", step="Waiting for STAR alignment slot...", progress_pct=45)
            logger.info(f"\n>>> STAR mapping (annotation={annotation})")
            with alignment_lock(job_dir, update_status, logger):
                update_status(job_dir, step="Running STAR alignment", progress_pct=45)
                star_out_dirs = run_star_mapping(trimmed_dirs, genome, annotation, is_paired)

            update_status(
                job_dir,
                status="counting",
                step=f"Running {count_tool}",
                progress_pct=75,
            )
            logger.info(f"\n>>> {count_tool}")
            if count_tool == "homer":
                homer_pc = config.get("homer_pc", 0)
                run_homer_count(star_out_dirs, genome, pc=homer_pc)
            else:
                strandedness = config.get("strandedness", 0)
                run_featurecounts(star_out_dirs, genome, annotation, strandedness,
                                  is_paired=is_paired)

            # Optional post-processing
            # bigWig requires a sorted+indexed BAM, so also convert when make_bigwig is set
            if config.get("convert_bam") or config.get("make_bigwig"):
                update_status(job_dir, status="postprocessing", step="BAM conversion", progress_pct=85)
                logger.info("\n>>> BAM conversion (sort & index)")
                convert_to_bam(star_out_dirs)

            if config.get("make_bigwig"):
                update_status(job_dir, status="postprocessing", step="bigWig generation", progress_pct=90)
                logger.info("\n>>> bigWig generation")
                generate_bigwig(star_out_dirs)

        # === Collect results ===
        update_status(job_dir, status="finalizing", step="Collecting results", progress_pct=95)
        logger.info("\n>>> Collecting results")
        collected = collect_results(job_dir, config, logger)

        # === Cleanup (FASTQ + intermediate files) ===
        if config.get("cleanup"):
            import shutil
            import glob as glob_mod
            update_status(job_dir, status="finalizing", step="Cleaning up temp files", progress_pct=98)
            save_to_lab = config.get("save_to_lab", False)
            count_tool_cfg = config.get("count_tool", "")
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
                # Homer tag directories (intermediate — no longer needed after Raw.txt is generated)
                # Each sample eats hundreds of MB, so leaving these defeats the point of cleanup
                if count_tool_cfg == "homer":
                    homer_dir = os.path.join(star_out_dir, "Homer")
                    if os.path.isdir(homer_dir):
                        for entry in sorted(os.listdir(homer_dir)):
                            entry_path = os.path.join(homer_dir, entry)
                            # Only remove directories (= tag directories); keep Raw.txt etc.
                            if os.path.isdir(entry_path):
                                try:
                                    shutil.rmtree(entry_path)
                                    logger.info(f"  Removed Homer tag dir: {entry}")
                                except Exception as e:
                                    logger.warning(f"  Failed: {entry_path}: {e}")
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
        logger.info("  Pipeline completed!")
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
