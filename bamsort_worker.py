#!/usr/bin/env python3
"""
bamsort_worker.py -- BAM file sorting background worker

Usage:
    python3 bamsort_worker.py /path/to/job_dir

config.json:
    input_mode: "server" | "upload"
    input_files: ["/abs/path/to/file.bam", ...]
    save_dir: "/abs/path/to/output/"
    threads: int

Status transitions:
    queued -> sorting -> done / error
"""

import sys
import os
import json
import time
import logging
import traceback
import subprocess
from datetime import datetime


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


def validate_bam(file_path, logger):
    """Check if BAM header is readable with sambamba."""
    try:
        subprocess.run(["sambamba", "view", "-H", file_path],
                       check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.warning(f"Invalid BAM: {file_path}: {e}")
        return False
    except FileNotFoundError:
        logger.error("sambamba not found in PATH")
        return False


def sort_bam(input_file, output_file, threads, logger):
    """Run sambamba sort."""
    cmd = f"sambamba sort -t {threads} -o {output_file} {input_file}"
    logger.info(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"sambamba sort failed: {result.stderr}")
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
    logger.info(f"Sorted: {output_file}")


def main(job_dir):
    # Logger setup
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("bamsort")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_files = config["input_files"]
        save_dir = config["save_dir"]
        threads = config.get("threads", 4)
        total = len(input_files)

        update_status(job_dir, status="sorting", step="Starting...",
                      started_at=now_iso(), progress_pct=0)

        os.makedirs(save_dir, exist_ok=True)

        sorted_files = []
        errors = []

        for i, file_path in enumerate(input_files):
            fname = os.path.basename(file_path)
            update_status(job_dir, step=f"Sorting ({i+1}/{total}): {fname}",
                          progress_pct=int(i / total * 100))

            if not os.path.isfile(file_path):
                msg = f"File not found: {file_path}"
                logger.error(msg)
                errors.append(msg)
                continue

            if not validate_bam(file_path, logger):
                msg = f"Invalid BAM: {fname}"
                logger.error(msg)
                errors.append(msg)
                continue

            output_bam = os.path.join(save_dir,
                                       fname.replace('.bam', '.sorted.bam'))
            try:
                sort_bam(file_path, output_bam, threads, logger)
                sorted_files.append(output_bam)
            except subprocess.CalledProcessError as e:
                msg = f"Sort failed: {fname}: {e.stderr}"
                logger.error(msg)
                errors.append(msg)

        # Complete
        if sorted_files:
            update_status(
                job_dir,
                status="done",
                step=f"Complete: {len(sorted_files)}/{total} files sorted",
                progress_pct=100,
                finished_at=now_iso(),
                sorted_files=sorted_files,
                errors=errors if errors else None,
            )
            logger.info(f"Done: {len(sorted_files)}/{total} files -> {save_dir}")
        else:
            update_status(
                job_dir,
                status="error",
                step="No files were sorted",
                progress_pct=100,
                finished_at=now_iso(),
                error="No valid BAM files were processed. " + "; ".join(errors),
            )
            logger.error("No files sorted")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(
            job_dir,
            status="error",
            step="Error",
            progress_pct=0,
            finished_at=now_iso(),
            error=str(e),
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bamsort_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
