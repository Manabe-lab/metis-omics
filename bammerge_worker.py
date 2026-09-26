#!/usr/bin/env python3
"""
bammerge_worker.py -- BAM merge + sort + index background worker

Usage: python3 bammerge_worker.py /path/to/job_dir

config.json:
    input_files: ["/abs/path/to/file.bam", ...]
    save_dir: "/abs/path/to/output/"
    output_filename: "merged.bam"
    threads: int

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
from datetime import datetime


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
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
    try:
        subprocess.run(["sambamba", "view", "-H", file_path],
                       check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError:
        logger.warning(f"Invalid BAM: {file_path}")
        return False
    except FileNotFoundError:
        logger.error("sambamba not found in PATH")
        return False


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("bammerge")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_files = config["input_files"]
        save_dir = config["save_dir"]
        output_filename = config.get("output_filename", "merged.bam")
        threads = config.get("threads", 4)

        update_status(job_dir, status="processing",
                      step="Validating BAM files...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)

        # Validate
        for fp in input_files:
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"File not found: {fp}")
            if not validate_bam(fp, logger):
                raise ValueError(f"Invalid BAM: {os.path.basename(fp)}")

        output_bam = os.path.join(save_dir, output_filename)
        mark_duplicates = config.get("mark_duplicates", True)

        # Merge
        update_status(job_dir, step=f"Merging {len(input_files)} BAM files...",
                      progress_pct=10)
        merge_cmd = f"sambamba merge -t {threads} {output_bam} {' '.join(input_files)}"
        logger.info(f"Running: {merge_cmd}")
        result = subprocess.run(merge_cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Merge failed: {result.stderr}")

        # Sort
        update_status(job_dir, step="Sorting merged BAM...", progress_pct=40)
        sorted_bam = output_bam + ".sorted"
        sort_cmd = f"sambamba sort -t {threads} -o {sorted_bam} {output_bam}"
        logger.info(f"Running: {sort_cmd}")
        result = subprocess.run(sort_cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Sort failed: {result.stderr}")
        os.rename(sorted_bam, output_bam)
        if os.path.isfile(sorted_bam + ".bai"):
            os.rename(sorted_bam + ".bai", output_bam + ".bai")

        # Mark duplicates
        if mark_duplicates:
            update_status(job_dir, step="Marking duplicates...",
                          progress_pct=65)
            markdup_bam = output_bam + ".markdup"
            markdup_cmd = (f"sambamba markdup -t {threads} "
                           f"{output_bam} {markdup_bam}")
            logger.info(f"Running: {markdup_cmd}")
            result = subprocess.run(markdup_cmd, shell=True,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"markdup failed: {result.stderr}")
            os.rename(markdup_bam, output_bam)
            if os.path.isfile(markdup_bam + ".bai"):
                os.rename(markdup_bam + ".bai", output_bam + ".bai")
            logger.info("Duplicate marking complete")

        # Index (if not already created)
        bai_path = output_bam + ".bai"
        if not os.path.isfile(bai_path):
            update_status(job_dir, step="Indexing...", progress_pct=90)
            index_cmd = f"sambamba index -t {threads} {output_bam}"
            logger.info(f"Running: {index_cmd}")
            result = subprocess.run(index_cmd, shell=True,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"Index failed: {result.stderr}")

        # Done
        output_files = [output_bam]
        if os.path.isfile(bai_path):
            output_files.append(bai_path)

        update_status(job_dir, status="done",
                      step=f"Complete: {output_filename}",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files)
        logger.info(f"Done: {output_bam}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bammerge_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
