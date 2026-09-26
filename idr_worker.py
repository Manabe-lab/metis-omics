#!/usr/bin/env python3
"""
idr_worker.py -- IDR (Irreproducible Discovery Rate) background worker

Usage: python3 idr_worker.py /path/to/job_dir

config.json:
    rep1_file: "/path/to/rep1.narrowPeak"
    rep2_file: "/path/to/rep2.narrowPeak"
    save_dir: "/path/to/output/"
    idr_opts: {
        "idr_thresh": 0.05,
        "rank": "signal.value",
        "peak_merge_method": "sum",
        "input_file_type": "narrowPeak",
        "plot": true
    }
    input_mode: "server" | "upload"
    job_id: "1710123456"
    created_at: "2026-03-16T14:30:00"

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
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


def detect_file_type(filepath):
    """Detect peak file type from extension."""
    name = os.path.basename(filepath).lower()
    if name.endswith('.narrowpeak'):
        return "narrowPeak"
    elif name.endswith('.broadpeak'):
        return "broadPeak"
    elif name.endswith('.bed'):
        return "bed"
    return "narrowPeak"  # default


def count_lines(filepath):
    """Count non-comment, non-empty lines."""
    count = 0
    with open(filepath) as f:
        for line in f:
            if not line.startswith('#') and line.strip():
                count += 1
    return count


def run_idr(config, job_dir, save_dir, logger):
    """Main IDR execution."""
    rep1_file = config["rep1_file"]
    rep2_file = config["rep2_file"]
    peak_list_file = config.get("peak_list_file")
    idr_opts = config.get("idr_opts", {})

    update_status(job_dir, status="processing",
                  step="Starting IDR analysis...",
                  started_at=now_iso(), progress_pct=10)

    # Verify files
    if not os.path.isfile(rep1_file):
        raise FileNotFoundError(f"Replicate 1 not found: {rep1_file}")
    if not os.path.isfile(rep2_file):
        raise FileNotFoundError(f"Replicate 2 not found: {rep2_file}")

    update_status(job_dir, step="Validating input files...", progress_pct=20)
    rep1_count = count_lines(rep1_file)
    rep2_count = count_lines(rep2_file)
    logger.info(f"Rep1: {rep1_count} peaks, Rep2: {rep2_count} peaks")

    # Build IDR command
    idr_thresh = idr_opts.get("idr_thresh", 0.05)
    rank = idr_opts.get("rank", "signal.value")
    peak_merge_method = idr_opts.get("peak_merge_method", "sum")
    input_file_type = idr_opts.get("input_file_type") or detect_file_type(rep1_file)
    do_plot = idr_opts.get("plot", True)

    output_file = os.path.join(save_dir, "idr_output.txt")

    # Use idr from PATH
    idr_bin = "idr"

    cmd = [
        idr_bin,
        "--samples", rep1_file, rep2_file,
        "--input-file-type", input_file_type,
        "--rank", rank,
        "--output-file", output_file,
        "--idr-threshold", str(idr_thresh),
        "--peak-merge-method", peak_merge_method,
    ]
    if peak_list_file:
        if not os.path.isfile(peak_list_file):
            raise FileNotFoundError(f"Peak list not found: {peak_list_file}")
        cmd += ["--peak-list", peak_list_file]
        logger.info(f"Using peak list: {peak_list_file}")
    if do_plot:
        cmd.append("--plot")

    update_status(job_dir, step="Running IDR...", progress_pct=30)
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"IDR failed: {result.stderr}")

    # Parse results
    update_status(job_dir, step="Analysing IDR results...", progress_pct=80)

    # Count peaks passing IDR threshold
    total_peaks = 0
    passed_peaks = 0
    if os.path.isfile(output_file):
        total_peaks = count_lines(output_file)
        passed_peaks = total_peaks  # IDR output only contains peaks passing threshold

    # Parse IDR stderr for summary
    idr_summary = result.stderr if result.stderr else ""

    # Collect output files
    output_files = []
    for fname in os.listdir(save_dir):
        fp = os.path.join(save_dir, fname)
        if os.path.isfile(fp):
            output_files.append(fp)

    # Create ZIP
    zip_path = os.path.join(save_dir, "idr_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in output_files:
            if fp != zip_path:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

    # Check for plot file (idr generates output_file.png)
    plot_file = output_file + ".png"
    has_plot = os.path.isfile(plot_file)

    update_status(job_dir, status="done",
                  step=f"Complete: {passed_peaks} peaks pass IDR < {idr_thresh}",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=output_files,
                  zip_path=zip_path,
                  rep1_peaks=rep1_count,
                  rep2_peaks=rep2_count,
                  passed_peaks=passed_peaks,
                  total_peaks=total_peaks,
                  idr_threshold=idr_thresh,
                  has_plot=has_plot,
                  plot_file=plot_file if has_plot else None,
                  idr_stderr=idr_summary[-2000:])
    logger.info(f"Done: {passed_peaks} peaks pass IDR threshold -> {save_dir}")


def main(job_dir):
    # Prevent duplicate worker launch
    lock_path = os.path.join(job_dir, "worker.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        sys.exit(0)

    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("idr")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        run_idr(config, job_dir, save_dir, logger)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 idr_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
