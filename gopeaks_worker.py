#!/usr/bin/env python3
"""
gopeaks_worker.py -- GoPeaks / Summit peak calling background worker

Usage: python3 gopeaks_worker.py /path/to/job_dir

config.json:
    peak_caller: "summit" | "gopeaks"       (default: "summit")
    target_file: "/path/to/sample.bam"
    control_file: "/path/to/control.bam"   (optional)
    chromsize_file: "/path/to/mm10.chrom.sizes" (optional)
    save_dir: "/path/to/output/"
    output_name: "sample_GoPeaks_output"
    gopeaks_args: ["--mindist", "1000", "--minreads", "15", ...]
    blacklist_path: "/path/to/blacklist.bed" (optional)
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


def count_peaks_bed(filepath):
    """Count peaks in BED file (skip comments and empty lines)."""
    count = 0
    with open(filepath) as f:
        for line in f:
            if not line.startswith('#') and line.strip():
                count += 1
    return count


def filter_blacklist(peak_file, blacklist_file, out_dir, logger):
    """Blacklist filtering using bedtools intersect.
    Preserves comment lines (#) and filters data lines only.
    Results are saved to out_dir with _filtered suffix."""
    comment_lines = []
    data_lines = []
    with open(peak_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                comment_lines.append(line)
            else:
                data_lines.append(line)

    before = len(data_lines)
    if before == 0:
        return None, 0

    data_tmp = peak_file + ".data.tmp"
    with open(data_tmp, "w") as f:
        f.writelines(data_lines)

    cmd = ["bedtools", "intersect", "-v", "-a", data_tmp, "-b", blacklist_file]
    result = subprocess.run(cmd, capture_output=True, text=True)
    os.remove(data_tmp)

    if result.returncode != 0:
        logger.warning(f"Blacklist filter failed for {peak_file}: "
                       f"{result.stderr}")
        return None, 0

    base, ext = os.path.splitext(os.path.basename(peak_file))
    filtered_path = os.path.join(out_dir, f"{base}_filtered{ext}")
    with open(filtered_path, "w") as f:
        f.writelines(comment_lines)
        f.write(result.stdout)

    after = sum(1 for line in result.stdout.splitlines() if line.strip())
    removed = before - after
    logger.info(f"Blacklist filtered {os.path.basename(peak_file)}: "
                f"{before} -> {after} peaks ({removed} removed)")
    return filtered_path, removed


def _find_summit_script():
    """Locate summit.py in known paths."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "summit.py"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _run_one_bam(peak_caller, target_file, control_file, chromsize_file,
                 gopeaks_args, output_prefix, logger):
    """Run peak calling on a single BAM. Returns (result, peak_file, json_file)."""
    tool_label = "Summit" if peak_caller == "summit" else "GoPeaks"

    if peak_caller == "summit":
        summit_script = _find_summit_script()
        if not summit_script:
            raise FileNotFoundError("summit.py not found")
        cmd = [sys.executable, summit_script, "-b", target_file, "--canonical"]
    else:
        cmd = ["gopeaks", "-b", target_file]

    if control_file:
        cmd += ["-c", control_file]
    if chromsize_file:
        cmd += ["-s", chromsize_file]
    cmd += ["-o", output_prefix]
    cmd += gopeaks_args

    logger.info(f"Running ({tool_label}): {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"{tool_label} failed: {result.stderr}")

    # Output file naming: Summit uses dash, GoPeaks uses underscore
    if peak_caller == "summit":
        peak_file = f"{output_prefix}-peaks.bed"
        json_file = f"{output_prefix}-summit.json"
    else:
        peak_file = f"{output_prefix}_peaks.bed"
        json_file = f"{output_prefix}_gopeaks.json"

    return result, peak_file, json_file


def run_gopeaks(config, job_dir, save_dir, logger):
    """Run GoPeaks or Summit peak calling on multiple BAMs sequentially."""
    peak_caller = config.get("peak_caller", "summit")
    # Support both old (target_file) and new (target_files) config format
    target_files = config.get("target_files") or [config["target_file"]]
    control_file = config.get("control_file")
    chromsize_file = config.get("chromsize_file")
    gopeaks_args = config.get("gopeaks_args", [])
    output_prefix_base = config.get("output_prefix", "GoPeaks_output")
    tool_label = "Summit" if peak_caller == "summit" else "GoPeaks"
    n_files = len(target_files)

    update_status(job_dir, status="processing",
                  step=f"Running {tool_label} ({n_files} files)...",
                  started_at=now_iso(), progress_pct=5)

    # Verify files exist
    for tf in target_files:
        if not os.path.isfile(tf):
            raise FileNotFoundError(f"Target not found: {tf}")
    if control_file and not os.path.isfile(control_file):
        raise FileNotFoundError(f"Control not found: {control_file}")
    if chromsize_file and not os.path.isfile(chromsize_file):
        raise FileNotFoundError(f"Chromsize not found: {chromsize_file}")

    blacklist_path = config.get("blacklist_path")
    all_output_files = []
    all_filtered_files = []
    total_peak_count = 0
    per_sample_results = []
    last_stderr = ""

    for i, target_file in enumerate(target_files, 1):
        bam_stem = os.path.splitext(os.path.basename(target_file))[0]
        output_name = f"{bam_stem}_{output_prefix_base}"
        output_prefix = os.path.join(save_dir, output_name)

        # Progress: distribute 10-80% across files
        pct = int(10 + 70 * (i - 1) / n_files)
        update_status(job_dir,
                      step=f"[{i}/{n_files}] {bam_stem}...",
                      progress_pct=pct)

        result, peak_file, json_file = _run_one_bam(
            peak_caller, target_file, control_file, chromsize_file,
            gopeaks_args, output_prefix, logger)
        last_stderr = result.stderr or ""

        # Read metadata
        tool_meta = {}
        if os.path.isfile(json_file):
            with open(json_file) as f:
                tool_meta = json.load(f)
            logger.info(f"{tool_label} metadata: {tool_meta}")

        # Count peaks
        peak_count = 0
        if os.path.isfile(peak_file):
            peak_count = count_peaks_bed(peak_file)
        logger.info(f"Peak count ({bam_stem}): {peak_count}")

        # Blacklist filtering
        if blacklist_path and os.path.isfile(blacklist_path):
            bl_dir = os.path.join(save_dir, "blacklist_filtered")
            os.makedirs(bl_dir, exist_ok=True)
            if os.path.isfile(peak_file):
                fpath, removed = filter_blacklist(
                    peak_file, blacklist_path, bl_dir, logger)
                if fpath:
                    all_filtered_files.append(fpath)
                    peak_count = count_peaks_bed(fpath)
                    logger.info(f"Filtered peak count ({bam_stem}): {peak_count}")

        total_peak_count += peak_count
        per_sample_results.append({
            "bam": bam_stem, "peaks": peak_count, "meta": tool_meta})

    # Collect all output files
    for root, dirs, files in os.walk(save_dir):
        for fname in files:
            fp = os.path.join(root, fname)
            if not fname.endswith('.bam'):
                all_output_files.append(fp)

    # Create ZIP
    zip_name = output_prefix_base if n_files == 1 else f"{output_prefix_base}_{n_files}samples"
    zip_path = os.path.join(save_dir, f"{zip_name}_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in all_output_files + all_filtered_files:
            if fp != zip_path:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

    # Summary
    summary_parts = [f"{r['bam']}: {r['peaks']} peaks"
                     for r in per_sample_results]
    summary = "; ".join(summary_parts)

    update_status(job_dir, status="done",
                  step=f"Complete: {total_peak_count} peaks total "
                       f"({n_files} files)",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=all_output_files,
                  zip_path=zip_path,
                  peak_count=total_peak_count,
                  per_sample=per_sample_results,
                  gopeaks_stderr=last_stderr[-2000:])
    logger.info(f"Done ({tool_label}): {summary} -> {save_dir}")


def main(job_dir):
    # Prevent duplicate worker launch (lock file)
    lock_path = os.path.join(job_dir, "worker.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        sys.exit(0)  # Another worker already running

    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("gopeaks")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        run_gopeaks(config, job_dir, save_dir, logger)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 gopeaks_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
