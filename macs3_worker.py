#!/usr/bin/env python3
"""
macs3_worker.py -- MACS3 callpeak / HMMRATAC background worker

Usage: python3 macs3_worker.py /path/to/job_dir

config.json:
    analysis_mode: "callpeak" | "hmmratac"
    target_files: ["/path/to/target.bam", ...]
    control_file: "/path/to/control.bam"          (callpeak only)
    save_dir: "/path/to/output/"
    macs3_args: ["-g", "mm", "-q", "0.05", ...]   (callpeak)
    hmmratac_args: ["-u", "20", "-l", "10", ...]   (hmmratac)
    output_name: "MACS3_output"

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


def count_peaks_narrowpeak(filepath):
    """Count peaks in narrowPeak/BED file (skip comments and empty lines)."""
    count = 0
    with open(filepath) as f:
        for line in f:
            if not line.startswith('#') and line.strip():
                count += 1
    return count


def filter_blacklist(peak_file, blacklist_file, out_dir, logger):
    """Blacklist filtering for MACS3 peak files.
    Preserves comment lines (#) and filters data lines only via bedtools intersect.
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


def _run_callpeak_single(target_file, control_file, macs3_args, output_name,
                         sample_dir, blacklist_path, logger):
    """Run macs3 callpeak for a single target file. Returns (peak_count, output_files, filtered_files)."""
    os.makedirs(sample_dir, exist_ok=True)

    cmd = ["macs3", "callpeak", "-t", target_file]
    if control_file:
        cmd += ["-c", control_file]
    cmd += ["-n", output_name, "--outdir", sample_dir]
    cmd += macs3_args

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"MACS3 callpeak failed for {os.path.basename(target_file)}: {result.stderr}")

    # Blacklist filtering
    filtered_files = []
    if blacklist_path and os.path.isfile(blacklist_path):
        bl_dir = os.path.join(sample_dir, "blacklist_filtered")
        os.makedirs(bl_dir, exist_ok=True)
        peak_suffixes = ('_peaks.narrowPeak', '_peaks.broadPeak',
                         '_summits.bed')
        for suffix in peak_suffixes:
            pf = os.path.join(sample_dir, f"{output_name}{suffix}")
            if os.path.isfile(pf):
                fpath, removed = filter_blacklist(
                    pf, blacklist_path, bl_dir, logger)
                if fpath:
                    filtered_files.append(fpath)

    # Collect output files
    output_files = []
    for fname in os.listdir(sample_dir):
        fp = os.path.join(sample_dir, fname)
        if not fname.endswith('.bam') and os.path.isfile(fp):
            output_files.append(fp)

    # Count peaks
    peak_count = 0
    if filtered_files:
        for fpath in filtered_files:
            bn = os.path.basename(fpath)
            if 'narrowPeak' in bn or 'broadPeak' in bn:
                peak_count = count_peaks_narrowpeak(fpath)
                break
    if peak_count == 0:
        for suffix in ('_peaks.narrowPeak', '_peaks.broadPeak'):
            pf = os.path.join(sample_dir, f"{output_name}{suffix}")
            if os.path.isfile(pf):
                peak_count = count_peaks_narrowpeak(pf)
                break
    if peak_count == 0:
        peak_file = os.path.join(sample_dir, f"{output_name}_peaks.xls")
        if os.path.isfile(peak_file):
            with open(peak_file) as f:
                peak_count = sum(1 for line in f
                                 if not line.startswith('#')
                                 and line.strip()) - 1

    return peak_count, output_files, filtered_files, result


def run_callpeak(config, job_dir, save_dir, logger):
    """Run macs3 callpeak — each target file processed individually."""
    target_files = config["target_files"]
    control_file = config.get("control_file")
    macs3_args = config.get("macs3_args", [])
    blacklist_path = config.get("blacklist_path")

    update_status(job_dir, status="processing",
                  step="Running MACS3 callpeak...",
                  started_at=now_iso(), progress_pct=10)

    # Verify files exist
    for fp in target_files:
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Target not found: {fp}")
    if control_file and not os.path.isfile(control_file):
        raise FileNotFoundError(f"Control not found: {control_file}")

    total = len(target_files)
    all_output_files = []
    all_filtered_files = []
    total_peaks = 0
    last_result = None

    for i, target_file in enumerate(target_files):
        sample_name = os.path.splitext(os.path.basename(target_file))[0]
        output_name = sample_name

        update_status(job_dir,
                      step=f"Running MACS3 callpeak ({i+1}/{total}): "
                           f"{sample_name}...",
                      progress_pct=10 + int(70 * i / total))

        # Each sample gets its own subdirectory if multiple samples
        if total > 1:
            sample_dir = os.path.join(save_dir, sample_name)
        else:
            sample_dir = save_dir

        pk, out_f, filt_f, last_result = _run_callpeak_single(
            target_file, control_file, macs3_args, output_name,
            sample_dir, blacklist_path, logger)

        total_peaks += pk
        all_output_files.extend(out_f)
        all_filtered_files.extend(filt_f)
        logger.info(f"Sample {sample_name}: {pk} peaks")

    # Blacklist filtering status
    if blacklist_path and os.path.isfile(blacklist_path):
        update_status(job_dir, step="Blacklist filtering complete",
                      progress_pct=85)

    # Create ZIP (all samples)
    zip_entries = list(all_output_files) + all_filtered_files
    zip_name = config.get("output_name", "MACS3_output")
    zip_path = os.path.join(save_dir, f"{zip_name}_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in zip_entries:
            if fp != zip_path:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

    update_status(job_dir, status="done",
                  step=f"Complete: {total_peaks} peaks ({total} samples)",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=all_output_files,
                  zip_path=zip_path,
                  peak_count=total_peaks,
                  macs3_stdout=last_result.stdout[-2000:] if last_result and last_result.stdout else "",
                  macs3_stderr=last_result.stderr[-2000:] if last_result and last_result.stderr else "")
    logger.info(f"Done: {total_peaks} peaks ({total} samples) → {save_dir}")


def run_hmmratac(config, job_dir, save_dir, logger):
    """Run macs3 hmmratac -- each target file processed individually."""
    target_files = config["target_files"]
    hmmratac_args = config.get("hmmratac_args", [])

    update_status(job_dir, status="processing",
                  step="Running MACS3 HMMRATAC...",
                  started_at=now_iso(), progress_pct=10)

    # Verify files exist
    for fp in target_files:
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Input not found: {fp}")

    total = len(target_files)
    all_output_files = []
    total_peaks = 0

    for i, target_file in enumerate(target_files):
        sample_name = os.path.splitext(os.path.basename(target_file))[0]
        output_name = sample_name

        update_status(job_dir,
                      step=f"Running HMMRATAC ({i+1}/{total}): "
                           f"{sample_name}...",
                      progress_pct=10 + int(70 * i / total))

        if total > 1:
            sample_dir = os.path.join(save_dir, sample_name)
        else:
            sample_dir = save_dir
        os.makedirs(sample_dir, exist_ok=True)

        cmd = ["macs3", "hmmratac", "-i", target_file]
        cmd += ["-n", output_name, "--outdir", sample_dir]
        cmd += hmmratac_args

        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        logger.info(f"stdout: {result.stdout}")
        logger.info(f"stderr: {result.stderr}")

        if result.returncode != 0:
            raise RuntimeError(
                f"HMMRATAC failed for {sample_name}: {result.stderr}")

        # Collect output files
        for fname in os.listdir(sample_dir):
            fp = os.path.join(sample_dir, fname)
            if os.path.isfile(fp):
                all_output_files.append(fp)

        # Count peaks
        peak_file = os.path.join(
            sample_dir, f"{output_name}_accessible_regions.narrowPeak")
        if os.path.isfile(peak_file):
            pk = count_peaks_narrowpeak(peak_file)
            total_peaks += pk
            logger.info(f"Sample {sample_name}: {pk} accessible regions")

    # Create ZIP
    zip_name = config.get("output_name", "HMMRATAC_output")
    zip_path = os.path.join(save_dir, f"{zip_name}_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in all_output_files:
            if fp != zip_path:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

    update_status(job_dir, status="done",
                  step=f"Complete: {total_peaks} accessible regions "
                       f"({total} samples)",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=all_output_files,
                  zip_path=zip_path,
                  peak_count=total_peaks,
                  macs3_stdout=result.stdout[-2000:] if result.stdout else "",
                  macs3_stderr=result.stderr[-2000:] if result.stderr else "")
    logger.info(f"Done: {total_peaks} accessible regions "
                f"({total} samples) -> {save_dir}")


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("macs3")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        analysis_mode = config.get("analysis_mode", "callpeak")

        if analysis_mode == "hmmratac":
            run_hmmratac(config, job_dir, save_dir, logger)
        else:
            run_callpeak(config, job_dir, save_dir, logger)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 macs3_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
